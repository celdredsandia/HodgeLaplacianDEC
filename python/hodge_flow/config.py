"""Run configurations: loading, validation, defaults and PETSc options.

A run configuration is a YAML (or JSON) mapping validated by the JSON Schema
``hodge-run.schema.json`` shipped with this package, the single source of
truth for its fields, types, defaults and cross-field rules. hodge-cli never
reads YAML: :func:`to_options` turns a configuration into the PETSc options
that hodge-cli reads.
"""

from __future__ import annotations

import copy
import hashlib
import json
from importlib import resources
from pathlib import Path
from typing import Any

AXES = ("x", "y", "z")

COEFFICIENT_NAMES = ("density", "conductivity", "permittivity", "permeability", "gauge")
TENSOR_NAMES = ("conductivity", "permittivity", "permeability")


def physical_slots(physics: str, n: int, ks: int) -> dict[str, tuple[str, int, bool]]:
    """The slots of the straight ``ks``-form problem: ``{slot: (name, power, tensor_allowed)}``.

    Mirror of ``hodge::physical_slots()`` (``include/hodge/coefficient.hpp``):
    slots ``lower``, ``mass`` and ``upper`` weight the degrees ``ks-1``,
    ``ks`` and ``ks+1``; power -1 means the slot weight is the reciprocal.
    Raises :class:`ValueError` for diffusion of straight 1-forms in 3D.
    """

    def tensor(d: int) -> bool:
        return n == 1 or d in (1, n - 1)

    t: dict[str, tuple[str, int, bool]] = {}
    if physics == "diffusion":
        if ks == 0:
            t = {"mass": ("density", 1, False), "upper": ("conductivity", 1, tensor(1))}
        elif ks == n:
            t = {"lower": ("conductivity", -1, tensor(n - 1)), "mass": ("density", -1, False)}
        elif ks == n - 1:
            t = {"lower": ("gauge", 1, False), "mass": ("conductivity", -1, tensor(n - 1)),
                 "upper": ("density", -1, False)}
        else:
            raise ValueError(f"diffusion has no proxy for straight {ks}-forms in {n}D; use electromagnetics")
    elif physics == "electromagnetics":
        if ks == 1:
            t = {"lower": ("gauge", 1, False), "mass": ("permittivity", 1, tensor(1))}
            if n >= 2:
                t["upper"] = ("permeability", -1, n == 3)
        elif ks == 2 and n == 3:
            t = {"lower": ("gauge", 1, False), "mass": ("permeability", -1, True)}
        elif ks == 0:
            t = {"upper": ("permittivity", 1, tensor(1))}
        elif ks == n:
            t = {"lower": ("permittivity", -1, tensor(n - 1))}
    return t


def _coefficient_kinds(value) -> list[str]:
    items = value if isinstance(value, list) else [value]
    return ["constant" if isinstance(v, (int, float)) else str(v).split(":", 1)[0] for v in items]


def _coefficient_errors(c: dict) -> list[str]:
    coefs = c.get("coefficients")
    if not isinstance(coefs, dict) or "physics" not in coefs:
        return []
    n, k = c["dimension"], c["degree"]
    ks = k if c.get("orientation", "straight") == "straight" else n - k
    try:
        slots = physical_slots(coefs["physics"], n, ks)
    except ValueError as e:
        return [f"coefficients/physics: {e}"]
    by_name = {name: tensor for name, _, tensor in slots.values()}
    out = []
    for name in COEFFICIENT_NAMES:
        if name not in coefs:
            continue
        if name not in by_name:
            allowed = ", ".join(by_name) or "none"
            out.append(f"coefficients/{name}: does not enter this {coefs['physics']} problem (allowed: {allowed})")
            continue
        v = coefs[name]
        if isinstance(v, list) and len(v) > 1:
            if not by_name[name]:
                out.append(f"coefficients/{name}: must be a scalar here")
            elif len(v) != n:
                out.append(f"coefficients/{name}: a diagonal tensor needs {n} entries, got {len(v)}")
        if c.get("problem", "source") == "source" and any(
            kind not in ("constant", "trig") for kind in _coefficient_kinds(v)
        ):
            out.append(f"coefficients/{name}: source problems need constant or trig coefficients")
    return out


class ConfigError(ValueError):
    """A configuration that fails the schema or a semantic check.

    ``errors`` lists one message per problem, each prefixed with the path of
    the offending field.
    """

    def __init__(self, errors: list[str], source: str | None = None):
        self.errors = errors
        self.source = source
        head = f"{source}: " if source else ""
        super().__init__(head + "; ".join(errors))


def schema() -> dict:
    """The run-configuration JSON Schema (draft 2020-12)."""
    text = resources.files("hodge_flow").joinpath("hodge-run.schema.json").read_text()
    return json.loads(text)


def load(path: str | Path) -> dict:
    """Read a configuration file (YAML or JSON), without validating it."""
    import yaml

    text = Path(path).read_text()
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ConfigError(["the file must hold a mapping"], str(path))
    return data


def _path(error) -> str:
    return "/".join(str(p) for p in error.absolute_path) or "(top level)"


def errors(config: dict) -> list[str]:
    """Every problem with ``config``: schema violations, then semantic checks.

    The semantic checks repeat the schema's cross-field rules with clearer
    messages and add those the schema cannot express.
    """
    import jsonschema

    validator = jsonschema.Draft202012Validator(schema())
    found = []
    for e in sorted(validator.iter_errors(config), key=lambda e: list(e.absolute_path)):
        found.append(f"{_path(e)}: {e.message}")
    # The semantic checks give clearer messages for some schema rules; keep
    # one message per field, preferring the semantic one.
    semantic = _semantic_errors(config)
    covered = {m.split(":", 1)[0] for m in semantic}
    found = [m for m in found if m.split(":", 1)[0] not in covered] + semantic
    return list(dict.fromkeys(found))


def _semantic_errors(c: dict) -> list[str]:
    out = []
    n, k = c.get("dimension"), c.get("degree")
    if not isinstance(n, int) or not isinstance(k, int):
        return out
    if not 0 <= k <= n:
        out.append(f"degree: must be between 0 and the dimension ({n}), got {k}")
    mesh = c.get("mesh", {})
    for key in ("cells", "lengths"):
        v = mesh.get(key)
        if isinstance(v, list) and len(v) != n:
            out.append(f"mesh/{key}: needs one entry per axis ({n}), got {len(v)}")
    for ax in c.get("boundary", {}):
        if ax in AXES and AXES.index(ax) >= n:
            out.append(f"boundary/{ax}: a {n}D box has no {ax} axis")
    if c.get("problem", "source") == "eigen":
        for key in ("manufactured", "boundary_data"):
            if key in c:
                out.append(f"{key}: only for source problems")
        if c.get("matrix_free"):
            out.append("matrix_free: only for source problems")
    elif "eigen" in c:
        out.append("eigen: only for eigen problems")
    out += _coefficient_errors(c)
    if c.get("matrix_free"):
        if c.get("formulation", "primal") != "primal":
            out.append("matrix_free: needs the primal formulation")
        if c.get("operator", "declib") != "declib":
            out.append("matrix_free: needs the declib operator")
    return out


def validate(config: dict, source: str | None = None) -> dict:
    """Raise :class:`ConfigError` if ``config`` has problems; return it otherwise."""
    found = errors(config)
    if found:
        raise ConfigError(found, source)
    return config


def normalize(config: dict) -> dict:
    """A validated configuration with every default filled in.

    Lists per axis are expanded (``cells: 8`` becomes ``[8, 8]`` in 2D) and
    every axis gets an explicit boundary entry ``{"low": ..., "high": ...}``.
    """
    validate(config)
    c = copy.deepcopy(config)
    s = schema()["properties"]
    for key, prop in s.items():
        if "default" in prop and key not in c:
            c[key] = prop["default"]
    n = c["dimension"]
    mesh = c.setdefault("mesh", {})
    mesh.setdefault("backend", "stag")
    mesh.setdefault("stencil_width", 1)
    cells = mesh.get("cells", 8 if n == 3 else 16)
    mesh["cells"] = cells if isinstance(cells, list) else [cells] * n
    lengths = mesh.get("lengths", 1.0)
    mesh["lengths"] = [float(v) for v in (lengths if isinstance(lengths, list) else [lengths] * n)]
    bc = c.setdefault("boundary", {})
    for ax in AXES[:n]:
        v = bc.get(ax, "periodic")
        bc[ax] = {"low": v, "high": v} if isinstance(v, str) else dict(v)
    ref = c.setdefault("refinement", {})
    ref.setdefault("levels", 3)
    ref.setdefault("factor", 2)
    if c["problem"] == "eigen":
        c.setdefault("eigen", {}).setdefault("count", 10)
        for key in ("manufactured", "boundary_data", "matrix_free"):
            c.pop(key, None)
    if "coefficients" in c:
        coefs = c["coefficients"]
        coefs.setdefault("average", "layered")
        coefs.setdefault("allow_misaligned", False)
    c.setdefault("solver_options", {})
    return c


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def to_options(config: dict) -> list[str]:
    """The PETSc options for hodge-cli, one ``-name value`` per line.

    They describe the problem only; ``hodge-flow run`` adds ``-hodge_solve``
    and ``-hodge_output``.
    """
    c = normalize(config)
    n = c["dimension"]
    o = [
        f"-hodge_problem {c['problem']}",
        f"-hodge_dim {n}",
        f"-hodge_k {c['degree']}",
        f"-hodge_orientation {c['orientation']}",
        f"-hodge_mapping {c['grid_mapping']}",
        f"-hodge_formulation {c['formulation']}",
        f"-hodge_operator {c['operator']}",
        "-hodge_cells " + ",".join(str(v) for v in c["mesh"]["cells"]),
        "-hodge_lengths " + ",".join(repr(v) for v in c["mesh"]["lengths"]),
        f"-hodge_stencil_width {c['mesh']['stencil_width']}",
        f"-hodge_levels {c['refinement']['levels']}",
        f"-hodge_refinement_factor {c['refinement']['factor']}",
    ]
    for ax in AXES[:n]:
        b = c["boundary"][ax]
        if b["low"] == b["high"]:
            o.append(f"-hodge_bc_{ax} {b['low']}")
        else:
            o += [f"-hodge_bc_{ax}_low {b['low']}", f"-hodge_bc_{ax}_high {b['high']}"]
    if c["problem"] == "source":
        o += [f"-hodge_manufactured {c['manufactured']}", f"-hodge_bc_data {c['boundary_data']}"]
        if c["matrix_free"]:
            o.append("-hodge_matrix_free")
    else:
        o.append(f"-hodge_eigen_count {c['eigen']['count']}")
    if "coefficients" in c:
        coefs = c["coefficients"]
        o.append(f"-hodge_physics {coefs['physics']}")
        for name in COEFFICIENT_NAMES:
            if name in coefs:
                items = coefs[name] if isinstance(coefs[name], list) else [coefs[name]]
                text = "|".join(f"constant:{v!r}" if isinstance(v, (int, float)) else v for v in items)
                o.append(f"-hodge_coef_{name} {text}")
        o.append(f"-hodge_coef_average {coefs['average']}")
        if coefs["allow_misaligned"]:
            o.append("-hodge_coef_allow_misaligned")
    for name, v in c["solver_options"].items():
        o.append(f"-{name}" if v is True else f"-{name} {_value(v)}")
    return o


def config_hash(config: dict, length: int = 8) -> str:
    """A short hash of the normalized configuration (stable across key order)."""
    text = json.dumps(normalize(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def _bc_tag(b: dict) -> str:
    letter = {"periodic": "P", "essential": "E", "natural": "N"}
    lo, hi = letter[b["low"]], letter[b["high"]]
    return lo if lo == hi else lo + hi


def stem(config: dict) -> str:
    """A readable, deterministic run name: problem, n, k, types, boundary and a hash.

    The configuration's ``name`` replaces the readable part when it is set.
    """
    c = normalize(config)
    if "name" in c:
        return f"{c['name']}-{config_hash(config)}"
    bc = "".join(_bc_tag(c["boundary"][ax]) for ax in AXES[: c["dimension"]])
    parts = [
        c["problem"],
        f"n{c['dimension']}k{c['degree']}",
        c["orientation"][0] + ("p" if c["grid_mapping"] == "straight_on_primal" else "d"),
        c["formulation"],
        bc,
    ]
    if "coefficients" in c:
        parts.append({"diffusion": "diff", "electromagnetics": "em"}[c["coefficients"]["physics"]])
    return "-".join(parts) + "-" + config_hash(config)


def template() -> str:
    """A commented YAML template listing every field with its default and description.

    The uncommented part is a valid 2D source-problem configuration; the
    eigen-only block is commented out.
    """
    s = schema()
    lines = [f"# {s['title']} configuration", f"# {s['description']}", ""]
    axis_choices = "periodic | essential | natural | {low: essential, high: natural}"

    def emit(props: dict, required: list[str], indent: int, commented: bool = False):
        pad = "  " * indent
        hide = "# " if commented else ""
        for key, p in props.items():
            desc = p.get("description", "")
            if desc:
                lines.append(f"{pad}# {desc}")
            if p.get("type") == "object" and "properties" in p and key != "boundary":
                off = commented or key in ("eigen", "coefficients")
                note = {
                    "eigen": "  # eigen problems only (drop manufactured and boundary_data)",
                    "coefficients": "  # material coefficients (optional)",
                }.get(key, "")
                lines.append(f"{pad}{'# ' if off else ''}{key}:{note}")
                emit(p["properties"], p.get("required", []), indent + 1, off)
                continue
            if key == "boundary":
                lines.append(f"{pad}{hide}boundary:")
                lines.append(f"{pad}  {hide}x: periodic  # {axis_choices}")
                lines.append(f"{pad}  {hide}y: {{low: essential, high: natural}}")
                lines.append(f"{pad}  # z: periodic  # 3D only")
                continue
            if "default" in p:
                value = json.dumps(p["default"])
            elif key == "dimension":
                value = "2"
            elif key == "degree":
                value = "1"
            else:
                value = None
            choices = f"  # one of: {', '.join(map(str, p['enum']))}" if "enum" in p else ""
            req = "  # required" if key in required else ""
            if value is None:
                lines.append(f"{pad}# {key}:{choices}")
            else:
                lines.append(f"{pad}{hide}{key}: {value}{choices}{req}")

    emit(s["properties"], s.get("required", []), 0)
    return "\n".join(lines) + "\n"


def reference_rst() -> str:
    """The configuration reference as reStructuredText (for the docs)."""
    s = schema()

    def kind(p: dict) -> str:
        if "enum" in p:
            return " | ".join(f"``{v}``" for v in p["enum"])
        if p.get("$ref") == "#/$defs/coefficient":
            return "number | string | list (tensor)"
        if "$ref" in p:
            return "``periodic`` | ``essential`` | ``natural`` | ``{low, high}``"
        if "oneOf" in p:
            return " or ".join(o.get("type", "?") if o.get("type") != "array" else "list" for o in p["oneOf"])
        t = p.get("type", "")
        return " | ".join(t) if isinstance(t, list) else t

    rows = []

    def walk(props: dict, prefix: str):
        for key, p in props.items():
            name = prefix + key
            default = f"``{json.dumps(p['default'])}``" if "default" in p else ""
            rows.append((f"``{name}``", kind(p), default, p.get("description", "")))
            if p.get("type") == "object" and "properties" in p:
                walk(p["properties"], name + ".")

    walk(s["properties"], "")
    out = [
        ".. list-table::",
        "   :header-rows: 1",
        "   :widths: 20 25 10 45",
        "",
        "   * - Field",
        "     - Type",
        "     - Default",
        "     - Description",
    ]
    for r in rows:
        out.append(f"   * - {r[0]}")
        out += [f"     - {v}" for v in r[1:]]
    return "\n".join(out) + "\n"
