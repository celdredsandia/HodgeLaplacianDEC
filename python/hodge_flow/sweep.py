"""Sweeps: one base configuration plus lists of values, expanded into runs.

A sweep file is YAML::

    base:                       # fields shared by every run
      problem: source
      refinement: {levels: 2}
    vary:                       # field path -> list of values (cartesian product)
      dimension: [1, 2, 3]
      degree: [0, 1, 2, 3]
      orientation: [straight, twisted]
      boundary: [{x: periodic}, {x: essential, y: natural}]
    where:                      # optional: keep only combinations matching ALL rules
      - {formulation: mixed, degree: {not: 0}}
    exclude:                    # optional: drop combinations matching ANY rule
      - {dimension: 3, formulation: mixed}

Field paths use dots for nested fields (``mesh.cells``). A value in a rule
matches by equality, or ``{not: v}``, or ``{in: [...]}``. Combinations
that fail the schema (``degree: 3`` in 2D, a ``z`` boundary in 1D...) are
dropped and reported, so a sweep can be written as a plain product.

Products whose lists depend on each other (other boundary sets in 3D than
in 2D, say) go in a list of sub-sweeps, each expanded on its own and merged
in order; the top-level ``base`` is shared::

    base: {problem: source, refinement: {levels: 2}}
    sweeps:
      - base: {dimension: 1, mesh: {cells: 16}}
        vary: {boundary: [{x: periodic}, {x: essential}]}
      - base: {dimension: 3, mesh: {cells: 8}}
        vary: {boundary: [{x: periodic, y: periodic, z: periodic}]}
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from pathlib import Path

from . import config as cfg


@dataclass
class Expansion:
    """The result of expanding a sweep."""

    configs: list[dict] = field(default_factory=list)  # valid runs, in product order
    dropped: list[tuple[dict, list[str]]] = field(default_factory=list)  # invalid combinations and why
    excluded: int = 0  # combinations removed by where/exclude rules


def _get(d: dict, path: str):
    for part in path.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def _set(d: dict, path: str, value) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        d = d.setdefault(part, {})
    d[parts[-1]] = copy.deepcopy(value)


def _matches(value, rule) -> bool:
    if isinstance(rule, dict) and set(rule) == {"not"}:
        return value != rule["not"]
    if isinstance(rule, dict) and set(rule) == {"in"}:
        return value in rule["in"]
    return value == rule


def _rule_holds(config: dict, rule: dict) -> bool:
    return all(_matches(_get(config, path), want) for path, want in rule.items())


def _merge(a: dict, b: dict) -> dict:
    """Deep merge: values of ``b`` win, nested mappings merge."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def expand(spec: dict) -> Expansion:
    """Expand a sweep mapping into validated configurations."""
    unknown = set(spec) - {"base", "vary", "where", "exclude", "sweeps"}
    if unknown:
        raise cfg.ConfigError([f"unknown sweep keys: {', '.join(sorted(unknown))}"])
    if "sweeps" in spec:
        if set(spec) - {"base", "sweeps"}:
            raise cfg.ConfigError(["with sweeps, the top level holds only base and sweeps"])
        total = Expansion()
        seen = set()
        for i, sub in enumerate(spec["sweeps"]):
            if not isinstance(sub, dict) or "sweeps" in sub:
                raise cfg.ConfigError([f"sweeps/{i}: a sub-sweep is a mapping without its own sweeps"])
            part = expand({**sub, "base": _merge(spec.get("base", {}) or {}, sub.get("base", {}) or {})})
            for c in part.configs:
                key = cfg.config_hash(c, 16)
                if key not in seen:
                    seen.add(key)
                    total.configs.append(c)
            total.dropped += part.dropped
            total.excluded += part.excluded
        return total
    base = spec.get("base", {}) or {}
    vary = spec.get("vary", {}) or {}
    for path, values in vary.items():
        if not isinstance(values, list) or not values:
            raise cfg.ConfigError([f"vary/{path}: needs a non-empty list"])
    where = spec.get("where", []) or []
    exclude = spec.get("exclude", []) or []
    out = Expansion()
    paths = list(vary)
    seen = set()
    for combo in itertools.product(*(vary[p] for p in paths)):
        c = copy.deepcopy(base)
        for path, value in zip(paths, combo):
            _set(c, path, value)
        if not all(_rule_holds(c, r) for r in where) or any(_rule_holds(c, r) for r in exclude):
            out.excluded += 1
            continue
        problems = cfg.errors(c)
        if problems:
            out.dropped.append((c, problems))
            continue
        key = cfg.config_hash(c, 16)
        if key in seen:  # two combinations that normalize to the same run
            continue
        seen.add(key)
        out.configs.append(c)
    return out


def load(path: str | Path) -> dict:
    """Read a sweep file."""
    import yaml

    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise cfg.ConfigError(["a sweep file holds a mapping"], str(path))
    return data


def write(expansion: Expansion, directory: str | Path) -> list[Path]:
    """Write one ``<stem>.yaml`` per configuration into ``directory``."""
    import yaml

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in expansion.configs:
        p = d / f"{cfg.stem(c)}.yaml"
        p.write_text(yaml.safe_dump(c, sort_keys=False))
        paths.append(p)
    return paths
