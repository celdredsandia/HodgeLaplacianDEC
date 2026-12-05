"""Reading results files and collecting a folder of runs.

This module reads the HodgeLaplacianDEC groups of a results file (the
``/hodge`` attributes, ``/hodge/convergence`` and ``/hodge/spectrum``) with
h5py; they are tables, not forms. Meshes and forms (solutions, errors,
eigenforms) are DecLib data and are read with ``declib.post``
(:mod:`hodge_flow.fields`), which also gives the reconstructed-field errors
:func:`load_run` adds to source-problem tables when it is available.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SOURCE_ERRORS = ("error_max", "error_l2", "error_l2_d", "error_l2_delta")
# Errors of the reconstructed field (declib.post), when the run has them.
FIELD_ERRORS = ("field_error_l2", "field_error_max")


def _text(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.generic):
        return v.item()
    return v


@dataclass
class Results:
    """The HodgeLaplacianDEC part of one results file."""

    path: Path
    attrs: dict  # the /hodge attributes, plus declib_version
    table: dict[str, np.ndarray]  # per-level datasets (squeezed); spectra are (levels, modes)

    @property
    def problem(self) -> str:
        """``source`` or ``eigen``."""
        return self.attrs["problem"]

    @property
    def levels(self) -> int:
        """Number of refinement levels in the table."""
        return len(self.table["h"])


def read(path: str | Path) -> Results:
    """Read the ``/hodge`` attributes and the convergence or spectrum data of a results file."""
    import h5py

    p = Path(path)
    with h5py.File(p, "r") as f:
        if "hodge" not in f:
            raise ValueError(f"{p}: not a HodgeLaplacianDEC results file (no /hodge group)")
        g = f["hodge"]
        attrs = {k: _text(v) for k, v in g.attrs.items()}
        version = attrs.get("hodge_format_version")
        if version != 1:
            raise ValueError(f"{p}: unknown hodge_format_version {version}")
        if "declib_version" in f.attrs:
            attrs["declib_version"] = _text(f.attrs["declib_version"])
        sub = "convergence" if attrs["problem"] == "source" else "spectrum"
        if sub not in g:
            raise ValueError(f"{p}: no /hodge/{sub} (the run did not finish)")
        table = {}
        for name, ds in g[sub].items():
            a = ds[()]
            # Per-level integers are stored with shape (levels, 1).
            if a.ndim == 2 and a.shape[1] == 1 and name != "cells":
                a = a[:, 0]
            table[name] = a
    return Results(p, attrs, table)


def rates(h: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Observed rates log(e_j / e_{j+1}) / log(h_j / h_{j+1}) between consecutive levels.

    NaN where an error is zero or not finite (a solved form that is exact).
    """
    h = np.asarray(h, dtype=float)
    e = np.asarray(e, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
    r[~np.isfinite(r)] = np.nan
    return r


def eigenvalue_errors(r: Results) -> np.ndarray:
    """Relative eigenvalue errors, (levels, modes); absolute for a zero eigenvalue."""
    exact, computed = r.table["exact"], r.table["computed"]
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(computed - exact) / np.where(exact == 0, 1.0, np.abs(exact))
    return rel


@dataclass
class Run:
    """One run folder: its configuration, status and results."""

    name: str
    directory: Path
    config: dict | None
    status: str  # from run.json: ok / failed; "missing" if it never ran
    info: dict = field(default_factory=dict)
    results: Results | None = None
    error: str | None = None  # why the results could not be read

    def summary(self) -> dict:
        """A flat record for tables: problem, n, k, types, boundary and the key numbers."""
        out = {"name": self.name, "status": self.status}
        if self.results is None:
            if self.error:
                out["error"] = self.error
            return out
        a, t = self.results.attrs, self.results.table
        out.update(problem=a["problem"], dimension=int(a["dimension"]), degree=int(a["degree"]),
                   orientation=a["orientation"], mapping=a["mapping"], formulation=a["formulation"],
                   boundary=a["boundary"], levels=self.results.levels, h_min=float(t["h"][-1]))
        if a.get("physics", "none") != "none":
            out["physics"] = a["physics"]
            out["coefficients"] = a.get("coefficients")
        if a["problem"] == "source":
            out["boundary_data"] = a.get("boundary_data")
            for e in SOURCE_ERRORS + FIELD_ERRORS:
                if e not in t:
                    continue
                out[e] = float(t[e][-1])
                r = rates(t["h"], t[e])
                out[f"rate_{e}"] = None if len(r) == 0 or math.isnan(r[-1]) else float(r[-1])
            out["converged"] = bool(np.all(t["reason"] > 0))
        else:
            rel = eigenvalue_errors(self.results)
            h = t["h"]
            # Variable coefficients have no exact spectrum: each level is
            # compared with the next (self-convergence), so the finest has none.
            if np.all(np.isnan(t["exact"][-1])) and self.results.levels > 1:
                rel, h = rel[:-1], h[:-1]
                out["reference"] = "next level"
            exact = t["exact"][len(h) - 1]
            nonzero = exact > 0
            out["modes"] = int(exact.size)
            out["betti"] = int(t["harmonic"][-1])
            out["zero_modes"] = int(t["zero_modes"][-1])
            out["max_eigenvalue_error"] = float(np.nanmax(rel[-1])) if np.isfinite(rel[-1]).any() else None
            for key in ("subspace_error", "vector_error"):
                row = t[key][len(h) - 1]
                out[f"max_{key}"] = float(np.nanmax(row)) if np.isfinite(row).any() else None
            if len(h) > 1 and nonzero.any():
                r = np.array([rates(h, rel[:, i])[-1] for i in np.flatnonzero(nonzero)])
                out["min_eigenvalue_rate"] = float(np.nanmin(r)) if np.isfinite(r).any() else None
            else:
                out["min_eigenvalue_rate"] = None
        return out


def load_run(directory: str | Path, field_errors: bool = True) -> Run:
    """Read one run folder written by ``hodge-flow run``.

    With ``field_errors`` (and declib.post available), source runs also get
    the reconstructed-field errors (:func:`hodge_flow.fields.add_field_errors`).
    """
    import yaml

    d = Path(directory)
    config = yaml.safe_load((d / "config.yaml").read_text()) if (d / "config.yaml").exists() else None
    info = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    run = Run(d.name, d, config, info.get("status", "missing"), info)
    if (d / "results.h5").exists():
        try:
            run.results = read(d / "results.h5")
        except (OSError, ValueError, KeyError) as e:
            run.error = str(e)
    if field_errors and run.results is not None:
        from . import fields

        fields.add_field_errors(run)
    return run


def collect(results_dir: str | Path, field_errors: bool = True) -> list[Run]:
    """Every run folder (one holding ``config.yaml``) under ``results_dir``, sorted by name."""
    root = Path(results_dir)
    return [load_run(p.parent, field_errors) for p in sorted(root.glob("*/config.yaml"))]


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1e4 else f"{v:.3e}"
    return str(v)


def markdown(records: list[dict], columns: list[str] | None = None) -> str:
    """A Markdown table of summary records."""
    if not records:
        return "(no runs)\n"
    if columns is None:
        columns = []
        for r in records:
            columns += [k for k in r if k not in columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for r in records:
        lines.append("| " + " | ".join(_fmt(r.get(c)) for c in columns) + " |")
    return "\n".join(lines) + "\n"


SOURCE_COLUMNS = ["name", "status", "dimension", "degree", "orientation", "mapping", "formulation", "boundary",
                  "boundary_data", "error_l2", "rate_error_l2", "error_max", "rate_error_max", "rate_error_l2_d",
                  "rate_error_l2_delta", "field_error_l2", "rate_field_error_l2", "rate_field_error_max"]
EIGEN_COLUMNS = ["name", "status", "dimension", "degree", "orientation", "mapping", "formulation", "boundary",
                 "betti", "zero_modes", "modes", "max_eigenvalue_error", "min_eigenvalue_rate", "max_subspace_error",
                 "max_vector_error"]


def write_summary(runs: list[Run], directory: str | Path) -> tuple[Path, Path]:
    """Write ``summary.json`` (every record) and ``summary.md`` (source and eigen tables) into ``directory``."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    records = [r.summary() for r in runs]
    jpath = d / "summary.json"
    jpath.write_text(json.dumps(records, indent=2) + "\n")
    parts = []
    src = [r for r in records if r.get("problem") == "source"]
    eig = [r for r in records if r.get("problem") == "eigen"]
    bad = [r for r in records if "problem" not in r]
    if src:
        parts += ["## Source problems", "", markdown(src, SOURCE_COLUMNS)]
    if eig:
        parts += ["## Eigenproblems", "", markdown(eig, EIGEN_COLUMNS)]
    if bad:
        parts += ["## Runs without results", "", markdown(bad, ["name", "status", "error"])]
    mpath = d / "summary.md"
    mpath.write_text("\n".join(parts) if parts else "(no runs)\n")
    return jpath, mpath
