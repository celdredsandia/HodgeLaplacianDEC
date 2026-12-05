"""End to end: run small configurations with hodge-cli, collect them, plot them."""

import json

import numpy as np
import pytest

from hodge_flow import cli as hcli
from hodge_flow import config as cfg
from hodge_flow import results as res
from hodge_flow import run

SOURCE = {
    "dimension": 2,
    "degree": 1,
    "orientation": "twisted",
    "boundary": {"x": "essential", "y": {"low": "essential", "high": "natural"}},
    "boundary_data": "inhomogeneous",
    "mesh": {"cells": 8},
    "refinement": {"levels": 2},
}
EIGEN = {
    "problem": "eigen",
    "dimension": 2,
    "degree": 1,
    "formulation": "mixed",
    "boundary": {"x": "natural"},
    "mesh": {"cells": 8},
    "refinement": {"levels": 2},
    "eigen": {"count": 4},
}


def test_rates():
    h = np.array([0.1, 0.05, 0.025])
    assert np.allclose(res.rates(h, 3 * h**2), [2, 2])
    r = res.rates(h, np.array([1e-3, 0.0, 0.0]))
    assert np.isnan(r).all()


def test_dry_run_commands(tmp_path):
    out = run.run_one(SOURCE, tmp_path, cli="hodge-cli", ranks=4, dry_run=True)
    assert out.status == "dry-run" and not out.directory.exists()
    argv = run.command(SOURCE, "hodge-cli", 4, "mpiexec", ["--oversubscribe"])
    assert argv[:4] == ["mpiexec", "-n", "4", "--oversubscribe"]
    assert argv[4:] == ["hodge-cli", "-options_file", "hodge.opts", "-hodge_solve", "-hodge_output", "results.h5"]
    assert "-hodge_output" not in run.command({**SOURCE, "output": False}, "hodge-cli")


def test_run_collect_and_plot(tmp_path, cli):
    results_dir = tmp_path / "results"
    out = run.run_many([SOURCE, EIGEN], results_dir, jobs=2, cli=cli, progress=None)
    for r in out:
        assert r.status == "ok", (r.directory / "log.txt").read_text()
        assert (r.directory / "hodge.opts").read_text().splitlines() == cfg.to_options(
            SOURCE if r.name.startswith("source") else EIGEN)
        info = json.loads((r.directory / "run.json").read_text())
        assert info["config_hash"] == cfg.config_hash(SOURCE if r.name.startswith("source") else EIGEN)
        assert info["declib_version"] and info["hodge_revision"]

    # Up-to-date runs are skipped; a changed configuration reruns.
    again = run.run_many([SOURCE, EIGEN], results_dir, cli=cli, progress=None)
    assert [r.status for r in again] == ["skipped", "skipped"]

    runs = res.collect(results_dir)
    assert len(runs) == 2
    by = {r.results.problem: r for r in runs}
    s = by["source"].summary()
    assert s["status"] == "ok" and s["converged"]
    assert s["rate_error_l2"] > 1.3  # twisted 1-form with data on dual half cells: L2 rate 3/2 (theory)
    e = by["eigen"].summary()
    assert e["zero_modes"] == e["betti"] == 1
    assert e["min_eigenvalue_rate"] > 1.8
    assert e["max_subspace_error"] < 1e-8

    # The summary matches what hodge-cli wrote, and the CLI front end works.
    assert hcli.main(["collect", str(results_dir), "--plots"]) == 0
    records = json.loads((results_dir / "summary.json").read_text())
    assert {r["name"] for r in records} == {r.name for r in runs}
    assert "## Source problems" in (results_dir / "summary.md").read_text()
    pngs = sorted(p.name for p in (results_dir / "plots").glob("*.png"))
    assert "rates.png" in pngs and len(pngs) == 4


def test_failed_run_is_reported(tmp_path, cli):
    bad = {**SOURCE, "solver_options": {"hodge_ksp_type": "no_such_solver"}}
    (r,) = run.run_many([bad], tmp_path, cli=cli, progress=None)
    assert r.status == "failed"
    assert json.loads((r.directory / "run.json").read_text())["status"] == "failed"
    (rec,) = [x.summary() for x in res.collect(tmp_path)]
    assert rec["status"] == "failed" and "problem" not in rec


def test_cli_validate_and_options(tmp_path, capsys):
    good = tmp_path / "good.yaml"
    good.write_text("dimension: 1\ndegree: 1\nboundary: {x: essential}\n")
    bad = tmp_path / "bad.yaml"
    bad.write_text("dimension: 1\ndegree: 2\n")
    assert hcli.main(["validate", str(good)]) == 0
    assert hcli.main(["validate", str(good), str(bad)]) == 1
    assert "degree" in capsys.readouterr().out
    assert hcli.main(["options", str(good)]) == 0
    assert "-hodge_bc_x essential" in capsys.readouterr().out


MATERIAL_EIGEN = {
    "problem": "eigen",
    "dimension": 2,
    "degree": 1,
    "boundary": {"x": "essential"},
    "mesh": {"cells": 8},
    "refinement": {"levels": 3},
    "eigen": {"count": 4},
    "coefficients": {"physics": "electromagnetics", "permittivity": ["layers:x:0.5:1,4", 2], "permeability": 3},
}
MATERIAL_SOURCE = {
    **SOURCE,
    "orientation": "straight",
    "coefficients": {"physics": "electromagnetics", "permittivity": "trig:2:0.5,6.283185307179586,0,0,0,0,0",
                     "gauge": 1.5},
}


def test_material_runs(tmp_path, cli):
    """Coefficient runs: options, self-convergence summary, coefficient figures."""
    from hodge_flow import fields

    out = run.run_many([MATERIAL_SOURCE, MATERIAL_EIGEN], tmp_path, jobs=2, cli=cli, progress=None)
    for r in out:
        assert r.status == "ok", (r.directory / "log.txt").read_text()
    runs = {r.results.problem: r for r in res.collect(tmp_path, field_errors=False)}
    s = runs["source"].summary()
    assert s["physics"] == "electromagnetics" and "permittivity=trig" in s["coefficients"]
    assert s["converged"] and s["rate_error_l2"] > 1.7
    e = runs["eigen"].summary()
    assert e["reference"] == "next level"
    assert e["zero_modes"] == e["betti"] == 1  # essential x, periodic y: one harmonic 1-form
    assert e["min_eigenvalue_rate"] > 1.5
    assert e["max_subspace_error"] is None
    if fields.available():
        paths = fields.plot_fields(runs["eigen"], tmp_path / "plots")
        names = [p.name for p in paths]
        assert any(nm.endswith("-coefficients.png") for nm in names), names
