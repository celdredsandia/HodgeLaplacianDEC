"""Field errors and field plots through declib.post (DecLib's python/ on PYTHONPATH)."""

import numpy as np
import pytest

from hodge_flow import cli as hcli
from hodge_flow import fields
from hodge_flow import results as res
from hodge_flow import run

needs_post = pytest.mark.skipif(not fields.available(), reason="declib.post not available")

SOURCE_1D = {"dimension": 1, "degree": 0, "orientation": "twisted", "boundary": {"x": {"low": "essential",
             "high": "natural"}}, "boundary_data": "inhomogeneous", "mesh": {"cells": 8},
             "refinement": {"levels": 3}}
SOURCE_2D = {"dimension": 2, "degree": 1, "boundary": {"x": "essential", "y": "periodic"},
             "mesh": {"cells": 8}, "refinement": {"levels": 3}}
EIGEN_2D = {"problem": "eigen", "dimension": 2, "degree": 0, "boundary": {"x": "essential", "y": "natural"},
            "mesh": {"cells": 8}, "refinement": {"levels": 1}, "eigen": {"count": 4}}
SOURCE_3D = {"dimension": 3, "degree": 2, "boundary": {"x": "natural"}, "mesh": {"cells": 4},
             "refinement": {"levels": 1}}


def test_field_kind():
    assert fields.field_kind({"field_kind": "one_form"}) == "one_form"
    assert fields.field_kind({"dimension": 2, "degree": 1}) == "one_form"
    assert fields.field_kind({"dimension": 3, "degree": 1}) == "components"
    assert fields.field_kind({"dimension": 2, "degree": 1, "solved_form": "star_u"}) == "one_form"
    assert fields.field_kind({"dimension": 2, "degree": 0, "solved_form": "star_u"}) == "components"


def test_without_post(monkeypatch, tmp_path, capsys):
    def missing():
        raise ImportError(fields.INSTALL_HINT)

    monkeypatch.setattr(fields, "post", missing)
    assert not fields.available()
    assert hcli.main(["plot", str(tmp_path), "-o", str(tmp_path / "f")]) == 1
    assert "declib.post" in capsys.readouterr().err


@needs_post
def test_field_errors_and_plots(tmp_path, cli):
    out = run.run_many([SOURCE_1D, SOURCE_2D, EIGEN_2D], tmp_path / "results", jobs=3, cli=cli, progress=None)
    for r in out:
        assert r.status == "ok", (r.directory / "log.txt").read_text()
    runs = res.collect(tmp_path / "results")
    for run_ in runs:
        t = run_.results.table
        if run_.results.problem == "eigen":
            assert "field_error_l2" not in t
            continue
        # The reconstructed field converges at order 2, like the cochain.
        for name in res.FIELD_ERRORS:
            assert np.all(t[name] > 0) and np.all(t[name] < 0.2)
            assert np.all(np.abs(res.rates(t["h"], t[name]) - 2) < 0.2), (run_.name, name, t[name])
        s = run_.summary()
        assert abs(s["rate_field_error_l2"] - 2) < 0.2

    assert hcli.main(["collect", str(tmp_path / "results"), "--plots", "--fields", "--modes", "3"]) == 0
    figs = sorted(p.name for p in (tmp_path / "results" / "plots" / "fields").iterdir())
    assert len(figs) == 3
    assert sum(f.endswith("-fields.png") for f in figs) == 2 and sum(f.endswith("-modes.png") for f in figs) == 1

    src = [r.directory for r in out if r.name.startswith("source")]
    assert hcli.main(["plot", *map(str, src), "-o", str(tmp_path / "coarse"), "--level", "0",
                      "--format", "pdf"]) == 0
    assert len(list((tmp_path / "coarse").glob("*-fields.pdf"))) == 2


@needs_post
@pytest.mark.skipif(not fields.pyvista_available(), reason="pyvista not available")
def test_plots_3d(tmp_path, cli):
    (r,) = run.run_many([SOURCE_3D], tmp_path, cli=cli, progress=None)
    assert r.status == "ok", (r.directory / "log.txt").read_text()
    written = fields.plot_fields(res.load_run(r.directory), tmp_path / "fields")
    assert sorted(p.name.rsplit("-", 1)[1] for p in written) == ["error.png", "fields.png"]
    assert all(p.stat().st_size > 1000 for p in written)
