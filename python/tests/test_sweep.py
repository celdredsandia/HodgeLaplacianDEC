from pathlib import Path

import pytest
import yaml

from hodge_flow import config as cfg
from hodge_flow import sweep

SWEEPS = Path(__file__).resolve().parents[2] / "sweeps"


def test_product_drops_invalid_combinations_and_applies_rules():
    spec = {
        "base": {"refinement": {"levels": 2}},
        "vary": {"dimension": [1, 2], "degree": [0, 1, 2], "formulation": ["primal", "mixed"]},
        "exclude": [{"formulation": "mixed", "degree": 0}],
    }
    e = sweep.expand(spec)
    # 1D: k in {0, 1}; 2D: k in {0, 1, 2}; mixed needs k >= 1.
    assert len(e.configs) == (2 + 1) + (3 + 2)
    assert e.excluded == 2  # mixed 0-forms in 1D and 2D
    assert len(e.dropped) == 2  # degree 2 in 1D, primal and mixed
    assert all(cfg.errors(c) == [] for c in e.configs)


def test_where_and_operators():
    spec = {
        "base": {"dimension": 2},
        "vary": {"degree": [0, 1, 2], "orientation": ["straight", "twisted"]},
        "where": [{"degree": {"not": 0}}, {"orientation": {"in": ["twisted"]}}],
    }
    e = sweep.expand(spec)
    assert [(c["degree"], c["orientation"]) for c in e.configs] == [(1, "twisted"), (2, "twisted")]


def test_nested_paths_and_sub_sweeps():
    spec = {
        "base": {"problem": "eigen", "degree": 0},
        "sweeps": [
            {"base": {"dimension": 1}, "vary": {"mesh.cells": [4, 8]}},
            {"base": {"dimension": 2}, "vary": {"eigen.count": [3]}},
        ],
    }
    e = sweep.expand(spec)
    assert [c["mesh"]["cells"] for c in e.configs[:2]] == [4, 8]
    assert e.configs[2]["eigen"] == {"count": 3}


def test_bad_sweeps_are_rejected():
    with pytest.raises(cfg.ConfigError):
        sweep.expand({"vary": {"degree": []}})
    with pytest.raises(cfg.ConfigError):
        sweep.expand({"varry": {}})


def test_write_names_files_by_stem(tmp_path):
    e = sweep.expand({"base": {"dimension": 1}, "vary": {"degree": [0, 1]}})
    paths = sweep.write(e, tmp_path)
    assert sorted(p.name for p in paths) == sorted(f"{cfg.stem(c)}.yaml" for c in e.configs)
    assert yaml.safe_load(paths[0].read_text()) in e.configs


@pytest.mark.parametrize("name", ["step2-source.yaml", "step3-eigen.yaml"])
def test_shipped_sweeps_reproduce_the_test_matrices(name):
    e = sweep.expand(sweep.load(SWEEPS / name))
    assert len(e.configs) == 240
    assert len({cfg.stem(c) for c in e.configs}) == 240
