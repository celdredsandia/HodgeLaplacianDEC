import copy

import pytest
import yaml

from hodge_flow import config as cfg

BASE = {"dimension": 2, "degree": 1}


def test_schema_is_valid_draft_2020_12():
    import jsonschema

    jsonschema.Draft202012Validator.check_schema(cfg.schema())


def test_minimal_config_gets_defaults():
    c = cfg.normalize(BASE)
    assert c["problem"] == "source"
    assert c["mesh"]["cells"] == [16, 16]
    assert c["mesh"]["lengths"] == [1.0, 1.0]
    assert c["boundary"] == {"x": {"low": "periodic", "high": "periodic"}, "y": {"low": "periodic", "high": "periodic"}}
    assert c["refinement"] == {"levels": 3, "factor": 2}
    assert cfg.normalize({"dimension": 3, "degree": 0})["mesh"]["cells"] == [8, 8, 8]


@pytest.mark.parametrize(
    "change, message",
    [
        ({"degree": 3}, "degree"),
        ({"dimension": 4}, "dimension"),
        ({"mesh": {"cells": [8, 8, 8]}}, "mesh/cells"),
        ({"boundary": {"z": "periodic"}}, "boundary"),
        ({"boundary": {"x": {"low": "periodic", "high": "natural"}}}, "boundary/x"),
        ({"boundary": {"x": {"low": "essential"}}}, "boundary/x"),
        ({"problem": "eigen", "boundary_data": "inhomogeneous"}, "boundary_data"),
        ({"eigen": {"count": 4}}, "eigen"),
        ({"matrix_free": True, "formulation": "mixed"}, "matrix_free"),
        ({"unknown": 1}, "unknown"),
        ({"solver_options": {"-ksp_type": "cg"}}, "solver_options"),
        ({"orientation": "bent"}, "orientation"),
    ],
)
def test_invalid_configs_are_reported(change, message):
    c = {**copy.deepcopy(BASE), **change}
    errs = cfg.errors(c)
    assert errs, c
    assert any(message in e for e in errs), errs
    with pytest.raises(cfg.ConfigError):
        cfg.validate(c)


def test_options_translation():
    c = {
        "problem": "source",
        "dimension": 3,
        "degree": 2,
        "orientation": "twisted",
        "grid_mapping": "twisted_on_primal",
        "formulation": "mixed",
        "mesh": {"cells": [4, 6, 8], "lengths": 2},
        "boundary": {"x": "essential", "y": {"low": "natural", "high": "essential"}},
        "boundary_data": "inhomogeneous",
        "refinement": {"levels": 2, "factor": 3},
        "solver_options": {"hodge_mixed_ksp_rtol": 1e-10, "hodge_mixed_ksp_monitor": True, "log_view": False},
    }
    o = cfg.to_options(c)
    for line in [
        "-hodge_problem source",
        "-hodge_dim 3",
        "-hodge_k 2",
        "-hodge_orientation twisted",
        "-hodge_mapping twisted_on_primal",
        "-hodge_formulation mixed",
        "-hodge_cells 4,6,8",
        "-hodge_lengths 2.0,2.0,2.0",
        "-hodge_levels 2",
        "-hodge_refinement_factor 3",
        "-hodge_bc_x essential",
        "-hodge_bc_y_low natural",
        "-hodge_bc_y_high essential",
        "-hodge_bc_z periodic",
        "-hodge_bc_data inhomogeneous",
        "-hodge_mixed_ksp_rtol 1e-10",
        "-hodge_mixed_ksp_monitor",
        "-log_view false",
    ]:
        assert line in o, (line, o)
    e = cfg.to_options({"problem": "eigen", "dimension": 1, "degree": 0, "eigen": {"count": 5}})
    assert "-hodge_eigen_count 5" in e
    assert not any(line.startswith("-hodge_bc_data") for line in e)


def test_hash_and_stem_are_deterministic():
    a = {"dimension": 2, "degree": 1, "boundary": {"x": "essential"}}
    b = {"boundary": {"x": {"low": "essential", "high": "essential"}}, "degree": 1, "dimension": 2, "problem": "source"}
    assert cfg.config_hash(a) == cfg.config_hash(b)  # same run once normalized
    assert cfg.stem(a) == cfg.stem(b)
    assert cfg.stem(a).startswith("source-n2k1-sp-primal-EP-")
    assert cfg.config_hash(a) != cfg.config_hash({**a, "degree": 2})
    assert cfg.stem({**a, "name": "mine"}).startswith("mine-")


def test_template_is_a_valid_config():
    c = yaml.safe_load(cfg.template())
    assert cfg.errors(c) == []
    assert "eigen" not in c


def test_reference_table_lists_every_field():
    rst = cfg.reference_rst()
    for key in cfg.schema()["properties"]:
        assert f"``{key}``" in rst
    assert "``mesh.cells``" in rst and "``refinement.levels``" in rst


def test_coefficients():
    base = {"problem": "source", "dimension": 2, "degree": 0, "boundary": {"x": "essential"}}
    ok = {**base, "coefficients": {"physics": "diffusion", "density": 2,
                                   "conductivity": ["trig:2:0.5,6.28,0,0,0,0,0", 3.0]}}
    assert cfg.errors(ok) == []
    o = cfg.to_options(ok)
    assert "-hodge_physics diffusion" in o
    assert "-hodge_coef_density constant:2" in o
    assert "-hodge_coef_conductivity trig:2:0.5,6.28,0,0,0,0,0|constant:3.0" in o
    assert "-hodge_coef_average layered" in o
    assert cfg.stem(ok).split("-")[-2] == "diff"
    bad = [
        ({"physics": "electromagnetics", "density": 1}, "does not enter"),
        ({"physics": "diffusion", "density": [1, 2]}, "must be a scalar"),
        ({"physics": "diffusion", "conductivity": [1, 2, 3]}, "needs 2 entries"),
        ({"physics": "diffusion", "conductivity": "layers:0:0.5:1,2"}, "constant or trig"),
        ({"physics": "diffusion", "conductivity": -1}, "coefficients"),
        ({"physics": "diffusion", "conductivity": "spline:1"}, "coefficients"),
        ({"density": 1}, "physics"),
    ]
    for coefs, message in bad:
        errs = cfg.errors({**base, "coefficients": coefs})
        assert any(message in e for e in errs), (coefs, errs)
    eigen = {"problem": "eigen", "dimension": 3, "degree": 1,
             "coefficients": {"physics": "diffusion"}}
    assert any("no proxy" in e for e in cfg.errors(eigen))
    eigen["coefficients"] = {"physics": "electromagnetics", "permittivity": "layers:z:0.5:1,4",
                             "permeability": [1, 2, 3], "average": "harmonic", "allow_misaligned": True}
    assert cfg.errors(eigen) == []
    o = cfg.to_options(eigen)
    assert "-hodge_coef_average harmonic" in o and "-hodge_coef_allow_misaligned" in o
