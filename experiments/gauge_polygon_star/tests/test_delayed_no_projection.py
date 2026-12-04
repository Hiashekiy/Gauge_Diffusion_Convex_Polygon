"""No projection, one decoder (plan v3 10.7): the safety comes from F_{P,1} alone."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from experiments.gauge_polygon_star.utils import EXPERIMENT_ROOT

DELAYED = EXPERIMENT_ROOT / "experiments" / "gauge_polygon_star" / "delayed"
FORBIDDEN = (
    "project_to_polygon",
    "clip_to_polygon",
    "project_onto",
    "cvxpy",
    "osqp",
    "quadprog",
    "augmented_lagrangian",
    "solver_qp",
)


def _source(name: str) -> str:
    return (DELAYED / name).read_text(encoding="utf-8")


def _tree(name: str) -> ast.Module:
    return ast.parse(_source(name))


def _called_names(tree: ast.AST) -> list[str]:
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name):
                names.append(target.id)
            elif isinstance(target, ast.Attribute):
                names.append(target.attr)
    return names


@pytest.mark.parametrize("name", ["sampling.py", "train.py", "gauge_map.py", "handoff.py", "bridge.py"])
def test_no_projection_helper_is_used(name):
    source = _source(name)
    for token in FORBIDDEN:
        assert token not in source, f"{name} mentions {token}"


@pytest.mark.parametrize("name", ["sampling.py", "evaluate.py", "gauge_map.py"])
def test_the_output_is_never_clipped(name):
    source = _source(name)
    assert "np.clip" not in source
    assert "torch.clamp" not in source or name == "evaluate.py"


def test_the_decoder_runs_once_with_lambda_one():
    tree = _tree("sampling.py")
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    decoder = [
        c
        for c in calls
        if isinstance(c.func, ast.Name)
        and c.func.id in {"forward_map", "gauge_map_lambda", "forward_map_torch"}
    ]
    assert len(decoder) == 1, [ast.dump(c.func) for c in decoder]
    arg = decoder[0].args[2]
    names = {n.id for n in ast.walk(arg) if isinstance(n, ast.Name)}
    consts = {float(n.value) for n in ast.walk(arg) if isinstance(n, ast.Constant)}
    assert "DECODER_LAMBDA" in names or 1.0 in consts
    assert "DECODER_LAMBDA = 1.0" in _source("sampling.py")


def test_the_physical_loop_has_no_mapping_at_all():
    tree = _tree("sampling.py")
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For))
    names = _called_names(loop)
    for banned in ("forward_map", "inverse_map", "gauge_map_lambda", "handoff"):
        assert banned not in names


def test_the_bridge_is_wired_into_training_and_sampling():
    train = _source("train.py")
    sampling = _source("sampling.py")
    for token in ("bridge_state", "bridge_velocity", "log_lambda_of_tau"):
        assert token in train, token
    assert "heun_integrate" in sampling
    assert "handoff(" in sampling


def test_training_targets_the_inverse_image_of_the_label():
    train = _source("train.py")
    assert "inverse_map(" in train
    assert "z0g" in train
    assert "q_sample(" in train
    # the raw star may only appear as the *input* of a Gauge map, never as the suffix target
    assert "z0g_out[rows]" in train


def test_invalid_samples_never_reach_the_decoder():
    source = _source("sampling.py")
    assert "if valid.any():" in source
    assert "np.flatnonzero(valid)" in source or "np.nonzero(valid)" in source
    assert "np.full((n_samples, n_vertices, 2), np.nan)" in source


def test_the_retired_cut_construction_is_not_referenced():
    for name in ("sampling.py", "train.py"):
        source = _source(name)
        for token in ("collision_target", "collision_ratio", "num_cut_edges", "cut_depth_tau"):
            assert token not in source, f"{name} still uses {token}"
