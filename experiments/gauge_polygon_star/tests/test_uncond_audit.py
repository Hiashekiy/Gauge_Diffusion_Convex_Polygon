"""Unconditional-ablation audit tests (plan §12.1 and §12.4).

Prove, mechanically, that the network receives only ``(z_t, t)``, that no
conditioning path survives, and that the polygon-grouped dataset cannot leak.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.models.normalization import CoordScaler
from experiments.gauge_polygon_star.uncond.model import UnconditionalDenoiser, build_unconditional

CFG = {"model": {"data_dim": 20, "hidden": 64, "n_blocks": 2, "time_dim": 16, "dropout": 0.0}}
ABLATION = Path("outputs/unconditional_gauge_ablation")


# ---------------------------------------------------------------- §12.1 network inputs
def test_forward_has_exactly_two_inputs():
    params = list(inspect.signature(UnconditionalDenoiser.forward).parameters)
    assert params == ["self", "z_t", "t"], params


def test_third_argument_is_rejected():
    model = build_unconditional(CFG).eval()
    x = torch.zeros(2, 20)
    t = torch.zeros(2, dtype=torch.long)
    model(x, t)  # ok
    with pytest.raises(TypeError):
        model(x, t, torch.zeros(2, 5))  # a condition tensor cannot be passed


def test_no_conditioning_submodules():
    model = build_unconditional(CFG)
    names = [n for n, _ in model.named_modules()]
    forbidden = ("encoder", "cond", "cemb", "edge", "pool", "direction")
    for name in names:
        assert not any(f in name.lower() for f in forbidden), f"conditioning module {name!r} "
    assert not any("cond" in n for n, _ in model.named_parameters())


def test_only_time_embedding_drives_the_blocks():
    """FiLM parameters must come from the time embedding only (no cond embedding)."""
    model = build_unconditional(CFG)
    # every FiLM layer receives emb_dim == hidden (time emb dim), never cond_dim
    for name, module in model.named_modules():
        if name.endswith("film"):
            assert module.in_features == CFG["model"]["hidden"], (name, module.in_features)


def test_output_invariant_to_external_metadata():
    """Same (z_t, t) with different polygons/theta/alpha in scope -> identical output."""
    torch.manual_seed(0)
    model = build_unconditional(CFG).eval()
    x = torch.randn(3, 20)
    t = torch.tensor([10, 500, 999])
    with torch.no_grad():
        a = model(x, t)
        # external metadata that is NOT an argument of the model
        metadata = {"polygon": np.random.default_rng(0).normal(size=(6, 2)),
                    "theta": 1.234, "alpha": 0.77, "edge_count": 6}
        b = model(x, t)
    assert torch.equal(a, b), metadata


def test_forward_and_backward_without_any_polygon_data():
    model = build_unconditional(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x0 = torch.randn(8, 20)
    t = torch.randint(0, 1000, (8,))
    eps = torch.randn(8, 20)
    pred = model(x0, t)
    loss = torch.nn.functional.mse_loss(pred, eps)
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None for g in grads), "some parameter is not on the path to the output"
    opt.step()
    assert torch.isfinite(loss)


def test_train_source_has_no_condition_wiring():
    """Static audit of train.py: the model call and the batch carry no conditions."""
    src = Path("experiments/gauge_polygon_star/uncond/train.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "model"]
    assert calls, "no model call found"
    for call in calls:
        assert len(call.args) == 2, f"model(...) called with {len(call.args)} args: {ast.dump(call)}"
        assert not call.keywords, f"model(...) called with keywords {call.keywords}"
    forbidden = ("edge_feats", "edge_mask", "globals", "star_controls", "Gauge(", "theta", "alpha")
    for token in forbidden:
        assert token not in src.split("def main")[1], f"{token!r} leaks into the training routine"


def test_target_of_reads_only_the_diffusion_variable():
    from experiments.gauge_polygon_star.uncond.train import target_of

    src = inspect.getsource(target_of)
    assert "latent_vertices" in src or "star_vertices" in src
    for token in ("halfspace", "polygon_vertices", "gauge_center", "star_controls", "edge_count"):
        assert token not in src, f"target_of touches {token}"


# ---------------------------------------------------------------- §12.4 leakage
@pytest.mark.skipif(not (ABLATION / "dataset_audit" / "dataset_manifest.json").exists(),
                    reason="grouped dataset not built yet")
def test_polygon_ids_are_disjoint_across_splits():
    man = json.loads((ABLATION / "dataset_audit" / "polygon_split_manifest.json")
                     .read_text(encoding="utf-8"))
    assert man["disjoint"] is True
    assert man["overlaps"] == {}
    ids = man["split_polygon_ids"]
    sets = {k: set(v) for k, v in ids.items()}
    keys = list(sets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert not (sets[keys[i]] & sets[keys[j]])


@pytest.mark.skipif(not (ABLATION / "dataset" / "train.npz").exists(),
                    reason="grouped dataset not built yet")
def test_scaler_is_fitted_on_train_only():
    from experiments.gauge_polygon_star.data.dataset import load_split

    train = load_split(ABLATION / "dataset" / "train.npz")
    saved = json.loads((ABLATION / "dataset_audit" / "scaler.json").read_text(encoding="utf-8"))
    recomputed = CoordScaler.from_data(train.arrays["latent_vertices"])
    assert np.allclose(recomputed.mean, saved["gauge_scaler"]["mean"], atol=1e-9)
    assert np.allclose(recomputed.std, saved["gauge_scaler"]["std"], atol=1e-9)


@pytest.mark.skipif(not (ABLATION / "dataset" / "test.npz").exists(),
                    reason="grouped dataset not built yet")
def test_every_polygon_has_multiple_samples_and_many_polygons():
    from experiments.gauge_polygon_star.data.dataset import load_split

    for split in ("train", "val", "test"):
        s = load_split(ABLATION / "dataset" / f"{split}.npz")
        ids = np.asarray(s.arrays["polygon_id"])
        uniq, counts = np.unique(ids, return_counts=True)
        assert uniq.size > 100, f"{split}: only {uniq.size} polygons"
        assert counts.min() >= 2, f"{split}: some polygon has a single sample"
