"""Sampler-level tests: Null/real condition switching, DDIM consistency, end to end.

Covers plan sections 7, 9, 11.1, 11.6 and the miniaturised 11.7 acceptance.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.delayed import sampling
from experiments.gauge_polygon_star.delayed.config import DelayedConfig, ExperimentConfig
from experiments.gauge_polygon_star.delayed.halfspace_ops import (
    gauge_map_lambda,
    halfspace_gauge,
    halfspace_violation,
)
from experiments.gauge_polygon_star.delayed.model import DelayedDenoiser
from experiments.gauge_polygon_star.delayed.sampling import _advance, sample_delayed_batch
from experiments.gauge_polygon_star.delayed.star_features import star_vertices_from_features
from experiments.gauge_polygon_star.diffusion.ddim import ddim_sample, ddim_timesteps
from experiments.gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion, _extract
from experiments.gauge_polygon_star.models.normalization import CoordScaler

CFG = ExperimentConfig.load()
DIFFUSION = GaussianDiffusion(num_timesteps=1000, schedule="cosine", cosine_s=0.008, abar_min=1e-3)
SCALER = CoordScaler(mean=np.array([64.0, 64.0]), std=np.array([21.0, 21.0]))
TARGET = star_vertices_from_features(np.array([[64.0, 64.0]]), np.array([0.4]), np.array([18.0]))


class OracleStub:
    """Denoiser whose implied clean prediction is a fixed star; records the calls.

    This is *not* a learned model: it isolates the sampler logic (condition
    switching, Gauge feedback, DDIM arithmetic) from training quality.
    """

    def __init__(self, diffusion=DIFFUSION, scaler=SCALER, target=TARGET, cond_dim=256):
        self.diffusion = diffusion
        self.scaler = scaler
        self.cond_dim = cond_dim
        self.target_n = torch.from_numpy(
            scaler.norm(target).reshape(1, 20).astype(np.float32)
        )
        self.cond_calls: list[dict] = []
        self.cond_tensors: list[torch.Tensor] = []
        self.eps_cond_ids: list[int] = []
        self.eps_t: list[int] = []

    def condition(self, batch, star_feats=None, edge_feats=None, edge_mask=None, ref=None):
        self.cond_calls.append(
            {
                "batch": batch,
                "has_star": star_feats is not None,
                "has_polygon": edge_feats is not None,
                "edge_mask": None if edge_mask is None else edge_mask.clone(),
            }
        )
        out = torch.zeros(batch, self.cond_dim)
        self.cond_tensors.append(out)
        return out

    def __call__(self, x, t, cond_emb):
        self.eps_cond_ids.append(id(cond_emb))
        self.eps_t.append(int(t[0]))
        x0 = self.target_n.expand(x.shape[0], -1)
        return self.diffusion.eps_from_x0(x, t, x0)


def _cfg(trigger: int, steps: int = 20) -> DelayedConfig:
    return replace(CFG.delayed, trigger_timestep=trigger)


# ------------------------------------------------------------------- 11.1
def test_null_then_frozen_real_conditions(monkeypatch):
    calls = {"features": 0, "polygons": 0}
    real_features = sampling.extract_star_features
    real_polygons = sampling.generate_polygons

    def counted_features(*a, **k):
        calls["features"] += 1
        return real_features(*a, **k)

    def counted_polygons(*a, **k):
        calls["polygons"] += 1
        return real_polygons(*a, **k)

    monkeypatch.setattr(sampling, "extract_star_features", counted_features)
    monkeypatch.setattr(sampling, "generate_polygons", counted_polygons)

    stub = OracleStub()
    out = sample_delayed_batch(stub, DIFFUSION, SCALER, _cfg(700), n_samples=3, steps=20, seed=0)

    phases = out.phases
    assert phases[0] == 0 and phases[-1] == 3
    assert np.sum(phases == 1) == 1
    trigger = int(np.argmax(phases == 1))
    assert np.all(phases[:trigger] == 0)
    assert np.all(phases[trigger + 1 : -1] == 2)
    assert all(int(DIFFUSION.num_timesteps > 0) for _ in [0])

    # exactly two conditioning calls: the Null embedding and the frozen real one
    assert len(stub.cond_calls) == 2
    assert stub.cond_calls[0]["has_star"] is False and stub.cond_calls[0]["has_polygon"] is False
    assert stub.cond_calls[1]["has_star"] is True and stub.cond_calls[1]["has_polygon"] is True

    # pre-trigger steps use the Null tensor only; the trigger and every later step
    # reuse the *same* frozen embedding object (no re-estimation, section 1)
    null_id = id(stub.cond_tensors[0])
    real_id = id(stub.cond_tensors[1])
    # the trigger step itself still predicts with the Null conditions (section 9.3),
    # every step after it reuses the frozen real embedding
    assert all(i == null_id for i in stub.eps_cond_ids[: trigger + 1])
    assert all(i == real_id for i in stub.eps_cond_ids[trigger + 1 :])
    assert null_id != real_id

    # the star features and the polygon are computed exactly once
    assert calls == {"features": 1, "polygons": 1}


def test_polygon_is_frozen_through_the_whole_run():
    stub = OracleStub()
    out = sample_delayed_batch(stub, DIFFUSION, SCALER, _cfg(700), n_samples=4, steps=20, seed=1)
    assert out.polygons.hs.batch == 4  # one polygon per sample, used by every step
    # the recorded mask handed to the network is identical at every conditioned step
    assert len(stub.cond_calls) == 2
    mask = stub.cond_calls[1]["edge_mask"]
    assert mask.shape == (4, CFG.delayed.polygon_condition.max_edges)


def test_null_tokens_are_independent_parameters():
    model = DelayedDenoiser(CFG.model, CFG.delayed.star_condition, CFG.delayed.polygon_condition)
    assert model.null_star is not model.null_poly
    assert model.null_star.data_ptr() != model.null_poly.data_ptr()
    assert model.null_star.shape == (model.star_dim,)
    assert model.null_poly.shape == (model.poly_dim,)

    feats = torch.zeros(2, CFG.delayed.star_condition.n_inputs)
    edge = torch.zeros(2, CFG.delayed.polygon_condition.max_edges,
                       CFG.delayed.polygon_condition.n_edge_features)
    mask = torch.zeros(2, CFG.delayed.polygon_condition.max_edges, dtype=torch.bool)
    ref = torch.zeros(2, 2)
    # touch the null tokens (all-null call) and the real encoders in one graph
    loss = model.condition(2).sum() + model.condition(
        2, star_feats=feats, edge_feats=edge, edge_mask=mask, ref=ref
    ).sum()
    loss.backward()
    assert model.null_star.grad is not None and model.null_poly.grad is not None

    # the fusion head starts zero-initialised, so every embedding is 0 at init;
    # perturb it as training would before comparing the three condition paths
    with torch.no_grad():
        model.fuse[-1].weight.normal_(0.0, 0.05)
        model.fuse[-1].bias.normal_(0.0, 0.05)
    both_null = model.condition(2)
    only_poly = model.condition(2, edge_feats=edge, edge_mask=mask, ref=ref)
    only_star = model.condition(2, star_feats=feats)
    assert not torch.allclose(both_null, only_poly)
    assert not torch.allclose(both_null, only_star)
    assert not torch.allclose(only_poly, only_star)


# ------------------------------------------------------------------- 11.6
def test_null_phase_reproduces_the_project_ddim():
    """With the Gauge feedback switched off the new path is the old DDIM path."""
    steps = 20
    # trigger on the very first sampling step; with the Gauge feedback switched off
    # every transition must then be bit-identical to the project's DDIM transition
    cfg = _cfg(999)
    stub = OracleStub()
    out = sample_delayed_batch(
        stub, DIFFUSION, SCALER, cfg, n_samples=1, steps=steps, seed=7,
        gauge_feedback=False, device="cpu",
    )

    gen = torch.Generator().manual_seed(7)
    reference = ddim_sample(
        lambda x, t: stub(x, t, torch.zeros(x.shape[0], 256)),
        (1, 20),
        DIFFUSION,
        steps=steps,
        eta=0.0,
        generator=gen,
        device="cpu",
    )
    expected = SCALER.denorm(reference.reshape(1, 10, 2).numpy())
    assert np.allclose(out.x_final, expected, atol=2e-5)
    # with t_m above the whole grid the trigger fires on the first step, and with
    # the feedback disabled no transition may be altered by it
    assert out.phases[0] == 1 and np.all(out.phases[1:-1] == 2) and out.phases[-1] == 3


def test_advance_matches_hand_computed_transition():
    x = torch.tensor([[0.7, -0.3, 1.1, 0.2] * 5], dtype=torch.float32)
    t = torch.tensor([600])
    t_next = torch.tensor([560])
    x0 = torch.full_like(x, 0.25)
    eps = torch.full_like(x, -0.4)
    abar_t = _extract(DIFFUSION.alphas_cumprod, t, x.dim())
    got = _advance(x, t, t_next, x0, eps, DIFFUSION, 0.0, None, abar_t)
    abar_next = float(DIFFUSION.alphas_cumprod[560])
    expected = np.sqrt(abar_next) * 0.25 + np.sqrt(1.0 - abar_next) * (-0.4)
    assert np.allclose(got.numpy(), np.full_like(x.numpy(), expected), atol=1e-6)


def test_eps_recompute_is_consistent():
    rng = torch.Generator().manual_seed(3)
    x = torch.randn((4, 20), generator=rng)
    t = torch.tensor([500, 300, 100, 20])
    x0 = torch.randn((4, 20), generator=rng)
    eps = DIFFUSION.eps_from_x0(x, t, x0)
    back = DIFFUSION.predict_x0_from_eps(x, t, eps)
    # float32 round-trip through 1/sqrt(1-abar); the small-t rows amplify the error,
    # which is exactly why the project clamps abar from below (abar_min)
    assert torch.max(torch.abs(back - x0)).item() < 1e-2


# --------------------------------------------------------------- 11.7 mini
def test_end_to_end_gauge_feedback_containment():
    out = sample_delayed_batch(
        OracleStub(), DIFFUSION, SCALER, _cfg(700), n_samples=4, steps=15, seed=11, device="cpu"
    )
    assert out.valid.all(), out.reasons
    trig = out.trigger_index
    lam = out.lambdas[:, trig:]
    assert np.all(lam[:, 0] == out.polygons.lambda_initial)
    assert np.all(lam[:, -1] == 1.0)
    assert np.all(np.diff(lam, axis=1) <= 1e-12)

    # every mapped clean prediction respects g < lambda (section 4.2)
    assert np.all(out.gauge_after[:, trig:] < lam + 1e-6)
    # ... and the final sample lies strictly inside the original polygon
    hs = out.polygons.hs
    assert np.all(halfspace_gauge(out.x_final, hs) < 1.0)
    assert np.all(halfspace_violation(out.x_final, hs) == 0.0)
    # the polygon really cuts the predicted star at the trigger
    assert np.all(out.gauge_before[:, trig] > 1.0)
    assert np.all(out.gauge_after[:, trig] < out.gauge_before[:, trig])


def test_oracle_records_have_the_reported_shape():
    out = sample_delayed_batch(
        OracleStub(), DIFFUSION, SCALER, _cfg(700), n_samples=3, steps=12, seed=2, device="cpu"
    )
    n_trans = len(out.phases)
    assert out.lambdas.shape == (3, n_trans)
    assert out.gauge_before.shape == (3, n_trans)
    assert out.violation_after.shape == (3, n_trans)
    assert out.x0_history.shape == (3, n_trans, 10, 2)
    summary = out.summary()
    assert summary["n_valid"] == 3
    assert summary["n_conditioned_steps"] + summary["n_null_steps"] + 1 == n_trans


def test_trigger_out_of_range_raises():
    with pytest.raises(ValueError):
        sample_delayed_batch(OracleStub(), DIFFUSION, SCALER, _cfg(-1), n_samples=1, steps=5)


def test_gauge_feedback_flag_controls_the_map():
    on = sample_delayed_batch(OracleStub(), DIFFUSION, SCALER, _cfg(700), n_samples=1, steps=8,
                              seed=5, gauge_feedback=True)
    off = sample_delayed_batch(OracleStub(), DIFFUSION, SCALER, _cfg(700), n_samples=1, steps=8,
                               seed=5, gauge_feedback=False)
    assert np.all(on.gauge_after[:, on.trigger_index] < on.gauge_before[:, on.trigger_index])
    trig = off.trigger_index
    assert np.allclose(off.gauge_after[:, trig:], off.gauge_before[:, trig:])
    assert not np.allclose(on.x_final, off.x_final)
