"""Train / inference consistency and invalid-sample handling (plan §7.3, §7.4).

The whole point of the fix is that the network always predicts the *undecoded*
latent star and that the Gauge decoder runs exactly once, after DDIM, on valid
polygons only.  These tests pin that down instead of trusting the docstrings.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.delayed import sampling, train
from experiments.gauge_polygon_star.delayed.config import ExperimentConfig
from experiments.gauge_polygon_star.delayed.halfspace_ops import (
    gauge_map_lambda,
    halfspace_gauge,
    halfspace_violation,
)
from experiments.gauge_polygon_star.delayed.sampling import sample_delayed_batch
from experiments.gauge_polygon_star.delayed.star_features import star_vertices_from_features
from experiments.gauge_polygon_star.diffusion.ddim import ddim_sample
from experiments.gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion
from experiments.gauge_polygon_star.models.normalization import CoordScaler

CFG = ExperimentConfig.load()
DIFFUSION = GaussianDiffusion(num_timesteps=1000, schedule="cosine", cosine_s=0.008, abar_min=1e-3)
SCALER = CoordScaler(mean=np.array([64.0, 64.0]), std=np.array([21.0, 21.0]))
TARGET = star_vertices_from_features(np.array([[64.0, 64.0]]), np.array([0.4]), np.array([18.0]))


class Stub:
    """Denoiser that ignores the conditions: isolates the sampler arithmetic."""

    def __init__(self, cond_dim: int = 256, honour_conditions: bool = False):
        self.cond_dim = cond_dim
        self.honour_conditions = honour_conditions
        self.target_n = torch.from_numpy(SCALER.norm(TARGET).reshape(1, 20).astype(np.float32))

    def condition(self, batch, **kwargs):
        out = torch.zeros(batch, self.cond_dim)
        if self.honour_conditions and kwargs.get("star_feats") is not None:
            out = out + 1.0
        return out

    def __call__(self, x, t, cond_emb):
        x0 = self.target_n.expand(x.shape[0], -1)
        return DIFFUSION.eps_from_x0(x, t, x0)


def _run(seed: int = 5, steps: int = 12, n: int = 3, stub=None, **kw):
    stub = stub or Stub()
    return sample_delayed_batch(stub, DIFFUSION, SCALER, CFG.delayed, n_samples=n,
                                steps=steps, seed=seed, device="cpu", **kw)


# ------------------------------------------------------------------- §7.3
def test_post_phase_target_is_the_raw_latent_star():
    x = torch.randn(4, 20)
    assert torch.equal(train._post_clean_target(x), x)


def test_training_source_never_maps_the_target():
    src = inspect.getsource(train)
    assert "map_torch" not in src
    assert "_post_targets" not in src
    assert "schedule_lambda_torch" not in src
    # the two phases both feed the raw x0 into q_sample
    assert src.count("diffusion.q_sample(x0") + src.count("diffusion.q_sample(tgt") >= 2


def test_sampler_never_mentions_the_retired_switch():
    src = inspect.getsource(sampling)
    assert "gauge_feedback" not in src
    assert "feedback_to_ddim" not in src
    assert "eps_from_x0" not in src  # no re-derived eps_til feeding DDIM


def test_decoder_is_applied_exactly_once_with_lambda_one(monkeypatch):
    calls = []
    real = sampling.gauge_map_lambda

    def counted(points, hs, lam):
        calls.append({"n": int(np.shape(points)[0]), "lam": np.asarray(lam).copy()})
        return real(points, hs, lam)

    monkeypatch.setattr(sampling, "gauge_map_lambda", counted)
    out = _run(n=4, steps=10)
    assert len(calls) == 1, "the decoder must run once, not once per DDIM step"
    assert calls[0]["n"] == int(out.valid.sum())
    assert np.allclose(calls[0]["lam"], 1.0)
    # and the output is exactly that single decode of the last raw prediction
    expected = real(out.x0_raw_final[out.valid], out.polygons.hs.subset(np.nonzero(out.valid)[0]), 1.0)
    assert np.allclose(out.x_final[out.valid], expected, atol=0.0)


def test_ddim_trajectory_is_the_project_ddim():
    """With the conditions ignored, the latent path must be the project's DDIM."""
    steps, seed = 12, 7
    out = _run(seed=seed, steps=steps, n=1)
    gen = torch.Generator().manual_seed(seed)
    ref = ddim_sample(lambda x, t: Stub()(x, t, torch.zeros(x.shape[0], 256)),
                      (1, 20), DIFFUSION, steps=steps, eta=0.0, generator=gen, device="cpu")
    expected = SCALER.denorm(ref.reshape(1, 10, 2).numpy())
    assert np.allclose(out.x0_raw_final, expected, atol=2e-5)


def test_decoder_does_not_feed_back_into_the_diffusion_state(monkeypatch):
    """A different polygon must change the output but not the latent trajectory."""
    base = _run(seed=3, steps=8, n=2)
    real = sampling.generate_polygons

    class _Other:
        def __init__(self, pb):
            self.pb = pb

    def shifted(star_vertices, features, rng, cfg=None, schedule_cfg=None):
        return real(star_vertices, features, np.random.default_rng(999), cfg, schedule_cfg)

    monkeypatch.setattr(sampling, "generate_polygons", shifted)
    other = _run(seed=3, steps=8, n=2)
    assert not np.array_equal(other.polygons.hs.normals, base.polygons.hs.normals)
    assert np.allclose(other.x0_raw_final, base.x0_raw_final, atol=0.0)
    assert not np.allclose(other.x_final, base.x_final)


def test_repeated_decode_is_bit_identical():
    a = _run(seed=11, steps=8, n=2)
    b = _run(seed=11, steps=8, n=2)
    assert np.array_equal(a.x_final, b.x_final)
    hs = a.polygons.hs.subset(np.nonzero(a.valid)[0])
    d1 = gauge_map_lambda(a.x0_raw_final[a.valid], hs, 1.0)
    d2 = gauge_map_lambda(a.x0_raw_final[a.valid], hs, 1.0)
    assert np.array_equal(d1, d2)


# ------------------------------------------------------------------- §7.4
class _InvalidBatch:
    """Stand-in for a generator that could not construct any polygon."""

    def __init__(self, n: int, m_max: int = 10):
        from experiments.gauge_polygon_star.delayed.halfspace_ops import HalfspaceSet
        from experiments.gauge_polygon_star.delayed.polygon_generator import PolygonBatch

        hs = HalfspaceSet(normals=np.zeros((n, m_max, 2)), d=np.zeros((n, m_max)),
                          center=np.zeros((n, 2)), mask=np.zeros((n, m_max), dtype=bool))
        self.batch = PolygonBatch(
            hs=hs, collision_ratio=np.full(n, np.nan), max_gauge=np.full(n, np.nan),
            lambda_initial=np.full(n, np.nan), area=np.full(n, np.nan),
            inradius=np.full(n, np.nan), n_vertices=np.zeros(n, dtype=np.int64),
            edge_count=np.zeros(n, dtype=np.int64),
            cut_mask=np.zeros((n, m_max), dtype=bool), attempts=np.ones(n, dtype=np.int64),
            valid=np.zeros(n, dtype=bool), failure=np.full(n, 7, dtype=np.int64),
            vertices=[np.zeros((0, 2)) for _ in range(n)], n_faces=np.full(n, 5),
        )


def test_invalid_polygon_never_reaches_the_decoder(monkeypatch):
    calls = []
    real = sampling.gauge_map_lambda
    monkeypatch.setattr(sampling, "gauge_map_lambda",
                        lambda p, hs, lam: calls.append(1) or real(p, hs, lam))
    monkeypatch.setattr(sampling, "generate_polygons",
                        lambda v, f, rng, cfg=None, sch=None: _InvalidBatch(len(v)).batch)
    out = _run(seed=1, steps=6, n=3)
    assert not out.valid.any()
    assert calls == [], "no decode for samples without a valid polygon"
    assert np.all(np.isnan(out.x_final))
    assert np.all(np.isnan(out.decoded_gauge))
    assert not np.any(out.x_final == 0.0), "an invalid sample must not get a zero-star"
    assert all(r.startswith("polygon:") for r in out.reasons)


def test_degenerate_trigger_star_is_reported_not_faked(monkeypatch):
    """A collapsed prediction must be labelled, never replaced by fitted/GT geometry."""
    zeros = {"calls": 0}

    def collapsed(star_vertices, features, rng, cfg=None, schedule_cfg=None):
        from experiments.gauge_polygon_star.delayed.polygon_generator import generate_polygons
        from experiments.gauge_polygon_star.delayed.star_features import extract_star_features

        zeros["calls"] += 1
        flat = np.zeros_like(np.asarray(star_vertices, dtype=np.float64))
        return generate_polygons(flat, extract_star_features(flat), rng, cfg, schedule_cfg)

    monkeypatch.setattr(sampling, "generate_polygons", collapsed)
    out = _run(seed=2, steps=6, n=2)
    assert zeros["calls"] == 1
    assert not out.valid.any()
    assert np.all(np.isnan(out.x_final))
    assert all(r.startswith("polygon:invalid_trigger_star") for r in out.reasons)


def test_collapsed_star_features_are_reported_as_star_failures():
    """When the *features* themselves are unusable the reason comes from them."""
    from experiments.gauge_polygon_star.delayed.star_features import extract_star_features

    feats = extract_star_features(np.zeros((1, 10, 2)))
    assert not feats.valid[0]
    assert feats.reasons[0] == "scale_too_small"


# --------------------------------------------------------------- reporting
def test_raw_gauge_and_decoded_gauge_are_both_reported():
    out = _run(seed=4, steps=10, n=4)
    ok = out.valid
    assert ok.all()
    raw = out.raw_gauge[ok, -1]
    dec = out.decoded_gauge[ok]
    assert np.all(raw > 1.0), "the raw prediction is allowed (and expected) to leave P"
    assert np.all(dec < 1.0)
    assert np.allclose(dec, raw / (1.0 + raw), atol=1e-12, rtol=0)
    assert np.all(out.decoded_violation[ok] == 0.0)
    summary = out.summary()
    assert summary["decoded_max_gauge"]["max"] < 1.0
    assert summary["raw_max_gauge_final"]["max"] > 1.0
    assert summary["decoder_lambda"] == 1.0


def test_outputs_are_inside_the_frozen_polygon():
    out = _run(seed=6, steps=12, n=4)
    hs = out.polygons.hs.subset(np.nonzero(out.valid)[0])
    x = out.x_final[out.valid]
    assert np.all(halfspace_gauge(x, hs) < 1.0)
    assert np.all(halfspace_violation(x, hs) == 0.0)
    mid = 0.5 * (x + np.roll(x, -1, axis=1))
    assert np.all(halfspace_violation(mid, hs) == 0.0)
