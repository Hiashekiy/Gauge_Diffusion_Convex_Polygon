"""Gauge family, multiplier schedule and geometric acceptance tests.

Covers plan sections 4.2, 5.2, 6.1-6.3, 11.3, 11.4 and 11.5.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.delayed.config import GaugeScheduleConfig
from experiments.gauge_polygon_star.delayed.gauge_schedule import (
    lambda_at,
    lambda_from_progress,
    lambda_initial,
    lambda_schedule,
    log_snr,
    progress_u,
    relative_displacement,
    smoothstep,
)
from experiments.gauge_polygon_star.delayed.halfspace_ops import (
    HalfspaceSet,
    gauge_map_inverse_lambda,
    gauge_map_lambda,
    halfspace_gauge,
    halfspace_margin,
    halfspace_violation,
)
from experiments.gauge_polygon_star.delayed.star_features import (
    extract_star_features,
    star_vertices_from_features,
)
from experiments.gauge_polygon_star.delayed.torch_ops import (
    progress_u_torch,
    schedule_lambda_torch,
)
from experiments.gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion
from experiments.gauge_polygon_star.diffusion.ddim import ddim_timesteps
from experiments.gauge_polygon_star.geometry.polygon import canonicalize_polygon

SCHED = GaugeScheduleConfig()
T_M = 700
SQUARE = [[16, 18], [112, 12], [118, 110], [22, 116]]


@pytest.fixture(scope="module")
def diffusion():
    return GaussianDiffusion(num_timesteps=1000, schedule="cosine", cosine_s=0.008, abar_min=1e-3)


@pytest.fixture(scope="module")
def abar(diffusion):
    return diffusion.alphas_cumprod.numpy().astype(np.float64)


@pytest.fixture(scope="module")
def hs():
    poly = canonicalize_polygon(SQUARE)
    half = poly.to_halfspaces()
    return HalfspaceSet.single(half.normals, half.d, half.center)


# ----------------------------------------------------------------- 4.2 / 11.5
def test_lambda_family_limits(hs):
    rng = np.random.default_rng(0)
    z = rng.uniform(0.0, 128.0, size=(1, 40, 2))
    ident = gauge_map_lambda(z, hs, 1e9)
    assert np.allclose(ident, z, atol=1e-4)
    mapped = gauge_map_lambda(z, hs, 1.0)
    assert np.max(halfspace_gauge(mapped, hs)) < 1.0


def test_lambda_one_equals_existing_gauge_forward(hs):
    gauge = hs.to_gauge()
    rng = np.random.default_rng(1)
    z = rng.uniform(-20.0, 148.0, size=(64, 2))
    mine = gauge_map_lambda(z[None], hs, 1.0)[0]
    theirs = gauge.forward(z)
    assert np.allclose(mine, theirs, atol=1e-12)


@pytest.mark.parametrize("lam", [1.0, 1.5, 5.0, 19.0, 100.0])
def test_gauge_bound_after_mapping(hs, lam):
    rng = np.random.default_rng(2)
    z = rng.uniform(-50.0, 200.0, size=(1, 256, 2))
    mapped = gauge_map_lambda(z, hs, lam)
    g = halfspace_gauge(mapped, hs)
    assert np.all(g < lam + 1e-9)


def test_final_step_containment_and_segments(hs):
    v = star_vertices_from_features(np.array([[64.0, 64.0]]), np.array([0.7]), np.array([22.0]))
    out = gauge_map_lambda(v, hs, 1.0)
    assert np.all(halfspace_violation(out, hs) == 0.0)
    assert np.all(halfspace_margin(out, hs) > 0.0)
    margins = halfspace_margin(out[0], hs)[0]
    assert margins.min() > 0.0
    mid = 0.5 * (out[0] + np.roll(out[0], -1, axis=0))
    assert np.all(halfspace_margin(mid[None], hs) > 0.0)


def test_inverse_map_roundtrip(hs):
    rng = np.random.default_rng(3)
    z = rng.uniform(-30.0, 160.0, size=(1, 64, 2))
    lam = 7.5
    fwd = gauge_map_lambda(z, hs, lam)
    back = gauge_map_inverse_lambda(fwd, hs, lam)
    assert np.allclose(back, z, atol=1e-8)


# ----------------------------------------------------------- 5.2 / 11.3
def test_initial_multiplier_guarantees_five_percent():
    v = star_vertices_from_features(np.array([[64.0, 64.0]]), np.array([0.2]), np.array([20.0]))
    rng = np.random.default_rng(4)
    angles = np.sort(rng.uniform(0, 2 * np.pi, 7))
    normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    center = np.array([[66.0, 62.0]])
    h = (normals @ (v[0] - center[0]).T).max(axis=1)  # (7,)
    assert h.shape == (7,)
    d = np.where(np.arange(7) < 2, h - 0.25 * 20.0, h + 0.2 * 20.0)
    hs = HalfspaceSet.single(normals, d, center[0])
    g_max = float(np.max(halfspace_gauge(v, hs)))
    assert g_max > 1.0
    lam_m = lambda_initial(g_max, SCHED)
    assert lam_m == pytest.approx(19.0 * g_max)
    mapped = gauge_map_lambda(v, hs, lam_m)
    rel = np.linalg.norm(mapped - v, axis=2) / np.maximum(
        np.linalg.norm(v - hs.center[:, None, :], axis=2), 1e-12
    )
    assert rel.max() <= SCHED.initial_relative_displacement + 1e-12
    assert relative_displacement(g_max, lam_m) <= 0.05 + 1e-12


def test_lambda_initial_rejects_non_cutting_polygon():
    with pytest.raises(ValueError):
        lambda_initial(1.0, SCHED)
    with pytest.raises(ValueError):
        lambda_initial(0.7, SCHED)


# ------------------------------------------------------------ 6.x / 11.4
def test_smoothstep_properties():
    assert smoothstep(0.0) == 0.0
    assert smoothstep(1.0) == 1.0
    h = 1e-6
    assert abs((smoothstep(h) - smoothstep(0.0)) / h) < 1e-5
    assert abs((smoothstep(1.0) - smoothstep(1.0 - h)) / h) < 1e-5
    u = np.linspace(0, 1, 50)
    assert np.all(np.diff(smoothstep(u)) >= 0)


def test_lambda_endpoints(abar):
    lam_m = 34.0
    assert lambda_at(T_M, T_M, lam_m, abar) == pytest.approx(lam_m)
    assert lambda_at(0, T_M, lam_m, abar) == pytest.approx(1.0)


def test_lambda_monotone_on_ddim_grid(abar):
    ts = ddim_timesteps(1000, 50).numpy()
    lam_m = 34.0
    post = ts[ts <= T_M]
    lam = lambda_schedule(post, T_M, lam_m, abar)
    assert np.all(np.isfinite(lam)) and np.all(lam > 0)
    assert np.all(np.diff(lam) <= 1e-12), np.diff(lam).max()
    # the first grid time is t = 699 (not exactly t_m), so lambda starts at
    # lambda(t = 699) ~ lambda_m; the sampler itself uses lambda_m on the trigger step
    assert lam[0] == pytest.approx(lam_m, rel=1e-3)
    assert lam[-1] == pytest.approx(1.0)
    assert lam.min() >= 1.0


def test_lambda_uses_log_snr_not_index_progress(abar):
    ts = ddim_timesteps(1000, 50).numpy()
    post = ts[ts <= T_M]
    lam = lambda_schedule(post, T_M, 30.0, abar)
    steps = np.arange(len(post))
    u_index = steps / (len(post) - 1)  # the naive alternative
    lam_index = lambda_from_progress(u_index, 30.0)
    assert not np.allclose(lam, lam_index, atol=1e-3)
    # the log-SNR progress is the one actually used
    u = progress_u(post, T_M, abar)
    assert np.allclose(lam, lambda_from_progress(u, 30.0))
    assert u[0] < 1e-3 and u[-1] == pytest.approx(1.0)
    assert progress_u(T_M, T_M, abar) == pytest.approx(0.0)


def test_progress_and_lambda_match_manual_formula(abar):
    t = 600
    l_now = np.log(abar[t]) - np.log1p(-abar[t])
    l_hi = np.log(abar[T_M]) - np.log1p(-abar[T_M])
    l_lo = np.log(abar[0]) - np.log1p(-abar[0])
    u = (l_now - l_hi) / (l_lo - l_hi)
    assert progress_u(t, T_M, abar) == pytest.approx(u)
    assert log_snr(abar[t]) == pytest.approx(l_now)
    lam_m = 23.0
    expected = np.exp((1.0 - (3 * u**2 - 2 * u**3)) * np.log(lam_m))
    assert lambda_at(t, T_M, lam_m, abar) == pytest.approx(expected)


def test_torch_and_numpy_schedules_agree(abar, diffusion):
    ts = torch.tensor([700, 650, 500, 300, 100, 20, 0])
    lam_m = torch.full((len(ts),), 31.0)
    lt = schedule_lambda_torch(progress_u_torch(ts, T_M, diffusion.alphas_cumprod), lam_m).numpy()
    ln = np.array([lambda_at(int(t), T_M, 31.0, abar) for t in ts])
    assert np.allclose(lt, ln, atol=1e-6)


def test_final_lambda_is_forced_exactly():
    # a sparse grid that never lands on t = 0 must still end at lambda = 1
    ts = np.array([700, 400, 90, 20])
    abar = np.full(1000, 0.5)
    abar[0] = 0.9999
    abar[700] = 0.2
    lam = lambda_schedule(ts, T_M, 40.0, abar)
    assert lam[-1] == 1.0
    assert lambda_schedule(ts, T_M, 40.0, abar, force_final=False)[-1] > 1.0


def test_schedule_rejects_degenerate_configuration(abar):
    with pytest.raises(ValueError):
        progress_u(0, 0, abar)
    with pytest.raises(ValueError):
        lambda_from_progress(0.5, 0.5)


# --------------------------------------------------------------- extra
def test_center_maps_to_center(hs):
    c = hs.center
    assert np.allclose(gauge_map_lambda(c[0][None], hs, 3.0)[0], c[0])


def test_star_feature_truthfulness_under_map(hs):
    v = star_vertices_from_features(np.array([[70.0, 60.0]]), np.array([0.3]), np.array([15.0]))
    mapped = gauge_map_lambda(v, hs, 1.0)
    feats = extract_star_features(mapped)
    assert feats.valid[0]
    assert feats.scale[0] < 15.0
