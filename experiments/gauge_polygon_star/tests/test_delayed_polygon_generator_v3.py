"""Polygon generator (plan v3 4 / 10.6): bounded, star-containing, never cut into the star."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.delayed.config import PolygonGeneratorConfig
from experiments.gauge_polygon_star.delayed.halfspace_ops import halfspace_gauge, halfspace_margin
from experiments.gauge_polygon_star.delayed.polygon_generator import (
    FAIL_LABELS,
    _offsets,
    generate_polygons,
)
from experiments.gauge_polygon_star.delayed.star_features import extract_star_features


def _star(center=(64.0, 64.0), outer=20.0, inner=9.0, rotation=0.0, phase=0.0, n=5):
    ang = rotation + np.arange(n) * (2 * np.pi / n)
    pts = []
    for i in range(n):
        pts.append((outer, ang[i]))
        pts.append((inner, ang[i] + np.pi / n + phase))
    radii = np.array([r for r, _ in pts])
    angles = np.array([a for _, a in pts])
    return np.stack(
        [center[0] + radii * np.cos(angles), center[1] + radii * np.sin(angles)], axis=1
    )


def _batch(n=8, **kw):
    return np.stack([_star(rotation=0.31 * i, **kw) for i in range(n)])


def _gen(stars, rho=0.3, seed=0, **over):
    cfg = PolygonGeneratorConfig(**over)
    feats = extract_star_features(stars)
    return generate_polygons(stars, feats, np.random.default_rng(seed), cfg, rho_cal=rho), feats


def test_defaults_match_the_plan():
    cfg = PolygonGeneratorConfig()
    assert (cfg.min_edges, cfg.max_edges) == (5, 10)
    assert cfg.slack_fraction == (0.0, 0.15)
    assert cfg.rho_cal_default == 0.0
    assert 0.0 <= cfg.center_offset_fraction < 1.0


def test_polygons_are_well_formed():
    stars = _batch(12)
    batch, _ = _gen(stars)
    assert batch.valid.all(), batch.failure
    assert np.all(batch.n_faces >= 5) and np.all(batch.n_faces <= 10)
    assert np.all(np.isfinite(batch.hs.normals))
    assert np.all(batch.hs.d[batch.hs.mask] > 0.0)
    assert np.all(batch.hs.mask.sum(axis=1) == batch.n_faces)
    assert np.all(batch.area > 0.0)
    assert np.all(batch.inradius > 0.0)
    margin = halfspace_margin(batch.hs.center, batch.hs)
    assert np.all(margin > 0.0)  # the reference point is strictly interior


def test_the_normals_never_leave_an_open_half_plane():
    stars = _batch(10)
    batch, _ = _gen(stars)
    angles = np.arctan2(batch.hs.normals[..., 1], batch.hs.normals[..., 0])
    order = np.argsort(angles, axis=1)
    sorted_angles = np.take_along_axis(angles, order, axis=1)
    mask = np.take_along_axis(batch.hs.mask, order, axis=1)
    for i in range(len(stars)):
        live = sorted_angles[i][mask[i]]
        gaps = np.diff(np.concatenate([live, live[:1] + 2 * np.pi]))
        assert gaps.max() < np.pi


def test_offsets_follow_the_calibration_formula():
    stars = _batch(6)
    batch, _ = _gen(stars, rho=0.3)
    cfg = PolygonGeneratorConfig()
    lo, hi = cfg.slack_fraction
    live = batch.hs.mask
    expect = _offsets(batch.h_pred, batch.mu, 0.3, batch.radius)
    assert np.allclose(batch.hs.d[live], expect[live])
    assert np.all(batch.hs.d[live] > batch.h_pred[live])
    radius = np.repeat(batch.radius[:, None], live.shape[1], axis=1)
    assert np.all(batch.mu[live] >= lo * radius[live] - 1e-9)
    assert np.all(batch.mu[live] <= hi * radius[live] + 1e-9)


def test_the_prediction_is_always_inside_its_own_polygon():
    stars = _batch(16)
    batch, _ = _gen(stars, rho=0.0)
    g = halfspace_gauge(stars, batch.hs).max(axis=1)
    assert np.all(g <= 1.0 + 1e-9)
    assert np.allclose(batch.pred_gauge_max[batch.valid], g[batch.valid], atol=1e-9)


def test_a_larger_calibration_margin_relaxes_the_ground_truth_gauge():
    gt = _batch(6, outer=22.0, inner=8.0)
    pred = _batch(6, outer=18.0, inner=10.0)
    feats = extract_star_features(pred)
    cfg = PolygonGeneratorConfig()
    prev = np.inf
    for rho in (0.0, 0.2, 0.5):
        batch = generate_polygons(pred, feats, np.random.default_rng(0), cfg, rho_cal=rho)
        g = halfspace_gauge(gt, batch.hs).max(axis=1)
        assert np.all(g <= prev + 1e-6)
        prev = g


def test_the_same_seed_reproduces_the_same_polygon():
    stars = _batch(4)
    a, _ = _gen(stars, seed=5)
    b, _ = _gen(stars, seed=5)
    assert np.array_equal(a.hs.mask, b.hs.mask)
    assert np.allclose(a.hs.d, b.hs.d)
    assert np.allclose(a.vertices[0], b.vertices[0])


def test_the_center_offset_is_bounded_by_the_configuration():
    stars = _batch(10)
    batch, _ = _gen(stars, rho=0.3, center_offset_fraction=0.05)
    assert np.all(batch.center_offset_ratio <= 0.05 + 1e-9)


def test_degenerate_stars_are_reported_not_papered_over():
    flat = np.repeat(_star()[:1], 10, axis=0)  # ten coincident vertices
    stars = np.stack([_star(), flat])
    batch, feats = _gen(stars, rho=0.3)
    assert not batch.trigger_valid[1]
    assert batch.failure[1] != 0
    assert FAIL_LABELS[batch.failure[1]] in {
        "invalid_trigger_star",
        "degenerate_star_geometry",
        "degenerate_polygon",
        "empty_intersection",
    }


def test_a_negative_margin_is_refused():
    stars = _batch(2)
    with pytest.raises(ValueError):
        _gen(stars, rho=-1.0)


def test_the_cut_construction_is_gone():
    stars = _batch(3)
    batch, _ = _gen(stars)
    summary = batch.summary()
    for key in ("collision_target", "collision_ratio", "num_cut_edges", "cut_depth_tau"):
        assert key not in summary
        assert not hasattr(batch, key)
