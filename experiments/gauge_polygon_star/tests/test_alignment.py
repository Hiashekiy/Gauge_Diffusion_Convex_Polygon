"""Alignment / error-decomposition tests (repair Phase 4).

Each test isolates one transform so the four error levels cannot be confused:
identity, translation only, rotation only, scale only, and a reflection that must
*not* be absorbed by a proper rotation.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.geometry.star_generator import generate_star
from experiments.gauge_polygon_star.geometry.polygon import canonicalize_polygon
from experiments.gauge_polygon_star.repair.alignment import align_and_score, kabsch_rotation

SQUARE = [[20, 20], [100, 20], [100, 100], [20, 100]]


def _star(theta=0.7, alpha=0.8):
    poly = canonicalize_polygon(SQUARE)
    return generate_star(poly.to_gauge(), theta, alpha).vertices


def _rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def test_identity_is_zero():
    s = _star()
    r = align_and_score(s, s)
    for k in ("raw_rmse", "translation_rmse", "rigid_rmse", "similarity_rmse",
              "centroid_error_px", "tip_angle_error_deg"):
        assert abs(r[k]) < 1e-9, (k, r[k])
    assert abs(r["rotation_det"] - 1.0) < 1e-12


def test_pure_translation():
    s = _star()
    moved = s + np.array([3.0, -2.0])
    r = align_and_score(moved, s)
    assert r["raw_rmse"] > 1.0
    assert r["translation_rmse"] < 1e-9
    assert r["rigid_rmse"] < 1e-9
    assert r["centroid_error_px"] == pytest.approx(np.hypot(3.0, 2.0), rel=1e-9)


def test_pure_rotation():
    s = _star()
    c = s.mean(axis=0)
    rotated = (s - c) @ _rot(12.0).T + c
    r = align_and_score(rotated, s)
    assert r["raw_rmse"] > 1.0
    assert r["translation_rmse"] > 1.0
    assert r["rigid_rmse"] < 1e-9          # rotation removes it completely
    assert abs(abs(r["abs_rotation_deg"]) - 12.0) < 1e-6
    assert abs(r["rotation_det"] - 1.0) < 1e-12


def test_pure_scale():
    s = _star()
    c = s.mean(axis=0)
    scaled = (s - c) * 1.10 + c
    r = align_and_score(scaled, s)
    assert r["raw_rmse"] > 1.0
    assert r["rigid_rmse"] > 1.0           # rigid alignment cannot rescale
    assert r["similarity_rmse"] < 1e-9     # similarity can
    assert r["similarity_scale"] == pytest.approx(1 / 1.10, rel=1e-6)
    assert r["scale_ratio_radial"] == pytest.approx(1.10, rel=1e-6)


def test_reflection_is_not_absorbed():
    s = _star()
    c = s.mean(axis=0)
    mirrored = (s - c) * np.array([1.0, -1.0]) + c
    r = align_and_score(mirrored, s)
    assert r["rigid_rmse"] > 1.0, "a reflected star must not align to zero error"
    assert abs(r["rotation_det"] - 1.0) < 1e-12      # proper rotation only
    assert r["similarity_rmse"] > 1.0


def test_rotation_matrix_is_proper():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.normal(size=(10, 2))
        q = p @ _rot(rng.uniform(-180, 180)).T * rng.uniform(0.5, 2.0)
        rot, res = kabsch_rotation(p - p.mean(0), q - q.mean(0))
        assert np.linalg.det(rot) == pytest.approx(1.0, abs=1e-9)
        # a rotation cannot fix a scale difference
        assert res >= 0.0


def test_error_levels_are_nested():
    """raw >= translation >= rigid >= similarity for any prediction."""
    rng = np.random.default_rng(1)
    s = _star()
    for _ in range(10):
        noisy = s + rng.normal(scale=2.0, size=s.shape)
        r = align_and_score(noisy, s)
        assert r["raw_rmse"] + 1e-9 >= r["translation_rmse"]
        assert r["translation_rmse"] + 1e-9 >= r["rigid_rmse"]
        assert r["rigid_rmse"] + 1e-9 >= r["similarity_rmse"]


def test_tip_angle_mod72_wraps():
    s = _star()
    c = s.mean(axis=0)
    # rotate by a full symmetry operation: 72°
    rotated = (s - c) @ _rot(72.0).T + c
    r = align_and_score(rotated, s)
    assert abs(r["tip_angle_error_mod72_deg"]) < 1e-6


def test_relative_reductions_are_bounded():
    s = _star()
    noisy = s + np.random.default_rng(2).normal(scale=1.0, size=s.shape)
    r = align_and_score(noisy, s)
    for k in ("relative_reduction_translation", "relative_reduction_rigid",
              "relative_reduction_similarity"):
        assert -1.0 <= r[k] <= 1.0
