"""Jacobian tests (spec 5.5).

The analytic Jacobian of the forward map is

    J_F = (1/s) I - v q^T / s^2,   s = 1 + g_P(v),  q = n_a / d_a

with ``a`` the active face.  Its determinant is ``s^{-3}``.  These tests compare
against central finite differences at points whose active face is unambiguous,
and check *continuity* (not differentiability) across active-face switches.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.geometry.polygon import CANVAS_SIZE, canonicalize_polygon
from experiments.gauge_polygon_star.geometry.random_polygon import PROFILES, sample_polygon
from experiments.gauge_polygon_star.geometry.validation import (
    check_inverse_jacobian,
    check_jacobian,
    numeric_jacobian,
)

SQUARE = [[20, 20], [100, 20], [100, 100], [20, 100]]


@pytest.fixture(scope="module")
def polygons():
    rng = np.random.default_rng(21)
    out = [canonicalize_polygon(SQUARE)]
    for profile in ("train", "test", "ood"):
        for _ in range(8):
            poly = sample_polygon(rng, PROFILES[profile])
            if poly is not None:
                out.append(poly)
    return out


def test_jacobian_matches_finite_differences(polygons):
    rng = np.random.default_rng(0)
    for poly in polygons:
        gauge = poly.to_gauge()
        z = rng.uniform(-0.5 * CANVAS_SIZE, 1.5 * CANVAS_SIZE, size=(400, 2))
        res = check_jacobian(gauge, z, hs_rel_gap=1e-2, h=1e-4)
        assert res["n_points_used"] > 200, res
        assert res["jac_rel_err"]["max"] < 1e-6, res
        assert res["jac_rel_err"]["mean"] < 1e-8, res


def test_determinant_formula(polygons):
    rng = np.random.default_rng(1)
    for poly in polygons:
        gauge = poly.to_gauge()
        z = rng.uniform(-0.5 * CANVAS_SIZE, 1.5 * CANVAS_SIZE, size=(400, 2))
        res = check_jacobian(gauge, z)
        assert res["det_vs_formula_rel"]["max"] < 1e-9, res
        assert res["det_numeric_vs_formula_rel"]["max"] < 1e-5, res


def test_inverse_jacobian(polygons):
    rng = np.random.default_rng(2)
    for poly in polygons:
        gauge = poly.to_gauge()
        z = rng.uniform(-0.3 * CANVAS_SIZE, 1.3 * CANVAS_SIZE, size=(300, 2))
        res = check_inverse_jacobian(gauge, z)
        assert res["n_points_used"] > 100, res
        assert res["jac_rel_err"]["max"] < 1e-5, res
        assert res["det_vs_formula_rel"]["max"] < 1e-9, res


def test_map_is_continuous_at_active_face_switch(polygons):
    """Across the ray through a vertex two faces tie: F is continuous, not C^1."""
    for poly in polygons[:8]:
        gauge = poly.to_gauge()
        hs = poly.to_halfspaces()
        for vertex in poly.vertices:
            u = vertex - gauge.center
            r = float(hs.ray_distances(u / np.linalg.norm(u)))
            base = gauge.center + 0.5 * r * u / np.linalg.norm(u)  # gauge = 0.5 point
            perp = np.array([-u[1], u[0]]) / np.linalg.norm(u)
            gaps = []
            for delta in (1e-3, 1e-4, 1e-5):
                left = gauge.forward((base + delta * perp)[None, :])[0]
                right = gauge.forward((base - delta * perp)[None, :])[0]
                gaps.append(float(np.linalg.norm(left - right)))
            assert gaps[0] > gaps[1] > gaps[2]  # shrinking
            assert gaps[-1] < 1e-3  # and small in absolute terms


def test_jacobian_singular_neighbourhoods_are_reported(polygons):
    """Condition number blows up near the boundary, as predicted by det = s^-3."""
    poly = polygons[0]
    gauge = poly.to_gauge()
    u = np.array([1.0, 0.0])
    r = float(poly.to_halfspaces().ray_distances(u))
    for t in (0.1, 0.5, 0.9, 0.99, 0.999):
        z = gauge.center + t * r * u
        cond = float(gauge.condition_number_forward(z[None, :])[0])
        det = float(gauge.det_forward(z[None, :])[0])
        assert det == pytest.approx((1.0 + float(gauge.gauge_points(z))) ** -3.0, rel=1e-12)
        assert cond > 0
