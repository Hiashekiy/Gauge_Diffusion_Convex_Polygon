"""Gauge function and map tests (spec 5.2, 5.3, 5.4)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.geometry.gauge import InverseMapDomainError
from experiments.gauge_polygon_star.geometry.polygon import CANVAS_SIZE, canonicalize_polygon
from experiments.gauge_polygon_star.geometry.random_polygon import PROFILES, sample_polygon
from experiments.gauge_polygon_star.geometry.validation import (
    check_forward_map,
    check_gauge_homogeneity,
    check_gauge_membership,
    check_inverse_rejection,
    check_roundtrip,
)

SQUARE = [[20, 20], [100, 20], [100, 100], [20, 100]]


@pytest.fixture(scope="module")
def polygons():
    rng = np.random.default_rng(11)
    out = [canonicalize_polygon(SQUARE)]
    for profile in ("train", "test", "ood"):
        for _ in range(12):
            poly = sample_polygon(rng, PROFILES[profile])
            if poly is not None:
                out.append(poly)
    return out


def test_gauge_zero_at_center(polygons):
    for poly in polygons:
        gauge = poly.to_gauge()
        assert abs(float(gauge.gauge(np.zeros(2)))) == 0.0


def test_gauge_membership_matches_halfspaces(polygons):
    rng = np.random.default_rng(0)
    for poly in polygons:
        hs = poly.to_halfspaces()
        gauge = poly.to_gauge()
        pts = rng.uniform(-0.4 * CANVAS_SIZE, 1.4 * CANVAS_SIZE, size=(4000, 2))
        res = check_gauge_membership(hs, gauge, pts)
        assert res["mismatch_decisive"] == 0, res
        assert res["g_max_inside"] <= 1.0 + 1e-12


def test_gauge_homogeneity(polygons):
    rng = np.random.default_rng(1)
    ks = np.array([0.0, 1e-6, 0.5, 1.0, 2.0, 10.0, 100.0])
    for poly in polygons:
        gauge = poly.to_gauge()
        for _ in range(20):
            v = rng.normal(size=2) * 3.0
            res = check_gauge_homogeneity(gauge, v, ks)
            assert res["max_rel_err"] < 1e-12, res


def test_gauge_is_max_of_faces(polygons):
    rng = np.random.default_rng(2)
    for poly in polygons[:6]:
        hs = poly.to_halfspaces()
        gauge = poly.to_gauge()
        v = rng.normal(size=(200, 2)) * 40
        manual = (v @ hs.normals.T / hs.d[None, :]).max(axis=1)
        assert np.allclose(gauge.gauge(v), manual, atol=1e-12, rtol=1e-12)


def test_forward_map_stays_inside(polygons):
    """F_P(z) in int(P) for arbitrary (also far away) inputs."""
    rng = np.random.default_rng(3)
    for poly in polygons:
        hs = poly.to_halfspaces()
        gauge = poly.to_gauge()
        z = np.concatenate(
            [
                rng.uniform(-0.5 * CANVAS_SIZE, 1.5 * CANVAS_SIZE, size=(4000, 2)),
                rng.normal(scale=1e3, size=(2000, 2)),
                poly.vertices + rng.normal(scale=1e-3, size=poly.vertices.shape),  # boundary
            ]
        )
        res = check_forward_map(hs, gauge, z)
        assert res["n_over_tolerance"] == 0, res
        assert res["max_gauge_after_forward"] < 1.0


def test_forward_map_boundary_points_go_inside(polygons):
    """A vertex of P (gauge == 1) must be mapped strictly inside, not fixed."""
    poly = polygons[0]
    hs = poly.to_halfspaces()
    gauge = poly.to_gauge()
    verts = poly.vertices
    assert np.allclose(gauge.gauge_points(verts), 1.0, atol=1e-12)
    mapped = gauge.forward(verts)
    assert np.all(np.atleast_1d(hs.max_violation(mapped)) == 0.0)
    assert np.all(np.atleast_1d(gauge.gauge_points(mapped)) < 1.0)
    # exactly the midpoint between the center and the vertex along that ray
    expected = gauge.center + 0.5 * (verts - gauge.center)
    assert np.allclose(mapped, expected, atol=1e-9)


def test_forward_map_far_away_approaches_boundary(polygons):
    """Along a ray from c the image approaches the boundary point, never crosses it."""
    poly = polygons[0]
    hs = poly.to_halfspaces()
    gauge = poly.to_gauge()
    u = np.array([0.5, 0.5])
    u /= np.linalg.norm(u)
    r = float(hs.ray_distances(u))
    t = np.array([1.0, 10.0, 1e2, 1e4, 1e6, 1e10])
    img = gauge.forward(gauge.center[None, :] + t[:, None] * u[None, :])
    dist_to_boundary = r - np.linalg.norm(img - gauge.center[None, :], axis=1)
    assert np.all(dist_to_boundary > 0)  # always strictly inside
    assert np.all(np.diff(dist_to_boundary) < 0)  # monotonically approaching
    # gap decays as r^2 / t
    assert dist_to_boundary[-1] < 1e-6
    assert np.all(np.atleast_1d(hs.max_violation(img)) == 0.0)


def test_inverse_rejects_outside_and_boundary(polygons):
    rng = np.random.default_rng(4)
    for poly in polygons[:12]:
        hs = poly.to_halfspaces()
        gauge = poly.to_gauge()
        res = check_inverse_rejection(gauge, hs, rng, n=500)
        assert res["n_expected_reject"] > 0
        assert res["n_leaked_invalid"] == 0, res
        with pytest.raises(InverseMapDomainError):
            gauge.inverse(poly.vertices[0])  # boundary point -> 1 - g = 0


def test_roundtrip(polygons):
    rng = np.random.default_rng(5)
    for poly in polygons:
        gauge = poly.to_gauge()
        # interior points with g <= 0.85
        dirs = rng.normal(size=(1000, 2))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        r = gauge.hs.ray_distances(dirs)
        t = rng.uniform(0.0, 0.85, size=1000)
        x = gauge.center + (t * r)[:, None] * dirs
        z = rng.normal(size=(1000, 2)) * 60.0
        res = check_roundtrip(gauge, x, z)
        assert res["fwd_inv_abs_err"]["max"] < 1e-9 * CANVAS_SIZE, res
        assert res["inv_fwd_rel_err"]["max"] < 1e-9, res


def test_ray_distances(polygons):
    for poly in polygons[:10]:
        hs = poly.to_halfspaces()
        # inradius direction check: distance to the closest face is at least r_in
        dirs = np.random.default_rng(6).normal(size=(500, 2))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        r = hs.ray_distances(dirs)
        assert np.all(r >= hs.inradius - 1e-9)
        # points at 0.99 * r are inside
        pts = hs.center + (0.99 * r)[:, None] * dirs
        assert np.all(np.atleast_1d(hs.max_violation(pts)) <= 1e-9)
        pts_out = hs.center + (1.01 * r)[:, None] * dirs
        assert np.all(np.atleast_1d(hs.max_violation(pts_out)) > 0)
