"""Star generation tests (spec 5.6).  The 10k-polygon campaign lives in
``evaluation/geometry_tests.py``; these are the fast unit-level checks."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.geometry.polygon import CANVAS_SIZE, canonicalize_polygon
from experiments.gauge_polygon_star.geometry.random_polygon import PROFILES, sample_polygon
from experiments.gauge_polygon_star.geometry.star_generator import (
    RHO,
    StarGenerationError,
    generate_star,
    star_directions,
)
from experiments.gauge_polygon_star.geometry.validation import check_star

SQUARE = [[20, 20], [100, 20], [100, 100], [20, 100]]


def test_rho_value():
    assert RHO == pytest.approx(np.sin(np.deg2rad(18)) / np.sin(np.deg2rad(54)))
    assert RHO == pytest.approx(0.3819660112501051)


def test_star_directions_geometry():
    theta = 0.7
    u, w = star_directions(theta)
    phi = np.arctan2(u[:, 1], u[:, 0])
    unwrapped = np.unwrap(phi)
    assert np.allclose(unwrapped - unwrapped[0], np.arange(10) * np.pi / 5)
    assert np.allclose(np.mod(phi[0] - theta, 2 * np.pi), 0.0, atol=1e-12)
    assert np.array_equal(w[0::2], np.ones(5))
    assert np.allclose(w[1::2], RHO)


@pytest.mark.parametrize("theta", [0.0, 0.3, 1.0, 2.4, 4.9, 6.1])
@pytest.mark.parametrize("alpha", [0.55, 0.6, 0.75, 0.8, 0.85])
def test_star_inside_square(theta, alpha):
    poly = canonicalize_polygon(SQUARE)
    hs, gauge = poly.to_halfspaces(), poly.to_gauge()
    star = generate_star(gauge, theta, alpha)
    res = check_star(hs, gauge, star, np.random.default_rng(0))
    assert res["vertex_violation_px"] == 0.0
    assert res["outline_violation_px"] == 0.0
    assert res["interior_violation_px"] == 0.0
    assert res["ordering_ok"] and res["alternation_ok"]
    assert res["radius_ratio_err"] < 1e-12
    assert star.outer_radius > 0
    assert 1e-12 < res["max_vertex_gauge"] <= 1.0


def test_star_batch_random_polygons():
    rng = np.random.default_rng(31)
    checked = 0
    for profile in ("train", "test", "ood"):
        for _ in range(120):
            poly = sample_polygon(rng, PROFILES[profile])
            if poly is None:
                continue
            hs, gauge = poly.to_halfspaces(), poly.to_gauge()
            theta = float(rng.uniform(0, 2 * np.pi))
            alpha = float(rng.uniform(0.55, 0.85))
            star = generate_star(gauge, theta, alpha, min_radius=0.0)
            res = check_star(hs, gauge, star, rng)
            assert res["vertex_violation_px"] == 0.0
            assert res["outline_violation_px"] == 0.0
            assert res["interior_violation_px"] == 0.0
            assert res["ordering_ok"]
            assert res["radius_ratio_err"] < 1e-12
            # every star vertex is strictly inside with a positive wall distance
            assert res["min_vertex_margin_px"] > 0
            checked += 1
    assert checked > 300


def test_star_radius_never_exceeds_polygon_ray():
    rng = np.random.default_rng(32)
    for _ in range(80):
        poly = sample_polygon(rng, PROFILES["train"])
        if poly is None:
            continue
        gauge = poly.to_gauge()
        theta = float(rng.uniform(0, 2 * np.pi))
        alpha = float(rng.uniform(0.55, 0.85))
        star = generate_star(gauge, theta, alpha, min_radius=0.0)
        u, w = star_directions(theta)
        reach = gauge.center[None, :] + star.outer_radius * w[:, None] * u
        assert np.allclose(reach, star.vertices)
        assert star.outer_radius <= alpha * star.ray_distances.min() / RHO + 1e-12


def test_star_too_small_is_rejected():
    tiny = canonicalize_polygon([[60, 60], [70, 60], [70, 70], [60, 70]])  # r_in = 5
    gauge = tiny.to_gauge()
    with pytest.raises(StarGenerationError) as exc:
        generate_star(gauge, 0.0, 0.55, min_radius=6.0)
    assert exc.value.reason == "star_too_small"


def test_alpha_out_of_range_rejected():
    poly = canonicalize_polygon(SQUARE)
    with pytest.raises(StarGenerationError):
        generate_star(poly.to_gauge(), 0.0, 1.0)
    with pytest.raises(StarGenerationError):
        generate_star(poly.to_gauge(), 0.0, 0.0)


def test_star_area_and_interior_sampling():
    poly = canonicalize_polygon(SQUARE)
    gauge = poly.to_gauge()
    star = generate_star(gauge, 0.0, 0.8)
    # area of a {10/2}-gram: 10 * (1/2) R^2 rho sin(36deg)
    expected = 10 * 0.5 * star.outer_radius ** 2 * RHO * np.sin(np.deg2rad(36))
    assert star.area() == pytest.approx(expected, rel=1e-9)
    pts = star.interior_points(500, np.random.default_rng(0))
    # every interior point is inside the convex hull of the star vertices
    from scipy.spatial import Delaunay

    tri = Delaunay(star.vertices)
    assert np.all(tri.find_simplex(pts) >= 0)


def test_star_scale_with_alpha():
    poly = canonicalize_polygon(SQUARE)
    gauge = poly.to_gauge()
    a = generate_star(gauge, 0.0, 0.6)
    b = generate_star(gauge, 0.0, 0.8)
    assert b.outer_radius / a.outer_radius == pytest.approx(0.8 / 0.6, rel=1e-12)


def test_star_fully_inside_polygon_for_max_alpha():
    """alpha close to 1 still keeps every vertex strictly inside."""
    rng = np.random.default_rng(33)
    for _ in range(60):
        poly = sample_polygon(rng, PROFILES["ood"])
        if poly is None:
            continue
        hs, gauge = poly.to_halfspaces(), poly.to_gauge()
        for _ in range(3):
            star = generate_star(gauge, float(rng.uniform(0, 2 * np.pi)), 0.95, min_radius=0.0)
            viol = float(np.atleast_1d(hs.max_violation(star.vertices)).max())
            assert viol == 0.0
            assert np.all(np.atleast_1d(gauge.gauge_points(star.vertices)) < 1.0)
