"""Expansion family F_{P,lambda} (plan section 2): limits, image, inverse."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.geometry.gauge import InverseMapDomainError
from experiments.gauge_polygon_star.geometry.polygon import CANVAS_SIZE
from experiments.gauge_polygon_star.tests.synthetic import make_polygons


def test_per_sample_lambda_broadcasts_over_vertices(polygons):
    """One lambda per sample with B != K, so the sample axis cannot hide in the vertex axis."""
    gauge = polygons[0].to_gauge()
    rng = np.random.default_rng(21)
    b, k = 3, 7
    z = rng.uniform(-0.5 * CANVAS_SIZE, 1.5 * CANVAS_SIZE, size=(b, k, 2))
    lam = np.array([1.0, 2.5, 40.0])
    out = gauge.forward_expanded(z, lam)
    assert out.shape == (b, k, 2)
    for i in range(b):
        expected = gauge.forward_expanded(z[i], float(lam[i]))
        np.testing.assert_allclose(out[i], expected, rtol=0.0, atol=1e-12)


def test_per_sample_lambda_with_equal_batch_and_vertex_counts(polygons):
    """B == K must still mean one lambda per sample, never one per vertex."""
    gauge = polygons[0].to_gauge()
    rng = np.random.default_rng(22)
    b = k = 4
    z = rng.uniform(-0.5 * CANVAS_SIZE, 1.5 * CANVAS_SIZE, size=(b, k, 2))
    lam = np.array([1.0, 3.0, 12.0, 250.0])
    out = gauge.forward_expanded(z, lam)
    for i in range(b):
        expected = gauge.forward_expanded(z[i], float(lam[i]))
        np.testing.assert_allclose(out[i], expected, rtol=0.0, atol=1e-12)
    reversed_out = gauge.forward_expanded(z, lam[::-1])
    assert np.abs(out - reversed_out).max() > 1e-6


def test_scalar_lambda_matches_a_constant_per_sample_lambda(polygons):
    gauge = polygons[0].to_gauge()
    rng = np.random.default_rng(23)
    z = rng.uniform(-0.5 * CANVAS_SIZE, 1.5 * CANVAS_SIZE, size=(5, 10, 2))
    np.testing.assert_array_equal(
        gauge.forward_expanded(z, 4.0),
        gauge.forward_expanded(z, np.full((5, 1), 4.0)),
    )


def test_per_sample_lambda_inverse_roundtrip(polygons):
    gauge = polygons[0].to_gauge()
    rng = np.random.default_rng(24)
    z = rng.uniform(-0.4 * CANVAS_SIZE, 1.4 * CANVAS_SIZE, size=(4, 6, 2))
    lam = np.array([1.0, 1.2, 7.0, 900.0])
    back = gauge.inverse_expanded(gauge.forward_expanded(z, lam), lam)
    np.testing.assert_allclose(back, z, rtol=1e-9, atol=1e-7)


def test_incompatible_lambda_shape_is_rejected(polygons):
    gauge = polygons[0].to_gauge()
    z = np.zeros((3, 7, 2))
    with pytest.raises(ValueError, match="does not broadcast"):
        gauge.forward_expanded(z, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="does not broadcast"):
        gauge.inverse_expanded(z, np.array([1.0, 2.0]))

LAMBDAS = (1.0, 1.5, 4.0, 50.0, 5000.0)


@pytest.fixture(scope="module")
def polygons():
    return make_polygons(4, seed=7)


@pytest.fixture(scope="module")
def latent_points():
    rng = np.random.default_rng(5)
    return rng.uniform(-0.5 * CANVAS_SIZE, 1.5 * CANVAS_SIZE, size=(200, 2))


def test_lambda_one_is_the_static_map(polygons, latent_points):
    for poly in polygons:
        gauge = poly.to_gauge()
        np.testing.assert_allclose(
            gauge.forward_expanded(latent_points, 1.0),
            gauge.forward(latent_points),
            rtol=0.0,
            atol=1e-12,
        )


def test_large_lambda_tends_to_identity(polygons, latent_points):
    for poly in polygons:
        gauge = poly.to_gauge()
        out = gauge.forward_expanded(latent_points, 1e9)
        np.testing.assert_allclose(out, latent_points, rtol=0.0, atol=1e-3)
        coarse = gauge.forward_expanded(latent_points, 1e3)
        assert np.abs(coarse - latent_points).max() > np.abs(out - latent_points).max()


def test_image_lies_inside_scaled_polygon(polygons, latent_points):
    for poly in polygons:
        gauge = poly.to_gauge()
        hs = poly.to_halfspaces()
        for lam in LAMBDAS:
            out = gauge.forward_expanded(latent_points, lam)
            g_out = hs.gauge(out)
            g_in = hs.gauge(latent_points)
            expected = lam * g_in / (lam + g_in)
            np.testing.assert_allclose(g_out, expected, rtol=1e-9, atol=1e-9)
            assert np.all(g_out <= lam + 1e-9)


def test_shrinkage_increases_with_lambda(polygons, latent_points):
    for poly in polygons:
        gauge = poly.to_gauge()
        prev = None
        for lam in LAMBDAS:
            out = gauge.forward_expanded(latent_points, lam)
            shift = np.linalg.norm(out - latent_points, axis=1).max()
            if prev is not None:
                assert shift < prev
            prev = shift


def test_inverse_expanded_roundtrip(polygons, latent_points):
    for poly in polygons:
        gauge = poly.to_gauge()
        for lam in LAMBDAS:
            out = gauge.forward_expanded(latent_points, lam)
            back = gauge.inverse_expanded(out, lam)
            np.testing.assert_allclose(back, latent_points, rtol=1e-9, atol=1e-7)


def test_inverse_expanded_rejects_points_outside(polygons):
    poly = polygons[0]
    gauge = poly.to_gauge()
    hs = poly.to_halfspaces()
    lam = 4.0
    outside = hs.center + (lam + 5.0) * (np.array([1.0, 0.0]) * 0.0 + np.array([[30.0, 0.0]]))
    with pytest.raises(InverseMapDomainError):
        gauge.inverse_expanded(outside, lam)


@pytest.mark.parametrize("lam", [0.5, 0.0, -3.0, float("nan"), float("inf")])
def test_invalid_lambda_is_rejected(polygons, latent_points, lam):
    gauge = polygons[0].to_gauge()
    with pytest.raises(ValueError):
        gauge.forward_expanded(latent_points, lam)
    with pytest.raises(ValueError):
        gauge.inverse_expanded(latent_points, lam)


def test_expansion_preserves_centre(polygons):
    poly = polygons[0]
    gauge = poly.to_gauge()
    hs = poly.to_halfspaces()
    for lam in LAMBDAS:
        out = gauge.forward_expanded(hs.center[None, :], lam)
        np.testing.assert_allclose(out[0], hs.center, rtol=0.0, atol=1e-9)
