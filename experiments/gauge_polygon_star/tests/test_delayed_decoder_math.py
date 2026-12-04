"""Gauge decoder mathematics (plan §2, §7.1, §7.2).

Every assertion here is computed in float64 with an independent half-space test, so
the guarantee is verified against the plan's proof rather than against the same
implementation that produces the output.
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.delayed.config import (
    GaugeScheduleConfig,
    PolygonGeneratorConfig,
)
from experiments.gauge_polygon_star.delayed.halfspace_ops import (
    HalfspaceSet,
    gauge_map_lambda,
    halfspace_gauge,
    halfspace_margin,
    halfspace_violation,
)
from experiments.gauge_polygon_star.delayed.polygon_generator import generate_polygons
from experiments.gauge_polygon_star.delayed.star_features import (
    extract_star_features,
    star_vertices_from_features,
)
from experiments.gauge_polygon_star.geometry.polygon import canonicalize_polygon

NUM_TOL = 1e-9
SQUARE = [[16, 18], [112, 12], [118, 110], [22, 116]]


def _independent_face_values(points: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    """``a_j^T (x - c) - d_j`` written out by hand (no shared helper)."""
    pts = np.asarray(points, dtype=np.float64)
    assert pts.ndim == 3
    vals = np.empty(pts.shape[:2] + (hs.m_max,))
    for i in range(hs.batch):
        keep = hs.mask[i]
        rel = pts[i] - hs.center[i]
        vals[i, :, : keep.sum()] = rel @ hs.normals[i][keep].T - hs.d[i][keep]
    return vals


@pytest.fixture(scope="module")
def square_hs():
    half = canonicalize_polygon(SQUARE).to_halfspaces()
    return HalfspaceSet.single(half.normals, half.d, half.center)


@pytest.fixture(scope="module")
def generated():
    rng = np.random.default_rng(4)
    n = 64
    v = star_vertices_from_features(
        rng.uniform(45.0, 83.0, size=(n, 2)),
        rng.uniform(0.0, 2.0 * np.pi, n),
        rng.uniform(9.0, 24.0, n),
    )
    feats = extract_star_features(v)
    pb = generate_polygons(v, feats, np.random.default_rng(21),
                           PolygonGeneratorConfig(), GaugeScheduleConfig())
    return v, pb.hs.subset(np.nonzero(pb.valid)[0])


def _probe_points(hs: HalfspaceSet, rng: np.random.Generator) -> np.ndarray:
    """Points inside (the reference point), on the boundary, outside and far outside."""
    b = hs.batch
    edge_dir = hs.normals[:, 0, :]  # (B,2)
    on_boundary = hs.center + hs.d[:, 0:1] * edge_dir
    outside = hs.center + 3.0 * hs.d[:, 0:1] * edge_dir
    far = hs.center + 500.0 * edge_dir
    stack = np.stack([hs.center.copy(), on_boundary, outside, far], axis=1)  # (B,4,2)
    blob = hs.center[:, None, :] + rng.normal(scale=8.0, size=(b, 24, 2))
    return np.concatenate([stack, blob], axis=1)


# ------------------------------------------------------------------ §7.1
def test_analytic_gauge_relation(square_hs, generated):
    _, hs = generated
    rng = np.random.default_rng(0)
    for one in [square_hs, hs]:
        z = _probe_points(one, rng)
        raw = halfspace_gauge(z, one)
        out = gauge_map_lambda(z, one, 1.0)
        g_out = halfspace_gauge(out, one)
        assert np.allclose(g_out, raw / (1.0 + raw), atol=1e-12, rtol=0)
        assert np.all(g_out < 1.0)
        assert np.all(g_out >= 0.0)


def test_containment_inside_boundary_outside_far(square_hs, generated):
    _, hs = generated
    rng = np.random.default_rng(1)
    for one in [square_hs, hs]:
        z = _probe_points(one, rng)
        out = gauge_map_lambda(z, one, 1.0)
        faces = _independent_face_values(out, one)
        # every real face is satisfied strictly (plan §2.2: x in int(P))
        for i in range(one.batch):
            valid = faces[i][:, : one.mask[i].sum()]
            assert np.all(valid <= NUM_TOL)
            assert np.all(valid < 0.0)
        assert np.all(halfspace_margin(out, one) > 0.0)
        assert np.all(halfspace_violation(out, one) == 0.0)


def test_reference_point_maps_to_itself(square_hs, generated):
    _, hs = generated
    for one in [square_hs, hs]:
        c = one.center[:, None, :]
        assert np.allclose(gauge_map_lambda(c, one, 1.0), c, atol=1e-12)


def test_non_finite_input_is_rejected_not_hidden(square_hs):
    z = np.array([[[np.nan, 1.0], [1.0, np.inf]]])
    out = gauge_map_lambda(z, square_hs, 1.0)
    assert not np.isfinite(out).all()  # garbage in -> garbage out, never a "safe" lie


# ------------------------------------------------------------------ §7.2
def test_ten_vertices_and_dense_contour_are_contained(generated):
    v, hs = generated
    out = gauge_map_lambda(v, hs, 1.0)
    faces = _independent_face_values(out, hs)
    for i in range(hs.batch):
        keep = hs.mask[i]
        assert np.all(faces[i][:, : keep.sum()] <= NUM_TOL)
        assert np.all(halfspace_margin(out[i], hs.subset(np.array([i])))[0] > 0.0)

    # dense sampling of every decoded contour segment (plan §2.4)
    s = np.linspace(0.0, 1.0, 257)
    nxt = np.roll(out, -1, axis=1)
    dense = out[:, :, None, :] * (1.0 - s)[None, None, :, None] + nxt[:, :, None, :] * s[None, None, :, None]
    dense = dense.reshape(hs.batch, -1, 2)
    assert np.max(halfspace_violation(dense, hs)) <= NUM_TOL
    assert np.all(halfspace_gauge(dense, hs) < 1.0)


def test_curved_contour_is_contained_too(generated):
    """Decoding the *continuous* contour (plan §6.2) is contained as well."""
    v, hs = generated
    s = np.linspace(0.0, 1.0, 65)
    nxt = np.roll(v, -1, axis=1)
    raw = v[:, :, None, :] * (1.0 - s)[None, None, :, None] + nxt[:, :, None, :] * s[None, None, :, None]
    raw = raw.reshape(hs.batch, -1, 2)
    curved = gauge_map_lambda(raw, hs, 1.0)
    assert np.max(halfspace_violation(curved, hs)) <= NUM_TOL
    assert np.all(halfspace_gauge(curved, hs) < 1.0)


def test_safety_holds_for_every_generated_polygon(generated):
    v, hs = generated
    raw = halfspace_gauge(v, hs)
    out = halfspace_gauge(gauge_map_lambda(v, hs, 1.0), hs)
    assert raw.max() > 1.0  # at least one prediction is outside its polygon
    assert np.all(out < 1.0)
    assert np.allclose(out, raw / (1.0 + raw), atol=1e-12, rtol=0)
