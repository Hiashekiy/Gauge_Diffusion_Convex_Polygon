"""Polygon / half-space validation tests (spec 5.1)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.geometry.polygon import (
    CANVAS_SIZE,
    PolygonValidationError,
    aspect_ratio,
    canonicalize_polygon,
    self_intersection_count,
)
from experiments.gauge_polygon_star.geometry.random_polygon import PROFILES, sample_polygon

SQUARE = [[20, 20], [100, 20], [100, 100], [20, 100]]


def test_ccw_preserved():
    poly = canonicalize_polygon(SQUARE)
    assert not poly.was_reversed
    assert poly.m == 4
    assert poly.area() == pytest.approx(80 * 80)


def test_clockwise_input_is_reversed():
    poly = canonicalize_polygon(SQUARE[::-1])
    assert poly.was_reversed
    assert np.allclose(poly.vertices, np.asarray(SQUARE, dtype=float))


def test_closing_vertex_dropped():
    poly = canonicalize_polygon(SQUARE + [SQUARE[0]])
    assert poly.m == 4
    assert poly.n_duplicates_removed == 1


def test_duplicate_vertices_dropped():
    verts = [[20, 20], [20, 20], [100, 20], [100, 20], [100, 100], [20, 100]]
    poly = canonicalize_polygon(verts)
    assert poly.m == 4
    assert poly.n_duplicates_removed == 2


def test_redundant_collinear_vertex_dropped():
    verts = [[20, 20], [60, 20], [100, 20], [100, 100], [20, 100]]
    poly = canonicalize_polygon(verts)
    assert poly.m == 4
    assert poly.n_collinear_removed == 1
    assert [60.0, 20.0] not in poly.vertices.tolist()


def test_non_convex_rejected_not_hulled():
    L_shape = [[20, 20], [100, 20], [100, 100], [70, 100], [70, 60], [20, 60]]
    with pytest.raises(PolygonValidationError) as exc:
        canonicalize_polygon(L_shape)
    assert exc.value.reason == "non_convex"


def test_self_intersecting_rejected():
    bowtie = [[20, 20], [100, 100], [100, 20], [20, 100]]
    with pytest.raises(PolygonValidationError) as exc:
        canonicalize_polygon(bowtie)
    assert exc.value.reason in {"self_intersecting", "non_convex"}


def test_self_intersection_count_direct():
    bowtie = np.asarray([[20, 20], [100, 100], [100, 20], [20, 100]], dtype=float)
    assert self_intersection_count(bowtie) == 1


def test_outside_canvas_rejected():
    with pytest.raises(PolygonValidationError) as exc:
        canonicalize_polygon([[20, 20], [140, 20], [140, 100], [20, 100]])
    assert exc.value.reason == "out_of_canvas"
    with pytest.raises(PolygonValidationError) as exc2:
        canonicalize_polygon([[-1, 20], [100, 20], [100, 100], [-1, 100]])
    assert exc2.value.reason == "out_of_canvas"


def test_degenerate_rejected():
    with pytest.raises(PolygonValidationError):
        canonicalize_polygon([[20, 20], [60, 60], [100, 100]])
    with pytest.raises(PolygonValidationError):
        canonicalize_polygon([[20, 20], [20, 20], [20, 20], [100, 100]])
    with pytest.raises(PolygonValidationError):
        canonicalize_polygon([[20, 20], [100, 20]])


def test_non_finite_rejected():
    with pytest.raises(PolygonValidationError) as exc:
        canonicalize_polygon([[20, 20], [np.nan, 20], [100, 100], [20, 100]])
    assert exc.value.reason == "non_finite"


def test_tiny_polygon_rejected_by_inradius():
    tiny = [[60, 60], [62, 60], [62, 62], [60, 62]]
    with pytest.raises(PolygonValidationError) as exc:
        canonicalize_polygon(tiny)
    assert exc.value.reason in {"area_too_small", "inradius_too_small"}


def test_chebyshev_center_inside_and_d_positive():
    rng = np.random.default_rng(0)
    for i in range(60):
        poly = sample_polygon(rng, PROFILES["train"])
        hs = poly.to_halfspaces()
        assert hs.inradius > 0
        assert np.all(hs.d > 0)
        # center strictly inside with a numeric margin
        assert float(hs.max_violation(hs.center)) < 1e-9
        assert np.min(hs.signed_margins(hs.center)) == pytest.approx(hs.inradius, rel=1e-9)
        # center is the furthest point from the closest face -> local optimality check
        for eps in (1e-3, 1e-2):
            for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                probe = hs.center + eps * np.array([np.cos(ang), np.sin(ang)])
                if float(hs.max_violation(probe)) > 0:
                    continue
                assert np.min(hs.signed_margins(probe)) <= hs.inradius + 1e-9


def test_normals_are_unit_and_outward():
    poly = canonicalize_polygon(SQUARE)
    hs = poly.to_halfspaces()
    assert np.allclose(np.linalg.norm(hs.normals, axis=1), 1.0)
    centroid = poly.centroid()
    for j in range(hs.m):
        a = poly.vertices[j]
        b = poly.vertices[(j + 1) % hs.m]
        mid = 0.5 * (a + b)
        # the face midpoint lies exactly on its own supporting line ...
        assert hs.normals[j] @ mid == pytest.approx(hs.offsets[j], abs=1e-9)
        # ... and the interior (centroid) is on the negative side
        assert hs.normals[j] @ centroid < hs.offsets[j]


def test_halfspace_vs_direct_point_in_polygon():
    rng = np.random.default_rng(1)
    for _ in range(40):
        poly = sample_polygon(rng, PROFILES["train"])
        hs = poly.to_halfspaces()
        pts = rng.uniform(0, CANVAS_SIZE, size=(500, 2))
        hs_inside = hs.contains(pts, tol=1e-9)
        # direct convex-polygon test: inside iff all edge cross products >= 0
        v = poly.vertices
        e = np.roll(v, -1, axis=0) - v
        direct = np.ones(len(pts), dtype=bool)
        for i in range(poly.m):
            direct &= (e[i, 0] * (pts[:, 1] - v[i, 1]) - e[i, 1] * (pts[:, 0] - v[i, 0])) >= -1e-9
        assert np.array_equal(hs_inside, direct)


def test_sorted_by_normal_angle_is_permutation():
    rng = np.random.default_rng(2)
    poly = sample_polygon(rng, PROFILES["test"])
    hs = poly.to_halfspaces()
    srt = hs.sorted_by_normal_angle()
    assert np.allclose(np.sort(srt.offsets), np.sort(hs.offsets))
    ang = np.arctan2(srt.normals[:, 1], srt.normals[:, 0])
    assert np.all(np.diff(ang) >= -1e-12)
    assert np.allclose(srt.center, hs.center)


def test_aspect_ratio_metric():
    thin = np.asarray([[10, 60], [118, 60], [118, 68], [10, 68]], dtype=float)
    assert aspect_ratio(thin) > 10
    square = np.asarray(SQUARE, dtype=float)
    assert aspect_ratio(square) == pytest.approx(1.0, abs=0.02)


def test_sampler_covers_edge_counts():
    rng = np.random.default_rng(3)
    spec = PROFILES["train"]
    counts = set()
    for _ in range(200):
        poly = sample_polygon(rng, spec)
        if poly is not None:
            counts.add(poly.m)
    assert {4, 5, 6, 7, 8, 9, 10, 11, 12} <= counts
