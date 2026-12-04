"""Random convex polygon generator tests (plan sections 3.2 - 3.5, 11.2)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from experiments.gauge_polygon_star.delayed.config import (
    GaugeScheduleConfig,
    PolygonGeneratorConfig,
)
from experiments.gauge_polygon_star.delayed.gauge_schedule import lambda_initial
from experiments.gauge_polygon_star.delayed.halfspace_ops import (
    gauge_map_lambda,
    halfspace_gauge,
    halfspace_margin,
    segment_inside_length,
)
from experiments.gauge_polygon_star.delayed.polygon_generator import (
    FAIL_LABELS,
    generate_polygons,
)
from experiments.gauge_polygon_star.delayed.star_features import (
    extract_star_features,
    star_vertices_from_features,
)

CFG = PolygonGeneratorConfig()
SCHED = GaugeScheduleConfig()


def stars(n: int = 96, seed: int = 7, jitter: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    center = rng.uniform(45.0, 83.0, size=(n, 2))
    scale = rng.uniform(9.0, 24.0, n)
    v = star_vertices_from_features(center, theta, scale)
    if jitter:
        v = v + rng.normal(scale=jitter, size=v.shape) * scale[:, None, None]
    return v


@pytest.fixture(scope="module")
def batch():
    v = stars(96)
    feats = extract_star_features(v)
    return v, feats, generate_polygons(v, feats, np.random.default_rng(11), CFG, SCHED)


def test_generator_produces_valid_polygons(batch):
    _, _, pb = batch
    ok = pb.valid
    assert ok.mean() > 0.9, pb.failure_histogram()

    hs = pb.hs.subset(np.nonzero(ok)[0])
    # 1. unit normals
    assert np.abs(np.linalg.norm(hs.normals, axis=2)[hs.mask] - 1.0).max() < 1e-12
    # 3. all d_j strictly positive
    assert hs.d[hs.mask].min() > CFG.min_edge_offset_px
    # 6./7. redundancy removed, <= 10 effective edges
    assert pb.edge_count[ok].max() <= CFG.max_edges
    assert np.all(pb.edge_count[ok] == pb.n_vertices[ok])
    # 8. convex vertex order: the polygon vertices are in angular order around c
    idx = np.nonzero(ok)[0]
    for k in range(min(24, len(idx))):
        rel = pb.vertices[idx[k]] - hs.center[k]
        ang = np.arctan2(rel[:, 1], rel[:, 0])
        step = np.mod(np.diff(ang), 2 * np.pi)
        assert np.all(step > 0) and step.sum() < 2 * np.pi + 1e-6
    # area floor
    assert pb.area[ok].min() > CFG.min_area_px2


def test_face_count_within_config(batch):
    _, _, pb = batch
    ok = pb.valid
    assert pb.n_faces is not None
    assert pb.n_faces[ok].min() >= CFG.min_edges
    assert pb.n_faces[ok].max() <= CFG.max_edges


def test_reference_point_is_strictly_inside(batch):
    v, _, pb = batch
    ok = pb.valid
    hs = pb.hs.subset(np.nonzero(ok)[0])
    for i in range(hs.batch):
        single = hs.subset(np.array([i]))
        margin = halfspace_margin(single.center[0][None], single)[0]
        assert margin > 0.0
        # and inside the convex hull of the predicted vertices with a margin
        from scipy.spatial import ConvexHull

        hull = ConvexHull(v[np.nonzero(ok)[0][i]])
        eq = hull.equations
        assert (-(eq[:, :2] @ single.center[0] + eq[:, 2])).min() >= CFG.center_margin_fraction * 0.5


def test_collision_ratio_in_window_and_real_intersection(batch):
    v, feats, pb = batch
    ok = pb.valid
    C = pb.collision_ratio[ok]
    assert C.min() >= CFG.collision_ratio_min - 1e-9
    assert C.max() <= CFG.collision_ratio_max + 1e-9
    # the polygon really cuts into the star: some contour vertex is outside P
    assert np.all(pb.max_gauge[ok] > 1.0)
    # and it is not merely a circumscribing polygon
    assert np.all(C > 0.0)


def test_collision_ratio_matches_exact_clipping(batch):
    v, _, pb = batch
    ok = np.nonzero(pb.valid)[0][:32]
    hs = pb.hs.subset(ok)
    inside, total = segment_inside_length(v[ok], np.roll(v[ok], -1, axis=1), hs)
    C = 1.0 - inside.sum(axis=1) / total.sum(axis=1)
    assert np.allclose(C, pb.collision_ratio[ok], atol=1e-12)
    # vertex-only reasoning would be wrong: at least one sample has all vertices
    # inside or all outside while C is strictly interior
    assert np.any((C > 0.05) & (C < 0.95))


def test_initial_multiplier_rule(batch):
    _, _, pb = batch
    ok = pb.valid
    assert np.allclose(pb.lambda_initial[ok], SCHED.lambda_multiplier * pb.max_gauge[ok])
    assert np.all(pb.max_gauge[ok] > 1.0)
    assert np.all(np.isfinite(pb.lambda_initial[ok]))
    assert np.allclose(lambda_initial(pb.max_gauge[ok], SCHED), pb.lambda_initial[ok])


def test_displacement_bound_at_lambda_m(batch):
    v, _, pb = batch
    ok = np.nonzero(pb.valid)[0]
    hs = pb.hs.subset(ok)
    lam = pb.lambda_initial[ok]
    mapped = gauge_map_lambda(v[ok], hs, lam)
    num = np.linalg.norm(mapped - v[ok], axis=2)
    den = np.linalg.norm(v[ok] - hs.center[:, None, :], axis=2)
    rel = num / np.maximum(den, 1e-12)
    assert rel.max() <= SCHED.initial_relative_displacement + 1e-9


def test_deterministic_for_a_fixed_seed():
    v = stars(24, seed=5)
    feats = extract_star_features(v)
    a = generate_polygons(v, feats, np.random.default_rng(123), CFG, SCHED)
    b = generate_polygons(v, feats, np.random.default_rng(123), CFG, SCHED)
    assert np.array_equal(a.valid, b.valid)
    assert np.array_equal(a.hs.normals, b.hs.normals)
    assert np.array_equal(a.hs.d, b.hs.d)
    assert np.allclose(a.collision_ratio, b.collision_ratio, equal_nan=True)
    c = generate_polygons(v, feats, np.random.default_rng(124), CFG, SCHED)
    assert not np.array_equal(a.hs.normals, c.hs.normals)


def test_redundancy_removal_preserves_collision_and_gauge(batch):
    v, _, pb = batch
    i = int(np.nonzero(pb.valid)[0][0])
    hs = pb.hs.subset(np.array([i]))
    keep = hs.mask[0]
    extra = np.array([0.30, 0.95])
    extra = extra / np.linalg.norm(extra)
    d_extra = float(np.max((v[i] - hs.center[0]) @ extra)) + 5.0  # loosely redundant
    normals = np.concatenate([hs.normals[0][keep], extra[None]], axis=0)[None]
    d = np.concatenate([hs.d[0][keep], [d_extra]])[None]
    mask = np.ones_like(d, dtype=bool)
    from experiments.gauge_polygon_star.delayed.halfspace_ops import HalfspaceSet

    loose = HalfspaceSet(normals=normals, d=d, center=hs.center, mask=mask)
    star = v[i][None]
    g_tight = np.max(halfspace_gauge(star, hs))
    g_loose = np.max(halfspace_gauge(star, loose))
    assert g_loose == pytest.approx(g_tight, abs=1e-12)
    in_tight, tot = segment_inside_length(star, np.roll(star, -1, axis=1), hs)
    in_loose, _ = segment_inside_length(star, np.roll(star, -1, axis=1), loose)
    assert np.allclose(in_tight, in_loose, atol=1e-12)


def test_degenerate_star_is_reported_not_raised():
    collapsed = np.zeros((2, 10, 2))
    feats = extract_star_features(collapsed)
    pb = generate_polygons(collapsed, feats, np.random.default_rng(0), CFG, SCHED)
    assert not pb.valid.any()
    assert set(FAIL_LABELS[int(f)] for f in pb.failure) == {"degenerate_star"}
    assert pb.failure_rate == 1.0


def test_offsets_follow_the_support_rule(batch):
    """Section 3.2: d_j = h_j - delta_j on cut faces, h_j + mu_j elsewhere.

    ``h_j = max_i a_j^T (p_i - c)`` over the predicted contour vertices.  A cut face
    must therefore sit strictly inside the star's support, a non-cut face strictly
    outside it, and the star outline may only leave P through cut faces.
    """
    v, _, pb = batch
    ok = np.nonzero(pb.valid)[0]
    for k in ok[:48]:
        mask = pb.hs.mask[k]
        rel = v[k] - pb.hs.center[k]
        h = (rel @ pb.hs.normals[k].T).max(axis=0)  # (M)
        d = pb.hs.d[k]
        cut = pb.cut_mask[k] & mask
        assert np.all(d[cut] < h[cut] - 1e-9), (d[cut] - h[cut]).max()
        assert np.all(d[mask & ~cut] > h[mask & ~cut] + 1e-9), (d[mask & ~cut] - h[mask & ~cut]).min()
        # the star is inside every non-cut face -> only cut faces can be violated
        viol = (rel @ pb.hs.normals[k].T) - d[None, :]
        violated = (viol > 1e-9) & mask[None, :]
        assert np.all(~violated[:, mask & ~cut])


def test_no_real_obstacle_inputs():
    params = set(inspect.signature(generate_polygons).parameters)
    assert params == {"star_vertices", "features", "rng", "cfg", "schedule_cfg"}
    with pytest.raises(ValueError):
        PolygonGeneratorConfig.from_dict({"use_real_obstacles": True})
    with pytest.raises(ValueError):
        PolygonGeneratorConfig.from_dict({"source": "obstacle_map"})


def test_no_canvas_escape_is_not_a_validity_condition(batch):
    """Plan 3.3 lists 8 conditions; canvas containment is *not* one of them."""
    _, _, pb = batch
    assert CFG.min_area_px2 > 0 and CFG.min_edge_offset_px > 0
    assert pb.inradius[pb.valid].min() > 0
