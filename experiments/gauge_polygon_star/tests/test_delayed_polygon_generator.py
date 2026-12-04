"""Support-distance polygon construction (plan §5.2 and §7 tests).

The generator must construct a polygon for *every* usable trigger prediction, with
bounded normals, strictly positive offsets, a reference point strictly inside, an
initial containing polygon, a monotone collision ratio and a bisection result inside
``[0.15, 0.30]``.
"""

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
    HalfspaceSet,
    halfspace_margin,
    halfspace_violation,
    segment_inside_length,
)
from experiments.gauge_polygon_star.delayed.polygon_generator import (
    FAIL_LABELS,
    NUMERIC_FAILURE_LABELS,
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
    centre = rng.uniform(45.0, 83.0, size=(n, 2))
    scale = rng.uniform(9.0, 24.0, n)
    v = star_vertices_from_features(centre, theta, scale)
    if jitter:
        v = v + rng.normal(scale=jitter, size=v.shape) * scale[:, None, None]
    return v


@pytest.fixture(scope="module")
def batch():
    v = stars(96)
    feats = extract_star_features(v)
    return v, feats, generate_polygons(v, feats, np.random.default_rng(11), CFG, SCHED)


def support_offsets(pb, v, k: int, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``h_j`` and the ``d_j(tau)`` of plan §5.2.4-§5.2.5 for one sample."""
    mask = pb.hs.mask[k]
    rel = v[k] - pb.hs.center[k]
    h = (rel @ pb.hs.normals[k].T).max(axis=0)
    cut = pb.cut_mask[k] & mask
    d = np.where(cut, (1.0 - tau) * h, pb.hs.d[k])
    return h, d, cut


def collision_of(pb, v, k: int, d: np.ndarray) -> float:
    hs = HalfspaceSet.single(pb.hs.normals[k], d, pb.hs.center[k], pb.hs.mask[k])
    inside, total = segment_inside_length(v[k][None], np.roll(v[k], -1, axis=0)[None], hs)
    return float(1.0 - inside.sum() / total.sum())


# ------------------------------------------------------------------ success
def test_every_valid_trigger_gets_a_polygon(batch):
    _, feats, pb = batch
    assert pb.trigger_valid.sum() == feats.valid.sum()
    assert pb.valid.all(), pb.failure_histogram()


def test_no_random_give_up_label_exists():
    assert "max_attempts_exceeded" not in FAIL_LABELS
    assert set(FAIL_LABELS) - {"ok", "invalid_trigger_star"} == set(NUMERIC_FAILURE_LABELS)


def test_failure_histogram_is_reported_on_degenerate_input():
    collapsed = np.zeros((2, 10, 2))
    feats = extract_star_features(collapsed)
    pb = generate_polygons(collapsed, feats, np.random.default_rng(0), CFG, SCHED)
    assert not pb.valid.any()
    assert set(FAIL_LABELS[int(f)] for f in pb.failure) == {"invalid_trigger_star"}
    assert pb.summary()["trigger_star_valid_rate"] == 0.0
    summary = pb.summary()
    assert summary["excluded_from_polygon_denominator"] == 2


# ------------------------------------------------------------ §5.2.2 / §7
def test_normals_are_unit_and_bounded(batch):
    _, _, pb = batch
    hs = pb.hs.subset(np.nonzero(pb.valid)[0])
    assert np.abs(np.linalg.norm(hs.normals, axis=2)[hs.mask] - 1.0).max() < 1e-12
    for i in range(hs.batch):
        keep = hs.mask[i]
        ang = np.arctan2(hs.normals[i][keep][:, 1], hs.normals[i][keep][:, 0])
        ang = np.sort(np.mod(ang, 2.0 * np.pi))
        gaps = np.diff(np.concatenate([ang, ang[:1] + 2.0 * np.pi]))
        assert gaps.max() < np.pi, gaps
        assert (gaps > 0).all()


def test_face_count_within_config(batch):
    _, _, pb = batch
    assert pb.n_faces is not None
    assert pb.n_faces[pb.valid].min() >= CFG.min_edges
    assert pb.n_faces[pb.valid].max() <= CFG.max_edges
    assert pb.hs.mask.sum(axis=1)[pb.valid].max() <= CFG.max_edges


# ------------------------------------------------------------ §5.2.3 / §7
def test_reference_point_is_strictly_inside(batch):
    v, _, pb = batch
    for k in np.nonzero(pb.valid)[0][:48]:
        single = pb.hs.subset(np.array([k]))
        assert float(halfspace_margin(single.center, single)[0]) > 0.0
        # and inside the convex hull of the predicted vertices
        rel = v[k] - single.center[0]
        h = (rel @ single.normals[0].T).max(axis=0)[single.mask[0]]
        assert np.all(h > 0.0)
    assert np.all(pb.center_offset_ratio[pb.valid] <= CFG.center_offset_fraction + 1e-12)


# ------------------------------------------------------ §5.2.4 / §5.2.5 / §7
def test_initial_polygon_contains_the_whole_contour(batch):
    """``tau = 0``: every vertex -- hence every contour segment -- is inside ``P_0``."""
    v, _, pb = batch
    for k in np.nonzero(pb.valid)[0][:48]:
        h, d0, _ = support_offsets(pb, v, k, 0.0)
        hs0 = HalfspaceSet.single(pb.hs.normals[k], d0, pb.hs.center[k], pb.hs.mask[k])
        assert np.max(halfspace_violation(v[k][None], hs0)) < 1e-9
        assert collision_of(pb, v, k, d0) == pytest.approx(0.0, abs=1e-9)


def test_all_offsets_are_strictly_positive(batch):
    v, _, pb = batch
    for k in np.nonzero(pb.valid)[0][:48]:
        d = pb.hs.d[k][pb.hs.mask[k]]
        assert d.min() > 0.0
        h, d_tau, cut = support_offsets(pb, v, k, pb.cut_depth_tau[k])
        assert d_tau[pb.hs.mask[k]].min() > 0.0
        assert np.all(d_tau[cut] < h[cut])  # cut faces really cut into the star
        assert np.all(d_tau[pb.hs.mask[k] & ~cut] > h[pb.hs.mask[k] & ~cut])


def test_cut_depth_and_face_count_within_config(batch):
    _, _, pb = batch
    ok = pb.valid
    tau = pb.cut_depth_tau[ok]
    assert np.all((tau > 0.0) & (tau < 1.0))
    n_cut = pb.cut_mask[ok].sum(axis=1)
    assert n_cut.min() >= CFG.min_cut_edges and n_cut.max() <= CFG.max_edges


# --------------------------------------------------------- §5.2.6 / §5.2.7 / §7
def test_collision_ratio_matches_exact_clipping(batch):
    v, _, pb = batch
    ok = np.nonzero(pb.valid)[0][:32]
    hs = pb.hs.subset(ok)
    inside, total = segment_inside_length(v[ok], np.roll(v[ok], -1, axis=1), hs)
    C = 1.0 - inside.sum(axis=1) / total.sum(axis=1)
    assert np.allclose(C, pb.collision_ratio[ok], atol=1e-12)


def test_collision_ratio_in_the_target_window(batch):
    _, _, pb = batch
    C = pb.collision_ratio[pb.valid]
    assert C.min() >= CFG.collision_ratio_min - 1e-9
    assert C.max() <= CFG.collision_ratio_max + 1e-9
    assert np.allclose(C, CFG.collision_target, atol=1e-6)
    assert pb.summary()["collision_target_rate"] == 1.0


def test_collision_ratio_is_monotone_non_decreasing_in_tau(batch):
    v, _, pb = batch
    taus = np.linspace(0.0, 1.0, 21)
    for k in np.nonzero(pb.valid)[0][:24]:
        cs = [collision_of(pb, v, k, support_offsets(pb, v, k, t)[1]) for t in taus]
        assert np.all(np.diff(cs) >= -1e-9), np.diff(cs)


# ---------------------------------------------------------- §5.2.8 / §7
def test_polygon_vertices_are_inside_every_halfspace(batch):
    v, _, pb = batch
    for k in np.nonzero(pb.valid)[0][:48]:
        verts = pb.vertices[k]
        assert verts.shape[0] == pb.edge_count[k]
        assert verts.shape[0] >= 3
        single = pb.hs.subset(np.array([k]))
        assert np.max(halfspace_violation(verts[None], single)) < 1e-9 * max(pb.scale[k], 1.0)
        ang = np.arctan2(*(verts - single.center[0]).T[::-1])
        step = np.mod(np.diff(np.concatenate([ang, ang[:1]])), 2.0 * np.pi)
        assert (step > 0).all() and abs(step.sum() - 2.0 * np.pi) < 1e-6


def test_area_floor_is_scale_normalised(batch):
    _, _, pb = batch
    ok = pb.valid
    assert pb.area[ok].min() > CFG.area_rel_floor * pb.scale[ok].min() ** 2
    assert np.allclose(pb.area[ok] / pb.scale[ok] ** 2, pb.area_ratio[ok])


def test_gauge_values_are_reported(batch):
    _, _, pb = batch
    ok = pb.valid
    assert np.all(pb.max_gauge[ok] > 1.0)  # the polygon really cuts the star
    assert np.allclose(pb.lambda_initial[ok], SCHED.lambda_multiplier * pb.max_gauge[ok])
    assert np.allclose(lambda_initial(pb.max_gauge[ok], SCHED), pb.lambda_initial[ok])


# --------------------------------------------------------------- determinism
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


def test_diversity_of_the_construction():
    """Edge count, orientation, scale and reference offset must all vary (§5.2.9)."""
    v = stars(240, seed=9)
    feats = extract_star_features(v)
    pb = generate_polygons(v, feats, np.random.default_rng(2), CFG, SCHED)
    ok = pb.valid
    assert len(np.unique(pb.n_faces[ok])) >= 4
    assert len(np.unique(pb.cut_mask[ok].sum(axis=1))) >= 3
    assert pb.center_offset_ratio[ok].max() > 0.01
    theta = np.arctan2(pb.hs.normals[ok][..., 1], pb.hs.normals[ok][..., 0])[pb.hs.mask[ok]]
    assert np.ptp(theta) > np.pi  # the normals cover the full circle
    assert pb.scale[ok].min() != pb.scale[ok].max()


# ------------------------------------------------------------------- guards
def test_no_real_obstacle_inputs():
    params = set(inspect.signature(generate_polygons).parameters)
    assert params == {"star_vertices", "features", "rng", "cfg", "schedule_cfg"}
    with pytest.raises(ValueError):
        PolygonGeneratorConfig.from_dict({"use_real_obstacles": True})
    with pytest.raises(ValueError):
        PolygonGeneratorConfig.from_dict({"source": "obstacle_map"})
    with pytest.raises(ValueError):
        PolygonGeneratorConfig.from_dict({"collision_target": 0.9})


def test_legacy_config_keys_are_readable():
    """Pre-§5.2 configs/checkpoints must still load (their keys are retired)."""
    cfg = PolygonGeneratorConfig.from_dict(
        {
            "max_attempts": 40,
            "delta_adapt": [0.65, 1.60],
            "min_area_px2": 150.0,
            "cut_depth_fraction": [0.08, 0.45],
            "active_edge_tol_px": 1e-6,
            "collision_target": 0.22,
        }
    )
    assert cfg.collision_target == 0.22


def test_padded_faces_are_not_constraints(batch):
    """Plan §7.4: padding must never take part in the Gauge maximum."""
    v, _, pb = batch
    for k in np.nonzero(pb.valid)[0][:24]:
        mask = pb.hs.mask[k]
        normals = pb.hs.normals[k].copy()
        d = pb.hs.d[k].copy()
        # poison every padded column with a constraint that would exclude everything
        normals[~mask] = [0.0, 1.0]
        d[~mask] = -1e6
        full = HalfspaceSet.single(normals, d, pb.hs.center[k], mask)
        tight = HalfspaceSet.single(normals[mask], d[mask], pb.hs.center[k])
        assert np.allclose(halfspace_violation(v[k][None], full),
                           halfspace_violation(v[k][None], tight), atol=1e-12)
        inside_full, total_full = segment_inside_length(
            v[k][None], np.roll(v[k], -1, axis=0)[None], full
        )
        inside_tight, total_tight = segment_inside_length(
            v[k][None], np.roll(v[k], -1, axis=0)[None], tight
        )
        assert np.allclose(inside_full, inside_tight, atol=1e-12)
        assert np.allclose(total_full, total_tight, atol=1e-12)
