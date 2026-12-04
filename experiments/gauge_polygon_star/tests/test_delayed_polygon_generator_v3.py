"""多边形确定性构造（v3 §5.2）：支撑距离 + 切入边 + 单调碰撞比二分。

这些测试对应方案 §7.2 与 §8.B：P_0 必须包含预测星（凸性 ⇒ 轮廓也在内），切入后
碰撞比必须落在 ``[0.15, 0.30]``，切入边数 1~3、切入深度 ``tau in [0, 1)``，
且 C(tau) 关于 tau 单调不减。
"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.delayed.config import ExperimentConfig, PolygonGeneratorConfig
from experiments.gauge_polygon_star.delayed.halfspace_ops import (
    HalfspaceSet,
    halfspace_gauge,
    halfspace_margin,
    halfspace_violation,
)
from experiments.gauge_polygon_star.delayed.polygon_generator import (
    FAIL_LABELS,
    _collision_ratio,
    _offsets,
    generate_polygons,
)
from experiments.gauge_polygon_star.delayed.star_features import extract_star_features


def _stars(n: int = 8, radius: float = 10.0, seed: int = 0, center=(64.0, 64.0)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = np.asarray(center, dtype=np.float64)
    out = []
    for _ in range(n):
        rot = rng.uniform(0, 2 * np.pi)
        inner = rng.uniform(0.32, 0.48)
        pts = []
        for i in range(10):
            ang = rot + np.pi / 2 + i * np.pi / 5
            r = radius * rng.uniform(0.92, 1.08) if i % 2 == 0 else radius * inner
            pts.append(c + r * np.array([np.cos(ang), np.sin(ang)]))
        out.append(np.stack(pts))
    return np.stack(out)


@pytest.fixture(scope="module")
def cfg() -> ExperimentConfig:
    return ExperimentConfig.load("delayed_polygon_gauge")


def _polygons(cfg, n=64, seed=0, **overrides):
    gen = cfg.delayed.polygon_generator
    for key, value in overrides.items():
        setattr(gen, key, value)
    stars = _stars(n, seed=seed)
    feats = extract_star_features(stars, cfg.delayed.star_features)
    return stars, feats, generate_polygons(stars, feats, np.random.default_rng(seed + 1), gen)


def test_config_defaults_follow_the_plan():
    gen = PolygonGeneratorConfig()
    assert gen.collision_target == pytest.approx(0.22)
    assert (gen.collision_ratio_min, gen.collision_ratio_max) == pytest.approx((0.15, 0.30))
    assert (gen.min_cut_edges, gen.max_cut_edges) == (1, 3)
    assert gen.slack_fraction == pytest.approx((0.05, 0.20))
    assert gen.bisection_iters >= 32


def test_polygon_is_well_formed(cfg):
    stars, _feats, polys = _polygons(cfg, n=48, seed=3)
    assert polys.valid.mean() > 0.95
    valid = np.flatnonzero(polys.valid)

    d = polys.hs.d[valid]
    mask = polys.hs.mask[valid]
    assert np.all(np.isfinite(d[mask]))
    d_min = cfg.delayed.polygon_generator.min_offset_rel * polys.radius[valid]
    assert np.all(d[mask] >= d_min[:, None].repeat(mask.shape[1], 1)[mask] - 1e-9)

    count = mask.sum(axis=1)
    assert np.all(count >= 3)
    assert np.all(polys.n_vertices[valid] >= 3)

    # 参考点必须严格在多边形内部：半空间是相对 c 的局部坐标，故 c 的 margin 就是 d_j > 0
    centers = polys.hs.center[valid][:, None, :].repeat(10, axis=1)
    margin = halfspace_margin(centers, polys.hs.subset(valid))
    assert np.all(margin[mask] > 0.0)

    # 顶点确实满足全部半空间（没有越过自身定义的 P）
    for k in valid[:8]:
        verts = np.asarray(polys.vertices[int(k)])
        assert verts.shape[0] >= 3
        worst = halfspace_violation(verts[None], polys.hs.subset([int(k)])).max()
        assert worst <= 1e-9, f"顶点越界 {worst}"


def test_cut_edges_stay_within_the_planned_range(cfg):
    _stars_, _feats, polys = _polygons(cfg, n=64, seed=5)
    valid = polys.valid
    assert set(np.unique(polys.num_cut_edges[valid])) <= {1, 2, 3}
    tau = polys.cut_depth_tau[valid]
    assert np.all(tau >= 0.0) and np.all(tau < 1.0)


def test_collision_ratio_hits_the_target_window(cfg):
    _stars_, _feats, polys = _polygons(cfg, n=96, seed=7)
    ratio = polys.collision_ratio[polys.valid]
    gen = cfg.delayed.polygon_generator
    summary = polys.summary()
    assert summary["collision_target_rate"] > 0.95
    assert ratio.min() >= gen.collision_ratio_min - 1e-9
    assert ratio.max() <= gen.collision_ratio_max + 1e-9
    assert abs(float(np.mean(ratio)) - gen.collision_target) < 0.02


def test_uncut_polygon_contains_the_star(cfg):
    """tau = 0 时 d_j = h_j，预测星必须落在 P 上或内部（§5.2.4 的 P_0）。"""
    stars, _feats, polys = _polygons(cfg, n=16, seed=11)
    d_free = polys.h_pred + polys.mu
    hs_free = HalfspaceSet(normals=polys.hs.normals, d=d_free, center=polys.hs.center,
                           mask=polys.hs.mask)
    gauge = halfspace_gauge(stars, hs_free)
    assert np.all(gauge <= 1.0 + 1e-6)


def test_cut_edges_let_the_prediction_leave_the_polygon(cfg):
    """v3 与 v2 的关键差别：切入后预测星**可以**越界（原始预测越界不是失败）。"""
    _stars_, _feats, polys = _polygons(cfg, n=64, seed=13)
    assert np.any(polys.pred_gauge_max[polys.valid] > 1.0)


def test_collision_ratio_is_monotone_in_tau(cfg):
    stars, _feats, polys = _polygons(cfg, n=6, seed=17)
    idx = np.flatnonzero(polys.valid)
    stars = stars[idx]
    normals = polys.hs.normals[idx]
    center = polys.hs.center[idx]
    mask = polys.hs.mask[idx]
    d_free = (polys.h_pred + polys.mu)[idx]
    h = polys.h_pred[idx]
    cut = mask.copy()

    ratios = []
    for tau in (0.0, 0.1, 0.25, 0.5, 0.75):
        d = _offsets(h, d_free, cut, np.full(len(idx), tau))
        ratios.append(_collision_ratio(stars, normals, center, d, mask))
    ratios = np.stack(ratios, axis=1)
    assert np.all(np.diff(ratios, axis=1) >= -1e-9), "C(tau) 必须单调不减"


def test_same_rng_gives_the_same_polygon(cfg):
    stars = _stars(4, seed=19)
    feats = extract_star_features(stars, cfg.delayed.star_features)
    a = generate_polygons(stars, feats, np.random.default_rng(23), cfg.delayed.polygon_generator)
    b = generate_polygons(stars, feats, np.random.default_rng(23), cfg.delayed.polygon_generator)
    assert np.array_equal(a.hs.d, b.hs.d)
    assert np.array_equal(a.hs.mask, b.hs.mask)
    assert np.array_equal(a.collision_ratio, b.collision_ratio)


def test_slack_moves_the_uncut_offsets(cfg):
    gen = PolygonGeneratorConfig(**{})
    stars = _stars(8, seed=29)
    feats = extract_star_features(stars, cfg.delayed.star_features)
    tight = generate_polygons(stars, feats, np.random.default_rng(31), gen)
    wide_gen = PolygonGeneratorConfig()
    wide_gen.slack_fraction = (0.5, 0.6)
    wide = generate_polygons(stars, feats, np.random.default_rng(31), wide_gen)
    free_tight = np.where(tight.hs.mask, tight.h_pred + tight.mu - tight.h_pred, 0.0)
    free_wide = np.where(wide.hs.mask, wide.mu, 0.0)
    assert np.all(free_wide[tight.hs.mask] > free_tight[tight.hs.mask])


def test_degenerate_star_is_rejected(cfg):
    points = np.zeros((2, 10, 2), dtype=np.float64)
    points[1] = np.stack([np.linspace(10.0, 60.0, 10), np.zeros(10)], axis=-1)  # collinear
    feats = extract_star_features(points, cfg.delayed.star_features)
    polys = generate_polygons(points, feats, np.random.default_rng(37), cfg.delayed.polygon_generator)
    assert not polys.valid.any()
    assert all(FAIL_LABELS[int(f)] != "ok" for f in polys.failure)
