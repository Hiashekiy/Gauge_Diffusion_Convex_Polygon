"""Decoder 安全性：``X_out = F_{P,1}(z_1)`` 永远严格在 P 内（方案 §5、§11）。"""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.delayed.config import (
    ExperimentConfig,
    PolygonGeneratorConfig,
)
from experiments.gauge_polygon_star.delayed.gauge_map import (
    forward_map,
    gauge,
    inverse_map,
    max_violation,
)
from experiments.gauge_polygon_star.delayed.halfspace_ops import HalfspaceSet
from experiments.gauge_polygon_star.delayed.polygon_generator import generate_polygons
from experiments.gauge_polygon_star.delayed.star_features import extract_star_features


def _pentagram(radius: float = 10.0, center=(64.0, 64.0), rotation: float = 0.0) -> np.ndarray:
    c = np.asarray(center, dtype=np.float64)
    pts = []
    for i in range(10):
        ang = rotation + np.pi / 2 + i * np.pi / 5
        r = radius if i % 2 == 0 else radius * 0.382
        pts.append(c + r * np.array([np.cos(ang), np.sin(ang)]))
    return np.stack(pts)[None]


def _star_polygon(star: np.ndarray) -> HalfspaceSet:
    cfg = ExperimentConfig.load("delayed_polygon_gauge")
    feats = extract_star_features(star, cfg.delayed.star_features)
    polys = generate_polygons(star, feats, np.random.default_rng(0), PolygonGeneratorConfig())
    assert polys.valid.all()
    return polys.hs


@pytest.fixture
def hs():
    return _star_polygon(_pentagram())


def test_decoded_output_inside_polygon(hs):
    rng = np.random.default_rng(0)
    raw = hs.center[:, None, :] + rng.normal(scale=25.0, size=(1, 10, 2))
    z, ok = inverse_map(raw, hs, 21.0)
    assert ok.all()
    out = forward_map(z, hs, 1.0)
    assert np.all(gauge(out, hs) < 1.0)
    assert np.all(max_violation(out, hs) <= 0.0)


def test_analytic_relation_of_a_single_decode(hs):
    """单次解码 ``F_{P,1}`` 把 Gauge 变成 ``g/(1+g)``（方案 §5）。"""
    rng = np.random.default_rng(1)
    raw = hs.center[:, None, :] + rng.normal(scale=8.0, size=(1, 10, 2))
    g_raw = gauge(raw, hs)
    out = forward_map(raw, hs, 1.0)
    assert np.allclose(gauge(out, hs), g_raw / (1.0 + g_raw), atol=1e-12)
    assert np.all(gauge(out, hs) < 1.0)


def test_analytic_relation_of_the_full_pipeline(hs):
    """切换 + 解码的复合：``g_out = g_raw / (1 + g_raw (1 - 1/lam_m))``。"""
    rng = np.random.default_rng(2)
    raw = hs.center[:, None, :] + rng.normal(scale=8.0, size=(1, 10, 2))
    g_raw = gauge(raw, hs)
    lam = 21.0
    z, ok = inverse_map(raw, hs, lam)
    out = forward_map(z, hs, 1.0)
    expected = g_raw / (1.0 + g_raw * (1.0 - 1.0 / lam))
    assert np.allclose(gauge(out, hs)[ok], expected[ok], atol=1e-9)


def test_decodable_region_is_the_whole_interior(hs):
    """定义域 ``g < lam``；内部点（g<1）在 λ≥2 时总能解码，且位移按 ``1/(1+g)`` 收缩。"""
    c = hs.center
    ang = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    pts = (c[0] + 0.5 * np.stack([np.cos(ang), np.sin(ang)], axis=1))[None]
    g = gauge(pts, hs)
    out = forward_map(pts, hs, 1.0)
    assert np.allclose(np.linalg.norm(out - c, axis=2), np.linalg.norm(pts - c, axis=2) / (1 + g))
    z, ok = inverse_map(out, hs, 21.0)
    assert ok.all()
    assert np.allclose(forward_map(z, hs, 21.0), out, atol=1e-12)


def test_far_predictions_are_pulled_in_but_keep_their_direction(hs):
    """超远预测被拉回边界（严格在内），方向不翻转。"""
    c = hs.center
    raw = np.stack([c[0] + np.array([80.0, 0.0]), c[0] + np.array([0.0, -60.0])])[None]
    g_raw = float(gauge(raw, hs).max())
    z, ok = inverse_map(raw, hs, g_raw + 1.0)
    assert ok.all()
    out = forward_map(z, hs, 1.0)
    for i in range(2):
        assert float(gauge(out[:, i:i + 1], hs)[0, 0]) < 1.0
        assert float(np.dot(raw[0, i] - c[0], out[0, i] - c[0])) > 0.0


def test_dense_polyline_and_curve_samples_stay_inside(hs):
    c = hs.center
    ang = np.linspace(0, 2 * np.pi, 257, endpoint=False)
    r = 8.0 + 3.0 * np.sin(5 * ang)
    pts = (c[0] + r[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=1))[None]
    g_raw = float(gauge(pts, hs).max())
    z, ok = inverse_map(pts, hs, 21.0 * g_raw + 1.0)
    out = forward_map(z, hs, 1.0)
    assert ok.all() and np.all(gauge(out, hs) < 1.0)


def test_decoded_gauge_is_strictly_below_one_even_at_lam_close_to_gauge(hs):
    """``lam_m = g + 1`` 的边界情况解码仍严格 <1。"""
    c = hs.center
    raw = np.stack([c[0] + np.array([12.0, 3.0])])[None]
    g = float(gauge(raw, hs).max())
    z, ok = inverse_map(raw, hs, g + 1e-3)
    assert ok.all()
    out = forward_map(z, hs, 1.0)
    assert float(gauge(out, hs).max()) < 1.0
    # g 接近边界时解码位移最大，但仍有限
    assert np.all(np.isfinite(out))


def _dense_polyline(vertices: np.ndarray, per_edge: int = 40) -> np.ndarray:
    """把闭合折线按每条边 ``per_edge`` 个点插值出来（含端点，不含重复终点）。"""
    closed = np.concatenate([vertices, vertices[:, :1]], axis=1)
    t = np.linspace(0.0, 1.0, per_edge, endpoint=False)
    a = closed[:, :-1, None, :]
    b = closed[:, 1:, None, :]
    return (a + (b - a) * t[None, None, :, None]).reshape(vertices.shape[0], -1, 2)


_INPUT_SCALES = {
    "center": None,
    "interior": 2.0,
    "near_boundary": 6.0,
    "outside": 20.0,
    "far_away": 200.0,
}


@pytest.mark.parametrize("position", list(_INPUT_SCALES))
def test_every_input_position_decodes_strictly_inside(hs, position):
    """方案 §7.1：内部 / 边界附近 / 外部 / 远离 / 等于 c 五种输入。"""
    c = hs.center
    scale = _INPUT_SCALES[position]
    if scale is None:
        raw = np.broadcast_to(c[:, None, :], (1, 10, 2)).copy()
    else:
        raw = c[:, None, :] + np.random.default_rng(7).normal(scale=scale, size=(1, 10, 2))
    g_raw = gauge(raw, hs)
    out = forward_map(raw, hs, 1.0)
    assert np.all(gauge(out, hs) < 1.0)
    assert np.all(max_violation(out, hs) <= 0.0)
    assert np.allclose(gauge(out, hs), g_raw / (1.0 + g_raw), atol=1e-9)
    if scale is None:
        assert np.allclose(out, raw)


@pytest.mark.parametrize(
    "rotation,center,m_edges",
    [
        (0.0, (64.0, 64.0), 5),
        (0.7, (62.0, 67.0), 6),
        (2.1, (67.0, 62.0), 10),
    ],
)
def test_decoded_contour_segments_stay_inside(rotation, center, m_edges):
    """方案 §7.2：不同边数 / 方向 / 参考点下，解码轮廓的每条相邻线段都在 P 内。"""
    star = _pentagram(rotation=rotation, center=center)
    feats = extract_star_features(star, ExperimentConfig.load("delayed_polygon_gauge").delayed.star_features)
    polygons = generate_polygons(
        star,
        feats,
        np.random.default_rng(11),
        PolygonGeneratorConfig(min_edges=m_edges, max_edges=m_edges),
    )
    assert polygons.valid.all()
    assert int(polygons.hs.normals.shape[1]) == m_edges
    raw = polygons.hs.center[:, None, :] + np.random.default_rng(5).normal(scale=14.0, size=(1, 10, 2))
    out = forward_map(raw, polygons.hs, 1.0)
    assert np.all(max_violation(out, polygons.hs) <= 0.0)
    assert np.all(gauge(out, polygons.hs) < 1.0)
    assert np.all(max_violation(_dense_polyline(out), polygons.hs) <= 1e-9)
