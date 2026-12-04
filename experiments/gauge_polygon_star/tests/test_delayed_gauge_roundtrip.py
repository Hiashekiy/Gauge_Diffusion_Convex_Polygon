"""Gauge 正/逆映射：往返、单位 Gauge 像等于自身、无穷倍率恒等。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.delayed.gauge_map import (
    DENOM_EPS,
    forward_map,
    gauge,
    inverse_map,
    roundtrip_error,
    forward_map_torch,
    gauge_torch,
    inverse_map_torch,
)
from experiments.gauge_polygon_star.delayed.halfspace_ops import HalfspaceSet


def _square(center=(0.0, 0.0), half=1.0, n_faces=4):
    angles = np.arange(n_faces) * (2 * np.pi / n_faces)
    normals = np.stack([np.cos(angles), np.sin(angles)], axis=1)[None]
    d = np.full((1, n_faces), half)
    center_arr = np.asarray(center, dtype=np.float64)[None]
    mask = np.ones((1, n_faces), dtype=bool)
    return HalfspaceSet(normals=normals, d=d, center=center_arr, mask=mask)


def _rng_star(rng, n=7, radius=2.0):
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    r = rng.uniform(0.6 * radius, radius, n)
    return np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)[None]


def _circumscribed(pts: np.ndarray) -> HalfspaceSet:
    """以顶点方向为法向、支撑距离为偏移，构造外接（星形内所有点 g<=1）的多边形。"""
    center = pts.mean(axis=1, keepdims=True)
    u = pts - center
    normals = u / np.linalg.norm(u, axis=2, keepdims=True)
    proj = np.einsum("bki,bji->bjk", u, normals)
    d = proj.max(axis=2)
    mask = np.ones(d.shape, dtype=bool)
    return HalfspaceSet(normals=normals, d=d, center=center[:, 0, :], mask=mask)


def test_unit_gauge_square():
    hs = _square(half=1.0)
    pts = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    g = gauge(pts, hs)
    assert np.allclose(g, [[0.0, 1.0, 1.0, 1.0]])


def test_unit_gauge_image_halves_the_boundary_and_fixes_the_center():
    """``F_{P,1}(x) = c + (x-c)/(1+g)``：边界点（g=1）映到一半半径，只有中心是定点。"""
    hs = _square(half=1.0)
    pts = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]])
    out = forward_map(pts, hs, 1.0)
    g = gauge(pts, hs)
    assert np.allclose(out, pts / (1.0 + g[..., None]), atol=1e-12)
    assert np.allclose(out[0, 0], pts[0, 0], atol=1e-12)
    assert np.allclose(out[0, 1], pts[0, 1] / 2.0, atol=1e-12)
    assert np.allclose(gauge(out, hs), g / (1.0 + g), atol=1e-12)


def test_reference_point_is_fixed_by_unit_map():
    hs = _square(half=1.0)
    pts = np.array([[[0.3, 0.0], [-0.5, 0.2]]])
    g = gauge(pts, hs)
    assert np.allclose(forward_map(pts, hs, 1.0), pts / (1.0 + g[..., None]))
    assert np.allclose(g, [[0.3, 0.5]])


@pytest.mark.parametrize("lam", [1.5, 3.0, 21.0, 50.0])
def test_roundtrip_random_stars(lam):
    rng = np.random.default_rng(0)
    for _ in range(20):
        pts = _rng_star(rng)
        hs = _circumscribed(pts)
        z, ok = inverse_map(pts, hs, lam)
        assert ok.all()
        back = forward_map(z, hs, lam)
        assert np.allclose(back, pts, atol=1e-9)
        assert np.all(roundtrip_error(pts, hs, lam) < 1e-9)


def test_large_lambda_is_nearly_identity():
    hs = _square(half=1.0)
    pts = np.array([[[3.0, -2.0], [0.2, 0.4]]])
    z, ok = inverse_map(pts, hs, 1e6)
    assert ok.all()
    assert np.allclose(z, pts, atol=1e-5)


def test_infinite_lambda_returns_input():
    hs = _square(half=1.0)
    pts = np.array([[[3.0, -2.0]]])
    assert np.allclose(forward_map(pts, hs, np.inf), pts)


def test_inverse_reports_invalid_when_denominator_not_positive():
    hs = _square(half=1.0)
    pts = np.array([[[4.0, 0.0]]])  # g = 4 > lam = 3
    z, ok = inverse_map(pts, hs, 3.0)
    assert not ok.any()
    assert np.allclose(z, pts)  # 回填原值，而不是裁剪


def test_inverse_rejects_lambda_not_above_gauge():
    """方案 §8.3：``lam <= g`` 必须报错/标无效，禁止静默裁剪。"""
    hs = _square(half=1.0)
    pts = np.array([[[1.0, 0.0]]])
    _, ok = inverse_map(pts, hs, 1.0)
    assert not ok.any()


@pytest.mark.parametrize("lam", [0.0, -1.0, np.nan])
def test_invalid_lambda_raises(lam):
    hs = _square(half=1.0)
    pts = np.zeros((1, 2, 2))
    with pytest.raises(ValueError):
        forward_map(pts, hs, lam)


def test_torch_matches_numpy():
    rng = np.random.default_rng(3)
    pts = np.concatenate([_rng_star(rng) for _ in range(4)], axis=0)
    hs = _circumscribed(pts)
    lam = np.array([3.0, 5.0, 8.0, 21.0])
    z_np, ok_np = inverse_map(pts, hs, lam)
    z_t, ok_t = inverse_map_torch(
        torch.from_numpy(pts), torch.from_numpy(hs.normals), torch.from_numpy(hs.d),
        torch.from_numpy(hs.mask), torch.from_numpy(hs.center),
        torch.from_numpy(lam),
    )
    assert ok_np.all() and ok_t.all()
    assert np.allclose(z_np, z_t.numpy(), atol=1e-9)
    assert np.allclose(gauge(pts, hs), gauge_torch(
        torch.from_numpy(pts), torch.from_numpy(hs.normals), torch.from_numpy(hs.d),
        torch.from_numpy(hs.mask), torch.from_numpy(hs.center)).numpy())
    assert np.allclose(
        forward_map(z_np, hs, lam),
        forward_map_torch(z_t, torch.from_numpy(hs.normals), torch.from_numpy(hs.d),
                          torch.from_numpy(hs.mask), torch.from_numpy(hs.center),
                          torch.from_numpy(lam)).numpy(),
        atol=1e-9,
    )
    assert DENOM_EPS > 0
