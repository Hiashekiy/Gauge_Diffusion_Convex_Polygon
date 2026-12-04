"""Gauge 正逆映射（v3 方案 §3.1–§3.2，唯一实现）。

定义沿用仓库既有 Gauge（``experiments/gauge_polygon_star/geometry/gauge.py``）::

    g_P(v)      = max_j a_j^T v / d_j ,   d_j = b_j - a_j^T c
    F_{P,lam}(z) = c + (z - c) / (1 + g_P(z - c) / lam)
    F^{-1}_{P,lam}(x) = c + (x - c) / (1 - g_P(x - c) / lam)

三条硬约束（方案 §3.2 的 forbiddens）：

* ``lam = 1`` 是 Decoder，输出**严格**在 ``int(P)``（``g_out = g_raw/(1+g_raw) < 1``）。
* ``lam -> inf`` 只作为极限引用，**不**用有限大数冒充（``lam=inf`` 直接返回输入）。
* 逆映射的分母 ``1 - g/lam`` 必须为正；任何非有限 / 非正 / ``lam <= g`` 的情况都必须
  显式标记为无效，禁止静默裁剪到边界。

numpy 与 torch 各有一套完全等价的实现：numpy 给生成器 / 采样器 / 离线标定用，torch 给
训练期构造 ``z_0^G`` 与逆映射用。
"""

from __future__ import annotations

import numpy as np
import torch

from .halfspace_ops import (
    HalfspaceSet,
    _face_values,
    _points_as_batch,
    halfspace_gauge,
    halfspace_violation,
)

#: 逆映射分母的最小可接受值（低于它视为“点落在 λ 缩放后的定义域外”）
DENOM_EPS: float = 1e-12

__all__ = [
    "DENOM_EPS",
    "gauge",
    "gauge_torch",
    "forward_map",
    "forward_map_torch",
    "inverse_map",
    "inverse_map_torch",
    "roundtrip_error",
    "roundtrip_error_torch",
    "vertex_containment",
]


# ------------------------------------------------------------------ numpy
def gauge(points: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    """``g_P(v)``；``points`` 为绝对坐标 (K,2) 或 (B,K,2)。"""
    return halfspace_gauge(points, hs)


def forward_map(points: np.ndarray, hs: HalfspaceSet, lam: np.ndarray | float) -> np.ndarray:
    """``F_{P,lam}``；``lam=inf``（标量）等价于恒等映射。"""
    lam_arr = np.asarray(lam, dtype=np.float64)
    if lam_arr.ndim == 0 and np.isinf(lam_arr):
        return np.array(points, dtype=np.float64, copy=True)
    p, single = _points_as_batch(points, hs)
    v = p - hs.center[:, None, :]
    g = _face_values(v, hs).max(axis=2)
    lam_b = np.broadcast_to(lam_arr.reshape(-1), (hs.batch,))
    if np.any(~np.isfinite(lam_b)) or np.any(lam_b <= 0.0):
        raise ValueError(f"lambda must be finite and positive, got {lam_b}")
    out = hs.center[:, None, :] + v / (1.0 + g / lam_b[:, None])[:, :, None]
    return out[0] if single else out


def inverse_map(
    points: np.ndarray,
    hs: HalfspaceSet,
    lam: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """``F^{-1}_{P,lam}``，返回 ``(z, ok)``；``ok=False`` 的行不保证正确性。"""
    p, single = _points_as_batch(points, hs)
    u = p - hs.center[:, None, :]
    g = _face_values(u, hs).max(axis=2)
    lam_b = np.broadcast_to(np.asarray(lam, dtype=np.float64).reshape(-1), (hs.batch,))
    denom = 1.0 - g / lam_b[:, None]
    ok = np.isfinite(denom) & (denom > DENOM_EPS) & np.isfinite(g)
    safe = np.where(ok, denom, 1.0)
    z = hs.center[:, None, :] + u / safe[:, :, None]
    z = np.where(ok[:, :, None], z, p)
    ok_b = ok.all(axis=1)
    if single:
        return z[0], np.asarray([ok_b[0]])
    return z, ok_b


def roundtrip_error(points: np.ndarray, hs: HalfspaceSet, lam: np.ndarray | float) -> np.ndarray:
    """``max_i |F(F^{-1}(x_i)) - x_i|``，每个样本一个标量（无效样本返回 ``inf``）。"""
    z, ok = inverse_map(points, hs, lam)
    back = forward_map(z, hs, lam)
    err = np.abs(back - np.asarray(points, dtype=np.float64))
    out = err.reshape(hs.batch, -1).max(axis=1)
    return np.where(ok, out, np.inf)


def vertex_containment(points: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    """每个样本的 ``max_i g_P(x_i - c)``（≤1 表示全在闭多边形内，<1 表示严格内部）。"""
    g = halfspace_gauge(points, hs)
    return g.max(axis=1) if g.ndim > 1 else g


def max_violation(points: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    v = halfspace_violation(points, hs)
    return v.max(axis=1) if v.ndim > 1 else v


# ------------------------------------------------------------------ torch
def _torch_faces(
    x: torch.Tensor,
    normals: torch.Tensor,
    d: torch.Tensor,
    mask: torch.Tensor,
    center: torch.Tensor,
) -> torch.Tensor:
    """(B,K,M) face values ``a_j^T (x-c) / d_j``，padding 面为 -inf。"""
    v = x - center[:, None, :]
    vals = torch.einsum("bkj,bmj->bkm", v, normals) / torch.where(mask, d, torch.ones_like(d))[:, None, :]
    return torch.where(mask[:, None, :].bool(), vals, torch.full_like(vals, float("-inf")))


def gauge_torch(
    x: torch.Tensor,
    normals: torch.Tensor,
    d: torch.Tensor,
    mask: torch.Tensor,
    center: torch.Tensor,
) -> torch.Tensor:
    """``g_P`` → (B,K)。"""
    return _torch_faces(x, normals, d, mask, center).max(dim=2).values


def forward_map_torch(
    z: torch.Tensor,
    normals: torch.Tensor,
    d: torch.Tensor,
    mask: torch.Tensor,
    center: torch.Tensor,
    lam: torch.Tensor | float,
) -> torch.Tensor:
    g = gauge_torch(z, normals, d, mask, center)
    lam_b = torch.as_tensor(lam, dtype=z.dtype, device=z.device).reshape(-1)
    if lam_b.numel() == 1:
        lam_b = lam_b.expand(g.shape[0])
    denom = 1.0 + g / lam_b[:, None]
    return center[:, None, :] + (z - center[:, None, :]) / denom[:, :, None]


def inverse_map_torch(
    x: torch.Tensor,
    normals: torch.Tensor,
    d: torch.Tensor,
    mask: torch.Tensor,
    center: torch.Tensor,
    lam: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``F^{-1}`` → ``(z, ok)``；``ok`` 形状 (B,) 表示该样本全部点可逆。"""
    g = gauge_torch(x, normals, d, mask, center)
    lam_b = torch.as_tensor(lam, dtype=x.dtype, device=x.device).reshape(-1)
    if lam_b.numel() == 1:
        lam_b = lam_b.expand(g.shape[0])
    denom = 1.0 - g / lam_b[:, None]
    ok = torch.isfinite(denom) & (denom > DENOM_EPS) & torch.isfinite(g)
    safe = torch.where(ok, denom, torch.ones_like(denom))
    z = center[:, None, :] + (x - center[:, None, :]) / safe[:, :, None]
    z = torch.where(ok[:, :, None], z, x)
    return z, ok.all(dim=1)


def roundtrip_error_torch(
    x: torch.Tensor,
    normals: torch.Tensor,
    d: torch.Tensor,
    mask: torch.Tensor,
    center: torch.Tensor,
    lam: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    z, ok = inverse_map_torch(x, normals, d, mask, center, lam)
    back = forward_map_torch(z, normals, d, mask, center, lam)
    err = (back - x).abs().reshape(x.shape[0], -1).max(dim=1).values
    return torch.where(ok, err, torch.full_like(err, float("inf"))), ok
