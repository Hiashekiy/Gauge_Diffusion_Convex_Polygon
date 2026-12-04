"""Half-space / Gauge primitives used by the delayed experiment.

The Gauge definition is **the existing one** (``experiments/gauge_polygon_star/
geometry/gauge.py``)::

    g_P(v) = max_j  a_j^T v / d_j ,     d_j = b_j - a_j^T c
    F_P(z) = c + (z - c) / (1 + g_P(z - c))

This module only adds the plan's one-parameter family (section 4.2)::

    F_{P,lam}(z) = c + (z - c) / (1 + g_P(z - c) / lam)

which is ``F_P`` at ``lam = 1`` and the identity as ``lam -> inf``.  The
reference point ``c``, the half-space parameters and the Gauge function itself
are untouched.  Everything is batched over B polygons so the training loop and
the sampler can evaluate a whole batch without touching Python loops.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: evaluator margin: slopes below this are treated as "segment parallel to face"
PARALLEL_EPS: float = 1e-12


@dataclass
class HalfspaceSet:
    """``P_b = {x : a_j^T (x - c) <= d_j}`` for a batch of B polygons."""

    normals: np.ndarray  # (B, M, 2) unit outward normals
    d: np.ndarray  # (B, M)     offset from the reference point c
    center: np.ndarray  # (B, 2)      reference point c (strictly interior)
    mask: np.ndarray  # (B, M) bool   True = real edge (padding otherwise)

    def __post_init__(self) -> None:
        self.normals = np.asarray(self.normals, dtype=np.float64)
        self.d = np.asarray(self.d, dtype=np.float64)
        self.center = np.asarray(self.center, dtype=np.float64)
        if self.normals.ndim != 3 or self.normals.shape[2] != 2:
            raise ValueError(f"normals must be (B,M,2), got {self.normals.shape}")
        b, m, _ = self.normals.shape
        if self.d.shape != (b, m) or self.center.shape != (b, 2):
            raise ValueError("halfspace shapes disagree")
        if self.mask is None:
            self.mask = np.ones((b, m), dtype=bool)
        self.mask = np.asarray(self.mask).astype(bool)
        if self.mask.shape != (b, m):
            raise ValueError(f"mask must be (B,M)={b,m}, got {self.mask.shape}")

    # ------------------------------------------------------------------ build
    @property
    def batch(self) -> int:
        return int(self.normals.shape[0])

    def __len__(self) -> int:
        return self.batch

    @property
    def m_max(self) -> int:
        return int(self.normals.shape[1])

    @property
    def edge_count(self) -> np.ndarray:
        return self.mask.sum(axis=1)

    @property
    def offsets(self) -> np.ndarray:
        """b_j = a_j^T c + d_j (the original half-space offsets)."""
        return np.einsum("bmj,bj->bm", self.normals, self.center) + self.d

    @classmethod
    def single(
        cls,
        normals: np.ndarray,
        d: np.ndarray,
        center: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> "HalfspaceSet":
        normals = np.asarray(normals, dtype=np.float64).reshape(1, -1, 2)
        d = np.asarray(d, dtype=np.float64).reshape(1, -1)
        center = np.asarray(center, dtype=np.float64).reshape(1, 2)
        if mask is None:
            mask = np.ones(d.shape, dtype=bool)
        else:
            mask = np.asarray(mask).astype(bool).reshape(1, -1)
        return cls(normals=normals, d=d, center=center, mask=mask)

    def subset(self, idx: np.ndarray) -> "HalfspaceSet":
        return HalfspaceSet(self.normals[idx], self.d[idx], self.center[idx], self.mask[idx])

    def to_normalized(self, std: np.ndarray, mean: np.ndarray) -> "HalfspaceSet":
        """Same polygon expressed in per-axis standardised coordinates.

        With ``x_px = std * x_n + mean`` the face ``a^T (x_px - c_px) <= d``
        becomes ``a_n^T (x_n - c_n) <= d_n`` for ``s = ||a * std||``,
        ``a_n = (a * std)/s``, ``d_n = d/s``: the hyperplane set *and* the Gauge
        value ``a^T v / d`` are unchanged, so ``g_P`` and every safety statement
        are identical in both coordinate systems.
        """
        std = np.asarray(std, dtype=np.float64).reshape(1, 2)
        mean = np.asarray(mean, dtype=np.float64).reshape(1, 2)
        scale = np.linalg.norm(self.normals * std[:, None, :], axis=-1)  # (B, M)
        safe = np.where(self.mask & (scale > 0.0), scale, 1.0)
        normals = np.where(self.mask[..., None], self.normals * std[:, None, :] / safe[..., None], 0.0)
        d = np.where(self.mask, self.d / safe, self.d)
        center = (self.center - mean) / std
        return HalfspaceSet(normals=normals, d=d, center=center, mask=self.mask)

    def to_gauge(self, i: int = 0):
        """Existing :class:`Gauge` object for polygon ``i`` (lam = 1 cross-check)."""
        from ..geometry.gauge import Gauge
        from ..geometry.halfspace import Halfspaces

        keep = self.mask[i]
        return Gauge(
            Halfspaces(
                normals=self.normals[i][keep],
                offsets=self.offsets[i][keep],
                center=self.center[i],
                inradius=float(self.d[i][keep].min()),
            )
        )

    def as_dict(self, i: int = 0) -> dict:
        keep = self.mask[i]
        return {
            "normals": self.normals[i][keep].tolist(),
            "offsets": self.offsets[i][keep].tolist(),
            "d": self.d[i][keep].tolist(),
            "center": self.center[i].tolist(),
            "edge_count": int(keep.sum()),
        }


# ---------------------------------------------------------------- helpers
def _points_as_batch(points: np.ndarray, hs: HalfspaceSet) -> tuple[np.ndarray, bool]:
    p = np.asarray(points, dtype=np.float64)
    if p.ndim == 2:
        return p[None, :, :], True
    if p.ndim != 3:
        raise ValueError(f"points must be (K,2) or (B,K,2), got {p.shape}")
    if p.shape[0] == 1 and hs.batch > 1:
        p = np.repeat(p, hs.batch, axis=0)
    if p.shape[0] != hs.batch:
        raise ValueError(f"points batch {p.shape[0]} != polygon batch {hs.batch}")
    return p, False


def _relative(points: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    p, _ = _points_as_batch(points, hs)
    return p - hs.center[:, None, :]


def _face_values(v: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    """(B, K, M) values ``a_j^T v / d_j`` with padded faces set to -inf."""
    vals = np.einsum("bkm,bjm->bkj", v, hs.normals) / np.where(hs.mask, hs.d, 1.0)[:, None, :]
    return np.where(hs.mask[:, None, :], vals, -np.inf)


def halfspace_gauge(points: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    """``g_P(p - c)`` for absolute points: (B, K) for (B, K, 2), (K,) for (K, 2)."""
    single = np.asarray(points).ndim == 2
    v = _relative(points, hs)
    out = _face_values(v, hs).max(axis=2)
    return out[0] if single else out


def halfspace_violation(points: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    """``max_j (a_j^T(p-c) - d_j)_+``; zero for interior points."""
    single = np.asarray(points).ndim == 2
    v = _relative(points, hs)
    vals = np.einsum("bkm,bjm->bkj", v, hs.normals) - np.where(hs.mask, hs.d, np.inf)[:, None, :]
    out = np.maximum(vals, 0.0).max(axis=2)
    return out[0] if single else out


def halfspace_margin(points: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    """``min_j (d_j - a_j^T(p-c))``; positive means strictly inside."""
    single = np.asarray(points).ndim == 2
    v = _relative(points, hs)
    vals = np.where(hs.mask, hs.d, np.inf)[:, None, :] - np.einsum("bkm,bjm->bkj", v, hs.normals)
    out = vals.min(axis=2)
    return out[0] if single else out


def gauge_map_lambda(points: np.ndarray, hs: HalfspaceSet, lam: np.ndarray | float) -> np.ndarray:
    """``F_{P,lam}(z) = c + (z - c) / (1 + g_P(z - c) / lam)``, per sample lam."""
    p, single = _points_as_batch(points, hs)
    v = p - hs.center[:, None, :]
    g = _face_values(v, hs).max(axis=2)  # (B, K)
    lam_b = np.broadcast_to(np.asarray(lam, dtype=np.float64).reshape(-1), (hs.batch,))
    if np.any(~np.isfinite(lam_b)) or np.any(lam_b <= 0.0):
        raise ValueError(f"lambda must be finite and positive, got {lam_b}")
    denom = 1.0 + g / lam_b[:, None]
    out = hs.center[:, None, :] + v / denom[:, :, None]
    return out[0] if single else out


def gauge_map_inverse_lambda(points: np.ndarray, hs: HalfspaceSet, lam: np.ndarray | float) -> np.ndarray:
    """Inverse of :func:`gauge_map_lambda` (defined where ``1 - g/lam > 0``)."""
    p, single = _points_as_batch(points, hs)
    u = p - hs.center[:, None, :]
    g = _face_values(u, hs).max(axis=2)
    lam_b = np.broadcast_to(np.asarray(lam, dtype=np.float64).reshape(-1), (hs.batch,))
    denom = 1.0 - g / lam_b[:, None]
    if np.any(denom <= 0.0):
        raise ValueError("point is outside the lam-scaled inverse domain (1 - g/lam <= 0)")
    out = hs.center[:, None, :] + u / denom[:, :, None]
    return out[0] if single else out


def segment_inside_length(p1: np.ndarray, p2: np.ndarray, hs: HalfspaceSet) -> tuple[np.ndarray, np.ndarray]:
    """Exact clipped length of each segment inside ``P`` (plan section 3.4).

    For the parameterisation ``x(t) = p1 + t (p2 - p1)``, ``t in [0, 1]``, every
    face contributes one linear inequality ``u0 + t u1 <= 0``, so the feasible
    set is a single interval whose endpoints are read off in closed form.  No
    vertex-only test and no discrete sampling is used.
    """
    a, _ = _points_as_batch(p1, hs)
    b, _ = _points_as_batch(p2, hs)
    direc = b - a  # (B,K,2) segment vector
    rel = a - hs.center[:, None, :]  # (B,K,2) relative start
    u0 = np.einsum("bkj,bmj->bkm", rel, hs.normals) - np.where(hs.mask, hs.d, 0.0)[:, None, :]
    u1 = np.einsum("bkj,bmj->bkm", direc, hs.normals)

    neg = u1 < -PARALLEL_EPS
    pos = u1 > PARALLEL_EPS
    lo_face = np.where(neg, -u0 / np.where(neg, u1, -1.0), -np.inf)
    hi_face = np.where(pos, -u0 / np.where(pos, u1, 1.0), np.inf)
    # a face the whole segment violates (u1 == 0, u0 > 0) empties the interval
    empties = (np.abs(u1) <= PARALLEL_EPS) & (u0 > 0.0)
    hi_face = np.where(empties, -np.inf, hi_face)

    lo = np.maximum(np.max(np.where(hs.mask[:, None, :], lo_face, -np.inf), axis=2), 0.0)
    hi = np.minimum(np.min(np.where(hs.mask[:, None, :], hi_face, np.inf), axis=2), 1.0)
    inside_frac = np.clip(hi - lo, 0.0, 1.0)
    total = np.linalg.norm(direc, axis=2)
    return total * inside_frac, total
