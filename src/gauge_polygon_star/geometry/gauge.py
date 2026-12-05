"""Gauge function and the fixed (lambda = 1) forward / inverse maps.

    g_P(v)      = max_j  n_j^T v / d_j
    F_P(z)      = c + (z - c) / (1 + g_P(z - c))
    F_P^{-1}(x) = c + (x - c) / (1 - g_P(x - c))

``F_P`` maps the whole plane into ``int(P)``: ``z = c`` maps to ``c``, a ray
``c + t u`` maps monotonically onto the segment from ``c`` to the boundary point
of ``P`` in direction ``u`` (approached as ``t -> +inf``), and every point of
``int(P)`` has exactly one finite pre-image.  ``F_P^{-1}`` is therefore only
defined on ``int(P)`` and its denominator is checked, never clipped.

The same family with an expansion factor ``lambda >= 1`` (used by the time-varying
method) is

    F_{P,lambda}(z)      = c + (z - c) / (1 + g_P(z - c) / lambda)
    F_{P,lambda}^{-1}(x) = c + (x - c) / (1 - g_P(x - c) / lambda)

``F_{P,1}`` is the same expression as ``F_P``, and the image of ``F_{P,lambda}`` is
``int(P_lambda)`` with ``P_lambda = c + lambda (P - c)``; ``lambda -> inf`` gives the
identity map.  The static methods below keep their exact previous behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .halfspace import Halfspaces

#: inverse map is rejected when 1 - g drops below this (spec section 1.3)
MIN_DENOM: float = 1e-6


def _check_lambda(lam) -> np.ndarray:
    """Validate an expansion factor: finite and >= 1 (the map only ever shrinks)."""
    arr = np.asarray(lam, dtype=np.float64)
    if np.any(~np.isfinite(arr)):
        raise ValueError("expansion factor lambda must be finite")
    if np.any(arr < 1.0):
        raise ValueError(
            f"expansion factor lambda must be >= 1, got min {float(arr.min()):.6g}"
        )
    return arr

def _align_lambda(lam_arr: np.ndarray, gauge_shape: tuple) -> np.ndarray:
    """Reshape a per-sample factor so it broadcasts over the vertex axes.

    A 1-D factor of length B is one factor per sample, so it has to match the first axis
    of the gauge array.  Left as (B,) it would broadcast against the last axis instead:
    that silently requires B == K and fails with a confusing error when they differ.
    """
    if lam_arr.ndim == 0:
        return lam_arr
    if lam_arr.ndim == 1 and len(gauge_shape) >= 2 and lam_arr.shape[0] == gauge_shape[0]:
        lam_arr = lam_arr.reshape((-1,) + (1,) * (len(gauge_shape) - 1))
    try:
        np.broadcast_shapes(lam_arr.shape, gauge_shape)
    except ValueError as exc:
        raise ValueError(
            f"expansion factor lambda of shape {lam_arr.shape} does not broadcast against "
            f"gauge values of shape {gauge_shape}"
        ) from exc
    return lam_arr

class InverseMapDomainError(FloatingPointError):
    """Raised when F_P^{-1} is asked for a point that is not strictly inside P."""

    def __init__(self, message: str, gauge_values: np.ndarray | float | None = None):
        super().__init__(message)
        self.gauge_values = gauge_values


@dataclass
class Gauge:
    """Gauge function bound to one convex polygon."""

    hs: Halfspaces
    active_tie_tol: float = 1e-12

    # -------------------------------------------------------------- members
    @property
    def center(self) -> np.ndarray:
        return self.hs.center

    @property
    def d(self) -> np.ndarray:
        return self.hs.d

    # --------------------------------------------------------------- gauge
    def gauge(self, v: np.ndarray) -> np.ndarray | float:
        """g_P(v) for relative coordinates ``v`` of shape (..., 2)."""
        v = np.asarray(v, dtype=np.float64)
        flat = v.reshape(-1, 2)
        g = (flat @ self.hs.normals.T / self.d[None, :]).max(axis=1)
        g = g.reshape(v.shape[:-1])
        return float(g) if g.ndim == 0 else g

    def gauge_points(self, x: np.ndarray) -> np.ndarray | float:
        """g_P(x - c) for absolute points ``x``."""
        return self.gauge(np.asarray(x, dtype=np.float64) - self.center)

    def active_face(self, v: np.ndarray) -> np.ndarray | int:
        """Index of the maximising half-space (first one on ties)."""
        v = np.asarray(v, dtype=np.float64)
        flat = v.reshape(-1, 2)
        idx = np.argmax(flat @ self.hs.normals.T / self.d[None, :], axis=1)
        idx = idx.reshape(v.shape[:-1])
        return int(idx) if idx.ndim == 0 else idx

    def face_gaps(self, v: np.ndarray) -> np.ndarray:
        """Difference between the largest and second largest face value.

        Small values (relative to ``g``) indicate proximity to an active-face
        switch, where the map is continuous but not differentiable.
        """
        v = np.asarray(v, dtype=np.float64)
        flat = v.reshape(-1, 2)
        vals = flat @ self.hs.normals.T / self.d[None, :]
        if vals.shape[1] < 2:
            return np.full(flat.shape[0], np.inf)
        part = np.partition(vals, -2, axis=1)
        gap = part[:, -1] - part[:, -2]
        return gap.reshape(v.shape[:-1])

    # ------------------------------------------------------------- forward
    def forward(self, z: np.ndarray) -> np.ndarray:
        """F_P(z): maps any finite point into int(P)."""
        z = np.asarray(z, dtype=np.float64)
        v = z - self.center
        g = self.gauge(v)
        s = 1.0 + np.asarray(g)
        return self.center + v / s[..., None]

    def inverse(self, x: np.ndarray, min_denom: float = MIN_DENOM) -> np.ndarray:
        """F_P^{-1}(x): only for strictly interior x.  Raises on failure."""
        x = np.asarray(x, dtype=np.float64)
        u = x - self.center
        g = np.asarray(self.gauge(u))
        denom = 1.0 - g
        bad = ~np.isfinite(denom) | (denom < min_denom)
        if np.any(bad):
            worst = float(np.nanmin(denom)) if np.size(denom) else float("nan")
            raise InverseMapDomainError(
                f"{int(np.sum(bad))} point(s) outside the inverse-map domain "
                f"(min 1-g = {worst:.3e} < {min_denom})",
                gauge_values=g,
            )
        return self.center + u / denom[..., None]

    # --------------------------------------------------- expansion family
    def forward_expanded(self, z: np.ndarray, lam) -> np.ndarray:
        """F_{P,lambda}(z) = c + (z - c) / (1 + g_P(z - c) / lambda).

        ``lam`` is broadcast against the point batch (scalar or ``(...)``).  The image
        lies strictly inside ``P_lambda = c + lambda (P - c)``; ``lam = 1`` reproduces
        ``forward`` exactly.
        """
        z = np.asarray(z, dtype=np.float64)
        lam_arr = _check_lambda(lam)
        v = z - self.center
        g = np.asarray(self.gauge(v))
        s = 1.0 + g / _align_lambda(lam_arr, g.shape)
        return self.center + v / s[..., None]

    def inverse_expanded(self, x: np.ndarray, lam, min_denom: float = MIN_DENOM) -> np.ndarray:
        """F_{P,lambda}^{-1}(x): only for x strictly inside ``P_lambda``.  Raises on failure."""
        x = np.asarray(x, dtype=np.float64)
        lam_arr = _check_lambda(lam)
        u = x - self.center
        g = np.asarray(self.gauge(u))
        denom = 1.0 - g / _align_lambda(lam_arr, g.shape)
        bad = ~np.isfinite(denom) | (denom < min_denom)
        if np.any(bad):
            worst = float(np.nanmin(denom)) if np.size(denom) else float("nan")
            raise InverseMapDomainError(
                f"{int(np.sum(bad))} point(s) outside the expanded inverse-map domain "
                f"(min 1 - g/lambda = {worst:.3e} < {min_denom})",
                gauge_values=g,
            )
        return self.center + u / denom[..., None]

    # ------------------------------------------------------------ jacobian
    def jacobian_forward(self, z: np.ndarray, active: np.ndarray | None = None) -> np.ndarray:
        """Analytic J_F = (1/s) I - v q^T / s^2 with q = n_active / d_active."""
        z = np.asarray(z, dtype=np.float64)
        v = z - self.center
        g = np.asarray(self.gauge(v))
        s = 1.0 + g
        a = self.active_face(v) if active is None else np.asarray(active)
        q = self.hs.normals[a] / self.d[a][..., None]
        eye = np.eye(2)
        outer = v[..., :, None] * q[..., None, :]
        return eye / s[..., None, None] - outer / (s[..., None, None] ** 2)

    def jacobian_inverse(self, x: np.ndarray) -> np.ndarray:
        """Analytic J_{F^{-1}} = (1/t) I + u q^T / t^2 with t = 1 - g, u = x - c."""
        x = np.asarray(x, dtype=np.float64)
        u = x - self.center
        g = np.asarray(self.gauge(u))
        t = 1.0 - g
        a = self.active_face(u)
        q = self.hs.normals[a] / self.d[a][..., None]
        eye = np.eye(2)
        outer = u[..., :, None] * q[..., None, :]
        return eye / t[..., None, None] + outer / (t[..., None, None] ** 2)

    def det_forward(self, z: np.ndarray) -> np.ndarray:
        """|det J_F| = s^{-3} (spec section 5.5)."""
        s = 1.0 + np.asarray(self.gauge(np.asarray(z, dtype=np.float64) - self.center))
        return s ** -3.0

    def det_inverse(self, x: np.ndarray) -> np.ndarray:
        """|det J_{F^{-1}}| = t^{-3}."""
        t = 1.0 - np.asarray(self.gauge(np.asarray(x, dtype=np.float64) - self.center))
        return t ** -3.0

    def condition_number_forward(self, z: np.ndarray) -> np.ndarray:
        """2-norm condition number of J_F (useful for latent-space analysis)."""
        j = self.jacobian_forward(z)
        sv = np.linalg.svd(j, compute_uv=False)
        return sv[..., 0] / np.maximum(sv[..., -1], 1e-300)

    # -------------------------------------------------------------- extras
    def star_radius_bound(self, directions: np.ndarray) -> np.ndarray:
        """r_P(u) from the Chebyshev center, per direction."""
        return self.hs.ray_distances(directions)
