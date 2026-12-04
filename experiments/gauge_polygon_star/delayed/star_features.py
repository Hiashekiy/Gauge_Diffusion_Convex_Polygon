"""Pentagram feature extraction from predicted (or real) star vertices.

The dataset's star convention (audited from :mod:`..geometry.star_generator` and
the stored dataset arrays, see ``AUDIT.md``):

    p_k = c + R * w_k * u(theta + k*pi/5),   k = 0..9,  contour order
    w_k = 1 for even k (outer tip), w_k = RHO = sin18/sin54 = 0.381966 for odd k

so the ten vertices alternate outer tips and inner notches, index 0 is the outer
tip pointing along ``theta``, and because the five even directions (likewise the
five odd) are equally spaced their vector sum vanishes: ``mean_k p_k == c``
exactly.  That identity gives an exact, parameter-free centre estimate and is
verified against the dataset in ``tests/test_delayed_star_features.py``.

Everything here is batched over samples (``(B, 10, 2)``) so the training loop can
extract the trigger features for a whole batch without a Python loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.star_generator import RHO
from .config import StarFeatureConfig

N_STAR: int = 10
#: parity of the dataset's vertex convention: even index = outer tip
OUTER_W: np.ndarray = np.where(np.arange(N_STAR) % 2 == 0, 1.0, RHO)


@dataclass
class StarFeatures:
    """Batched pentagram parameters with validity diagnostics."""

    center: np.ndarray  # (B, 2) canvas px
    theta: np.ndarray  # (B,)   radians
    sin_theta: np.ndarray  # (B,)
    cos_theta: np.ndarray  # (B,)
    scale: np.ndarray  # (B,)   outer radius R in canvas px
    residual: np.ndarray  # (B,)   relative pentagram fit residual
    inner_ratio: np.ndarray  # (B,)   measured inner/outer radius ratio
    order_error: np.ndarray  # (B,)   max |angle increment - pi/5| (rad)
    valid: np.ndarray  # (B,) bool
    reasons: list[str]

    def __len__(self) -> int:
        return int(self.center.shape[0])

    def feature_matrix(self, canvas_size: float) -> np.ndarray:
        """S_t = (o_x, o_y, sin theta, cos theta, r), scale-free (canvas units)."""
        return np.stack(
            [
                self.center[:, 0] / canvas_size,
                self.center[:, 1] / canvas_size,
                self.sin_theta,
                self.cos_theta,
                self.scale / canvas_size,
            ],
            axis=1,
        )

    def fitted_vertices(self) -> np.ndarray:
        """The ideal pentagram implied by the fitted parameters, (B, 10, 2)."""
        return star_vertices_from_features(self.center, self.theta, self.scale)

    @property
    def failure_rate(self) -> float:
        return float(np.mean(~self.valid)) if len(self) else 0.0


def star_directions_batch(theta: np.ndarray) -> np.ndarray:
    """(B, 10, 2) unit directions u_k = (cos(theta + k pi/5), sin(theta + k pi/5))."""
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    k = np.arange(N_STAR, dtype=np.float64) * (np.pi / 5.0)
    ang = theta[:, None] + k[None, :]
    return np.stack([np.cos(ang), np.sin(ang)], axis=-1)


def star_vertices_from_features(center: np.ndarray, theta: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Inverse of the extraction: ideal pentagram vertices (B, 10, 2)."""
    center = np.asarray(center, dtype=np.float64).reshape(-1, 2)
    scale = np.asarray(scale, dtype=np.float64).reshape(-1)
    u = star_directions_batch(theta)
    return center[:, None, :] + (scale[:, None] * OUTER_W[None, :])[:, :, None] * u


def extract_star_features(
    vertices: np.ndarray,
    cfg: StarFeatureConfig | None = None,
    min_scale_px: float | None = None,
) -> StarFeatures:
    """Fit ``(o, theta, r)`` to ``(B, 10, 2)`` vertices; never raises on bad input.

    Degenerate predictions are reported through ``valid`` / ``reasons`` so the
    caller can record an invalid trigger sample.  No Ground-Truth fallback exists
    anywhere in this function (plan section 2).
    """
    cfg = cfg or StarFeatureConfig()
    min_scale = float(cfg.min_scale_px if min_scale_px is None else min_scale_px)
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim == 2:
        v = v[None]
    if v.ndim != 3 or v.shape[1] != N_STAR or v.shape[2] != 2:
        raise ValueError(f"expected (B, {N_STAR}, 2) star vertices, got {v.shape}")
    b = v.shape[0]

    reasons = [""] * b
    finite = np.all(np.isfinite(v), axis=(1, 2))

    with np.errstate(invalid="ignore", divide="ignore"):
        center = v.mean(axis=1)  # exact when the ten vertices follow the model
        rel = v - center[:, None, :]
        radii = np.linalg.norm(rel, axis=2)  # (B, 10)
        angles = np.arctan2(rel[:, :, 1], rel[:, :, 0])

        # theta: circular mean of (angle_k - k pi/5) over all ten vertices
        k = np.arange(N_STAR, dtype=np.float64) * (np.pi / 5.0)
        shifted = angles - k[None, :]
        theta = np.arctan2(np.sin(shifted).mean(axis=1), np.cos(shifted).mean(axis=1))

        outer = radii[:, OUTER_W == 1.0]
        inner = radii[:, OUTER_W != 1.0]
        scale = outer.mean(axis=1)
        inner_ratio = np.divide(
            inner.mean(axis=1), scale, out=np.zeros(b), where=scale > 0
        )

        fitted = star_vertices_from_features(center, theta, scale)
        resid = np.linalg.norm(v - fitted, axis=2).mean(axis=1) / np.maximum(scale, 1e-12)

        # contour order: successive vertex directions must advance by ~pi/5
        dphi = np.diff(angles, axis=1)
        dphi = np.mod(dphi, 2.0 * np.pi)
        order_error = np.max(np.abs(dphi - np.pi / 5.0), axis=1)

    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    valid = finite.copy()
    lo, hi = cfg.inner_ratio_range
    for i in range(b):
        if not finite[i]:
            reasons[i] = "non_finite"
            continue
        if not np.isfinite(scale[i]) or scale[i] < min_scale:
            reasons[i] = "scale_too_small"
        elif not np.isfinite(resid[i]) or resid[i] > cfg.max_fit_residual:
            reasons[i] = "fit_residual_too_large"
        elif not (lo <= inner_ratio[i] <= hi):
            reasons[i] = "inner_ratio_out_of_range"
        elif not np.isfinite(order_error[i]) or order_error[i] > np.pi / 2:
            reasons[i] = "vertex_order_violated"
        if reasons[i]:
            valid[i] = False

    return StarFeatures(
        center=center,
        theta=theta,
        sin_theta=sin_theta,
        cos_theta=cos_theta,
        scale=scale,
        residual=resid,
        inner_ratio=inner_ratio,
        order_error=order_error,
        valid=valid,
        reasons=reasons,
    )
