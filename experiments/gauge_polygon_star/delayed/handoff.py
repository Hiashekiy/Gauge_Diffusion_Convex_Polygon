"""Exact coordinate hand-off ``x_tm -> z_m`` at the trigger (plan v3 §5.1-§5.3).

At the trigger step the physical diffusion state ``x_tm`` is still noisy, but it
carries the network's clean prediction ``X0_hat_m`` which the polygon ``P_m`` was
built from.  Switching coordinates means applying the exact inverse Gauge map

    z_m,i = c + (x_tm,i - c) / (1 - g_{P_m}(x_tm,i - c) / lam_m),

which satisfies ``F_{P_m,lam_m}(z_m) = x_tm`` to machine precision.  The
multiplier is adaptive (§5.2) so the switch is a small relative displacement,
and the round trip is *verified* instead of assumed: a row whose denominator is
non-positive or whose round trip exceeds ``ROUNDTRIP_TOL_PX`` is reported
invalid -- never clipped, projected or silently repaired (§5.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .halfspace_ops import HalfspaceSet, halfspace_gauge
from .lambda_schedule import RELATIVE_DISPLACEMENT_EPS, handoff_lambda, lambda_multiplier

__all__ = [
    "ROUNDTRIP_TOL_PX",
    "ROUNDTRIP_TOL_PX_TORCH",
    "Handoff",
    "max_gauge",
    "handoff",
    "handoff_torch",
    "summary",
]

#: Round-trip budget of ``F_{P,lam}(F^{-1}_{P,lam}(x)) = x`` in pixel units
#: (coordinates live on a 128 px canvas, float64 arithmetic).
ROUNDTRIP_TOL_PX = 1e-9
#: float32 budget for the torch mirror of the same check.
ROUNDTRIP_TOL_PX_TORCH = 1e-4

REASON_OK = "ok"
REASON_NAN = "non_finite_state"
REASON_LAMBDA = "lambda_not_above_gauge"
REASON_DENOM = "nonpositive_denominator"
REASON_ROUNDTRIP = "roundtrip_error"


@dataclass
class Handoff:
    """Result of the trigger hand-off; one row per sample."""

    z_m: np.ndarray  # (B, K, 2) Gauge state handed to the bridge
    lam_m: np.ndarray  # (B,)      initial multiplier lam(0)
    gauge_max: np.ndarray  # (B,)   G_m = max_i g_{P_m}(x_tm,i - c)
    roundtrip_error: np.ndarray  # (B,)  max_i |F(z_m) - x_tm|, px
    rel_displacement: np.ndarray  # (B,)  max_i ||z_i - x_i|| / ||x_i - c||
    valid: np.ndarray  # (B,)
    reasons: tuple[str, ...]

    def __len__(self) -> int:
        return int(self.z_m.shape[0])

    @property
    def valid_rate(self) -> float:
        return float(np.mean(self.valid)) if len(self) else 0.0


def max_gauge(points: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    """``G(x) = max_i g_P(x_i - c)`` per sample (§5.2)."""
    g = halfspace_gauge(points, hs)
    return g.max(axis=1) if g.ndim > 1 else g


def handoff(
    x_tm: np.ndarray,
    hs: HalfspaceSet,
    *,
    lam_floor: float = 2.0,
    delta_lambda: float = 1.0,
    eps: float = RELATIVE_DISPLACEMENT_EPS,
    tol: float = ROUNDTRIP_TOL_PX,
) -> Handoff:
    """Apply ``F^{-1}_{P_m,lam_m}`` to ``x_tm`` and verify the round trip."""
    x = np.asarray(x_tm, dtype=np.float64)
    if x.ndim == 2:
        x = x[None]
    if x.shape[0] != hs.batch:
        raise ValueError(f"x_tm batch {x.shape[0]} != polygon batch {hs.batch}")

    g = halfspace_gauge(x, hs)  # (B, K)
    finite = np.all(np.isfinite(x), axis=(1, 2)) & np.all(np.isfinite(g), axis=1)
    gauge_max = np.full(x.shape[0], np.nan)
    gauge_max[finite] = g[finite].max(axis=1)

    lam = np.full(x.shape[0], np.nan)
    if np.any(finite):
        lam[finite] = handoff_lambda(
            gauge_max[finite],
            floor=lam_floor,
            delta=delta_lambda,
            multiplier=lambda_multiplier(eps),
        )
    lam_ok = finite & np.isfinite(lam) & (lam > gauge_max)

    lam_safe = np.where(lam_ok, lam, 1.0)[:, None]
    center = hs.center[:, None, :]
    rel = x - center
    denom = 1.0 - g / lam_safe
    denom_ok = lam_ok & np.all(np.isfinite(denom) & (denom > 0.0), axis=1)

    z = center + rel / np.where(denom_ok[:, None], denom, 1.0)[..., None]
    # the forward check must use the gauge of z (g(z) = g(x) / (lam - g(x))), not g(x)
    gauge_z = np.abs(halfspace_gauge(z, hs))
    back = center + (z - center) / (1.0 + gauge_z / lam_safe)[..., None]
    roundtrip = np.full(x.shape[0], np.inf)
    rel_disp = np.full(x.shape[0], np.inf)
    if denom_ok.any():  # empty batches (all rows unusable) keep +inf diagnostics
        roundtrip[denom_ok] = np.abs(back[denom_ok] - x[denom_ok]).reshape(
            int(denom_ok.sum()), -1
        ).max(axis=1)
        rel_disp[denom_ok] = (
            np.linalg.norm(z[denom_ok] - x[denom_ok], axis=2)
            / np.maximum(np.linalg.norm(rel[denom_ok], axis=2), 1e-12)
        ).max(axis=1)

    in_tol = denom_ok & (roundtrip <= tol)
    valid = in_tol & np.isfinite(rel_disp)
    z = np.where(valid[:, None, None], z, np.nan)

    reasons = np.full(x.shape[0], REASON_OK, dtype=object)
    reasons[~finite] = REASON_NAN
    reasons[finite & ~lam_ok] = REASON_LAMBDA
    reasons[lam_ok & ~denom_ok] = REASON_DENOM
    reasons[denom_ok & ~in_tol] = REASON_ROUNDTRIP

    return Handoff(
        z_m=z,
        lam_m=lam,
        gauge_max=gauge_max,
        roundtrip_error=roundtrip,
        rel_displacement=rel_disp,
        valid=valid,
        reasons=tuple(str(r) for r in reasons),
    )


def handoff_torch(
    x_tm,
    normals,
    d,
    center,
    mask,
    *,
    lam_floor: float = 2.0,
    delta_lambda: float = 1.0,
    eps: float = RELATIVE_DISPLACEMENT_EPS,
    tol: float = ROUNDTRIP_TOL_PX_TORCH,
) -> dict:
    """Torch mirror of :func:`handoff` on raw half-space tensors (diagnostics)."""
    import torch

    x = torch.as_tensor(x_tm)
    a = torch.as_tensor(normals, dtype=x.dtype, device=x.device)
    dd = torch.as_tensor(d, dtype=x.dtype, device=x.device)
    cc = torch.as_tensor(center, dtype=x.dtype, device=x.device)
    mm = torch.as_tensor(mask, dtype=torch.bool, device=x.device)

    rel = x - cc[:, None, :]
    g = (a[:, None, :, :] * rel[:, :, None, :]).sum(-1) / torch.where(
        mm, dd, torch.ones_like(dd)
    )[:, None, :]
    g = torch.where(mm[:, None, :], g, torch.full_like(g, -float("inf")))
    g = g.max(dim=-1).values
    gauge_max = g.max(dim=-1).values

    lam = torch.clamp(lambda_multiplier(eps) * gauge_max + delta_lambda, min=float(lam_floor))
    denom = 1.0 - g / lam[:, None]
    ok = (denom > 0.0) & torch.isfinite(denom)
    z = cc[:, None, :] + rel / torch.where(ok, denom, torch.ones_like(denom))[:, :, None]

    back = cc[:, None, :] + (z - cc[:, None, :]) / (1.0 + g / lam[:, None])[:, :, None]
    roundtrip = (back - x).abs().reshape(x.shape[0], -1).max(dim=1).values
    rel_disp = ((z - x).norm(dim=-1) / rel.norm(dim=-1).clamp_min(1e-12)).max(dim=1).values
    valid = ok.all(dim=1) & (roundtrip <= tol)
    return {
        "z_m": z,
        "lam_m": lam,
        "gauge_max": gauge_max,
        "roundtrip_error": roundtrip,
        "rel_displacement": rel_disp,
        "valid": valid,
    }


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {
        "count": int(x.size),
        "min": float(x.min()),
        "mean": float(x.mean()),
        "p50": float(np.percentile(x, 50)),
        "max": float(x.max()),
    }


def summary(h: Handoff) -> dict:
    """Report block of §10.3 (switch continuity) for one batch."""
    counts: dict[str, int] = {}
    for r in h.reasons:
        counts[r] = counts.get(r, 0) + 1
    return {
        "n": len(h),
        "valid": int(h.valid.sum()),
        "valid_rate": h.valid_rate,
        "reasons": counts,
        "gauge_max": _stats(h.gauge_max),
        "lam_m": _stats(h.lam_m),
        "roundtrip_error_px": _stats(h.roundtrip_error),
        "rel_displacement": _stats(h.rel_displacement),
        "roundtrip_tol_px": ROUNDTRIP_TOL_PX,
    }
