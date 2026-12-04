"""Torch mirrors of the Gauge primitives, for the training loop.

The evaluation and acceptance paths always use the float64 numpy implementation
(:mod:`..delayed.halfspace_ops`); these float32 versions exist only so that the
per-batch training target ``F_{P, lambda(t)}(X0)`` can be built on the GPU without
a host round-trip.  At canvas scale (<= 128 px) the float32 error is ~1e-5 px,
far below the sampling noise, and the acceptance numbers are recomputed in
float64 afterwards.
"""

from __future__ import annotations

import torch


def _face_values(rel: torch.Tensor, normals: torch.Tensor, d: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """(B, K, M) values ``a_j^T v / d_j``, padded faces set to -inf."""
    vals = torch.einsum("bkj,bmj->bkm", rel, normals) / torch.where(mask, d, torch.ones_like(d)).unsqueeze(1)
    return torch.where(mask.unsqueeze(1), vals, torch.full_like(vals, float("-inf")))


def gauge_torch(
    points: torch.Tensor,
    normals: torch.Tensor,
    d: torch.Tensor,
    center: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """``g_P(p - c)`` for points ``(B, K, 2)`` -> ``(B, K)``."""
    rel = points - center.unsqueeze(1)
    return _face_values(rel, normals, d, mask).max(dim=2).values


def map_torch(
    points: torch.Tensor,
    normals: torch.Tensor,
    d: torch.Tensor,
    center: torch.Tensor,
    mask: torch.Tensor,
    lam: torch.Tensor,
) -> torch.Tensor:
    """``F_{P,lam}(z) = c + (z - c) / (1 + g_P(z - c)/lam)`` for ``(B, K, 2)``."""
    rel = points - center.unsqueeze(1)
    g = _face_values(rel, normals, d, mask).max(dim=2).values
    denom = 1.0 + g / lam.unsqueeze(1)
    return center.unsqueeze(1) + rel / denom.unsqueeze(2)


def progress_u_torch(t: torch.Tensor, t_trigger: int, alphas_cumprod: torch.Tensor) -> torch.Tensor:
    """Torch twin of :func:`..delayed.gauge_schedule.progress_u` (same log-SNR)."""
    a = alphas_cumprod.to(t.device).clamp(1e-12, 1.0 - 1e-12)
    log_snr = torch.log(a) - torch.log1p(-a)
    l_now = log_snr[t]
    l_hi = log_snr[int(t_trigger)]
    l_lo = log_snr[0]
    span = l_lo - l_hi
    if not torch.isfinite(span) or float(torch.abs(span)) < 1e-12:  # pragma: no cover
        raise ValueError("degenerate log-SNR span between trigger and final timestep")
    return torch.clamp((l_now - l_hi) / span, 0.0, 1.0)


def schedule_lambda_torch(u: torch.Tensor, lambda_m: torch.Tensor) -> torch.Tensor:
    """``lambda = exp((1 - smoothstep(u)) ln lambda_m)`` (plan section 6.3)."""
    s = 3.0 * u**2 - 2.0 * u**3
    return torch.exp((1.0 - s) * torch.log(torch.clamp(lambda_m, min=1.0)))


def violation_torch(
    points: torch.Tensor,
    normals: torch.Tensor,
    d: torch.Tensor,
    center: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """``max_j (a_j^T(p-c) - d_j)_+`` for ``(B, K, 2)`` -> ``(B, K)``."""
    rel = points - center.unsqueeze(1)
    vals = torch.einsum("bkj,bmj->bkm", rel, normals) - torch.where(
        mask, d, torch.full_like(d, float("inf"))
    ).unsqueeze(1)
    return torch.clamp(vals, min=0.0).max(dim=2).values
