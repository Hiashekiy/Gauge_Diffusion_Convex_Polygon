"""Physical-space GT-fitting loss, evaluated through the *static* Gauge decode.

The one-shot estimate ``x̂0`` is rebuilt from ``q_t`` and the predicted noise, decoded
with ``lambda = 1``, and compared with the GT points.  ``lambda = 1`` is deliberate: this
term supervises the trajectory that is finally delivered, not the intermediate pre-image
at the current timestep.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .epsilon_loss import masked_mean


def predict_q0(diffusion, q_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """``q̂0 = (q_t - sqrt(1 - ābar_t) ε̂) / sqrt(ābar_t)`` in the standardised latent space."""
    return diffusion.predict_x0_from_eps(q_t, t, eps)


def huber_per_point(x_hat: torch.Tensor, x_gt: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """Per-point Huber sum over the two coordinates, shape ``(B, N)``."""
    if x_hat.shape != x_gt.shape:
        raise ValueError(f"x_hat {tuple(x_hat.shape)} and x_gt {tuple(x_gt.shape)} differ")
    return F.huber_loss(x_hat, x_gt, reduction="none", delta=float(delta)).sum(dim=-1)


def trajectory_huber(
    x_hat: torch.Tensor,
    x_gt: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor | None = None,
    delta: float = 1.0,
) -> torch.Tensor:
    """Masked (optionally per-sample weighted) Huber loss of a decoded trajectory."""
    per_point = huber_per_point(x_hat, x_gt, delta)
    if weight is None:
        return masked_mean(per_point, mask)
    if weight.shape != (x_hat.shape[0],):
        raise ValueError(f"weight must be ({x_hat.shape[0]},), got {tuple(weight.shape)}")
    weight = weight.to(per_point.dtype)
    m = mask.to(per_point.dtype)
    denom = (m * weight.unsqueeze(1)).sum()
    if float(denom) <= 0.0:
        raise ValueError("weighted mask selects no valid point")
    return (per_point * m * weight.unsqueeze(1)).sum() / denom
