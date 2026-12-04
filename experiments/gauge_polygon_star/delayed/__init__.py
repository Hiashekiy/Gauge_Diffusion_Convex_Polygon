"""Delayed polygon-conditioned Gauge diffusion (implementation plan v1.0).

One diffusion model, one trigger time ``t_m``, one randomly constructed convex
polygon frozen at ``t_m``, and one Gauge multiplier ``lambda`` that contracts
from ``19 * G_m`` down to exactly 1.

    Null -> X0_hat_m -> (S_m, P_m) -> lambda_m = 19 G_m -> lambda(t) down to 1
         -> X_final in P_m

Nothing in this package modifies the existing experiment: the original Gauge
theory (:mod:`..geometry.gauge`), DDIM sampler (:mod:`..diffusion.ddim`) and
dataset are imported and reused as-is.
"""

from __future__ import annotations

__all__ = [
    "config",
    "gauge_schedule",
    "halfspace_ops",
    "model",
    "polygon_generator",
    "sampling",
    "star_features",
]
