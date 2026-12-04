"""Delayed polygon-conditioned Gauge diffusion (deterministic-construction revision).

One diffusion model, one trigger time ``t_m``, one convex polygon deterministically
constructed from the predicted pentagram and frozen at ``t_m``.  DDIM runs entirely
in latent space; the Gauge decoder is applied exactly once at the end:

    Null -> Z0_hat_m -> (S_m, P_m) -> DDIM in latent space -> X_out = D_{P_m}(Z0_hat)

``lambda_m = 19 G_m`` survives only as a reported diagnostic of the cut depth
(:mod:`gauge_schedule`); it never enters the reverse process.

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
