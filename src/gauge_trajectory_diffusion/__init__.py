"""Map-conditioned point-wise time-varying Gauge diffusion for 2-D trajectories.

Scope of this package: it builds the network, the diffusion chain, the losses, the
samplers and the safety checks for a trajectory model whose every point carries its
own convex polygon.  It deliberately does *not* train, generate checkpoints or build
the real dataset; those are follow-up rounds.

The package is a sibling of ``gauge_polygon_star`` (the pentagram experiment) and only
borrows its already verified building blocks: ``geometry.gauge`` (reference maps),
``geometry.gauge_torch`` (differentiable maps), ``GaugeSchedule``, ``CoordScaler``,
``GaussianDiffusion`` and ``ddim``.  Nothing in ``gauge_polygon_star`` is modified.

Data flow in one sentence: the diffusion state is a standardised latent trajectory
``q_t``; every denoiser call rebuilds ``z_t = denorm(q_t)``, maps each point through its
own ``F_{P_i, lambda_t}`` to a physical point ``x_t``, samples the map there, and the
DiT predicts the latent noise ``eps``.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
