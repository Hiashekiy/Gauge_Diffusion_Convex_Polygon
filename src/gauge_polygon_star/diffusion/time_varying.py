"""The per-call preprocessing of the time-varying Gauge method.

One denoiser call is a chain of four exact maps, and the diffusion state never
leaves the latent space:

    q_t                       standardised latent state (what DDPM / DDIM propagate)
      -> latent_scaler.denorm -> z_t                 physical latent, arbitrary far away
      -> F_{P, lambda_t}      -> x_t                 inside P_{lambda_t}
      -> gauge_input_scaler.norm -> u_t              zero-mean / unit-std physical pre-image
      -> eps_theta(u_t, t, r_t, h_P)                 predicts the *latent* Gaussian eps

The prediction target stays the latent Gaussian noise ``eps``: the network sees a
well-scaled physical picture, but the diffusion arithmetic is untouched, so the
DDPM forward process and the DDIM update formula keep their exact previous form.
``r_t = log(lambda_t) / log(lambda_max)`` is the extra conditioning scalar, in
``[0, 1]``, which tells the network how much the map contracted this step.

The final decode from ``q_0`` uses the static map ``F_P`` (i.e. ``lambda = 1``); this module
is only about the interior of the trajectory.
"""

from __future__ import annotations

import math

import torch

from ..geometry.polygon import CANVAS_SIZE
from ..geometry import gauge_torch
from .gauge_schedule import GaugeSchedule

METHOD = "gauge_time_varying"


def gauge_progress_from_lambda(lam: torch.Tensor, lambda_max: float) -> torch.Tensor:
    """``log(lambda) / log(lambda_max)``, shape as ``lam``, in ``[0, 1]`` for a valid schedule."""
    if lambda_max < 1.0 or not math.isfinite(lambda_max):
        raise ValueError(f"lambda_max must be finite and >= 1, got {lambda_max!r}")
    lam = torch.as_tensor(lam)
    if lambda_max == 1.0:
        if not bool((lam == 1.0).all()):
            raise ValueError(
                "lambda_max == 1 means every lambda_t must be 1, got "
                f"[{float(lam.min()):.6g}, {float(lam.max()):.6g}]"
            )
        return torch.zeros_like(lam, dtype=torch.get_default_dtype())
    return torch.log(lam.double()) / math.log(lambda_max)


def prepare_time_varying_gauge_input(
    q_t: torch.Tensor,
    t: torch.Tensor,
    edge_feats: torch.Tensor,
    edge_mask: torch.Tensor,
    globals_: torch.Tensor,
    latent_scaler,
    input_scaler,
    gauge_schedule: GaugeSchedule,
    canvas_size: float = CANVAS_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map the latent state ``q_t`` to the denoiser input together with its two conditionings.

    Returns ``(model_input, gauge_progress, lambda_t)`` where ``model_input`` has the shape of
    ``q_t`` and both conditionings are per-sample vectors of length ``B``.
    """
    if q_t.dim() != 3 or q_t.shape[-1] != 2:
        raise ValueError(f"q_t must be (B, K, 2), got {tuple(q_t.shape)}")
    batch = q_t.shape[0]
    if t.dim() != 1 or t.shape[0] != batch:
        raise ValueError(f"t must be (B,) with B={batch}, got {tuple(t.shape)}")
    num_timesteps = gauge_schedule.num_timesteps
    if num_timesteps is None:
        raise ValueError(
            "gauge_schedule.num_timesteps is unset: the schedule needs the total number of "
            "diffusion steps to know which lambda_t belongs to timestep t"
        )
    t_idx = t.to(torch.int64)
    if int(t_idx.min()) < 0 or int(t_idx.max()) >= num_timesteps:
        raise ValueError(
            f"timesteps must be in [0, {num_timesteps - 1}], got "
            f"[{int(t_idx.min())}, {int(t_idx.max())}]"
        )

    z_t = latent_scaler.torch_denorm(q_t)
    lam = torch.as_tensor(gauge_schedule.lambda_at(t_idx, num_timesteps), device=q_t.device)
    lam = lam.to(dtype=z_t.dtype).reshape(-1)
    x_t = gauge_torch.expanded_forward(z_t, edge_feats, edge_mask, globals_, lam, canvas_size)
    u_t = input_scaler.torch_norm(x_t)
    progress = gauge_progress_from_lambda(lam, gauge_schedule.lambda_max)
    return u_t, progress.to(dtype=q_t.dtype).reshape(-1), lam


def make_prepare_fn(
    latent_scaler,
    input_scaler,
    gauge_schedule: GaugeSchedule,
    canvas_size: float = CANVAS_SIZE,
):
    """Closure with the exact signature training, validation and sampling all use."""

    def prepare(q_t, t, edge_feats, edge_mask, globals_):
        return prepare_time_varying_gauge_input(
            q_t,
            t,
            edge_feats,
            edge_mask,
            globals_,
            latent_scaler,
            input_scaler,
            gauge_schedule,
            canvas_size,
        )

    return prepare

