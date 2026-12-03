"""DDIM sampling (deterministic for eta = 0)."""

from __future__ import annotations

from typing import Callable

import torch

from .gaussian_diffusion import GaussianDiffusion, _extract


def ddim_timesteps(num_timesteps: int, steps: int) -> torch.Tensor:
    """Descending subsequence of timesteps of length ``steps + 1`` ending at 0."""
    return torch.linspace(num_timesteps - 1, 0, steps + 1).round().long()


@torch.no_grad()
def ddim_sample(
    denoise_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    shape: tuple[int, ...],
    diffusion: GaussianDiffusion,
    steps: int = 50,
    eta: float = 0.0,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Returns x0 in the (standardised) diffusion variable.

    ``denoise_fn(x, t)`` must return eps_theta for a batch of ``t`` values.  The
    last transition uses ``abar_prev = 1``, so the returned sample is exactly the
    predicted ``x0`` of the final step.
    """
    device = torch.device(device)
    ts = ddim_timesteps(diffusion.num_timesteps, steps).to(device)
    x = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    for i in range(len(ts) - 1):
        t = ts[i].expand(shape[0])
        t_prev = ts[i + 1].expand(shape[0])
        eps = denoise_fn(x, t)
        abar_t = _extract(diffusion.alphas_cumprod, t, x.dim())
        abar_prev = _extract(diffusion.alphas_cumprod_prev, t_prev, x.dim())
        x0 = (x - torch.sqrt(1.0 - abar_t) * eps) / torch.sqrt(abar_t)
        if i == len(ts) - 2:
            x = x0
            break
        sigma = (
            eta
            * torch.sqrt((1.0 - abar_prev) / (1.0 - abar_t))
            * torch.sqrt(torch.clamp(1.0 - abar_t / abar_prev, min=0.0))
        )
        dir_xt = torch.sqrt(torch.clamp(1.0 - abar_prev - sigma**2, min=0.0)) * eps
        x = torch.sqrt(abar_prev) * x0 + dir_xt
        if eta > 0:
            x = x + sigma * torch.randn(shape, generator=generator, device=device, dtype=dtype)
    return x
