"""DDIM sampling (deterministic for eta = 0).

Timestep / index conventions used here (verified against
``GaussianDiffusion``):

* ``alphas_cumprod[t]``       == ᾱ_t          = prod_{i<=t} α_i  (clamped below by ``abar_min``)
* ``alphas_cumprod_prev[t]``  == ᾱ_{t-1}      with ``prev[0] = 1``
* ``ddim_timesteps(T, S)``    == strictly decreasing sample times t_0 > t_1 > ... > t_S = 0

The DDIM transition from the current sampling time ``t`` to the **next sampling
time itself** ``t'`` is (Song et al., σ = 0)

    x̂0      = (x_t − √(1−ᾱ_t) · ε_θ(x_t, t)) / √ᾱ_t
    x_{t'}  = √ᾱ_{t'} · x̂0 + √(1 − ᾱ_{t'}) · ε_θ(x_t, t)

so the coefficient must be ᾱ_{**t'**} — *not* ᾱ_{t'−1}.  The terminal transition
to the clean sample uses the convention ᾱ = 1 (i.e. ``t_S = 0`` yields x̂0).

``alpha_prev_mode="prev_index"`` reproduces the historical (buggy) behaviour and
exists **only** so the repair report can quantify the difference on the old
checkpoints; it must not be used for new results.
"""

from __future__ import annotations

from typing import Callable

import torch

from .gaussian_diffusion import GaussianDiffusion, _extract

VALID_ALPHA_PREV_MODES = ("next_timestep", "prev_index")


def ddim_timesteps(num_timesteps: int, steps: int) -> torch.Tensor:
    """Strictly decreasing sampling times of length ``steps + 1`` ending at 0.

    ``steps = 50`` on ``num_timesteps = 1000`` gives 999, 979, …, 20, 0.
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if num_timesteps < 2:
        raise ValueError(f"num_timesteps must be >= 2, got {num_timesteps}")
    ts = torch.linspace(num_timesteps - 1, 0, steps + 1).round().long()
    if ts.numel() > 1 and not bool(torch.all(ts[1:] < ts[:-1])):
        raise ValueError(f"sampling times are not strictly decreasing: {ts.tolist()}")
    if int(ts[0]) > num_timesteps - 1 or int(ts[-1]) < 0:
        raise ValueError(f"sampling times out of range: {ts.tolist()}")
    return ts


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
    alpha_prev_mode: str = "next_timestep",
    on_step: Callable[[int, int, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Returns x0 in the (standardised) diffusion variable.

    ``denoise_fn(x, t)`` must return ε_θ for a batch of ``t`` values, where ``t``
    is the sampling time of the *current* noisy state ``x``.

    ``on_step(i, t, x0)`` (optional) receives the transition index, the sampling
    time and the one-shot estimate ``x̂0`` computed at that transition, so a
    caller can trace what the sampler predicts while it is still running.
    """
    if alpha_prev_mode not in VALID_ALPHA_PREV_MODES:
        raise ValueError(
            f"alpha_prev_mode must be one of {VALID_ALPHA_PREV_MODES}, got {alpha_prev_mode!r}"
        )
    device = torch.device(device)
    ts = ddim_timesteps(diffusion.num_timesteps, steps).to(device)
    abar_source = (
        diffusion.alphas_cumprod if alpha_prev_mode == "next_timestep"
        else diffusion.alphas_cumprod_prev
    )
    x = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    n_transitions = len(ts) - 1
    for i in range(n_transitions):
        t = ts[i].expand(shape[0])
        t_next = ts[i + 1].expand(shape[0])
        eps = denoise_fn(x, t)
        abar_t = _extract(diffusion.alphas_cumprod, t, x.dim())
        x0 = (x - torch.sqrt(1.0 - abar_t) * eps) / torch.sqrt(abar_t)
        if on_step is not None:
            on_step(i, int(ts[i]), x0)
        if i == n_transitions - 1:
            # terminal transition: ᾱ = 1 by convention -> x = x̂0 (both modes agree)
            x = x0
            break
        abar_next = _extract(abar_source, t_next, x.dim())
        sigma = (
            eta
            * torch.sqrt((1.0 - abar_next) / (1.0 - abar_t))
            * torch.sqrt(torch.clamp(1.0 - abar_t / abar_next, min=0.0))
        )
        dir_xt = torch.sqrt(torch.clamp(1.0 - abar_next - sigma**2, min=0.0)) * eps
        x = torch.sqrt(abar_next) * x0 + dir_xt
        if eta > 0:
            x = x + sigma * torch.randn(shape, generator=generator, device=device, dtype=dtype)
    return x
