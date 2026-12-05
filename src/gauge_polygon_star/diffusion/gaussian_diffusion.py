"""Gaussian diffusion schedules (cosine by default, spec 4.5)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def cosine_betas(num_timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal cosine schedule."""
    steps = num_timesteps + 1
    t = torch.linspace(0, num_timesteps, steps, dtype=torch.float64) / num_timesteps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 1e-8, 0.999).float()


def linear_betas(num_timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)


def _extract(arr: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
    out = arr.to(t.device)[t]
    while out.dim() < ndim:
        out = out.unsqueeze(-1)
    return out


@dataclass
class GaussianDiffusion:
    """DDPM forward process + Gaussian-posterior quantities.

    ``abar_min`` clamps ``alphas_cumprod`` from below (Improved-DDPM convention).
    The cosine schedule drives ``abar[T-1]`` to ~1e-9, which makes the first
    DDIM step divide by ``sqrt(abar) ~ 5e-5`` and destroys the trajectory; with
    the clamp ``abar[T-1] = abar_min`` the first step is well conditioned.  The
    clamp is applied identically during training and sampling.
    """

    num_timesteps: int = 1000
    schedule: str = "cosine"
    cosine_s: float = 0.008
    beta_start: float = 1e-4
    beta_end: float = 0.02
    abar_min: float = 1e-3
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.schedule == "cosine":
            betas = cosine_betas(self.num_timesteps, self.cosine_s)
        elif self.schedule == "linear":
            betas = linear_betas(self.num_timesteps, self.beta_start, self.beta_end)
        else:
            raise ValueError(f"unknown schedule {self.schedule!r}")
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alphas_cumprod = torch.clamp(
            torch.cumprod(self.alphas, dim=0), min=float(self.abar_min)
        )
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=torch.float32), self.alphas_cumprod[:-1]]
        )
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1.0)
        self.posterior_variance = betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )
        self.posterior_mean_coef1 = (
            betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )

    # ------------------------------------------------------------------ fwd
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ndim = x0.dim()
        return (
            _extract(self.sqrt_alphas_cumprod, t, ndim) * x0
            + _extract(self.sqrt_one_minus_alphas_cumprod, t, ndim) * noise
        )

    def predict_x0_from_eps(self, xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        ndim = xt.dim()
        return (
            _extract(self.sqrt_recip_alphas_cumprod, t, ndim) * xt
            - _extract(self.sqrt_recipm1_alphas_cumprod, t, ndim) * eps
        )

    def eps_from_x0(self, xt: torch.Tensor, t: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        ndim = xt.dim()
        return (xt - _extract(self.sqrt_alphas_cumprod, t, ndim) * x0) / _extract(
            self.sqrt_one_minus_alphas_cumprod, t, ndim
        )

    def to(self, device) -> "GaussianDiffusion":
        for name, value in list(vars(self).items()):
            if isinstance(value, torch.Tensor):
                setattr(self, name, value.to(device))
        self.device = str(device)
        return self

    def config(self) -> dict:
        return {
            "num_timesteps": self.num_timesteps,
            "schedule": self.schedule,
            "cosine_s": self.cosine_s,
            "beta_start": self.beta_start,
            "beta_end": self.beta_end,
            "abar_min": self.abar_min,
        }
