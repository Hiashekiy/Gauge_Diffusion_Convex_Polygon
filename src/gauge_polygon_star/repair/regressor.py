"""Deterministic regression probes with matched capacity (repair Phase 3 helpers).

``FixedTimestepRegressor``
    Wraps the **unchanged** diffusion denoiser and feeds it a fixed timestep, so a
    conditional regressor has bit-for-bit the same architecture, the same condition
    encoder and exactly the same parameter count as the DDPM it is compared with
    (parameter difference = 0 %, not merely < 1 %).  The only thing that changes
    between the diffusion model and this probe is the training objective.

``TorchGaugeMap``
    A differentiable, batched ``F_P`` / ``F_P^{-1}`` over padded half-space arrays,
    used for the physical-space loss (experiment B).  It mirrors
    ``geometry.gauge.Gauge`` (same max over active faces, same formula) so the probe
    does not accidentally fit a slightly different map.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..models.denoiser import MLPDenoiser


class FixedTimestepRegressor(nn.Module):
    """cond_emb -> x0 prediction, using the DDPM denoiser with t fixed to 0."""

    def __init__(self, denoiser: MLPDenoiser, data_dim: int = 20, timestep: int = 0) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.data_dim = data_dim
        self.timestep = int(timestep)

    def forward(self, cond_emb: torch.Tensor) -> torch.Tensor:
        b = cond_emb.shape[0]
        t = torch.full((b,), self.timestep, dtype=torch.long, device=cond_emb.device)
        x_dummy = torch.zeros(b, self.data_dim, device=cond_emb.device, dtype=cond_emb.dtype)
        return self.denoiser(x_dummy, t, cond_emb)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TorchGaugeMap:
    """Batched differentiable gauge map for padded half-space arrays."""

    def __init__(self, normals: torch.Tensor, offsets: torch.Tensor, centers: torch.Tensor,
                 edge_mask: torch.Tensor, eps: float = 1e-12) -> None:
        # normals (B,M,2), offsets (B,M), centers (B,2), edge_mask (B,M) bool
        self.normals = normals
        self.offsets = offsets
        self.centers = centers
        self.mask = edge_mask
        self.d = (offsets - torch.einsum("bmj,bj->bm", normals, centers)).clamp(min=eps)

    def gauge(self, v: torch.Tensor) -> torch.Tensor:
        """g_P(v) for v of shape (B, K, 2)."""
        proj = torch.einsum("bkj,bmj->bkm", v, self.normals) / self.d[:, None, :]
        proj = proj.masked_fill(~self.mask[:, None, :], -torch.inf)
        return proj.max(dim=-1).values

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """F_P(z) for z of shape (B, K, 2)."""
        v = z - self.centers[:, None, :]
        g = self.gauge(v)
        return self.centers[:, None, :] + v / (1.0 + g.unsqueeze(-1))

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        """F_P^{-1}(x); refuses vertices whose 1 - g is below 1e-6."""
        u = x - self.centers[:, None, :]
        g = self.gauge(u)
        denom = 1.0 - g
        if bool((denom < 1e-6).any()):
            raise FloatingPointError("inverse map domain violated")
        return self.centers[:, None, :] + u / denom.unsqueeze(-1)
