"""Small MLP denoiser for 20-dimensional star vertices (spec 4.2)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class TimestepEmbedding(nn.Module):
    def __init__(self, time_dim: int = 64, emb_dim: int = 256, max_period: float = 10000.0) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.max_period = max_period
        half = time_dim // 2
        self.register_buffer(
            "freqs", torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half),
            persistent=False,
        )
        self.mlp = nn.Sequential(nn.Linear(time_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float().unsqueeze(-1) * self.freqs.to(t.device).unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class ResidualMLPBlock(nn.Module):
    """FiLM-conditioned residual block: h <- h + MLP(h, emb)."""

    def __init__(self, hidden: int, emb_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.lin1 = nn.Linear(hidden, hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.act = nn.SiLU()
        self.film = nn.Linear(emb_dim, 2 * hidden)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.zeros_(self.lin2.weight)
        nn.init.zeros_(self.lin2.bias)

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(emb).chunk(2, dim=-1)
        x = self.norm(h)
        x = self.lin1(x) * (1.0 + scale) + shift
        x = self.act(x)
        x = self.drop(x)
        x = self.lin2(x)
        return h + x


class MLPDenoiser(nn.Module):
    """eps_theta(Z_t, t, cond(P, theta, alpha)) for a 20-dim diffusion variable."""

    def __init__(
        self,
        data_dim: int = 20,
        cond_dim: int = 256,
        hidden: int = 256,
        n_blocks: int = 6,
        time_dim: int = 64,
        emb_dim: int | None = None,
        dropout: float = 0.0,
        use_gauge_time_condition: bool = False,
    ) -> None:
        super().__init__()
        emb_dim = emb_dim or hidden
        self.data_dim = data_dim
        self.temb = TimestepEmbedding(time_dim, emb_dim)
        self.cemb = nn.Sequential(nn.Linear(cond_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.use_gauge_time_condition = bool(use_gauge_time_condition)
        self.gemb = (
            nn.Sequential(nn.Linear(1, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
            if self.use_gauge_time_condition
            else None
        )
        self.inp = nn.Linear(data_dim, hidden)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden, emb_dim, dropout) for _ in range(n_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, data_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond_emb: torch.Tensor,
        gauge_progress: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """eps prediction; ``gauge_progress`` (= r_t in [0, 1]) only when the flag is on."""
        emb = self.temb(t) + self.cemb(cond_emb)
        if self.use_gauge_time_condition:
            if gauge_progress is None:
                raise ValueError(
                    "this denoiser was built with use_gauge_time_condition=True and needs "
                    "gauge_progress (r_t) on every call"
                )
            emb = emb + self.gemb(gauge_progress.reshape(-1, 1).to(dtype=emb.dtype, device=emb.device))
        elif gauge_progress is not None:
            raise ValueError(
                "gauge_progress was given but this denoiser was built without "
                "use_gauge_time_condition; the static Gauge model takes no time-varying input"
            )
        h = self.inp(x)
        for block in self.blocks:
            h = block(h, emb)
        return self.out(self.out_norm(h))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
