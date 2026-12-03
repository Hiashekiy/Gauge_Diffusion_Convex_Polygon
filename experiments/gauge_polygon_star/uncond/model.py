"""Unconditional denoiser: the network sees **only** ``(z_t, t)``.

Everything that could carry geometry into the network is gone:

* no polygon condition encoder (no edge features, no per-direction pooling),
* no theta / alpha embedding,
* no condition FiLM / additive injection — ``ResidualMLPBlock`` is now modulated
  **only** by the time embedding,
* ``forward(z_t, t)`` has exactly two required arguments.

The body (hidden width, number of residual blocks, time embedding) is inherited
from the conditional denoiser, so the Raw and Gauge variants differ only in the
space they are trained on (identical parameter count).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..models.denoiser import ResidualMLPBlock, TimestepEmbedding


class UnconditionalDenoiser(nn.Module):
    """``epsilon_phi(z_t, t)`` — no conditioning path of any kind."""

    def __init__(
        self,
        data_dim: int = 20,
        hidden: int = 512,
        n_blocks: int = 8,
        time_dim: int = 64,
        emb_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        emb_dim = emb_dim or hidden
        self.data_dim = data_dim
        self.temb = TimestepEmbedding(time_dim, emb_dim)
        self.inp = nn.Linear(data_dim, hidden)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden, emb_dim, dropout) for _ in range(n_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, data_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.temb(t)  # time is the only modulator
        h = self.inp(z_t)
        for block in self.blocks:
            h = block(h, emb)
        return self.out(self.out_norm(h))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_unconditional(cfg: dict) -> UnconditionalDenoiser:
    m = cfg["model"]
    return UnconditionalDenoiser(
        data_dim=m["data_dim"],
        hidden=m["hidden"],
        n_blocks=m["n_blocks"],
        time_dim=m["time_dim"],
        dropout=m.get("dropout", 0.0),
    )
