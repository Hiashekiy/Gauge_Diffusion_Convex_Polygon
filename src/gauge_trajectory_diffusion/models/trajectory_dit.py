"""Trajectory DiT: self-attention over the path, cross-attention over the map, AdaLN-Zero.

Every block applies three modulated residual branches in order:

    x = x + gate_msa   * SelfAttn (LN(x) * (1 + scale_msa)   + shift_msa)
    x = x + gate_cross * CrossAttn(LN(x) * (1 + scale_cross) + shift_cross, ctx)
    x = x + gate_mlp   * MLP      (LN(x) * (1 + scale_mlp)   + shift_mlp)

The nine modulation vectors come from a single linear layer driven by
``c_t = e_t + e_g`` (diffusion timestep plus Gauge progress), and that layer's weights
are zero-initialised, so at initialisation every block is the identity and the network
predicts zero noise — the standard AdaLN-Zero start.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .embeddings import sinusoidal_1d


class ConditionEmbedding(nn.Module):
    """``c_t = MLP(PE(t)) + MLP(r_t)``, with ``r_t`` the Gauge progress in ``[0, 1]``."""

    def __init__(self, dim: int = 256, time_dim: int = 128) -> None:
        super().__init__()
        self.time_dim = int(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.gauge_mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        # Keyed conditioning for the label's own frame.  Both maps start at zero so a
        # checkpoint trained on one frame keeps its exact behaviour when they are unused.
        self.next_time_mlp = nn.Sequential(
            nn.Linear(time_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.next_gauge_mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        for mlp in (self.next_time_mlp, self.next_gauge_mlp):
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)

    def forward(
        self,
        t: torch.Tensor,
        progress: torch.Tensor,
        *,
        t_next: torch.Tensor | None = None,
        progress_next: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if t.dim() != 1:
            raise ValueError(f"t must be (B,), got {tuple(t.shape)}")
        if progress.shape != t.shape:
            raise ValueError(f"progress must be {tuple(t.shape)}, got {tuple(progress.shape)}")
        pe = sinusoidal_1d(t.to(torch.float32), self.time_dim).to(progress.dtype)
        out = self.time_mlp(pe) + self.gauge_mlp(progress.unsqueeze(-1))
        if t_next is None and progress_next is None:
            return out
        if t_next is None or progress_next is None:
            raise ValueError("t_next and progress_next must be given together")
        if t_next.shape != t.shape or progress_next.shape != t.shape:
            raise ValueError(
                f"t_next and progress_next must be {tuple(t.shape)}, got "
                f"{tuple(t_next.shape)} and {tuple(progress_next.shape)}"
            )
        pe_next = sinusoidal_1d(t_next.to(torch.float32), self.time_dim).to(progress.dtype)
        return (
            out
            + self.next_time_mlp(pe_next)
            + self.next_gauge_mlp(progress_next.unsqueeze(-1))
        )


class DiTBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, ff_mult: int, cond_dim: int) -> None:
        super().__init__()
        if hidden % heads:
            raise ValueError(f"hidden {hidden} is not divisible by heads {heads}")
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(hidden, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, ff_mult * hidden),
            nn.GELU(),
            nn.Linear(ff_mult * hidden, hidden),
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 9 * hidden))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def _modulate(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        params = self.modulation(cond).reshape(x.shape[0], 9, x.shape[-1])
        shift_msa, scale_msa, gate_msa = params[:, 0], params[:, 1], params[:, 2]
        shift_cross, scale_cross, gate_cross = params[:, 3], params[:, 4], params[:, 5]
        shift_mlp, scale_mlp, gate_mlp = params[:, 6], params[:, 7], params[:, 8]

        q = self._modulate(self.norm1(x), shift_msa, scale_msa)
        h, _ = self.self_attn(q, q, q, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * h

        h, _ = self.cross_attn(
            self._modulate(self.norm2(x), shift_cross, scale_cross),
            ctx,
            ctx,
            need_weights=False,
        )
        x = x + gate_cross.unsqueeze(1) * h

        x = x + gate_mlp.unsqueeze(1) * self.mlp(self._modulate(self.norm3(x), shift_mlp, scale_mlp))
        return x


class TrajectoryDiT(nn.Module):
    """``(B, N, hidden)`` trajectory tokens + map context -> ``(B, N, out_dim)`` noise."""

    def __init__(
        self,
        hidden: int = 256,
        layers: int = 8,
        heads: int = 8,
        ff_mult: int = 4,
        cond_dim: int = 256,
        out_dim: int = 2,
        time_dim: int = 128,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.out_dim = int(out_dim)
        self.cond = ConditionEmbedding(cond_dim, time_dim)
        self.blocks = nn.ModuleList(
            [DiTBlock(hidden, heads, ff_mult, cond_dim) for _ in range(layers)]
        )
        self.norm_out = nn.LayerNorm(hidden, elementwise_affine=False)
        self.head = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        t: torch.Tensor,
        progress: torch.Tensor,
        context: torch.Tensor,
        *,
        t_next: torch.Tensor | None = None,
        progress_next: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tokens.dim() != 3 or tokens.shape[-1] != self.hidden:
            raise ValueError(
                f"trajectory tokens must be (B, N, {self.hidden}), got {tuple(tokens.shape)}"
            )
        if context.dim() != 3 or context.shape[-1] != self.hidden:
            raise ValueError(
                f"context must be (B, M, {self.hidden}), got {tuple(context.shape)}"
            )
        cond = self.cond(
            t, progress, t_next=t_next, progress_next=progress_next
        ).to(tokens.dtype)
        h = tokens
        for block in self.blocks:
            h = block(h, cond, context)
        return self.head(self.norm_out(h))
