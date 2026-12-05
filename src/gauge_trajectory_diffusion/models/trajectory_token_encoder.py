"""Trajectory token encoder, plus the local map sampler it consumes.

    f_i = [u_{t,i}, h_{M,i}, m_i]        u_t is the *standardised Gauge state*
    h_i = MLP(f_i) + PE(i)               PE(i) is the order encoding
    H_Q (B, N, 256)

``h_{M,i}`` is sampled from the multi-scale map features at the *physical* point
``x_{t,i}`` (never at ``z_t`` or ``u_t``, which need not live in the map frame).  A point
that falls outside the map gets a fixed, learned out-of-bounds token plus a flag in
``m_i``; it is never given border features.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..utils.coordinate_transform import MapGeometry
from ..utils.map_sampling import sample_feature_maps
from .embeddings import sinusoidal_1d

DEFAULT_LOCAL_SCALES = (8, 16)


class LocalMapSampler(nn.Module):
    """Sample 1/8 and 1/16 features at physical points and fuse them to ``out_dim``."""

    def __init__(
        self,
        channels: int = 256,
        scales: tuple[int, ...] = DEFAULT_LOCAL_SCALES,
        out_dim: int = 256,
    ) -> None:
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        self.out_dim = int(out_dim)
        self.proj = nn.Sequential(
            nn.Linear(channels * len(self.scales), out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.out_of_bounds = nn.Parameter(torch.zeros(out_dim))

    def forward(
        self,
        features: dict[int, torch.Tensor],
        xy: torch.Tensor,
        geom: MapGeometry,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(local (B, N, out_dim), valid (B, N))``."""
        missing = [s for s in self.scales if s not in features]
        if missing:
            raise KeyError(f"map features are missing scales {missing}")
        stacked, valid = sample_feature_maps([features[s] for s in self.scales], xy, geom)
        local = self.proj(stacked.transpose(1, 2))
        outside = (~valid).unsqueeze(-1).to(local.dtype)
        local = local * (1.0 - outside) + self.out_of_bounds * outside
        return local, valid


class TrajectoryTokenEncoder(nn.Module):
    """Per-point token: Gauge state + local map feature + flags, plus the order code."""

    def __init__(
        self,
        hidden: int = 256,
        local_dim: int = 256,
        num_flags: int = 3,
        max_points: int = 1024,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.max_points = int(max_points)
        self.embed = nn.Sequential(
            nn.Linear(2 + local_dim + num_flags, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        pe = sinusoidal_1d(torch.arange(max_points, dtype=torch.float32), hidden)
        self.register_buffer("order_pe", pe.unsqueeze(0), persistent=False)

    def forward(
        self,
        u_t: torch.Tensor,
        local: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        if u_t.dim() != 3 or u_t.shape[-1] != 2:
            raise ValueError(f"u_t must be (B, N, 2), got {tuple(u_t.shape)}")
        b, n, _ = u_t.shape
        if n > self.max_points:
            raise ValueError(f"trajectory has {n} points, encoder supports {self.max_points}")
        if local.shape[:2] != (b, n):
            raise ValueError(f"local features must be {(b, n, self.hidden)}-like, got {tuple(local.shape)}")
        index = torch.arange(n, device=u_t.device)
        flags = torch.stack(
            [
                valid.to(u_t.dtype),
                (index == 0).to(u_t.dtype).expand(b, n),
                (index == n - 1).to(u_t.dtype).expand(b, n),
            ],
            dim=-1,
        )
        tokens = self.embed(torch.cat([u_t, local, flags], dim=-1))
        return tokens + self.order_pe[:, :n].to(tokens.dtype)
