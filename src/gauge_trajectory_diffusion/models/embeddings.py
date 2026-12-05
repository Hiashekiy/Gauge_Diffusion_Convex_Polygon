"""Sinusoidal positional encodings shared by the map and trajectory encoders."""

from __future__ import annotations

import math

import torch


def _frequencies(dim: int, device, dtype) -> torch.Tensor:
    if dim % 2:
        raise ValueError(f"encoding dimension must be even, got {dim}")
    half = dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float64)
    return torch.exp(-math.log(10000.0) * idx / max(half - 1, 1))


def sinusoidal_1d(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """``positions (...,)`` -> ``(..., dim)`` standard transformer encoding."""
    freqs = _frequencies(dim, positions.device, positions.dtype).to(positions.dtype)
    angle = positions.unsqueeze(-1) * freqs
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


def sinusoidal_2d(u: torch.Tensor, v: torch.Tensor, dim: int) -> torch.Tensor:
    """Encode a normalised 2-D position, half the channels per axis.

    ``u`` and ``v`` live in ``[0, 1]`` across the map, so the same encoder can be used
    for every feature scale: a map token at 1/8 and a map token at 1/32 that cover the
    same physical area get similar encodings, which is what "aligned with the original
    map coordinates" means in practice.
    """
    if dim % 4:
        raise ValueError(f"2-D encoding dimension must be a multiple of 4, got {dim}")
    half = dim // 2
    return torch.cat(
        [sinusoidal_1d(u, half), sinusoidal_1d(v, half)], dim=-1
    )
