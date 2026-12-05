"""Condition encoder: polygon half-spaces + star controls -> embedding.

Two pooling modes:

``global`` (spec 4.1 baseline)
    shared edge MLP + masked mean/max pooling over edges.

``per_direction`` (default)
    the same shared edge MLP, but the pooled statistics are computed *per star
    direction* ``u_k = (cos(θ + kπ/5), sin(θ + kπ/5))``, ``k = 0..9``.  For every
    direction the masked max/mean over edges is kept separately, so the
    embedding can represent "which face is extreme along direction k" — the
    quantity the target star actually depends on.  A single global pool cannot:
    it keeps only order-invariant statistics of the edge set and throws away the
    edge↔direction pairing.

Global features (all scale-free, spec 4.1):
    c_x / canvas, c_y / canvas, r_in / canvas, edge_count / 32,
    sin(theta), cos(theta), alpha, area / canvas^2

No formula of the target is hand-coded: the encoder only receives the polygon
half-spaces and the star controls, and learns the mapping.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

GLOBAL_FEATURES = (
    "center_x",
    "center_y",
    "inradius",
    "edge_frac",
    "sin_theta",
    "cos_theta",
    "alpha",
    "area_frac",
    "star_center_x",
    "star_center_y",
)
N_GLOBAL = len(GLOBAL_FEATURES)
N_EDGE = 3

#: indices of the star controls inside the global feature vector
CONTEXT_KEYS = ("sin_theta", "cos_theta", "alpha")
CONTEXT_IDX = [GLOBAL_FEATURES.index(k) for k in CONTEXT_KEYS]
N_CONTEXT = len(CONTEXT_IDX)


def _mlp(n_in: int, n_hidden: int, n_out: int, n_layers: int = 2, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = n_in
    for _ in range(n_layers):
        layers += [nn.Linear(last, n_hidden), nn.SiLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        last = n_hidden
    layers.append(nn.Linear(last, n_out))
    return nn.Sequential(*layers)


class ConditionEncoder(nn.Module):
    def __init__(
        self,
        cond_dim: int = 256,
        edge_hidden: int = 128,
        global_hidden: int = 128,
        n_edge_layers: int = 2,
        n_global_layers: int = 2,
        dropout: float = 0.0,
        n_global: int = N_GLOBAL,
        n_edge: int = N_EDGE,
        pool_mode: str = "per_direction",
        n_directions: int = 10,
        direction_hidden: int = 64,
        use_context: bool = True,
    ) -> None:
        super().__init__()
        if pool_mode not in ("global", "per_direction"):
            raise ValueError(f"unknown pool_mode {pool_mode!r}")
        self.pool_mode = pool_mode
        self.use_context = use_context
        self.n_directions = n_directions
        self.edge_hidden = edge_hidden

        if pool_mode == "global":
            in_dim = n_edge + (N_CONTEXT if use_context else 0)
            self.edge_mlp = _mlp(in_dim, edge_hidden, edge_hidden, n_edge_layers, dropout)
            pooled_dim = 2 * edge_hidden
        else:
            # per (edge, direction) features
            in_dim = n_edge + 2 + (N_CONTEXT if use_context else 0)
            self.edge_mlp = _mlp(in_dim, direction_hidden, direction_hidden, n_edge_layers, dropout)
            self.edge_mean_mlp = _mlp(in_dim, direction_hidden, direction_hidden, n_edge_layers, dropout)
            pooled_dim = n_directions * 2 * direction_hidden + 2 * direction_hidden
        self.global_mlp = _mlp(n_global, global_hidden, global_hidden, n_global_layers, dropout)
        self.out = nn.Sequential(
            nn.Linear(pooled_dim + global_hidden, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_dim = cond_dim

    # ------------------------------------------------------------------ util
    def _star_directions(self, globals_: torch.Tensor) -> torch.Tensor:
        """(B, K, 2) unit vectors u_k = (cos(θ+kπ/5), sin(θ+kπ/5))."""
        sin_t = globals_[:, GLOBAL_FEATURES.index("sin_theta")]
        cos_t = globals_[:, GLOBAL_FEATURES.index("cos_theta")]
        k = torch.arange(self.n_directions, device=globals_.device, dtype=globals_.dtype)
        ang = k * (math.pi / 5.0)
        ck, sk = torch.cos(ang), torch.sin(ang)
        # cos(θ+φ) = cosθ cosφ − sinθ sinφ ; sin(θ+φ) = sinθ cosφ + cosθ sinφ
        ux = cos_t[:, None] * ck[None, :] - sin_t[:, None] * sk[None, :]
        uy = sin_t[:, None] * ck[None, :] + cos_t[:, None] * sk[None, :]
        return torch.stack([ux, uy], dim=-1)

    @staticmethod
    def _masked_pool(h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked mean/max over the edge axis (dim=-2); mask is (..., M, 1)."""
        counts = mask.sum(dim=-2, keepdim=True).clamp(min=1.0)  # (..., 1, 1)
        mean = ((h * mask).sum(dim=-2, keepdim=True) / counts).squeeze(-2)  # (..., H)
        neg_fill = torch.where(mask > 0, torch.zeros_like(h), torch.full_like(h, torch.finfo(h.dtype).min))
        pooled_max = (h + neg_fill).max(dim=-2).values  # (..., H)
        return mean, pooled_max

    # --------------------------------------------------------------- forward
    def forward(self, edge_feats: torch.Tensor, edge_mask: torch.Tensor, globals_: torch.Tensor) -> torch.Tensor:
        """edge_feats (B, M, 3), edge_mask (B, M) bool, globals (B, G)."""
        if edge_mask.dtype != edge_feats.dtype:
            edge_mask = edge_mask.to(edge_feats.dtype)
        b, m, _ = edge_feats.shape
        ctx = globals_[:, CONTEXT_IDX] if self.use_context else None  # (B, 3)

        if self.pool_mode == "global":
            feats = edge_feats
            if ctx is not None:
                feats = torch.cat([feats, ctx[:, None, :].expand(-1, m, -1)], dim=-1)
            h = self.edge_mlp(feats) * edge_mask.unsqueeze(-1)
            mean, pooled_max = self._masked_pool(h, edge_mask.unsqueeze(-1))
            pooled = torch.cat([mean, pooled_max], dim=-1)
        else:
            u = self._star_directions(globals_)  # (B, K, 2)
            k = self.n_directions
            feats = edge_feats[:, None, :, :].expand(-1, k, -1, -1)  # (B,K,M,3)
            dirs = u[:, :, None, :].expand(-1, -1, m, -1)  # (B,K,M,2)
            parts = [feats, dirs]
            if ctx is not None:
                parts.append(ctx[:, None, None, :].expand(-1, k, m, -1))
            h = torch.cat(parts, dim=-1)  # (B,K,M,feat)
            mask = edge_mask[:, None, :, None].expand(-1, k, -1, 1)
            h_max = self.edge_mlp(h) * mask
            h_mean = self.edge_mean_mlp(h) * mask
            mean_k, max_k = self._masked_pool(h_max, mask)  # (B,K,hidden)
            mean2_k, _ = self._masked_pool(h_mean, mask)
            # global mean/max over edges too (cheap summary of the whole edge set)
            pooled = torch.cat(
                [mean_k.flatten(1), max_k.flatten(1), mean2_k.mean(dim=1), mean2_k.max(dim=1).values],
                dim=-1,
            )

        g = self.global_mlp(globals_)
        return self.out(torch.cat([pooled, g], dim=-1))
