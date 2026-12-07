"""The complete denoiser: map encoder -> local map query -> token encoder -> DiT.

One call is exactly the chain the specification fixes:

    q_t -> denorm -> z_t -> point-wise Gauge F_{P_i, lambda_t} -> x_t
        -> map sampling at x_t -> trajectory tokens -> DiT -> eps_hat

and the polygon never reaches the network.  What the network can learn about the
constraint is what the Gauge map did to the trajectory state, which is the hypothesis
this prototype is built to test.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..utils.coordinate_transform import MapGeometry
from .map_encoder import DEFAULT_SCALES, MapEncoder
from .trajectory_dit import TrajectoryDiT
from .trajectory_token_encoder import DEFAULT_LOCAL_SCALES, LocalMapSampler, TrajectoryTokenEncoder


class MapConditionedTrajectoryModel(nn.Module):
    def __init__(
        self,
        hidden: int = 256,
        layers: int = 8,
        heads: int = 8,
        ff_mult: int = 4,
        map_base: int = 32,
        map_scales: tuple[int, ...] = DEFAULT_SCALES,
        local_scales: tuple[int, ...] = DEFAULT_LOCAL_SCALES,
        out_dim: int = 2,
        max_points: int = 1024,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.out_dim = int(out_dim)
        self.map_scales = tuple(int(s) for s in map_scales)
        self.local_scales = tuple(int(s) for s in local_scales)
        self.map_encoder = MapEncoder(hidden, base=map_base, scales=self.map_scales)
        self.local_sampler = LocalMapSampler(hidden, self.local_scales, hidden)
        self.token_encoder = TrajectoryTokenEncoder(hidden, hidden, 3, max_points)
        self.start_encoder = nn.Sequential(
            nn.Linear(2, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.goal_encoder = nn.Sequential(
            nn.Linear(2, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.dit = TrajectoryDiT(
            hidden=hidden,
            layers=layers,
            heads=heads,
            ff_mult=ff_mult,
            cond_dim=hidden,
            out_dim=out_dim,
        )

    def forward(
        self,
        u_t: torch.Tensor,
        x_phys: torch.Tensor,
        t: torch.Tensor,
        progress: torch.Tensor,
        occupancy: torch.Tensor,
        sdf: torch.Tensor,
        start_goal: torch.Tensor,
        geom: MapGeometry,
        valid: torch.Tensor | None = None,
        *,
        t_next: torch.Tensor | None = None,
        progress_next: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict the next frame's latent state, ``(B, N, 2)``.

        ``u_t`` is the standardised Gauge state the tokens carry; ``x_phys`` is the
        *unstandardised* Gauge pre-image used for the map query.  Passing ``u_t`` here by
        mistake still returns a tensor, which is why the two are separate arguments with
        separate shapes in every test.
        """
        if x_phys.shape != u_t.shape:
            raise ValueError(
                f"u_t and x_phys must have the same shape, got {tuple(u_t.shape)} and "
                f"{tuple(x_phys.shape)}"
            )
        encoded = self.map_encoder(occupancy, sdf, geom)
        local, inside = self.local_sampler(encoded["features"], x_phys, geom)
        mask = inside if valid is None else (valid & inside)
        tokens = self.token_encoder(u_t, local, mask)
        start = self.start_encoder(start_goal[:, 0]).unsqueeze(1)
        goal = self.goal_encoder(start_goal[:, 1]).unsqueeze(1)
        context = torch.cat([encoded["tokens"], start, goal], dim=1)
        return self.dit(
            tokens, t, progress, context, t_next=t_next, progress_next=progress_next
        )

    # ------------------------------------------------------------- bookkeeping
    def num_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def config(self) -> dict:
        return {
            "hidden": self.hidden,
            "out_dim": self.out_dim,
            "map_scales": list(self.map_scales),
            "local_scales": list(self.local_scales),
            "layers": len(self.dit.blocks),
            "num_parameters": self.num_parameters(),
        }
