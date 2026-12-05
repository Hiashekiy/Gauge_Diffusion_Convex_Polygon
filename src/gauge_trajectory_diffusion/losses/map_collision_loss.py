"""Map-collision loss, evaluated at the *current* timestep's Gauge pre-image.

The trajectory is densified (points plus interpolated points along each segment), the SDF
is queried there, and every sample closer than ``safe_clearance`` is penalised.  Points
that leave the map are not clamped: :func:`sdf_with_outside_continuation` returns
``-distance`` there, so an escaped point keeps a gradient that pulls it back.

The pre-image used here is ``F_{P_i, lambda_t}(ẑ0)`` — the same map the network saw on
the way in.  The GT term uses ``lambda = 1`` instead; using one for the other would
supervise the wrong geometry.
"""

from __future__ import annotations

import torch

from ..utils.coordinate_transform import MapGeometry
from ..utils.map_sampling import sdf_with_outside_continuation

DEFAULT_SAMPLES_PER_SEGMENT = 4


def polyline_samples(
    x: torch.Tensor,
    mask: torch.Tensor,
    samples_per_segment: int = DEFAULT_SAMPLES_PER_SEGMENT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Densify ``x (B, N, 2)`` to ``(B, N + (N-1)*sp, 2)`` with matching validity."""
    if x.dim() != 3 or x.shape[-1] != 2:
        raise ValueError(f"x must be (B, N, 2), got {tuple(x.shape)}")
    sp = int(samples_per_segment)
    if sp < 0:
        raise ValueError(f"samples_per_segment must be >= 0, got {sp}")
    points = [x]
    valid = [mask]
    if sp > 0:
        starts, ends = x[:, :-1], x[:, 1:]
        pair_valid = mask[:, :-1] & mask[:, 1:]
        for k in range(1, sp + 1):
            tau = k / (sp + 1)
            points.append((1.0 - tau) * starts + tau * ends)
            valid.append(pair_valid)
    return torch.cat(points, dim=1), torch.cat(valid, dim=1)


def map_collision_loss(
    x: torch.Tensor,
    sdf: torch.Tensor,
    geom: MapGeometry,
    safe_clearance: float,
    mask: torch.Tensor,
    weight: torch.Tensor | None = None,
    samples_per_segment: int = DEFAULT_SAMPLES_PER_SEGMENT,
) -> torch.Tensor:
    """``mean max(0, d_safe - SDF(p))^2`` over the densified trajectory."""
    samples, valid = polyline_samples(x, mask, samples_per_segment)
    values, inside = sdf_with_outside_continuation(sdf, samples, geom)
    penalty = torch.clamp(float(safe_clearance) - values, min=0.0).pow(2)
    weights = valid.to(penalty.dtype)
    if weight is not None:
        if weight.shape != (x.shape[0],):
            raise ValueError(f"weight must be ({x.shape[0]},), got {tuple(weight.shape)}")
        weights = weights * weight.to(penalty.dtype).unsqueeze(1)
    denom = weights.sum()
    if float(denom) <= 0.0:
        raise ValueError("no valid map sample to score")
    loss = (penalty * weights).sum() / denom
    # ``inside`` is returned for callers that want to report the fraction of out-of-map
    # samples; it is not multiplied in, precisely so that escaped points stay penalised.
    _ = inside
    return loss
