"""Synthetic batches used by the forward smoke test and by the unit tests.

This is *not* the dataset builder: it fabricates a straight-ish path, a rectangular
corridor around every segment and a single circular obstacle, purely so the network,
the diffusion chain and the losses can be exercised without the real map pipeline.
"""

from __future__ import annotations

import numpy as np
import torch

from ..geometry.corridor_constraints import build_pointwise_polygons
from ..utils.coordinate_transform import MapGeometry
from .batch import TrajectoryBatch
from .trajectory_interface import build_trajectory_sample, resample_polyline


def make_synthetic_map(
    height: int = 64,
    width: int = 64,
    resolution: float = 0.05,
    obstacles: tuple[tuple[float, float, float], ...] = (),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Occupancy (1 on obstacles) and an analytic SDF (positive in free space)."""
    geom = MapGeometry(width=width, height=height, resolution=resolution)
    xs = geom.origin_x + (np.arange(width) + 0.5) * resolution
    ys = geom.origin_y + (height - np.arange(height) - 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)
    sdf = np.full((height, width), np.inf, dtype=np.float64)
    for cx, cy, radius in obstacles:
        sdf = np.minimum(sdf, np.hypot(gx - cx, gy - cy) - radius)
    if not np.isfinite(sdf).all():  # no obstacle: free space everywhere
        sdf = np.full((height, width), float(geom.span), dtype=np.float64)
    occ = np.where(sdf < 0.0, 1.0, 0.0)
    return (
        torch.as_tensor(occ, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(sdf, dtype=torch.float32).unsqueeze(0),
    )


def make_synthetic_batch(
    num_samples: int = 2,
    num_points: int = 128,
    *,
    height: int = 64,
    width: int = 64,
    resolution: float = 0.05,
    half_width: float | None = None,
    overlap: float | None = None,
    seed: int = 0,
) -> TrajectoryBatch:
    """Build a small batch with per-point polygons and a circular obstacle."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    geom = MapGeometry(width=width, height=height, resolution=resolution)
    xmin, ymin, xmax, ymax = geom.extent
    rng = np.random.default_rng(seed)

    span_x = xmax - xmin
    span_y = ymax - ymin
    hw = 0.06 * min(span_x, span_y) if half_width is None else float(half_width)
    ov = 0.5 * hw if overlap is None else float(overlap)

    occupancy, sdf = make_synthetic_map(
        height, width, resolution, ((0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.06 * span_x),)
    )

    trajectories = []
    centers = []
    normals = []
    distances = []
    masks = []
    starts = []
    for _ in range(num_samples):
        mid_x = rng.uniform(xmin + 0.2 * span_x, xmax - 0.2 * span_x)
        mid_y = rng.uniform(ymin + 0.25 * span_y, ymax - 0.25 * span_y)
        waypoints = np.array(
            [
                [xmin + 0.15 * span_x, rng.uniform(ymin + 0.2 * span_y, ymax - 0.2 * span_y)],
                [mid_x, mid_y],
                [xmax - 0.15 * span_x, rng.uniform(ymin + 0.2 * span_y, ymax - 0.2 * span_y)],
            ],
            dtype=np.float64,
        )
        sample = build_trajectory_sample(
            waypoints, num_points, half_width=hw, overlap=ov, min_inradius=1e-4
        )
        trajectories.append(sample.trajectory)
        centers.append(sample.polygons.centers)
        normals.append(sample.polygons.normals)
        distances.append(sample.polygons.distances)
        masks.append(sample.polygons.mask)
        starts.append(sample.start_goal)

    jmax = max(m.shape[1] for m in masks)
    n = num_points
    padded_normals = np.zeros((num_samples, n, jmax, 2), dtype=np.float32)
    padded_distances = np.ones((num_samples, n, jmax), dtype=np.float32)
    padded_mask = np.zeros((num_samples, n, jmax), dtype=bool)
    for i, (nm, dd, mk) in enumerate(zip(normals, distances, masks)):
        j = nm.shape[1]
        padded_normals[i, :, :j] = nm
        padded_distances[i, :, :j] = dd
        padded_mask[i, :, :j] = mk

    batch = num_samples
    return TrajectoryBatch(
        trajectory_gt=torch.as_tensor(np.stack(trajectories), dtype=torch.float32),
        polygon_center=torch.as_tensor(np.stack(centers), dtype=torch.float32),
        polygon_normals=torch.as_tensor(padded_normals, dtype=torch.float32),
        polygon_distances=torch.as_tensor(padded_distances, dtype=torch.float32),
        polygon_mask=torch.as_tensor(padded_mask, dtype=torch.bool),
        sample_mask=torch.ones((batch, n), dtype=torch.bool),
        map_occ=occupancy.expand(batch, -1, -1, -1).clone(),
        map_sdf=sdf.expand(batch, -1, -1, -1).clone(),
        start_goal=torch.as_tensor(np.stack(starts), dtype=torch.float32),
        map_meta=geom,
    )
