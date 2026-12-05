"""Safety verification of a sampled trajectory against its point-wise constraints."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..geometry.corridor_constraints import DEFAULT_MIN_INRADIUS, HalfspaceSet
from ..geometry.pointwise_gauge import PointwisePolygons, gauge_values_numpy
from ..utils.coordinate_transform import MapGeometry
from ..utils.map_sampling import sdf_with_outside_continuation

#: a point exactly on its polygon wall counts as inside up to this slack
DEFAULT_TOLERANCE = 1e-6
#: endpoint restoration must be exact to this tolerance
ENDPOINT_TOLERANCE = 1e-4


@dataclass
class SafetyReport:
    point_max_violation: float
    corridor_max_violation: float
    segment_max_violation: float
    min_inradius: float
    endpoint_error: float
    min_sdf: float
    issues: list[str] = field(default_factory=list)

    @property
    def points_inside(self) -> bool:
        return self.point_max_violation <= DEFAULT_TOLERANCE

    @property
    def corridors_feasible(self) -> bool:
        return self.min_inradius > DEFAULT_MIN_INRADIUS

    @property
    def segments_inside(self) -> bool:
        return self.segment_max_violation <= DEFAULT_TOLERANCE

    @property
    def endpoints_ok(self) -> bool:
        return self.endpoint_error <= ENDPOINT_TOLERANCE

    @property
    def collision_free(self) -> bool:
        return self.min_sdf >= -DEFAULT_TOLERANCE

    @property
    def ok(self) -> bool:
        return (
            self.points_inside
            and self.corridors_feasible
            and self.segments_inside
            and self.endpoints_ok
            and self.collision_free
            and not self.issues
        )

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "points_inside": self.points_inside,
            "corridors_feasible": self.corridors_feasible,
            "segments_inside": self.segments_inside,
            "endpoints_ok": self.endpoints_ok,
            "collision_free": self.collision_free,
            "point_max_violation": self.point_max_violation,
            "corridor_max_violation": self.corridor_max_violation,
            "segment_max_violation": self.segment_max_violation,
            "min_inradius": self.min_inradius,
            "endpoint_error": self.endpoint_error,
            "min_sdf": self.min_sdf,
            "issues": list(self.issues),
        }


def _segment_points(a: np.ndarray, b: np.ndarray, samples: int) -> np.ndarray:
    """Interior points of one segment (endpoints are already checked separately)."""
    if samples <= 0:
        return np.empty((0, 2))
    taus = np.linspace(0.0, 1.0, int(samples) + 2)[1:-1]
    return a[None, :] * (1.0 - taus)[:, None] + b[None, :] * taus[:, None]


def _sdf_tensor(sdf, geom: MapGeometry) -> torch.Tensor:
    """Accept ``(H, W)``, ``(1, H, W)`` or ``(1, 1, H, W)`` and return the 4-D tensor."""
    t = sdf if isinstance(sdf, torch.Tensor) else torch.as_tensor(np.asarray(sdf), dtype=torch.float32)
    t = t.to(torch.float32)
    if t.dim() == 2:
        t = t[None, None]
    elif t.dim() == 3:
        t = t[None]
    elif t.dim() != 4:
        raise ValueError(f"sdf must be 2-D to 4-D, got {tuple(t.shape)}")
    if t.shape[0] != 1 or t.shape[1] != 1:
        raise ValueError(f"sdf must be single-channel and single-map, got {tuple(t.shape)}")
    if tuple(t.shape[-2:]) != (geom.height, geom.width):
        raise ValueError(
            f"sdf is {tuple(t.shape[-2:])}, the map geometry is {(geom.height, geom.width)}"
        )
    return t


def validate_trajectory(
    trajectory: np.ndarray,
    polygons: PointwisePolygons,
    corridors: list[HalfspaceSet],
    start_goal: np.ndarray,
    sdf,
    geom: MapGeometry,
    *,
    safe_clearance: float = 0.0,
    segment_samples: int = 8,
    tolerance: float = DEFAULT_TOLERANCE,
) -> SafetyReport:
    """Check points, shared corridors, segments, endpoints and map collision.

    A point inside ``P_i`` is not on its own a safety proof: the guarantee comes from
    ``x_i ∈ P_i ⊆ C_i`` and ``x_{i+1} ∈ P_{i+1} ⊆ C_i`` together with convexity of
    ``C_i``.  This function therefore checks the segment against the *shared* corridor,
    not only the endpoints against their own polygons.
    """
    points = np.asarray(trajectory, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"trajectory must be (N, 2), got {points.shape}")
    n = points.shape[0]
    if len(corridors) != n - 1:
        raise ValueError(f"need {n - 1} corridors for {n} points, got {len(corridors)}")
    endpoints = np.asarray(start_goal, dtype=np.float64).reshape(2, 2)

    issues: list[str] = []
    g = gauge_values_numpy(
        points[None],
        polygons.centers.detach().cpu().numpy(),
        polygons.normals.detach().cpu().numpy(),
        polygons.distances.detach().cpu().numpy(),
        polygons.mask.detach().cpu().numpy(),
    )[0]
    point_max = float(np.max(g - 1.0))
    if point_max > tolerance:
        issues.append(f"{int(np.sum(g > 1.0 + tolerance))} point(s) outside their polygon")

    corridor_max = 0.0
    min_inradius = float(np.inf)
    for index, corridor in enumerate(corridors):
        _, radius = corridor.center_inradius()
        min_inradius = min(min_inradius, float(radius))
        if radius <= DEFAULT_MIN_INRADIUS:
            issues.append(f"corridor {index} is empty or degenerate (inradius {radius:.3e})")
        pair = np.vstack([points[index], points[index + 1]])
        corridor_max = max(corridor_max, float(np.max(corridor.max_violation(pair))))
    if corridor_max > tolerance:
        issues.append("adjacent points are not both inside their shared corridor")

    segment_max = 0.0
    for index, corridor in enumerate(corridors):
        dense = _segment_points(points[index], points[index + 1], segment_samples)
        if dense.size:
            segment_max = max(segment_max, float(np.max(corridor.max_violation(dense))))
    if segment_max > tolerance:
        issues.append("a segment leaves its convex corridor")

    endpoint_error = float(
        max(
            np.linalg.norm(points[0] - endpoints[0]),
            np.linalg.norm(points[-1] - endpoints[1]),
        )
    )
    if endpoint_error > ENDPOINT_TOLERANCE:
        issues.append("start/goal are not exactly the first/last point")

    dense_segments = [_segment_points(points[i], points[i + 1], segment_samples) for i in range(n - 1)]
    dense = np.concatenate([points[None]] + [seg[None] for seg in dense_segments if seg.size], axis=1)
    values, _inside = sdf_with_outside_continuation(
        _sdf_tensor(sdf, geom), torch.as_tensor(dense, dtype=torch.float32), geom
    )
    min_sdf = float(values.min())
    if min_sdf < safe_clearance - tolerance:
        issues.append(f"trajectory enters the unsafe band (min SDF {min_sdf:.4f})")

    return SafetyReport(
        point_max_violation=point_max,
        corridor_max_violation=corridor_max,
        segment_max_violation=segment_max,
        min_inradius=min_inradius,
        endpoint_error=endpoint_error,
        min_sdf=min_sdf,
        issues=issues,
    )


def validate_batch(
    trajectories: np.ndarray,
    polygons: PointwisePolygons,
    corridor_sets: list[list[HalfspaceSet]],
    start_goals: np.ndarray,
    sdf,
    geom: MapGeometry,
    **kwargs,
) -> list[SafetyReport]:
    """Batch wrapper: one report per trajectory."""
    reports = []
    for index in range(len(trajectories)):
        reports.append(
            validate_trajectory(
                trajectories[index],
                _slice_polygons(polygons, index),
                corridor_sets[index],
                start_goals[index],
                sdf,
                geom,
                **kwargs,
            )
        )
    return reports


def _slice_polygons(polygons: PointwisePolygons, index: int) -> PointwisePolygons:
    return PointwisePolygons(
        centers=polygons.centers[index : index + 1],
        normals=polygons.normals[index : index + 1],
        distances=polygons.distances[index : index + 1],
        mask=polygons.mask[index : index + 1],
    )
