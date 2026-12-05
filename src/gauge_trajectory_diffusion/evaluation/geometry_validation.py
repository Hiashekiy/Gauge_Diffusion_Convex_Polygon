"""Safety verification of a sampled trajectory against its point-wise constraints.

Three independent checks, with different strength:

* **corridors** — ``x_i ∈ P_i ⊆ C_i`` together with convexity of ``C_i`` proves the
  whole segment lies in ``C_i``; the sampled check here only confirms it.
* **map clearance** — the SDF is evaluated at sub-cell spacing (half the map resolution
  by default) plus both endpoints.  That is a dense sampling of a continuous field, so
  it can miss an obstacle thinner than the sample step; the occupancy traversal below is
  the exact check on the raster.
* **occupancy** — Amanatides-Woo cell traversal visits every raster cell the segment
  passes through, so a one-cell obstacle between two sample points is still found.  This
  is exact with respect to the rasterised map, not with respect to the real world.
"""

from __future__ import annotations

import math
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
#: collision sampling step, as a fraction of the map resolution
DEFAULT_COLLISION_SPACING_FRACTION = 0.5
#: two axis crossings closer than this are one corner event, not two crossings
_TIE_EPS = 1e-12


@dataclass
class SafetyReport:
    point_max_violation: float
    corridor_max_violation: float
    segment_max_violation: float
    min_inradius: float
    endpoint_error: float
    min_sdf: float
    required_clearance: float = 0.0
    occupancy_hits: int = 0
    leaves_map: bool = False
    collision_spacing: float = 0.0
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
        return (
            self.min_sdf >= self.required_clearance - DEFAULT_TOLERANCE
            and self.occupancy_hits == 0
            and not self.leaves_map
        )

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
            "required_clearance": self.required_clearance,
            "occupancy_hits": self.occupancy_hits,
            "leaves_map": self.leaves_map,
            "collision_spacing": self.collision_spacing,
            "issues": list(self.issues),
        }


def _adaptive_points(a: np.ndarray, b: np.ndarray, spacing: float) -> np.ndarray:
    """Points along one segment, at most ``spacing`` apart, excluding both endpoints."""
    length = float(np.linalg.norm(b - a))
    count = max(1, int(math.ceil(length / max(spacing, 1e-12))))
    taus = (np.arange(count) + 0.5) / count
    return a[None, :] * (1.0 - taus)[:, None] + b[None, :] * taus[:, None]


def _fixed_points(a: np.ndarray, b: np.ndarray, samples: int) -> np.ndarray:
    """Interior points of one segment at a fixed count (endpoints are checked separately)."""
    if samples <= 0:
        return np.empty((0, 2))
    taus = np.linspace(0.0, 1.0, int(samples) + 2)[1:-1]
    return a[None, :] * (1.0 - taus)[:, None] + b[None, :] * taus[:, None]


def _world_to_pixel(p: np.ndarray, geom: MapGeometry) -> tuple[float, float]:
    """Continuous pixel coordinates, the inverse of ``MapGeometry.pixel_to_physical``."""
    col = (float(p[0]) - geom.origin_x) / geom.resolution - 0.5
    row = geom.height - 0.5 - (float(p[1]) - geom.origin_y) / geom.resolution
    return col, row


def segment_occupancy_hit(
    occupancy, p0: np.ndarray, p1: np.ndarray, geom: MapGeometry
) -> tuple[bool, bool]:
    """Traverse every raster cell the segment crosses; returns ``(hit, leaves_map)``.

    Amanatides-Woo stepping, so the result does not depend on a sampling step: an
    obstacle one cell wide is detected even when both endpoints sit in free space.

    Corner rule: when the segment passes exactly through a cell corner, the two axis
    crossings are simultaneous and the path touches four cells.  Stepping only one axis
    would make the outcome depend on floating-point tie-breaking and differ between a
    segment and its mirror image.  The rule here is conservative and direction-free: a
    corner contact counts as a collision if *any* of the eight cells around that corner is
    occupied, then both axes are stepped.  Checking only the cells ahead would still be
    asymmetric, because reversing a path (which is what mirroring does) turns "ahead" into
    "behind".
    """
    occ = np.asarray(occupancy)
    if occ.ndim == 4:
        occ = occ[0, 0]
    elif occ.ndim == 3:
        occ = occ[0]
    if occ.ndim != 2:
        raise ValueError(f"occupancy must be (H, W) up to (1, 1, H, W), got {occ.shape}")
    height, width = occ.shape

    col0, row0 = _world_to_pixel(p0, geom)
    col1, row1 = _world_to_pixel(p1, geom)
    # cell (r, c) covers u in [c, c+1], v in [r, r+1]
    u0, v0 = col0 + 0.5, row0 + 0.5
    u1, v1 = col1 + 0.5, row1 + 0.5

    c, r = int(math.floor(u0)), int(math.floor(v0))
    step_c = 1 if u1 > u0 else -1
    step_r = 1 if v1 > v0 else -1
    du, dv = abs(u1 - u0), abs(v1 - v0)

    inf = float("inf")
    if du > 0.0:
        t_max_u = ((c + 1 - u0) if step_c > 0 else (u0 - c)) / du
        t_delta_u = 1.0 / du
    else:
        t_max_u, t_delta_u = inf, inf
    if dv > 0.0:
        t_max_v = ((r + 1 - v0) if step_r > 0 else (v0 - r)) / dv
        t_delta_v = 1.0 / dv
    else:
        t_max_v, t_delta_v = inf, inf

    for _ in range(2 * (height + width) + 4):
        if not (0 <= r < height and 0 <= c < width):
            return False, True
        if occ[r, c]:
            return True, False
        if min(t_max_u, t_max_v) > 1.0:
            # No cell boundary is crossed again before the segment ends.  Terminating on
            # the parameter rather than on "reached the end cell" matters when an endpoint
            # lies exactly on a cell boundary: floor() would name the cell on the far side,
            # which the monotone traversal never reaches, and the loop would run off the map.
            return False, False
        if t_max_u < t_max_v - _TIE_EPS:
            c += step_c
            t_max_u += t_delta_u
        elif t_max_v < t_max_u - _TIE_EPS:
            r += step_r
            t_max_v += t_delta_v
        else:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < height and 0 <= nc < width and occ[nr, nc]:
                        return True, False
            c += step_c
            r += step_r
            t_max_u += t_delta_u
            t_max_v += t_delta_v
    return False, False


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
    robot_radius: float = 0.0,
    occupancy=None,
    collision_spacing: float | None = None,
    segment_samples: int | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    require_occupancy: bool = False,
) -> SafetyReport:
    """Check points, shared corridors, segments, endpoints, map clearance and occupancy.

    A point inside ``P_i`` is not on its own a safety proof: the guarantee comes from
    ``x_i ∈ P_i ⊆ C_i`` and ``x_{i+1} ∈ P_{i+1} ⊆ C_i`` together with convexity of
    ``C_i``.  This function therefore checks the segment against the *shared* corridor,
    not only the endpoints against their own polygons.

    ``safe_clearance`` and ``robot_radius`` are added into one required distance, because
    an SDF computed on the raw obstacles does not know how large the robot is.  Pass the
    robot radius explicitly or pre-inflate the map; the default of zero only says that
    the body is treated as a point.

    ``require_occupancy`` turns "the raster check was requested but not supplied" into an
    error instead of a silent downgrade to SDF sampling.
    """
    if require_occupancy and occupancy is None:
        raise ValueError(
            "occupancy traversal was requested but no occupancy raster was supplied"
        )
    points = np.asarray(trajectory, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"trajectory must be (N, 2), got {points.shape}")
    n = points.shape[0]
    if len(corridors) != n - 1:
        raise ValueError(f"need {n - 1} corridors for {n} points, got {len(corridors)}")
    endpoints = np.asarray(start_goal, dtype=np.float64).reshape(2, 2)
    required = float(safe_clearance) + float(robot_radius)
    spacing = (
        float(collision_spacing)
        if collision_spacing is not None
        else DEFAULT_COLLISION_SPACING_FRACTION * float(geom.resolution)
    )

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
        if segment_samples is None:
            dense = _adaptive_points(points[index], points[index + 1], spacing)
        else:
            dense = _fixed_points(points[index], points[index + 1], segment_samples)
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

    dense_segments = [
        _adaptive_points(points[i], points[i + 1], spacing) for i in range(n - 1)
    ]
    dense = np.concatenate(
        [points[None]] + [seg[None] for seg in dense_segments if seg.size], axis=1
    )
    values, _inside = sdf_with_outside_continuation(
        _sdf_tensor(sdf, geom), torch.as_tensor(dense, dtype=torch.float32), geom
    )
    min_sdf = float(values.min())
    if min_sdf < required - tolerance:
        issues.append(
            f"trajectory clears only {min_sdf:.4f} m of the obstacles, needs {required:.4f} m"
        )

    occupancy_hits = 0
    leaves_map = False
    if occupancy is not None:
        for index in range(n - 1):
            hit, outside = segment_occupancy_hit(
                occupancy, points[index], points[index + 1], geom
            )
            occupancy_hits += int(hit)
            leaves_map = leaves_map or bool(outside)
        if occupancy_hits:
            issues.append(f"{occupancy_hits} segment(s) cross an occupied cell")
        if leaves_map:
            issues.append("a segment leaves the map")

    return SafetyReport(
        point_max_violation=point_max,
        corridor_max_violation=corridor_max,
        segment_max_violation=segment_max,
        min_inradius=min_inradius,
        endpoint_error=endpoint_error,
        min_sdf=min_sdf,
        required_clearance=required,
        occupancy_hits=occupancy_hits,
        leaves_map=leaves_map,
        collision_spacing=spacing,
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
