"""Trajectory representation: ``N`` ordered 2-D points, resampled by arc length.

No spline, no control points, no decoder.  The model emits one point per token and the
final path is the polyline joining them, which is why the safety argument has to be
about *segments* and consecutive corridors, not about points alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.corridor_constraints import (
    DEFAULT_MIN_INRADIUS,
    HalfspaceSet,
    PolygonArrays,
    build_pointwise_polygons,
)
from ..geometry.pointwise_gauge import gauge_values_numpy, inverse_numpy

DEFAULT_NUM_POINTS = 128
SUPPORTED_NUM_POINTS = (128, 256)


class TrajectoryDataError(ValueError):
    """Raised when a trajectory, corridor list or GT point is not usable."""


def resample_polyline(points: np.ndarray, num_points: int) -> np.ndarray:
    """Uniform arc-length resampling of a polyline, keeping both endpoints exactly."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        raise TrajectoryDataError(f"points must be (K >= 2, 2), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise TrajectoryDataError("trajectory contains non-finite coordinates")
    n = int(num_points)
    if n < 2:
        raise TrajectoryDataError(f"num_points must be >= 2, got {n}")
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    length = float(seg.sum())
    if not length > 0.0:
        raise TrajectoryDataError("trajectory has zero length; cannot resample")
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, length, n)
    x = np.interp(targets, cumulative, pts[:, 0])
    y = np.interp(targets, cumulative, pts[:, 1])
    out = np.stack([x, y], axis=-1)
    out[0] = pts[0]
    out[-1] = pts[-1]
    return out


def corridors_along_polyline(
    points: np.ndarray,
    half_width: float,
    *,
    overlap: float | None = None,
) -> list[HalfspaceSet]:
    """A rectangle around every segment, extended so consecutive corridors overlap.

    The extension is what makes ``C_{i-1} ∩ C_i`` a set with non-zero area at a joint:
    two collinear rectangles that merely touch intersect in a zero-thickness slab, whose
    inradius is zero and whose Gauge map is not usable.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        raise TrajectoryDataError(f"points must be (K >= 2, 2), got {pts.shape}")
    if not float(half_width) > 0.0:
        raise TrajectoryDataError(f"half_width must be > 0, got {half_width}")
    ov = float(half_width) if overlap is None else float(overlap)
    if not ov >= 0.0:
        raise TrajectoryDataError(f"overlap must be >= 0, got {ov}")

    corridors: list[HalfspaceSet] = []
    for i in range(pts.shape[0] - 1):
        p0, p1 = pts[i], pts[i + 1]
        delta = p1 - p0
        seg = float(np.linalg.norm(delta))
        if seg <= 0.0:
            raise TrajectoryDataError(f"segment {i} has zero length")
        u = delta / seg
        e = np.array([-u[1], u[0]])
        a = p0 - ov * u
        b = p1 + ov * u
        mid = 0.5 * (a + b)
        normals = np.stack([u, -u, e, -e], axis=0)
        offsets = np.array([u @ b, -u @ a, e @ mid + half_width, -e @ mid + half_width])
        corridors.append(HalfspaceSet(normals=normals, offsets=offsets))
    return corridors


@dataclass
class TrajectorySample:
    """One training/inference sample before batching."""

    trajectory: np.ndarray  # (N, 2) physical GT points
    corridors: list[HalfspaceSet]  # (N - 1,)
    polygons: PolygonArrays  # (N, Jmax, ...)
    start_goal: np.ndarray  # (2, 2) [start, goal]

    def latent(self, *, min_denom: float = 1e-6) -> np.ndarray:
        """``Z_0 = F_P^{-1}(X_0)`` point by point, with the static ``lambda = 1`` map."""
        return inverse_numpy(
            self.trajectory,
            self.polygons.centers,
            self.polygons.normals,
            self.polygons.distances,
            self.polygons.mask,
            min_denom=min_denom,
        )

    def gauge_values(self) -> np.ndarray:
        """``g_{P_i}(x_i)``, strictly below 1 for a valid sample."""
        return gauge_values_numpy(
            self.trajectory,
            self.polygons.centers,
            self.polygons.normals,
            self.polygons.distances,
            self.polygons.mask,
        )


def build_trajectory_sample(
    gt_polyline: np.ndarray,
    num_points: int = DEFAULT_NUM_POINTS,
    *,
    corridors: list[HalfspaceSet] | None = None,
    half_width: float | None = None,
    overlap: float | None = None,
    start_goal: np.ndarray | None = None,
    min_inradius: float = DEFAULT_MIN_INRADIUS,
    max_gauge: float = 1.0,
) -> TrajectorySample:
    """Resample, build the point-wise polygons, and verify the GT stays strictly inside.

    A GT point on or outside a polygon wall is a data / corridor error: the inverse map
    is not defined there, and the specification forbids hiding that behind a clamp.
    """
    trajectory = resample_polyline(gt_polyline, num_points)
    if corridors is None:
        if half_width is None:
            raise TrajectoryDataError(
                "either corridors or half_width must be given to build the constraints"
            )
        # Corridors are indexed by *point pair*, so they must be built from the resampled
        # trajectory and not from the sparse waypoints.
        corridors = corridors_along_polyline(trajectory, half_width, overlap=overlap)
    polygons = build_pointwise_polygons(corridors, min_inradius=min_inradius)
    if polygons.centers.shape[0] != trajectory.shape[0]:
        raise TrajectoryDataError(
            f"{trajectory.shape[0]} points but {polygons.centers.shape[0]} polygons"
        )
    gauge = gauge_values_numpy(
        trajectory,
        polygons.centers,
        polygons.normals,
        polygons.distances,
        polygons.mask,
    )
    if not np.all(np.isfinite(gauge)):
        raise TrajectoryDataError("GT produced a non-finite Gauge value")
    if np.any(gauge >= max_gauge):
        worst = int(np.argmax(gauge))
        raise TrajectoryDataError(
            f"GT point {worst} is not strictly inside its polygon: g = {gauge[worst]:.6f} >= {max_gauge}"
        )
    sg = np.stack([trajectory[0], trajectory[-1]]) if start_goal is None else np.asarray(
        start_goal, dtype=np.float64
    )
    if sg.shape != (2, 2):
        raise TrajectoryDataError(f"start_goal must be (2, 2), got {sg.shape}")
    if not np.allclose(sg[0], trajectory[0], atol=1e-9) or not np.allclose(
        sg[1], trajectory[-1], atol=1e-9
    ):
        raise TrajectoryDataError("start_goal must equal the first and last trajectory points")
    return TrajectorySample(
        trajectory=trajectory, corridors=corridors, polygons=polygons, start_goal=sg
    )
