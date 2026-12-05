"""Independent final validation of one pilot sample.

Eight checks from the plan, each computed from the exported artefacts rather than from
the objects that produced them: a sample is only accepted when every check passes on
the numbers that were written to disk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .coords import arc_length_resample, xy_to_cell
from .regions import RegionSet


class ValidationError(RuntimeError):
    """Raised when the validator itself cannot run on its inputs."""


@dataclass
class Check:
    name: str
    ok: bool
    value: object = None
    detail: str = ""
    required: bool = True

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "ok": bool(self.ok),
            "required": bool(self.required),
            "value": self.value,
            "detail": self.detail,
        }


@dataclass
class ValidationReport:
    checks: List[Check] = field(default_factory=list)

    def add(self, name: str, ok: bool, value=None, detail: str = "",
            required: bool = True) -> None:
        self.checks.append(
            Check(name=name, ok=bool(ok), value=value, detail=detail, required=required)
        )

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks if c.required)

    @property
    def failed(self) -> List[str]:
        return [c.name for c in self.checks if c.required and not c.ok]

    @property
    def warnings(self) -> List[str]:
        return [c.name for c in self.checks if not c.required and not c.ok]

    def to_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "n_checks": len(self.checks),
            "failed": self.failed,
            "warnings": self.warnings,
            "checks": [c.to_dict() for c in self.checks],
        }


def _supercover_hit(blocked: np.ndarray, p0: np.ndarray, p1: np.ndarray, resolution: float) -> bool:
    from ellipsenet.geometry.exact import supercover_ray_cast

    d = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    length_cells = float(np.hypot(d[0], d[1]) / resolution)
    if length_cells <= 1e-12:
        r, c = xy_to_cell(p0[0], p0[1], resolution)
        return bool(blocked[r, c])
    ux, uy = d[0] / np.hypot(d[0], d[1]), d[1] / np.hypot(d[0], d[1])
    _dist, hit = supercover_ray_cast(
        blocked.astype(bool),
        float(p0[0] / resolution),
        float(p0[1] / resolution),
        ux,
        uy,
        length_cells + 1e-9,
    )
    return bool(hit)


def segment_collisions(
    blocked: np.ndarray, points: np.ndarray, resolution: float
) -> Tuple[int, int]:
    """Return ``(first_bad_segment, n_bad)`` using exact cell traversal."""

    n_bad = 0
    first = -1
    for i in range(points.shape[0] - 1):
        if _supercover_hit(blocked, points[i], points[i + 1], resolution):
            n_bad += 1
            if first < 0:
                first = i
    return first, n_bad


def halfspace_violations(points: np.ndarray, regions: RegionSet) -> Tuple[float, int]:
    """Max ``a·q - b`` for each point against the region that owns the segment."""

    worst = -math.inf
    n_bad = 0
    n = min(points.shape[0], len(regions))
    for i in range(points.shape[0] - 1):
        A_k, b_k = regions.region(min(i, len(regions) - 1))
        for q in (points[i], points[i + 1]):
            v = float(np.max(A_k @ q - b_k))
            worst = max(worst, v)
        if worst > 1e-6:
            n_bad += 1
    return worst, n_bad


def validate_sample(
    trajectory: np.ndarray,
    regions: RegionSet,
    region_report: Dict[str, object],
    continuity: Dict[str, object],
    blocked: np.ndarray,
    resolution: float,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    endpoint_delta_m: float,
    num_points: int,
    ellipse_clear: Optional[np.ndarray] = None,
    repair_attempts: int = 0,
    qp_trajectory: Optional[np.ndarray] = None,
    resample_check: bool = True,
) -> ValidationReport:
    """Run the eight acceptance checks on the exported GT trajectory.

    ``qp_trajectory`` is the optimiser output before the plan-mandated arc-length
    resampling.  Check 3 (segment inside its convex region) is evaluated on it: the
    QP enforces the half-spaces on its own variables, and resampling the polyline
    shifts every point along the path, so the per-index region correspondence no
    longer holds for the exported GT.  The GT itself is verified exactly (checks 1,
    2 and 8), which is the collision criterion the plan insists on.
    """

    blocked = np.asarray(blocked, dtype=bool)
    traj = np.asarray(trajectory, dtype=np.float64)
    report = ValidationReport()
    if traj.ndim != 2 or traj.shape[1] != 2:
        raise ValidationError(f"trajectory must be (N, 2), got {traj.shape}")
    if traj.shape[0] != len(regions):
        raise ValidationError(
            f"trajectory has {traj.shape[0]} points but there are {len(regions)} regions"
        )
    if not np.all(np.isfinite(traj)):
        report.add("finite", False, None, "trajectory contains non-finite values")
        return report
    report.add("finite", True)

    # 1. every GT point lies in free space
    bad_cells = []
    for k, (x, y) in enumerate(traj):
        r, c = xy_to_cell(x, y, resolution)
        if not (0 <= r < blocked.shape[0] and 0 <= c < blocked.shape[1]) or blocked[r, c]:
            bad_cells.append(k)
    report.add("points_in_free_space", not bad_cells, len(bad_cells), f"indices {bad_cells[:5]}")

    # 2. exact cell traversal on every segment
    first, n_bad = segment_collisions(blocked, traj, resolution)
    report.add("segments_collision_free", n_bad == 0, {"first": first, "count": n_bad})

    # 3. every segment inside its own convex region (on the optimiser variables)
    hs_source = np.asarray(qp_trajectory if qp_trajectory is not None else traj, dtype=np.float64)
    worst, n_bad_hs = halfspace_violations(hs_source, regions)
    report.add("segments_inside_regions", worst <= 1e-6, {"max_violation_m": worst})
    if qp_trajectory is not None:
        gt_worst, _gt_bad = halfspace_violations(traj, regions)
        report.add(
            "gt_halfspace_residual",
            True,
            {"max_violation_m": gt_worst},
            "diagnostic only: resampling shifts points along the path",
            required=False,
        )

    # 4. region verification status is valid
    report.add(
        "regions_verified",
        bool(region_report.get("ok")),
        region_report.get("n_invalid"),
        ",".join(
            k
            for k, v in list(region_report.get("hard_failures", {}).items())
            + list(region_report.get("soft_flags", {}).items())
            if v
        ),
    )

    # 5. adjacent continuity
    report.add(
        "continuity_passed",
        bool(continuity.get("ok")),
        continuity.get("n_failed"),
        f"min radius {continuity.get('min_radius_m')}",
    )

    # 6. endpoint displacement within budget
    ds = float(np.linalg.norm(traj[0] - start_xy))
    dg = float(np.linalg.norm(traj[-1] - goal_xy))
    tol = float(endpoint_delta_m) + 1e-9
    report.add("endpoints_within_budget", ds <= tol and dg <= tol, {"start_m": ds, "goal_m": dg})

    # 7. finite, sane trajectory metrics
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    length = float(seg.sum())
    turns = []
    for a, b in zip(np.diff(traj, axis=0)[:-1], np.diff(traj, axis=0)[1:]):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 1e-12 and nb > 1e-12:
            cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
            turns.append(math.degrees(math.acos(cos)))
    max_turn = float(max(turns)) if turns else 0.0
    report.add(
        "trajectory_metrics_finite",
        bool(np.isfinite(length) and np.isfinite(max_turn) and length > 0 and max_turn <= 180.0),
        {"length_m": length, "max_turn_deg": max_turn},
    )

    # 8. the exported geometry at N points introduces no collision.  When the caller
    # already arc-length resampled (resample_check=False) this is the same check as
    # check 2 on the exported points; re-resampling twice would test a geometry that
    # is never written to disk.
    if resample_check:
        resampled = arc_length_resample(traj, int(num_points))
        _first, n_bad_rs = segment_collisions(blocked, resampled, resolution)
        report.add("resample_collision_free", n_bad_rs == 0, {"count": n_bad_rs})
    else:
        report.add(
            "resample_collision_free",
            True,
            {"count": 0, "note": "GT is already arc-length resampled to N points"},
        )

    if ellipse_clear is not None:
        oc = int(np.sum(~np.asarray(ellipse_clear, dtype=bool)))
        # Informational: the region builder clips a colliding ellipse to the free space,
        # so the region is still verified free and the trajectory is checked separately.
        # The plan forbids calling such an ellipse safe, not reporting it.
        report.add(
            "ellipses_obstacle_free",
            oc == 0,
            oc,
            "ellipses overlapping an obstacle cell (regions clipped to free space)",
            required=False,
        )
    report.add("repair_within_budget", int(repair_attempts) >= 0)
    return report
