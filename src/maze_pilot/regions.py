"""Per-station convex safe regions and the adjacent-continuity test.

Regions come from the package's own builder (``build_polytopes``); this module does
not construct half-spaces itself.  What it adds is *independent* verification, because
the package's ``converged`` flag only says that its support-function loop converged,
not that the ellipse is inside the region, that the region stays out of obstacles, or
that it is bounded.

Continuity between consecutive regions is checked as a small linear program: the
largest Chebyshev ball inside :math:`P_i \\cap P_{i+1}`.  An empty intersection, or
one that is only a point/edge, is a failure -- a point-sized intersection cannot host
the trajectory segment that must cross it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from .pse_adapter import EllipseChain


class RegionError(RuntimeError):
    """Raised when convex regions cannot be built or verified."""


def _unit_normals(A: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    return A / np.maximum(norms, 1e-12)


@dataclass
class RegionSet:
    A: np.ndarray  # (N, P, 2) outward unit normals, padded rows point at (0,0)
    b: np.ndarray  # (N, P)
    n_planes: np.ndarray  # (N,)
    converged: np.ndarray
    n_rounds: np.ndarray
    centre: np.ndarray
    feasible: np.ndarray
    centre_ok: np.ndarray
    vertices: List[np.ndarray]
    area: np.ndarray

    def __len__(self) -> int:
        return int(self.A.shape[0])

    def region(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        k = int(self.n_planes[index])
        return self.A[index, :k], self.b[index, :k]

    def contains(self, index: int, points: np.ndarray, tol: float = 0.0) -> np.ndarray:
        A_k, b_k = self.region(index)
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        return np.all(pts @ A_k.T <= b_k + tol, axis=1)


def _polygon_from_halfspaces(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    from ellipsenet.geometry.polytopes import polygon_from_halfspaces

    return np.asarray(polygon_from_halfspaces(A, b), dtype=np.float64)


def _polygon_area(vertices: np.ndarray) -> float:
    if vertices.shape[0] < 3:
        return 0.0
    x, y = vertices[:, 0], vertices[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5)


def build_regions(
    chain: EllipseChain,
    blocked: np.ndarray,
    resolution_m: float,
    region_margin_m: float = 0.02,
    max_planes: int = 16,
    window_margin_m: float = 3.0,
    refine: bool = True,
) -> RegionSet:
    """Build one convex region per station with the package builder."""

    import torch
    from ellipsenet.geometry.polytopes import build_polytopes

    blocked_t = torch.from_numpy(np.asarray(blocked, dtype=np.float32))
    polys = build_polytopes(
        torch.from_numpy(np.asarray(chain.centres, dtype=np.float32)),
        torch.from_numpy(np.asarray(chain.a, dtype=np.float32)),
        torch.from_numpy(np.asarray(chain.b, dtype=np.float32)),
        torch.from_numpy(np.asarray(chain.theta, dtype=np.float32)),
        blocked_t,
        float(resolution_m),
        region_margin_m=float(region_margin_m),
        max_planes=int(max_planes),
        window_margin_m=float(window_margin_m),
        refine=bool(refine),
    )
    A = polys.A.detach().cpu().numpy().astype(np.float64)
    b = polys.b.detach().cpu().numpy().astype(np.float64)
    n_planes = polys.n_planes.detach().cpu().numpy().astype(np.int64)
    vertices = [_polygon_from_halfspaces(A[i, : n_planes[i]], b[i, : n_planes[i]]) for i in range(A.shape[0])]
    area = np.array([_polygon_area(v) for v in vertices], dtype=np.float64)
    return RegionSet(
        A=A,
        b=b,
        n_planes=n_planes,
        converged=np.asarray(polys.converged, dtype=bool),
        n_rounds=np.asarray(polys.n_rounds, dtype=np.int64),
        centre=np.asarray(polys.center, dtype=np.float64),
        feasible=np.asarray(polys.feasible, dtype=bool),
        centre_ok=np.asarray(polys.centre_ok, dtype=bool),
        vertices=vertices,
        area=area,
    )


def verify_regions(
    chain: EllipseChain,
    regions: RegionSet,
    blocked: np.ndarray,
    resolution_m: float,
    geometry_tol: float = 1e-6,
    bounds_pad_cells: float = 0.5,
) -> Dict[str, object]:
    """Independently check every region; return per-check failure lists."""

    from ellipsenet.geometry.polytopes import ellipse_support, verify_polytopes

    blocked = np.asarray(blocked, dtype=bool)
    h, w = blocked.shape
    xmin, ymin = -bounds_pad_cells * resolution_m, -bounds_pad_cells * resolution_m
    xmax, ymax = (w - 1 + bounds_pad_cells) * resolution_m, (h - 1 + bounds_pad_cells) * resolution_m

    n = len(regions)
    hard: Dict[str, List[int]] = {
        "non_finite": [],
        "too_few_planes": [],
        "unbounded_or_degenerate": [],
        "obstacle_overlap": [],
        "outside_map": [],
        "centre_outside_region": [],
        "centre_flag_false": [],
    }
    soft: Dict[str, List[int]] = {
        # The region is clipped to the free space, so it no longer contains the whole
        # predicted ellipse.  That is allowed (the plan forbids calling the *ellipse*
        # safe, not using a verified free region) but it is reported.
        "ellipse_not_contained": [],
        "converged_false": [],
        "feasible_false": [],
        "reference_outside_region": [],
    }
    for i in range(n):
        A_k, b_k = regions.region(i)
        if not (np.all(np.isfinite(A_k)) and np.all(np.isfinite(b_k))):
            hard["non_finite"].append(i)
            continue
        if A_k.shape[0] < 3:
            hard["too_few_planes"].append(i)
            continue
        vertices = regions.vertices[i]
        if vertices.shape[0] < 3 or regions.area[i] <= 1e-9:
            hard["unbounded_or_degenerate"].append(i)
        norms = np.linalg.norm(A_k, axis=1)[:, None]
        A_unit = A_k / np.maximum(norms, 1e-12)
        b_unit = b_k / np.maximum(norms[:, 0], 1e-12)
        S = chain.matrix(i)
        c = np.asarray(chain.centres[i], dtype=np.float64)
        # max_{x in E} n.x = n.c + sqrt(n^T S n)  -- exact support function
        quad = np.einsum("pi,ij,pj->p", A_unit, S, A_unit).clip(min=0.0)
        support = A_unit @ c + np.sqrt(quad)
        if np.any(support > b_unit + geometry_tol):
            soft["ellipse_not_contained"].append(i)
        if np.any(A_k @ c > b_k + geometry_tol):
            hard["centre_outside_region"].append(i)
        if i < len(regions.centre_ok) and not bool(regions.centre_ok[i]):
            hard["centre_flag_false"].append(i)
        if vertices.shape[0] >= 3:
            if (
                np.any(vertices[:, 0] < xmin)
                or np.any(vertices[:, 1] < ymin)
                or np.any(vertices[:, 0] > xmax)
                or np.any(vertices[:, 1] > ymax)
            ):
                hard["outside_map"].append(i)
        if not bool(regions.converged[i]):
            soft["converged_false"].append(i)
        if not bool(regions.feasible[i]):
            soft["feasible_false"].append(i)

    hard["obstacle_overlap"] = _obstacle_overlap_indices(
        regions, blocked, float(resolution_m)
    )

    invalid = np.zeros(n, dtype=bool)
    for key, idx in hard.items():
        for i in idx:
            invalid[int(i)] = True

    return {
        "n_regions": n,
        "hard_failures": hard,
        "soft_flags": soft,
        "invalid": invalid,
        "n_invalid": int(invalid.sum()),
        "clipped_regions": len(soft["ellipse_not_contained"]),
        "violating_regions": sorted(hard["obstacle_overlap"]),
        "ok": not bool(invalid.any()),
    }


def _obstacle_overlap_indices(regions: RegionSet, blocked: np.ndarray, resolution_m: float) -> List[int]:
    """Regions whose interior touches a blocked cell square, exactly.

    Uses the package's own ``_overlap_mask`` (corner test) and ``_vertex_hits``
    (region inside a cell), so this is the same exact criterion the package uses,
    but reported per region instead of aggregated.
    """

    import torch
    from ellipsenet.geometry.polytopes import _overlap_mask, _vertex_hits

    blocked_t = torch.from_numpy(np.asarray(blocked, dtype=np.float32))
    rr, cc = torch.nonzero(blocked_t > 0.5, as_tuple=True)
    if rr.numel() == 0:
        return []
    cells = torch.stack([cc.float() * resolution_m, rr.float() * resolution_m], dim=-1)
    half = 0.5 * float(resolution_m)
    bad: List[int] = []
    for i in range(len(regions)):
        k = int(regions.n_planes[i])
        A = torch.from_numpy(regions.A[i : i + 1, :k])
        b = torch.from_numpy(regions.b[i : i + 1, :k])
        n = torch.tensor([k])
        overlap = _overlap_mask(A, b, n, cells.unsqueeze(0), half)
        vertex_bad = _vertex_hits(A, b, blocked_t, float(resolution_m))
        if bool(overlap[0].any()) or bool(vertex_bad[0]):
            bad.append(i)
    return bad


def intersection_radius(
    region_a: Tuple[np.ndarray, np.ndarray],
    region_b: Tuple[np.ndarray, np.ndarray],
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[float, Optional[np.ndarray]]:
    """Largest Chebyshev radius of ``P_a ∩ P_b``; ``-inf`` when infeasible.

    Variables are ``(x, y, t)`` with ``t`` the ball radius: maximise ``t`` subject to
    ``a·x + t <= b`` for every unit-normalised half-space of either region.
    """

    A_a, b_a = region_a
    A_b, b_b = region_b
    A = np.vstack([_unit_normals(np.asarray(A_a, dtype=np.float64)),
                   _unit_normals(np.asarray(A_b, dtype=np.float64))])
    b = np.concatenate([np.asarray(b_a, dtype=np.float64), np.asarray(b_b, dtype=np.float64)])
    if A.shape[0] < 3:
        return -math.inf, None
    # a·x + t <= b  ->  [A, 1] [x, t] <= b
    a_ub = np.hstack([A, np.ones((A.shape[0], 1))])
    c = np.array([0.0, 0.0, -1.0])
    bnds = [(-np.inf, np.inf), (-np.inf, np.inf), (0.0, None)]
    if bounds is not None:
        xmin, ymin, xmax, ymax = bounds
        bnds[0] = (xmin, xmax)
        bnds[1] = (ymin, ymax)
    res = linprog(c, A_ub=a_ub, b_ub=b, bounds=bnds, method="highs")
    if not res.success:
        return -math.inf, None
    t = float(res.x[2])
    if t < 0:
        return -math.inf, None
    return t, np.asarray(res.x[:2], dtype=np.float64)


def continuity_report(
    regions: RegionSet,
    min_radius_m: float,
    bounds: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, object]:
    """Check every adjacent pair; return failures with their intersection radius."""

    radii: List[float] = []
    failed: List[Dict[str, object]] = []
    for i in range(len(regions) - 1):
        radius, point = intersection_radius(regions.region(i), regions.region(i + 1), bounds)
        radii.append(radius)
        if not math.isfinite(radius) or radius < min_radius_m:
            failed.append(
                {
                    "pair": [i, i + 1],
                    "radius_m": None if not math.isfinite(radius) else float(radius),
                    "reason": "empty_intersection" if not math.isfinite(radius) else "insufficient_radius",
                    "point": None if point is None else [float(v) for v in point],
                }
            )
    finite = [r for r in radii if math.isfinite(r)]
    return {
        "n_pairs": len(radii),
        "n_failed": len(failed),
        "min_radius_m": float(min(finite)) if finite else None,
        "median_radius_m": float(np.median(finite)) if finite else None,
        "failed": failed,
        "ok": not failed,
    }
