"""Corridor-constrained quadratic programme for the ground-truth trajectory.

The decision variable is the trajectory itself, ``Q = [q_0 ... q_{N-1}]`` with
:math:`q_i \\in \\mathbb{R}^2` -- no spline is fitted, so the exported points are the
GT points.  Each station ``i`` owns the convex region :math:`P_i` built from ellipse
``i``; convexity is what lets one half-space set constrain the whole segment
:math:`[q_i, q_{i+1}]`, hence both endpoints are required to be inside :math:`P_i`.
Every interior point therefore lies in :math:`P_{i-1} \\cap P_i`.

The objective follows the plan:

.. math::

    J = w_{ref}\\sum_i \\lVert q_i - p_i\\rVert^2
      + w_{sm}\\sum_i \\lVert q_{i+1} - 2q_i + q_{i-1}\\rVert^2
      + w_{len}\\sum_i \\lVert q_{i+1} - q_i\\rVert^2
      + w_{end}\\left(\\lVert q_0 - s\\rVert^2 + \\lVert q_{N-1} - g\\rVert^2\\right)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from .config import OptimizationConfig
from .regions import RegionSet


class OptimizationError(RuntimeError):
    """Raised when the QP cannot even be assembled."""


@dataclass
class OptimizationResult:
    success: bool
    status: str
    trajectory: np.ndarray
    solver: str
    solver_version: str
    iterations: Optional[int]
    objective: Optional[float]
    objective_terms: Dict[str, float]
    max_violation_m: float
    time_s: float
    reference: np.ndarray
    message: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "success": bool(self.success),
            "status": self.status,
            "solver": self.solver,
            "solver_version": self.solver_version,
            "iterations": self.iterations,
            "objective": self.objective,
            "objective_terms": self.objective_terms,
            "max_violation_m": float(self.max_violation_m),
            "time_s": float(self.time_s),
            "message": self.message,
        }


def max_halfspace_violation(
    trajectory: np.ndarray, regions: RegionSet, margin_m: float = 0.0
) -> float:
    """Largest ``a·q - b`` over all station constraints (metres, positive = outside)."""

    n = min(len(regions), trajectory.shape[0])
    worst = -np.inf
    for i in range(n):
        A_k, b_k = regions.region(i)
        for point in (trajectory[i],):
            worst = max(worst, float(np.max(A_k @ point - b_k)))
        if i < n - 1:
            worst = max(worst, float(np.max(A_k @ trajectory[i + 1] - b_k)))
    return worst - margin_m if np.isfinite(worst) else float("inf")


def optimize_trajectory(
    regions: RegionSet,
    reference: np.ndarray,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    cfg: OptimizationConfig,
) -> OptimizationResult:
    """Solve the corridor QP; never silently repairs an infeasible problem."""

    import cvxpy as cp

    ref = np.asarray(reference, dtype=np.float64)
    n = int(ref.shape[0])
    if n < 2:
        raise OptimizationError("reference trajectory must have at least two points")
    if len(regions) != n:
        raise OptimizationError(f"expected {n} regions, got {len(regions)}")
    margin = float(cfg.feasible_margin_m)
    t0 = time.perf_counter()

    Q = cp.Variable((n, 2))
    terms = {}
    terms["reference"] = cfg.weight_reference * cp.sum_squares(Q - ref)
    smooth = Q[2:] - 2 * Q[1:-1] + Q[:-2] if n >= 3 else cp.Constant(0.0)
    terms["smoothness"] = cfg.weight_smoothness * cp.sum_squares(smooth)
    terms["length"] = cfg.weight_length * cp.sum_squares(Q[1:] - Q[:-1])
    # Keep each segment close to the reference segment vector: this preserves the
    # near-uniform arc-length spacing of the reference, so the export resampling in
    # the plan's step 10 moves the points by very little.
    d_ref = ref[1:] - ref[:-1]
    terms["segment"] = cfg.weight_segment * cp.sum_squares(
        (Q[1:] - Q[:-1]) - d_ref
    )
    terms["endpoint"] = cfg.weight_endpoint * (
        cp.sum_squares(Q[0] - start_xy) + cp.sum_squares(Q[-1] - goal_xy)
    )
    objective = sum(terms.values())

    constraints = []
    for i in range(n - 1):
        A_k, b_k = regions.region(i)
        b = b_k - margin
        constraints.append(A_k @ Q[i] <= b)
        constraints.append(A_k @ Q[i + 1] <= b)
    A_last, b_last = regions.region(n - 1)
    constraints.append(A_last @ Q[-1] <= b_last - margin)
    delta = float(cfg.endpoint_delta_m)
    if delta <= 0.0:
        constraints.append(Q[0] == start_xy)
        constraints.append(Q[-1] == goal_xy)
    else:
        constraints.append(cp.norm(Q[0] - start_xy, 2) <= delta)
        constraints.append(cp.norm(Q[-1] - goal_xy, 2) <= delta)

    problem = cp.Problem(cp.Minimize(objective), constraints)
    solve_kwargs = {}
    if cfg.solver.upper() == "CLARABEL":
        solve_kwargs["tol_gap_abs"] = 1e-8
        solve_kwargs["tol_feas"] = 1e-8
    try:
        problem.solve(solver=cfg.solver, **solve_kwargs)
    except Exception as exc:  # solver failure is a sample failure, not a crash
        elapsed = time.perf_counter() - t0
        return OptimizationResult(
            success=False,
            status="solver_error",
            trajectory=ref.copy(),
            solver=cfg.solver,
            solver_version=str(cp.__version__),
            iterations=None,
            objective=None,
            objective_terms={},
            max_violation_m=max_halfspace_violation(ref, regions, margin),
            time_s=elapsed,
            reference=ref.copy(),
            message=f"{type(exc).__name__}: {exc}",
        )

    ok = problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and Q.value is not None
    trajectory = Q.value if ok else ref
    trajectory = np.asarray(trajectory, dtype=np.float64)
    total = float(problem.value) if ok else None
    term_values: Dict[str, float] = {}
    if ok:
        for name, term in terms.items():
            try:
                term_values[name] = float(term.value)
            except Exception:
                term_values[name] = float("nan")
    stats = getattr(problem, "solver_stats", None)
    return OptimizationResult(
        success=bool(ok),
        status=str(problem.status),
        trajectory=trajectory,
        solver=str(getattr(stats, "solver_name", cfg.solver) if stats else cfg.solver),
        solver_version=str(cp.__version__),
        iterations=int(getattr(stats, "num_iters", -1)) if stats and getattr(stats, "num_iters", None) else None,
        objective=total,
        objective_terms=term_values,
        max_violation_m=max_halfspace_violation(trajectory, regions, margin),
        time_s=time.perf_counter() - t0,
        reference=ref.copy(),
        message="",
    )
