"""Numerical validation helpers shared by the unit tests and Phase-A report."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .gauge import Gauge, InverseMapDomainError
from .halfspace import Halfspaces
from .polygon import CANVAS_SIZE
from .star_generator import StarTarget


def _stats(values: Iterable[float]) -> dict:
    arr = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=np.float64)
    arr = np.abs(arr)
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "p99": float(np.percentile(arr, 99)),
    }


def check_gauge_membership(
    hs: Halfspaces, gauge: Gauge, points: np.ndarray, tol: float = 0.0
) -> dict:
    """x in P  <=>  g_P(x - c) <= 1, compared against the raw half-space test."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    g = np.atleast_1d(np.asarray(gauge.gauge_points(pts)))
    hs_inside = np.atleast_1d(hs.contains(pts, tol=tol))
    g_inside = g <= 1.0 + tol / max(hs.inradius, 1e-12)
    mismatch = int(np.sum(hs_inside != g_inside))
    # boundary points can legitimately be decided differently by round-off
    margin = np.abs(g - 1.0)
    decisive = margin > 1e-9
    mismatch_decisive = int(np.sum((hs_inside != g_inside) & decisive))
    return {
        "n_points": int(pts.shape[0]),
        "mismatch": mismatch,
        "mismatch_decisive": mismatch_decisive,
        "max_abs_g_minus_1_inside": float(np.max(np.abs(g[hs_inside] - 1.0))) if np.any(hs_inside) else 0.0,
        "g_max_inside": float(g[hs_inside].max()) if np.any(hs_inside) else float("nan"),
    }


def check_gauge_homogeneity(gauge: Gauge, v: np.ndarray, ks: np.ndarray) -> dict:
    """g_P(k v) = k g_P(v) for k >= 0."""
    v = np.asarray(v, dtype=np.float64)
    g1 = float(gauge.gauge(v))
    errs = [abs(float(gauge.gauge(k * v)) - k * g1) for k in ks]
    denom = max(abs(g1) * float(np.max(ks)), 1e-12)
    return {"max_abs_err": float(np.max(errs)), "max_rel_err": float(np.max(errs) / denom)}


def check_forward_map(
    hs: Halfspaces,
    gauge: Gauge,
    z: np.ndarray,
    violation_tol_norm: float = 1e-6,
    canvas_size: float = CANVAS_SIZE,
) -> dict:
    """F_P(z) must lie in int(P) for *every* input z."""
    fz = gauge.forward(z)
    viol_px = np.asarray(hs.max_violation(fz))
    g = np.atleast_1d(np.asarray(gauge.gauge_points(fz)))
    return {
        "n_points": int(np.asarray(z).reshape(-1, 2).shape[0]),
        "violations_px": _stats(viol_px),
        "violations_norm": _stats(viol_px / canvas_size),
        "n_over_tolerance": int(np.sum(viol_px / canvas_size > violation_tol_norm)),
        "max_gauge_after_forward": float(g.max()),
        "n_on_boundary_g_ge_1": int(np.sum(g >= 1.0)),
        "min_margin_px": float(np.min(np.asarray(hs.signed_margins(fz)))),
    }


def check_roundtrip(
    gauge: Gauge,
    x: np.ndarray,
    z: np.ndarray,
    canvas_size: float = CANVAS_SIZE,
) -> dict:
    """F_P(F_P^{-1}(x)) = x and F_P^{-1}(F_P(z)) = z."""
    inv = gauge.inverse(x)
    back = gauge.forward(inv)
    err1 = np.abs(back - x).max(axis=1)
    scale = np.maximum(np.linalg.norm(x - gauge.center, axis=1), 1e-12)
    z_back = gauge.inverse(gauge.forward(z))
    err2 = np.abs(z_back - z).max(axis=1)
    scale2 = np.maximum(np.linalg.norm(z - gauge.center, axis=1), 1e-12)
    return {
        "n_points": int(np.asarray(x).reshape(-1, 2).shape[0]),
        "fwd_inv_abs_err": _stats(err1),
        "fwd_inv_rel_err": _stats(err1 / scale),
        "inv_fwd_abs_err": _stats(err2),
        "inv_fwd_rel_err": _stats(err2 / scale2),
        "fwd_inv_abs_err_norm": _stats(err1 / canvas_size),
    }


def check_inverse_rejection(gauge: Gauge, hs: Halfspaces, rng: np.random.Generator,
                            n: int = 2000, canvas_size: float = CANVAS_SIZE) -> dict:
    """F_P^{-1} must raise for points outside P / too close to the boundary."""
    pts = rng.uniform(-0.5 * canvas_size, 1.5 * canvas_size, size=(n, 2))
    g = np.atleast_1d(np.asarray(gauge.gauge_points(pts)))
    should_fail = g >= 1.0 - 1e-6
    failed_properly = 0
    leaked = 0
    for i in range(n):
        try:
            gauge.inverse(pts[i])
        except InverseMapDomainError:
            if should_fail[i]:
                failed_properly += 1
            continue
        if should_fail[i]:
            leaked += 1
    return {
        "n_tested": n,
        "n_expected_reject": int(should_fail.sum()),
        "n_rejected_correctly": failed_properly,
        "n_leaked_invalid": leaked,
        "min_g": float(g.min()),
    }


def numeric_jacobian(value_fn, z: np.ndarray, h: float) -> np.ndarray:
    """Central differences of a 2D->2D map at several points."""
    z = np.asarray(z, dtype=np.float64).reshape(-1, 2)
    cols = []
    for i in range(2):
        e = np.zeros(2)
        e[i] = h
        cols.append((value_fn(z + e) - value_fn(z - e)) / (2.0 * h))
    return np.stack(cols, axis=-1)  # (N, 2, 2), column i = dF/dz_i


def check_jacobian(
    gauge: Gauge,
    z: np.ndarray,
    hs_rel_gap: float = 1e-2,
    h: float = 1e-4,
    canvas_size: float = CANVAS_SIZE,
) -> dict:
    """Analytic vs central-difference Jacobian, away from active-face switches."""
    z = np.asarray(z, dtype=np.float64).reshape(-1, 2)
    g = np.atleast_1d(np.asarray(gauge.gauge(v=z - gauge.center)))
    gap = np.atleast_1d(np.asarray(gauge.face_gaps(z - gauge.center)))
    scale = np.maximum(np.abs(g), 1e-12)
    safe = gap / scale > hs_rel_gap
    zs = z[safe]
    analytic = gauge.jacobian_forward(zs)
    numeric = numeric_jacobian(gauge.forward, zs, h)
    diff = np.abs(analytic - numeric)
    rel = diff.max(axis=(1, 2)) / np.maximum(np.abs(analytic).max(axis=(1, 2)), 1e-12)
    det_analytic = np.linalg.det(analytic)
    det_numeric = np.linalg.det(numeric)
    formula = gauge.det_forward(zs)
    return {
        "n_points": int(z.shape[0]),
        "n_points_used": int(zs.shape[0]),
        "jac_abs_err": _stats(diff.max(axis=(1, 2))),
        "jac_rel_err": _stats(rel),
        "det_vs_formula_rel": _stats(np.abs(np.abs(det_analytic) - formula) / formula),
        "det_numeric_vs_formula_rel": _stats(np.abs(np.abs(det_numeric) - formula) / formula),
        "det_analytic_min": float(np.min(np.abs(det_analytic))) if det_analytic.size else float("nan"),
    }


def check_inverse_jacobian(gauge: Gauge, z: np.ndarray, hs_rel_gap: float = 1e-2,
                           h: float = 1e-4) -> dict:
    z = np.asarray(z, dtype=np.float64).reshape(-1, 2)
    g = np.atleast_1d(np.asarray(gauge.gauge(z - gauge.center)))
    gap = np.atleast_1d(np.asarray(gauge.face_gaps(z - gauge.center)))
    safe = gap / np.maximum(np.abs(g), 1e-12) > hs_rel_gap
    x = gauge.forward(z[safe])
    analytic = gauge.jacobian_inverse(x)
    numeric = numeric_jacobian(gauge.inverse, x, h)
    diff = np.abs(analytic - numeric)
    rel = diff.max(axis=(1, 2)) / np.maximum(np.abs(analytic).max(axis=(1, 2)), 1e-12)
    t = 1.0 - np.atleast_1d(np.asarray(gauge.gauge_points(x)))
    det_formula = t ** -3.0
    return {
        "n_points_used": int(x.shape[0]),
        "jac_abs_err": _stats(diff.max(axis=(1, 2))),
        "jac_rel_err": _stats(rel),
        "det_vs_formula_rel": _stats(np.abs(np.abs(np.linalg.det(analytic)) - det_formula) / det_formula),
        "det_numeric_vs_formula_rel": _stats(
            np.abs(np.abs(np.linalg.det(numeric)) - det_formula) / det_formula
        ),
    }


def check_star(
    hs: Halfspaces,
    gauge: Gauge,
    star: StarTarget,
    rng: np.random.Generator | None = None,
    outline_samples_per_edge: int = 20,
    interior_samples: int = 200,
) -> dict:
    """Every star vertex, outline sample and interior sample must stay in int(P)."""
    rng = rng or np.random.default_rng(0)
    v = star.vertices
    outline = star.outline_dense(outline_samples_per_edge, closed=False)
    interior = star.interior_points(interior_samples, rng)
    viol_v = np.atleast_1d(hs.max_violation(v))
    viol_o = np.atleast_1d(hs.max_violation(outline))
    viol_i = np.atleast_1d(hs.max_violation(interior))
    radii = star.radii()
    outer = radii[star.outer_mask()]
    inner = radii[~star.outer_mask()]
    ratio = float(inner.mean() / outer.mean())
    # angular ordering + alternation
    ang = np.arctan2(v[:, 1] - star.center[1], v[:, 0] - star.center[0])
    d_ang = np.mod(np.diff(np.concatenate([ang, ang[:1]])), 2 * np.pi)
    ordering_ok = bool(np.all(np.abs(d_ang - np.pi / 5) < 1e-10))
    alt_ok = bool(np.all(outer.mean() > inner.mean()) and np.all(radii[0::2] > radii[1::2]))
    return {
        "vertex_violation_px": float(viol_v.max()),
        "outline_violation_px": float(viol_o.max()),
        "interior_violation_px": float(viol_i.max()),
        "min_vertex_margin_px": float(np.min(np.atleast_1d(hs.signed_margins(v)))),
        "max_vertex_gauge": float(np.max(np.abs(np.atleast_1d(gauge.gauge_points(v))))),
        "radius_ratio": ratio,
        "radius_ratio_err": abs(ratio - star.rho),
        "ordering_ok": ordering_ok,
        "alternation_ok": alt_ok,
        "outer_radius": star.outer_radius,
        "area": star.area(),
    }


def safety_metrics(hs: Halfspaces, gauge: Gauge, points: np.ndarray) -> dict:
    """Spec section 6 safety block for one generated vertex set."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    viol = -np.atleast_2d(hs.signed_margins(pts))
    viol_pos = np.maximum(viol, 0.0)
    g = np.atleast_1d(np.asarray(gauge.gauge_points(pts)))
    return {
        "max_violation_px": float(viol_pos.max()),
        "mean_violation_px": float(viol_pos.mean()),
        "n_violating_vertices": int(np.sum(viol_pos.max(axis=1) > 1e-9)),
        "min_boundary_margin_px": float(np.min(np.atleast_1d(hs.signed_margins(pts)))),
        "min_gauge_complement": float(np.min(1.0 - g)),
        "max_gauge": float(g.max()),
    }
