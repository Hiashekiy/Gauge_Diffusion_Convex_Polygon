"""Metrics: safety (spec 6) and shape quality (spec 6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from ..geometry.gauge import Gauge
from ..geometry.polygon import self_intersection_count
from ..geometry.star_generator import RHO

OUTLINE_SAMPLES = 100


def sample_outline(vertices: np.ndarray, n_per_edge: int = OUTLINE_SAMPLES // 10) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    nxt = np.roll(v, -1, axis=0)
    ts = np.linspace(0.0, 1.0, n_per_edge, endpoint=False)
    pts = [a[None, :] + ts[:, None] * (b - a)[None, :] for a, b in zip(v, nxt)]
    return np.concatenate(pts, axis=0)


def polygon_signed_area(vertices: np.ndarray) -> float:
    v = np.asarray(vertices, dtype=np.float64)
    nxt = np.roll(v, -1, axis=0)
    return 0.5 * float(np.sum(v[:, 0] * nxt[:, 1] - v[:, 1] * nxt[:, 0]))


def procrustes_alignment(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    """Best rotation+scale+translation alignment of ``pred`` onto ``gt``.

    Returns ``(rotation_deg, scale, residual_rmse_px)``.  The residual is what is
    left after removing a global rotation/scale error, which separates "the star
    is rotated a few degrees" from "the shape itself is wrong".
    """
    p = np.asarray(pred, dtype=np.float64) - np.asarray(pred, dtype=np.float64).mean(axis=0)
    q = np.asarray(gt, dtype=np.float64) - np.asarray(gt, dtype=np.float64).mean(axis=0)
    num = float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]))
    den = float(np.sum(p[:, 0] * q[:, 0] + p[:, 1] * q[:, 1]))
    angle = float(np.arctan2(num, den))
    npn = float(np.linalg.norm(p))
    nqn = float(np.linalg.norm(q))
    scale = nqn / max(npn, 1e-12)
    c, s = np.cos(angle), np.sin(angle)
    aligned = (p @ np.array([[c, s], [-s, c]])) * scale
    resid = float(np.sqrt(np.mean(np.sum((aligned - q) ** 2, axis=1))))
    return float(np.rad2deg(angle)), scale, resid


def shape_metrics(pred: np.ndarray, gt: np.ndarray, rho: float = RHO) -> dict:
    """Shape quality for one predicted pentagram against its oracle."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    diff = np.linalg.norm(pred - gt, axis=1)
    rmse = float(np.sqrt(np.mean(diff**2)))
    po = sample_outline(pred)
    go = sample_outline(gt)
    d = cdist(po, go)
    chamfer = 0.5 * (float(d.min(axis=1).mean()) + float(d.min(axis=0).mean()))
    hausdorff = float(max(d.min(axis=1).max(), d.min(axis=0).max()))
    tip_err = float(np.mean(diff[0::2]))
    radii = np.linalg.norm(pred - pred.mean(axis=0), axis=1)
    center_gt = gt.mean(axis=0)
    radii_gt = np.linalg.norm(gt - center_gt, axis=1)
    ratio_pred = float(radii[1::2].mean() / max(radii[0::2].mean(), 1e-12))
    ratio_gt = float(radii_gt[1::2].mean() / max(radii_gt[0::2].mean(), 1e-12))
    area_pred = abs(polygon_signed_area(pred))
    area_gt = abs(polygon_signed_area(gt))
    simple = self_intersection_count(pred) == 0
    alternation = bool(np.all(radii[0::2] > radii[1::2]))
    # best cyclic shift RMSE diagnoses a global rotation error
    shifts = [float(np.sqrt(np.mean(np.linalg.norm(np.roll(pred, s, axis=0) - gt, axis=1) ** 2)))
              for s in range(10)]
    rot_deg, rot_scale, aligned_rmse = procrustes_alignment(pred, gt)
    return {
        "rmse_px": rmse,
        "chamfer_px": chamfer,
        "hausdorff_px": hausdorff,
        "tip_error_px": tip_err,
        "ratio_pred": ratio_pred,
        "ratio_error": abs(ratio_pred - ratio_gt),
        "area_pred": area_pred,
        "area_abs_error": abs(area_pred - area_gt),
        "area_rel_error": abs(area_pred - area_gt) / max(area_gt, 1e-12),
        "is_simple": float(simple),
        "alternation_ok": float(alternation),
        "rmse_best_shift_px": float(min(shifts)),
        "best_shift": int(np.argmin(shifts)),
        "rotation_deg": rot_deg,
        "abs_rotation_deg": abs(rot_deg),
        "aligned_scale": rot_scale,
        "rmse_after_alignment_px": aligned_rmse,
        "rotation_share": 1.0 - aligned_rmse / max(rmse, 1e-12),
    }


def safety_metrics(poly_normals: np.ndarray, poly_offsets: np.ndarray, hs, gauge: Gauge,
                   pred: np.ndarray, tol_px: float = 1e-6) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    margins = poly_offsets[None, :] - pred @ poly_normals.T  # (10, M)
    viol = np.maximum(-margins, 0.0)
    g = np.atleast_1d(np.asarray(gauge.gauge_points(pred)))
    return {
        "max_violation_px": float(viol.max()),
        "mean_violation_px": float(viol.mean()),
        "n_violating_vertices": int((viol.max(axis=1) > tol_px).sum()),
        "n_violating_edges": int((viol.max(axis=0) > tol_px).sum()),
        "min_boundary_margin_px": float(margins.min()),
        "min_gauge_complement": float((1.0 - g).min()),
        "max_gauge": float(g.max()),
    }


@dataclass
class MetricAccumulator:
    keys: tuple = ()

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.keys: list[str] = []

    def add(self, row: dict) -> None:
        self.rows.append(row)
        for k in row:
            if k not in self.keys:
                self.keys.append(k)

    def to_arrays(self) -> dict[str, np.ndarray]:
        out = {}
        for k in self.keys:
            vals = [r.get(k, np.nan) for r in self.rows]
            out[k] = np.asarray(vals, dtype=np.float64)
        return out


def _q(arr: np.ndarray, q: float) -> float:
    arr = arr[np.isfinite(arr)]
    return float(np.percentile(arr, q)) if arr.size else float("nan")


def summarize(per_sample: dict[str, np.ndarray], tolerance_px: float = 1e-6) -> dict:
    """Aggregate per-sample metric arrays into the report block."""
    n = int(len(next(iter(per_sample.values())))) if per_sample else 0
    if n == 0:
        return {"n_samples": 0}

    def mean(key):
        return float(np.nanmean(per_sample[key]))

    def acc(key):
        return float(np.nanmean(per_sample[key])) if key in per_sample else float("nan")

    viol = per_sample["max_violation_px"]
    n_viol_vertices = per_sample["n_violating_vertices"]
    return {
        "n_samples": n,
        # ---- safety
        "safety_fraction_samples_any_violation": float(np.mean(viol > tolerance_px)),
        "safety_fraction_samples_any_violation_over_0.5px": float(np.mean(viol > 0.5)),
        "safety_fraction_vertices_outside": float(np.mean(n_viol_vertices) / 10.0),
        "safety_max_violation_px": float(np.max(viol)),
        "safety_mean_max_violation_px": float(np.mean(viol)),
        "safety_p95_violation_px": _q(viol, 95),
        "safety_mean_mean_violation_px": mean("mean_violation_px"),
        "safety_min_boundary_margin_px": float(np.min(per_sample["min_boundary_margin_px"])),
        "safety_mean_boundary_margin_px": mean("min_boundary_margin_px"),
        "safety_mean_gauge_complement": mean("min_gauge_complement"),
        "safety_min_gauge_complement": float(np.min(per_sample["min_gauge_complement"])),
        # ---- shape
        "shape_rmse_px": mean("rmse_px"),
        "shape_rmse_px_median": _q(per_sample["rmse_px"], 50),
        "shape_rmse_px_p95": _q(per_sample["rmse_px"], 95),
        "shape_rmse_px_max": float(np.max(per_sample["rmse_px"])),
        "shape_chamfer_px": mean("chamfer_px"),
        "shape_hausdorff_px": mean("hausdorff_px"),
        "shape_hausdorff_px_p95": _q(per_sample["hausdorff_px"], 95),
        "shape_tip_error_px": mean("tip_error_px"),
        "shape_ratio_error": mean("ratio_error"),
        "shape_area_rel_error": mean("area_rel_error"),
        "shape_fraction_simple_outline": mean("is_simple"),
        "shape_fraction_alternating": mean("alternation_ok"),
        "shape_rmse_best_shift_px": mean("rmse_best_shift_px"),
        "shape_fraction_shift_rotation": float(np.mean(per_sample["best_shift"] != 0)),
        # ---- error decomposition (Procrustes)
        "shape_abs_rotation_deg": mean("abs_rotation_deg"),
        "shape_rotation_p95_deg": _q(per_sample["abs_rotation_deg"], 95),
        "shape_aligned_scale": mean("aligned_scale"),
        "shape_rmse_after_alignment_px": mean("rmse_after_alignment_px"),
        "shape_rotation_share": mean("rotation_share"),
    }
