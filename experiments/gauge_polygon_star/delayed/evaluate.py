"""Evaluation and deliverable writer (plan §8).

Runs the frozen pipeline on the requested split, then writes everything the plan
asks for into ``outputs/delayed_polygon_gauge_diffusion/<tag>/``:

    sampling/per_step_geometry.csv     raw Gauge / violation per (sample, DDIM step)
    sampling/generated_samples.npz     final stars, raw predictions, polygons
    polygon_generation/…               construction report + per-sample CSV
    evaluation/polygon_containment.json raw vs decoded Gauge, containment audit
    evaluation/shape_metrics.json      pentagram / distribution metrics
    evaluation/plots/*.png             decay of the raw Gauge, examples, …

The report separates the three things plan §8 forbids mixing:

* **theoretical safety** -- decoded Gauge < 1 and zero half-space violation;
* **construction availability** -- trigger validity, polygon success, label
  invertibility (Ground-Truth Gauge), every failure label;
* **generation quality** -- shape, scale, self-intersections.

No model is trained here and no Ground Truth enters the sampling path: the polygon
always comes from the model's own ``Z0_hat^(m)``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import load_split
from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..models.normalization import CoordScaler
from ..utils import EXPERIMENT_ROOT, dump_json, python_environment, sha256_file
from .calibration import load_calibration
from .config import DelayedConfig, ExperimentConfig
from .halfspace_ops import (
    gauge_map_lambda,
    halfspace_gauge,
    halfspace_margin,
    halfspace_violation,
    segment_inside_length,
)
from .model import DelayedDenoiser
from .polygon_generator import FAIL_LABELS
from .sampling import PHASE_LABELS, sample_delayed_batch
from .star_features import RHO, extract_star_features

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"

SAMPLE_KEYS = (
    "x_final", "x0_raw_final", "z_final", "x_tm", "trigger_center", "theta", "scale",
    "residual", "lambda_m", "gauge_max_m", "handoff_roundtrip", "raw_gauge",
    "raw_violation", "decoded_gauge", "decoded_violation", "rel_displacement", "valid",
    "x0_history",
)


def _trigger_step(res: dict) -> int:
    """Column where the polygon appears (``phases`` is per sample now)."""
    return int(np.argmax(res["phases"][0] >= 1))


def _masked_max(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise max over the live faces only (padding rows are garbage)."""
    out = np.full(values.shape[0], np.nan)
    for i in range(values.shape[0]):
        live = mask[i]
        if live.any():
            out[i] = float(np.max(values[i][live]))
    return out


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    finite = x[np.isfinite(x)]
    out = {"count": int(finite.size), "n_nonfinite": int(x.size - finite.size)}
    if finite.size == 0:
        return out
    out.update({
        "min": float(finite.min()),
        "mean": float(finite.mean()),
        "p50": float(np.percentile(finite, 50)),
        "p90": float(np.percentile(finite, 90)),
        "p99": float(np.percentile(finite, 99)),
        "max": float(finite.max()),
        "std": float(finite.std()),
    })
    return out


def _nanmed(x) -> float:
    """Median ignoring NaN, without the "All-NaN slice" warning chatter."""
    import warnings

    arr = np.asarray(x, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmedian(arr)) if arr.size else float("nan")


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, dtype=np.float64).ravel())
    b = np.sort(np.asarray(b, dtype=np.float64).ravel())
    if a.size == 0 or b.size == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def load_delayed_checkpoint(path: str | Path, device: torch.device) -> tuple[DelayedDenoiser, dict, ExperimentConfig, CoordScaler]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    raw = ckpt["config"]
    delayed_raw = raw["delayed_polygon_condition"] if "delayed_polygon_condition" in raw else raw["delayed"]
    cfg = ExperimentConfig(
        raw=raw,
        delayed=DelayedConfig.from_dict(delayed_raw),
        diffusion=dict(raw["diffusion"]),
        model=dict(raw["model"]),
        train=dict(raw["train"]),
        canvas_size=float(raw["canvas_size"]),
    )
    model = DelayedDenoiser(cfg.model, cfg.delayed.star_condition, cfg.delayed.polygon_condition)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt, cfg, CoordScaler.from_dict(ckpt["scaler"])


def sample_split(
    model: DelayedDenoiser,
    diffusion: GaussianDiffusion,
    scaler: CoordScaler,
    cfg: ExperimentConfig,
    n_samples: int,
    steps: int,
    seed: int,
    device: torch.device,
    chunk: int = 250,
    rho_cal: float | None = None,
    sigma_b: float | None = None,
    n_bridge_steps: int | None = None,
) -> dict:
    """Batch-wise delayed sampling; returns concatenated per-step records."""
    acc: dict = {k: [] for k in SAMPLE_KEYS}
    poly_parts = []
    for start in range(0, n_samples, chunk):
        n = min(chunk, n_samples - start)
        out = sample_delayed_batch(
            model, diffusion, scaler, cfg.delayed, n_samples=n, steps=steps,
            seed=seed + 1000 * start, device=device, canvas_size=cfg.canvas_size,
            rho_cal=rho_cal, sigma_b=sigma_b, n_bridge_steps=n_bridge_steps,
        )
        for k in SAMPLE_KEYS:
            acc[k].append(getattr(out, k))
        poly_parts.append(out.polygons)
        acc.setdefault("phases", []).append(out.phases)
        acc.setdefault("timesteps", []).append(out.timesteps)
        acc.setdefault("reasons", []).extend(out.reasons)
    merged = {k: np.concatenate(acc[k], axis=0) for k in SAMPLE_KEYS}
    merged["reasons"] = acc["reasons"]
    merged["phases"] = np.concatenate(acc["phases"], axis=0)
    merged["timesteps"] = acc["timesteps"][0]
    merged["polygons"] = _merge_polygons(poly_parts)
    return merged


def _merge_polygons(parts):
    from .halfspace_ops import HalfspaceSet
    from .polygon_generator import PolygonBatch

    def cat(name):
        vals = [getattr(p, name) for p in parts]
        return None if any(v is None for v in vals) else np.concatenate(vals)

    hs = HalfspaceSet(
        normals=np.concatenate([p.hs.normals for p in parts]),
        d=np.concatenate([p.hs.d for p in parts]),
        center=np.concatenate([p.hs.center for p in parts]),
        mask=np.concatenate([p.hs.mask for p in parts]),
    )
    return PolygonBatch(
        hs=hs,
        valid=np.concatenate([p.valid for p in parts]),
        failure=np.concatenate([p.failure for p in parts]),
        trigger_valid=np.concatenate([p.trigger_valid for p in parts]),
        rho_cal=float(parts[0].rho_cal),
        mu=np.concatenate([p.mu for p in parts]),
        h_pred=np.concatenate([p.h_pred for p in parts]),
        radius=np.concatenate([p.radius for p in parts]),
        area=np.concatenate([p.area for p in parts]),
        inradius=np.concatenate([p.inradius for p in parts]),
        n_vertices=np.concatenate([p.n_vertices for p in parts]),
        edge_count=np.concatenate([p.edge_count for p in parts]),
        n_faces=np.concatenate([p.n_faces for p in parts]),
        center_offset_ratio=np.concatenate([p.center_offset_ratio for p in parts]),
        area_ratio=np.concatenate([p.area_ratio for p in parts]),
        pred_gauge_max=np.concatenate([p.pred_gauge_max for p in parts]),
        vertices=[v for p in parts for v in p.vertices],
    )


def _write_per_step_csv(res: dict, sampling_dir: Path) -> None:
    n, n_trans = res["raw_gauge"].shape
    sampling_dir.mkdir(parents=True, exist_ok=True)
    with (sampling_dir / "per_step_geometry.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "step", "timestep", "phase", "raw_gauge", "raw_violation"])
        for i in range(n):
            for k in range(n_trans):
                w.writerow([
                    i, k, int(res["timesteps"][k]),
                    PHASE_LABELS[int(res["phases"][i, k])],
                    f"{res['raw_gauge'][i, k]:.10g}",
                    f"{res['raw_violation'][i, k]:.10g}",
                ])


def _write_examples(res: dict, outdir: Path, limit: int = 8) -> list[dict]:
    """One JSON per example: the star predicted at t_m, the polygon, the final output."""
    ex_dir = outdir / "polygon_generation" / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    ok = np.nonzero(res["valid"])[0][:limit]
    trig = _trigger_step(res)
    records = []
    poly = res["polygons"]
    for i in ok.tolist():
        single = poly.hs.subset(np.array([i]))
        rec = {
            "sample": i,
            "trigger_timestep": int(res["timesteps"][trig]),
            "predicted_star_at_trigger": res["x0_history"][i, trig].tolist(),
            "polygon_vertices": poly.vertices[i].tolist(),
            "polygon_center": poly.hs.center[i].tolist(),
            "polygon_normals": poly.hs.normals[i][poly.hs.mask[i]].tolist(),
            "polygon_d": poly.hs.d[i][poly.hs.mask[i]].tolist(),
            "polygon_edge_count": int(poly.edge_count[i]),
            "rho_cal": float(poly.rho_cal),
            "slack_px_max": float(np.max(poly.mu[i][poly.hs.mask[i]])),
            "max_gauge_at_trigger": float(poly.pred_gauge_max[i]),
            "raw_final_star": res["x0_raw_final"][i].tolist(),
            "final_star": res["x_final"][i].tolist(),
            "raw_final_max_gauge": float(np.max(halfspace_gauge(res["x0_raw_final"][i][None], single))),
            "decoded_max_gauge": float(np.max(halfspace_gauge(res["x_final"][i][None], single))),
            "decoded_max_violation": float(np.max(halfspace_violation(res["x_final"][i][None], single))),
        }
        records.append(rec)
        dump_json(rec, ex_dir / f"example_{i:04d}.json")
    return records


def containment_report(res: dict, split_name: str) -> dict:
    """Plan §8 A: theoretical safety of the decoded output, plus raw for contrast."""
    ok = res["valid"]
    hs = res["polygons"].hs
    n = int(len(ok))
    n_valid = int(ok.sum())
    viol = np.full(n, np.nan)
    gauge = np.full(n, np.nan)
    raw_gauge = np.full(n, np.nan)
    margin = np.full(n, np.nan)
    seg_ratio = np.full(n, np.nan)
    analytic_err = np.full(n, np.nan)
    ok_idx = np.nonzero(ok)[0]
    if ok_idx.size:
        sub = hs.subset(ok_idx)
        x = res["x_final"][ok_idx]
        raw = res["x0_raw_final"][ok_idx]
        viol[ok_idx] = np.max(halfspace_violation(x, sub), axis=1)
        gauge[ok_idx] = np.max(halfspace_gauge(x, sub), axis=1)
        raw_gauge[ok_idx] = np.max(halfspace_gauge(raw, sub), axis=1)
        margin[ok_idx] = np.min(halfspace_margin(x, sub), axis=1)
        analytic_err[ok_idx] = np.max(
            np.abs(gauge[ok_idx] - raw_gauge[ok_idx] / (1.0 + raw_gauge[ok_idx]))
        )
        inside, total = segment_inside_length(x, np.roll(x, -1, axis=1), sub)
        seg_ratio[ok_idx] = inside.sum(axis=1) / np.maximum(total.sum(axis=1), 1e-12)
    return {
        "split": split_name,
        "n_samples": n,
        "n_valid": n_valid,
        "valid_fraction": float(n_valid / n) if n else 0.0,
        "invalid_reasons": res["reasons"],
        "raw_max_gauge": _stats(raw_gauge[ok_idx]),
        "raw_n_vertices_outside": int(
            np.sum(halfspace_violation(res["x0_raw_final"][ok_idx], hs.subset(ok_idx)) > 0.0)
        ) if ok_idx.size else 0,
        "decoded_max_gauge": _stats(gauge[ok_idx]),
        "decoded_max_violation_px": _stats(viol[ok_idx]),
        "decoded_min_margin_px": _stats(margin[ok_idx]),
        "n_decoded_gauge_below_one": int(np.sum(gauge[ok_idx] < 1.0)) if ok_idx.size else 0,
        "decoded_gauge_below_one_fraction": float(np.mean(gauge[ok_idx] < 1.0)) if ok_idx.size else 0.0,
        "decoded_zero_violation_fraction": float(np.mean(viol[ok_idx] == 0.0)) if ok_idx.size else 0.0,
        "decoded_segment_inside_fraction": _stats(seg_ratio[ok_idx]),
        "n_numeric_anomalies": int(np.sum(~np.isfinite(res["x_final"]))),
        "analytic_relation_max_abs_error": float(np.nanmax(analytic_err)) if ok_idx.size else None,
        "note": ("only decoded_max_gauge / decoded_max_violation decide safety; the raw "
                 "prediction is allowed to leave P (plan §0 and §8 C)"),
    }


def shape_report(res: dict, dataset_dir: Path, split_name: str, canvas_size: float) -> dict:
    ok = res["valid"]
    idx = np.nonzero(ok)[0]
    trig = int(np.argmax(res["phases"] >= 1))
    out: dict = {"split": split_name}
    if idx.size == 0:
        return {**out, "error": "no valid samples"}
    final = res["x_final"][idx]
    raw_final = res["x0_raw_final"][idx]
    trigger = res["x0_history"][idx, trig]  # the unconditional prediction the polygon came from
    f_final = extract_star_features(final)
    f_raw = extract_star_features(raw_final)
    f_trig = extract_star_features(trigger)

    ref = load_split(dataset_dir / f"{split_name}.npz", canvas_size)
    arr = ref.arrays
    ds_radius = np.asarray(arr["outer_radius"], dtype=np.float64)
    ds_area = np.asarray(arr["star_area"], dtype=np.float64)

    areas = []
    for v in final:
        nxt = np.roll(v, -1, axis=0)
        areas.append(0.5 * abs(float(np.sum(v[:, 0] * nxt[:, 1] - v[:, 1] * nxt[:, 0]))))
    final_area = np.asarray(areas)

    from ..geometry.polygon import self_intersection_count

    self_int = np.array([self_intersection_count(v) for v in final])
    canvas_ok = np.all((final >= -1e-6) & (final <= canvas_size + 1e-6), axis=(1, 2))

    out.update({
        "n_valid": int(idx.size),
        "final_fit_residual": _stats(f_final.residual),
        "final_feature_valid_fraction": float(f_final.valid.mean()),
        "raw_final_fit_residual": _stats(f_raw.residual),
        "trigger_fit_residual": _stats(f_trig.residual),
        "trigger_feature_valid_fraction": float(f_trig.valid.mean()),
        "final_inner_outer_ratio": _stats(f_final.inner_ratio),
        "dataset_inner_outer_ratio": float(RHO),
        "final_outer_radius_px": _stats(f_final.scale),
        "raw_final_outer_radius_px": _stats(f_raw.scale),
        "trigger_outer_radius_px": _stats(f_trig.scale),
        "final_area_px2": _stats(final_area),
        "dataset_outer_radius_px": _stats(ds_radius),
        "dataset_area_px2": _stats(ds_area),
        "ks_distance_outer_radius_vs_dataset": _ks(f_final.scale, ds_radius),
        "ks_distance_area_vs_dataset": _ks(final_area, ds_area),
        "self_intersections": {"n_with_any": int(np.sum(self_int > 0)),
                               "max": int(self_int.max()) if self_int.size else 0},
        "inside_canvas_fraction": float(np.mean(canvas_ok)),
        "trigger_to_final_rmse_px": _stats(np.linalg.norm(final - trigger, axis=2).mean(axis=1)),
        "scale_ratio_final_over_trigger": _stats(f_final.scale / np.maximum(f_trig.scale, 1e-9)),
        "scale_ratio_final_over_raw": _stats(f_final.scale / np.maximum(f_raw.scale, 1e-9)),
        "raw_to_final_rmse_px": _stats(np.linalg.norm(final - raw_final, axis=2).mean(axis=1)),
        "decoder_relative_displacement": _stats(res["rel_displacement"][idx]),
        "geometry_only_reference": _geometry_only_reference(res, idx, trig),
        "note": ("the polygon is generated from the model's own prediction, so no Ground-Truth "
                 "pairing exists at inference; shape metrics are distributional plus pentagram-fit "
                 "based.  The scale drop is a property of the decoder (plan §6.1), not a safety "
                 "failure."),
    })
    return out


def _geometry_only_reference(res: dict, idx: np.ndarray, trig: int) -> dict:
    """``F_{P,1}`` applied to the *t_m* prediction, with no diffusion involved."""
    trigger = res["x0_history"][idx, trig]
    hs = res["polygons"].hs.subset(idx)
    mapped = gauge_map_lambda(trigger, hs, 1.0)
    f0 = extract_star_features(trigger)
    f1 = extract_star_features(mapped)
    num = np.linalg.norm(mapped - trigger, axis=2)
    den = np.linalg.norm(trigger - hs.center[:, None, :], axis=2)
    return {
        "description": "F_{P,1}(X0_hat^(m)) - pure geometry, no sampling",
        "scale_ratio_vs_trigger": _stats(f1.scale / np.maximum(f0.scale, 1e-9)),
        "fit_residual": _stats(f1.residual),
        "rmse_vs_trigger_px": _stats(num.mean(axis=1)),
        "max_relative_displacement": _stats((num / np.maximum(den, 1e-12)).max(axis=1)),
        "gauge_after": _stats(np.max(halfspace_gauge(mapped, hs), axis=1)),
    }


def polygon_report(res: dict, trig: int = 0) -> dict:
    """Plan §8 B: construction availability, with every failure label separated."""
    poly = res["polygons"]
    ok = res["valid"]
    summary = poly.summary()
    return {
        "construction": summary,
        "trigger_star_valid_rate": summary["trigger_star_valid_rate"],
        "polygon_valid_rate": summary["polygon_valid_rate"],
        "pred_containment_rate": summary["pred_containment_rate"],
        "construction_numeric_failure": summary["construction_numeric_failure"],
        "failure_histogram": poly.failure_histogram(),
        "rho_cal": summary["rho_cal"],
        "slack_px": _stats(_masked_max(poly.mu, poly.hs.mask)[ok]),
        "pred_gauge_max": _stats(poly.pred_gauge_max[ok]),
        "face_count": _stats(poly.n_faces[ok].astype(np.float64)),
        "label_invertibility": {
            "lambda_m": _stats(res["lambda_m"][ok]),
            "gauge_max_at_trigger": _stats(res["gauge_max_m"][ok]),
            "handoff_roundtrip_px": _stats(res["handoff_roundtrip"][ok]),
            "relative_displacement": _stats(res["rel_displacement"][ok]),
            "decoder_relative_displacement": _stats(res["rel_displacement"][ok]),
        },
        "decoded_max_gauge": _stats(res["decoded_gauge"][ok]),
        "numeric_anomalies": int(np.sum(~np.isfinite(res["x_final"]))),
        "source": "predicted_clean_star (no map, no obstacle data, no ground truth)",
        "note": ("a trigger-star failure is not a polygon-construction failure; the polygon "
                 "denominator is the number of valid trigger stars only"),
    }


def _write_per_sample_polygon_csv(res: dict, path: Path) -> None:
    poly = res["polygons"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "valid", "trigger_valid", "faces", "edge_count",
                    "rho_cal", "slack_px_max", "center_offset_ratio",
                    "pred_gauge_max", "area_ratio", "area_px2", "inradius_px",
                    "lambda_m", "gauge_max_at_trigger", "handoff_roundtrip_px",
                    "decoded_max_gauge", "decoded_max_violation", "failure", "reason"])
        for i in range(len(poly)):
            w.writerow([
                i, int(poly.valid[i]),
                int(poly.trigger_valid[i]) if poly.trigger_valid is not None else -1,
                int(poly.n_faces[i]) if poly.n_faces is not None else -1,
                int(poly.edge_count[i]), f"{float(poly.rho_cal):.10g}",
                f"{_nanmed(float(np.max(poly.mu[i][poly.hs.mask[i]]))):.10g}",
                f"{_nanmed(poly.center_offset_ratio[i]) if poly.center_offset_ratio is not None else float('nan'):.10g}",
                f"{poly.pred_gauge_max[i]:.10g}",
                f"{_nanmed(poly.area_ratio[i]) if poly.area_ratio is not None else float('nan'):.10g}",
                f"{poly.area[i]:.10g}", f"{poly.inradius[i]:.10g}",
                f"{_nanmed(res['lambda_m'][i]):.10g}",
                f"{_nanmed(res['gauge_max_m'][i]):.10g}",
                f"{_nanmed(res['handoff_roundtrip'][i]):.10g}",
                f"{_nanmed(res['decoded_gauge'][i]):.10g}",
                f"{_nanmed(res['decoded_violation'][i]):.10g}",
                FAIL_LABELS[int(poly.failure[i])], res["reasons"][i],
            ])


def make_plots(res: dict, outdir: Path, dataset_dir: Path, split_name: str) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = outdir / "evaluation" / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    ok = res["valid"]
    idx = np.nonzero(ok)[0]
    trig = _trigger_step(res)
    steps = np.arange(res["raw_gauge"].shape[1])
    if idx.size == 0:  # pragma: no cover - only if every trigger prediction failed
        return written

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, [_nanmed(res["raw_gauge"][idx, k]) for k in range(len(steps))],
            color="tab:orange", label="gauge(raw Z0_hat), median")
    ax.plot(steps, [_nanmed(np.percentile(res["raw_gauge"][idx, k], 90)) for k in range(len(steps))],
            color="tab:orange", ls=":", lw=0.9, label="gauge(raw), p90")
    ax.axhline(1.0, color="r", lw=0.8, ls=":", label="P boundary (g = 1)")
    ax.axvline(trig, color="k", lw=0.8, ls=":", label=f"trigger step {trig}")
    ax.set_yscale("log")
    ax.set_xlabel("DDIM step")
    ax.set_title("Raw prediction Gauge: the network is free to leave P (no feedback)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(plot_dir / "raw_gauge_trace.png", dpi=150)
    plt.close(fig)
    written.append("raw_gauge_trace.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    raw = res["raw_gauge"][idx, -1]
    dec = res["decoded_gauge"][idx]
    bins = np.linspace(0.0, max(2.0, float(np.nanmax(raw)) * 1.05), 40)
    ax.hist(raw, bins=bins, alpha=0.6, color="tab:orange", label="raw prediction")
    ax.hist(dec, bins=bins, alpha=0.8, color="tab:blue", label="decoded output")
    ax.axvline(1.0, color="r", lw=0.9, ls=":", label="P boundary")
    ax.set_xlabel("max Gauge of the final prediction")
    ax.set_title("g_out = g_raw / (1 + g_raw) < 1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "raw_vs_decoded_gauge.png", dpi=150)
    plt.close(fig)
    written.append("raw_vs_decoded_gauge.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(res["lambda_m"][idx], bins=30, color="tab:blue")
    ax.set_xlabel("hand-off multiplier lambda_m")
    ax.set_title("Adaptive multiplier: lam_m = max(floor, 21 G_m + delta)")
    fig.tight_layout()
    fig.savefig(plot_dir / "lambda_m_hist.png", dpi=150)
    plt.close(fig)
    written.append("lambda_m_hist.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(res["gauge_max_m"][idx], bins=30, color="tab:purple")
    ax.axvline(1.0, color="r", lw=0.9, ls=":", label="P boundary")
    ax.set_xlabel("G_m = max_i g_{P_m}(x_tm,i)")
    ax.set_title("Gauge of the noisy state at the trigger")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plot_dir / "gauge_max_at_trigger_hist.png", dpi=150)
    plt.close(fig)
    written.append("gauge_max_at_trigger_hist.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    viol = res["decoded_violation"][idx]
    ax.hist(viol, bins=30, color="tab:green")
    ax.set_xlabel("decoded max half-space violation (px)")
    ax.set_title("Decoded containment violation (0 = strictly inside)")
    fig.tight_layout()
    fig.savefig(plot_dir / "decoded_violation_hist.png", dpi=150)
    plt.close(fig)
    written.append("decoded_violation_hist.png")

    # raw prediction (outside P) vs decoded output (inside P)
    pick = idx[:6]
    if pick.size:
        poly = res["polygons"]
        fig, axes = plt.subplots(2, pick.size, figsize=(2.9 * pick.size, 6.2))
        axes = np.atleast_2d(axes)
        for col, i in enumerate(pick.tolist()):
            verts = poly.vertices[i]
            closed = np.vstack([verts, verts[:1]])
            for row, (star, title) in enumerate((
                (res["x0_raw_final"][i], f"raw Z0_hat (g={res['raw_gauge'][i, -1]:.2f})"),
                (res["x_final"][i], f"decoded D_P(Z0_hat) (g={res['decoded_gauge'][i]:.2f})"),
            )):
                ax = axes[row, col]
                ax.plot(closed[:, 0], closed[:, 1], "k-", lw=1.2)
                ax.fill(closed[:, 0], closed[:, 1], color="k", alpha=0.04)
                star_c = np.vstack([star, star[:1]])
                ax.plot(star_c[:, 0], star_c[:, 1], "-o", ms=2.5, lw=1.0,
                        color="tab:orange" if row == 0 else "tab:blue")
                ax.scatter(*poly.hs.center[i], marker="+", color="tab:green")
                ax.set_xlim(0, 128)
                ax.set_ylim(0, 128)
                ax.set_aspect("equal")
                ax.set_title(title, fontsize=7)
                ax.tick_params(labelsize=6)
        fig.suptitle("The polygon constrains the OUTPUT, not the raw prediction "
                     f"(lambda_m={res['lambda_m'][pick[0]]:.2f})", fontsize=9)
        fig.tight_layout()
        fig.savefig(plot_dir / "examples.png", dpi=150)
        plt.close(fig)
        written.append("examples.png")

    # shape distributions vs the dataset
    ref = load_split(dataset_dir / f"{split_name}.npz", 128.0)
    f_final = extract_star_features(res["x_final"][idx])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    axes[0].hist(np.asarray(ref.arrays["outer_radius"]), bins=40, alpha=0.6, label="dataset", density=True)
    axes[0].hist(f_final.scale, bins=40, alpha=0.6, label="generated", density=True)
    axes[0].set_title("outer radius (px)")
    axes[0].legend(fontsize=7)
    axes[1].hist(f_final.residual, bins=40, color="tab:red")
    axes[1].set_title("pentagram fit residual (relative)")
    axes[2].hist(f_final.inner_ratio, bins=40, color="tab:purple")
    axes[2].axvline(RHO, color="k", ls=":", label=f"exact rho={RHO:.3f}")
    axes[2].set_title("inner / outer radius ratio")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(plot_dir / "shape_distributions.png", dpi=150)
    plt.close(fig)
    written.append("shape_distributions.png")

    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate the delayed polygon-conditioned sampler")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--calibration", default=None,
                    help="calibration.json from the roster calibration (rho_cal, sigma_b)")
    ap.add_argument("--rho-cal", type=float, default=None, help="override rho_cal (px)")
    ap.add_argument("--sigma-b", type=float, default=None, help="override bridge noise scale")
    ap.add_argument("--bridge-steps", type=int, default=None, help="Heun steps")
    args = ap.parse_args(argv)

    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt, cfg, scaler = load_delayed_checkpoint(args.checkpoint, device)
    steps = int(args.steps or cfg.diffusion.get("ddim_steps", 50))
    outdir = Path(args.outdir) if args.outdir else OUTPUT_ROOT / (args.tag or f"eval_{args.split}")
    outdir.mkdir(parents=True, exist_ok=True)
    diffusion = GaussianDiffusion(
        num_timesteps=int(cfg.diffusion["num_timesteps"]),
        schedule=cfg.diffusion["schedule"],
        cosine_s=float(cfg.diffusion.get("cosine_s", 0.008)),
        abar_min=float(cfg.diffusion.get("abar_min", 1e-3)),
    ).to(device)

    calibration = load_calibration(args.calibration) if args.calibration else None
    rho_cal = args.rho_cal if args.rho_cal is not None else (
        calibration.rho_cal if calibration else None)
    sigma_b = args.sigma_b if args.sigma_b is not None else (
        calibration.sigma_b if calibration else None)
    print(f"[eval] checkpoint={args.checkpoint} split={args.split} n={args.n} steps={steps} "
          f"rho_cal={rho_cal} sigma_b={sigma_b}")
    res = sample_split(model, diffusion, scaler, cfg, args.n, steps, args.seed, device,
                       rho_cal=rho_cal, sigma_b=sigma_b, n_bridge_steps=args.bridge_steps)
    print(f"[eval] valid {int(res['valid'].sum())}/{len(res['valid'])}  "
          f"failure histogram {res['polygons'].failure_histogram()}")

    _write_per_step_csv(res, outdir / "sampling")
    trig_idx = _trigger_step(res)
    np.savez_compressed(
        outdir / "sampling" / "generated_samples.npz",
        x_final=res["x_final"],
        x0_raw_final=res["x0_raw_final"],
        x0_at_trigger=res["x0_history"][:, trig_idx],
        trigger_center=res["trigger_center"],
        trigger_theta=res["theta"],
        trigger_scale=res["scale"],
        trigger_residual=res["residual"],
        lambda_m=res["lambda_m"],
        gauge_max_m=res["gauge_max_m"],
        handoff_roundtrip=res["handoff_roundtrip"],
        z_final=res["z_final"],
        x_tm=res["x_tm"],
        raw_gauge=res["raw_gauge"],
        raw_violation=res["raw_violation"],
        decoded_gauge=res["decoded_gauge"],
        decoded_violation=res["decoded_violation"],
        rel_displacement=res["rel_displacement"],
        phases=res["phases"],
        timesteps=res["timesteps"],
        valid=res["valid"],
        polygon_normals=res["polygons"].hs.normals,
        polygon_d=res["polygons"].hs.d,
        polygon_center=res["polygons"].hs.center,
        polygon_mask=res["polygons"].hs.mask,
        polygon_failure=res["polygons"].failure,
    )
    _write_per_sample_polygon_csv(res, outdir / "polygon_generation" / "per_sample_polygon.csv")
    dump_json(polygon_report(res, trig_idx), outdir / "polygon_generation" / "polygon_generation_report.json")
    examples = _write_examples(res, outdir)
    dump_json({"n_examples": len(examples), "examples": [e["sample"] for e in examples]},
              outdir / "polygon_generation" / "examples" / "index.json")

    containment = containment_report(res, args.split)
    dump_json(containment, outdir / "evaluation" / "polygon_containment.json")
    dump_json(shape_report(res, Path(args.dataset), args.split, cfg.canvas_size),
              outdir / "evaluation" / "shape_metrics.json")
    plots = make_plots(res, outdir, Path(args.dataset), args.split)
    dump_json({"plots": plots}, outdir / "evaluation" / "plots" / "index.json")

    ok = res["valid"]
    steps_summary = []
    for k in range(len(res["timesteps"])):
        steps_summary.append({
            "step": k,
            "timestep": int(res["timesteps"][k]),
            "phase": PHASE_LABELS[int(res["phases"][0, k])],
            "raw_gauge_median": _nanmed(res["raw_gauge"][ok, k]),
            "raw_violation_median": _nanmed(res["raw_violation"][ok, k]),
        })
    manifest = {
        "experiment": "delayed_polygon_gauge_diffusion",
        "decoder": "single final Gauge decode, lambda = 1, no projection / QP / ALM / clipping",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_val_loss": ckpt.get("val_loss"),
        "backbone_init": ckpt.get("backbone_init"),
        "dataset": str(args.dataset),
        "dataset_split": args.split,
        "n_samples": int(args.n),
        "ddim_steps": steps,
        "seed": int(args.seed),
        "calibration": calibration.as_dict() if calibration else None,
        "rho_cal": rho_cal,
        "sigma_b": sigma_b,
        "bridge_steps": int(args.bridge_steps or cfg.delayed.bridge.n_steps),
        "trigger_timestep": int(cfg.delayed.trigger_timestep),
        "trigger_step_index": trig_idx,
        "trigger_timestep_actual": int(res["timesteps"][trig_idx]),
        "end_to_end": {
            "valid_trigger_stars": int(res["polygons"].trigger_valid.sum())
            if res["polygons"].trigger_valid is not None else None,
            "valid_polygons": int(res["polygons"].valid.sum()),
            "decoded_outputs": int(res["valid"].sum()),
            "end_to_end_success_rate": float(res["valid"].mean()),
        },
        "config": cfg.to_dict(),
        "scaler": scaler.to_dict(),
        "environment": python_environment(),
        "per_step_summary": steps_summary,
        "phase_layout": [PHASE_LABELS[int(p)] for p in res["phases"][0]],
    }
    dump_json(manifest, outdir / "experiment_manifest.json")
    dump_json({
        "checkpoint": str(args.checkpoint),
        "sha256": sha256_file(args.checkpoint),
        "epoch": ckpt.get("epoch"),
        "val_loss_at_save": ckpt.get("val_loss"),
        "train_log_row_at_save": ckpt.get("train_log_row"),
        "seed": ckpt.get("seed"),
        "trigger_timestep": ckpt.get("trigger_timestep"),
        "method": ckpt.get("method"),
        "backbone_init": ckpt.get("backbone_init"),
        "scaler": ckpt.get("scaler"),
        "config": ckpt.get("config"),
        "audit": {
            "shared_denoiser": "MLPDenoiser (data_dim=20, cond_dim=256, hidden=512, n_blocks=8)",
            "condition_encoders": "star (5->128->128) + polygon edges (3->128->128, masked pool, reference point)",
            "null_tokens": "two independent learnable vectors; the fusion head is zero-initialised",
            "ground_truth_in_inference_path": False,
            "gauge_map_inside_ddim_loop": False,
        },
        "state_dict_key_count": len(ckpt["model"]),
    }, outdir / "checkpoint_info.json")
    import yaml

    with (outdir / "config_resolved.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False, allow_unicode=True)
    print(f"[eval] artifacts written to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
