"""Evaluation and deliverable writer (plan sections 11.7 and 12).

Runs the frozen pipeline on the requested split, then writes everything the plan
asks for into ``outputs/delayed_polygon_gauge_diffusion/``:

    sampling/per_step_lambda.csv        lambda per (sample, DDIM step)
    sampling/per_step_geometry.csv      Gauge / violation / displacement per step
    sampling/generated_samples.npz      final stars, trigger predictions, polygons
    polygon_generation/…                generation report + per-sample CSV
    evaluation/polygon_containment.json final containment and violation audit
    evaluation/shape_metrics.json       pentagram / distribution metrics
    evaluation/plots/*.png              lambda curve, contraction, examples, …

No model is trained here and no Ground Truth enters the sampling path: the
polygon always comes from the model's own ``X0_hat^(m)``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import load_split
from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..models.normalization import CoordScaler
from ..utils import EXPERIMENT_ROOT, dump_json, python_environment, sha256_file
from .config import DelayedConfig, ExperimentConfig
from .gauge_schedule import progress_u
from .halfspace_ops import gauge_map_lambda, halfspace_gauge, halfspace_margin, halfspace_violation
from .model import DelayedDenoiser
from .polygon_generator import FAIL_LABELS
from .sampling import PHASE_LABELS, sample_delayed_batch
from .star_features import RHO, extract_star_features

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"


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
    cfg = ExperimentConfig(
        raw=raw,
        delayed=DelayedConfig.from_dict(raw["delayed_polygon_condition"]),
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
) -> dict:
    """Batch-wise delayed sampling; returns concatenated per-step records."""
    keys = ("x_final", "x0_raw_final", "trigger_center", "trigger_theta", "trigger_scale",
            "trigger_residual", "lambdas", "gauge_before", "gauge_after", "violation_before",
            "violation_after", "rel_displacement", "valid", "x0_history")
    acc: dict = {k: [] for k in keys}
    poly_parts = []
    for start in range(0, n_samples, chunk):
        n = min(chunk, n_samples - start)
        out = sample_delayed_batch(
            model, diffusion, scaler, cfg.delayed, n_samples=n, steps=steps,
            seed=seed + 1000 * start, device=device,
        )
        for k in keys:
            acc[k].append(getattr(out, k))
        poly_parts.append(out.polygons)
        acc.setdefault("phases", []).append(out.phases)
        acc.setdefault("timesteps", []).append(out.timesteps)
        acc.setdefault("reasons", []).extend(out.reasons)
    merged = {k: np.concatenate(acc[k], axis=0) for k in keys}
    merged["reasons"] = acc["reasons"]
    merged["phases"] = acc["phases"][0]
    merged["timesteps"] = acc["timesteps"][0]
    merged["polygons"] = _merge_polygons(poly_parts)
    return merged


def _merge_polygons(parts):
    from .halfspace_ops import HalfspaceSet
    from .polygon_generator import PolygonBatch

    hs = HalfspaceSet(
        normals=np.concatenate([p.hs.normals for p in parts]),
        d=np.concatenate([p.hs.d for p in parts]),
        center=np.concatenate([p.hs.center for p in parts]),
        mask=np.concatenate([p.hs.mask for p in parts]),
    )
    return PolygonBatch(
        hs=hs,
        collision_ratio=np.concatenate([p.collision_ratio for p in parts]),
        max_gauge=np.concatenate([p.max_gauge for p in parts]),
        lambda_initial=np.concatenate([p.lambda_initial for p in parts]),
        area=np.concatenate([p.area for p in parts]),
        inradius=np.concatenate([p.inradius for p in parts]),
        n_vertices=np.concatenate([p.n_vertices for p in parts]),
        edge_count=np.concatenate([p.edge_count for p in parts]),
        cut_mask=np.concatenate([p.cut_mask for p in parts]),
        attempts=np.concatenate([p.attempts for p in parts]),
        valid=np.concatenate([p.valid for p in parts]),
        failure=np.concatenate([p.failure for p in parts]),
        vertices=[v for p in parts for v in p.vertices],
        n_faces=np.concatenate([p.n_faces for p in parts]) if parts[0].n_faces is not None else None,
    )


def _write_per_step_csv(res: dict, sampling_dir: Path) -> None:
    n, n_trans = res["lambdas"].shape
    sampling_dir.mkdir(parents=True, exist_ok=True)
    with (sampling_dir / "per_step_lambda.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "step", "timestep", "phase", "lambda"])
        for i in range(n):
            for k in range(n_trans):
                w.writerow([i, k, int(res["timesteps"][k]), PHASE_LABELS[int(res["phases"][k])],
                            f"{res['lambdas'][i, k]:.10g}"])
    with (sampling_dir / "per_step_geometry.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "step", "timestep", "phase", "lambda", "gauge_before", "gauge_after",
                    "violation_before", "violation_after", "relative_displacement"])
        for i in range(n):
            for k in range(n_trans):
                w.writerow([
                    i, k, int(res["timesteps"][k]), PHASE_LABELS[int(res["phases"][k])],
                    f"{res['lambdas'][i, k]:.10g}",
                    f"{res['gauge_before'][i, k]:.10g}",
                    f"{res['gauge_after'][i, k]:.10g}",
                    f"{res['violation_before'][i, k]:.10g}",
                    f"{res['violation_after'][i, k]:.10g}",
                    f"{res['rel_displacement'][i, k]:.10g}",
                ])


def _write_examples(res: dict, outdir: Path, limit: int = 8) -> list[dict]:
    """One JSON per example: the star predicted at t_m, the polygon, the final star."""
    ex_dir = outdir / "polygon_generation" / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    ok = np.nonzero(res["valid"])[0][:limit]
    trig = int(np.argmax(res["phases"] >= 1))
    records = []
    for i in ok.tolist():
        poly = res["polygons"]
        rec = {
            "sample": i,
            "trigger_timestep": int(res["timesteps"][trig]),
            "predicted_star_at_trigger": res["x0_history"][i, trig].tolist(),
            "polygon_vertices": poly.vertices[i].tolist(),
            "polygon_center": poly.hs.center[i].tolist(),
            "polygon_normals": poly.hs.normals[i][poly.hs.mask[i]].tolist(),
            "polygon_d": poly.hs.d[i][poly.hs.mask[i]].tolist(),
            "polygon_edge_count": int(poly.edge_count[i]),
            "collision_ratio": float(poly.collision_ratio[i]),
            "max_gauge_at_trigger": float(poly.max_gauge[i]),
            "lambda_initial": float(poly.lambda_initial[i]),
            "final_star": res["x_final"][i].tolist(),
            "final_max_violation": float(np.max(halfspace_violation(res["x_final"][i][None],
                                                                    poly.hs.subset(np.array([i]))))),
            "final_max_gauge": float(np.max(halfspace_gauge(res["x_final"][i][None],
                                                            poly.hs.subset(np.array([i]))))),
            "lambda_curve": res["lambdas"][i].tolist(),
        }
        records.append(rec)
        dump_json(rec, ex_dir / f"example_{i:04d}.json")
    return records


def containment_report(res: dict, split_name: str) -> dict:
    ok = res["valid"]
    hs = res["polygons"].hs
    n = int(len(ok))
    n_valid = int(ok.sum())
    viol = np.full(n, np.nan)
    gauge = np.full(n, np.nan)
    margin = np.full(n, np.nan)
    seg_inside = np.zeros(n, dtype=bool)
    seg_len = np.full(n, np.nan)
    ok_idx = np.nonzero(ok)[0]
    if ok_idx.size:
        sub = hs.subset(ok_idx)
        x = res["x_final"][ok_idx]
        viol[ok_idx] = np.max(halfspace_violation(x, sub), axis=1)
        gauge[ok_idx] = np.max(halfspace_gauge(x, sub), axis=1)
        margin[ok_idx] = np.min(halfspace_margin(x, sub), axis=1)
        from .halfspace_ops import segment_inside_length

        inside, total = segment_inside_length(x, np.roll(x, -1, axis=1), sub)
        seg_len[ok_idx] = inside.sum(axis=1) / np.maximum(total.sum(axis=1), 1e-12)
        seg_inside[ok_idx] = inside.sum(axis=1) >= total.sum(axis=1) - 1e-9
    return {
        "split": split_name,
        "n_samples": n,
        "n_valid": n_valid,
        "valid_fraction": float(n_valid / n) if n else 0.0,
        "invalid_reasons": res["reasons"],
        "final_max_violation_px": _stats(viol),
        "final_max_gauge": _stats(gauge),
        "final_min_margin_px": _stats(margin),
        "n_samples_fully_inside": int(np.sum(viol[ok_idx] == 0.0)) if ok_idx.size else 0,
        "fully_inside_fraction": float(np.mean(viol[ok_idx] == 0.0)) if ok_idx.size else 0.0,
        "n_samples_gauge_below_one": int(np.sum(gauge[ok_idx] < 1.0)) if ok_idx.size else 0,
        "segment_inside_fraction": _stats(seg_len[ok_idx]) if ok_idx.size else {},
        "all_segments_inside_fraction": float(np.mean(seg_inside[ok_idx])) if ok_idx.size else 0.0,
        "n_numeric_anomalies": int(np.sum(~np.isfinite(res["x_final"]))),
        "note": ("containment is guaranteed for the Gauge-mapped final output only, not for the "
                 "unmapped intermediate noisy states (plan section 7.6)"),
    }


def shape_report(res: dict, dataset_dir: Path, split_name: str, canvas_size: float) -> dict:
    ok = res["valid"]
    idx = np.nonzero(ok)[0]
    trig = int(np.argmax(res["phases"] >= 1))
    out: dict = {"split": split_name}
    if idx.size == 0:
        return {**out, "error": "no valid samples"}
    final = res["x_final"][idx]
    trigger = res["x0_history"][idx, trig]  # the unconditional prediction the polygon came from
    f_final = extract_star_features(final)
    f_trig = extract_star_features(trigger)

    ref = load_split(dataset_dir / f"{split_name}.npz", canvas_size)
    arr = ref.arrays
    ds_radius = np.asarray(arr["outer_radius"], dtype=np.float64)
    ds_area = np.asarray(arr["star_area"], dtype=np.float64)
    ds_inner_ratio = RHO * np.ones_like(ds_radius)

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
        "trigger_fit_residual": _stats(f_trig.residual),
        "trigger_feature_valid_fraction": float(f_trig.valid.mean()),
        "final_inner_outer_ratio": _stats(f_final.inner_ratio),
        "final_outer_radius_px": _stats(f_final.scale),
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
        "geometry_only_reference": _geometry_only_reference(res, idx, trig),
        "note": ("the polygon is generated from the model's own prediction, so no Ground-Truth "
                 "pairing exists at inference; shape metrics are distributional plus pentagram-fit "
                 "based"),
    })
    return out


def _geometry_only_reference(res: dict, idx: np.ndarray, trig: int) -> dict:
    """``F_{P,1}`` applied to the *t_m* prediction, with no diffusion involved.

    This separates "the Gauge constraint distorts the shape" from "the diffusion
    sampler failed": it is the pure geometry image of the very prediction the
    polygon was cut into.
    """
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
    poly = res["polygons"]
    ok = res["valid"]
    return {
        "failure_analysis": _failure_analysis(res, trig),
        "generation": poly.summary(),
        "collision_ratio": _stats(poly.collision_ratio[ok]),
        "max_gauge": _stats(poly.max_gauge[ok]),
        "lambda_initial": _stats(poly.lambda_initial[ok]),
        "failure_rate": poly.failure_rate,
        "failure_histogram": poly.failure_histogram(),
        "numeric_anomalies": int(np.sum(~np.isfinite(res["x_final"]))),
        "source": "predicted_clean_star (no map, no obstacle data, no ground truth)",
    }


def _write_per_sample_polygon_csv(res: dict, path: Path) -> None:
    poly = res["polygons"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "valid", "rows_drawn", "edge_count", "cut_faces", "collision_ratio",
                    "max_gauge", "lambda_initial", "area_px2", "inradius_px", "attempts",
                    "failure", "reason"])
        for i in range(len(poly)):
            w.writerow([
                i, int(poly.valid[i]), int(poly.n_faces[i]) if poly.n_faces is not None else -1,
                int(poly.edge_count[i]), int(poly.cut_mask[i].sum()),
                f"{poly.collision_ratio[i]:.10g}", f"{poly.max_gauge[i]:.10g}",
                f"{poly.lambda_initial[i]:.10g}", f"{poly.area[i]:.10g}",
                f"{poly.inradius[i]:.10g}", int(poly.attempts[i]),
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
    trig = int(np.argmax(res["phases"] >= 1))
    steps = np.arange(len(res["phases"]))

    fig, ax = plt.subplots(figsize=(7, 4))
    for q in (0.1, 0.5, 0.9):
        ax.plot(steps, np.nanpercentile(res["lambdas"][ok], int(q * 100), axis=0),
                label=f"lambda p{int(q*100)}")  # NaN during the null phase, by design
    ax.axvline(trig, color="k", ls=":", label=f"trigger step {trig}")
    ax.set_yscale("log")
    ax.set_xlabel("DDIM step")
    ax.set_ylabel("Gauge multiplier lambda")
    ax.set_title("Time-varying multiplier (log scale), smoothstep on log-SNR progress")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "lambda_contraction.png", dpi=150)
    plt.close(fig)
    written.append("lambda_contraction.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, [_nanmed(res["gauge_before"][ok, k]) for k in range(len(steps))],
            label="gauge before map (median)")
    ax.plot(steps, [_nanmed(res["gauge_after"][ok, k]) for k in range(len(steps))],
            label="gauge after map (median)")
    ax.plot(steps, [_nanmed(res["lambdas"][ok, k]) for k in range(len(steps))], "--", label="lambda")
    ax.axhline(1.0, color="r", lw=0.8, ls=":")
    ax.axvline(trig, color="k", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("DDIM step")
    ax.set_title("Gauge value of the clean prediction, before and after the map")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "gauge_contraction.png", dpi=150)
    plt.close(fig)
    written.append("gauge_contraction.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(res["polygons"].collision_ratio[ok], bins=30, color="tab:blue")
    ax.set_xlabel("collision ratio C = length(Gamma \\ P) / length(Gamma)")
    ax.set_title("Collision ratio of the synthesized polygons")
    fig.tight_layout()
    fig.savefig(plot_dir / "collision_ratio_hist.png", dpi=150)
    plt.close(fig)
    written.append("collision_ratio_hist.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    viol = np.max(halfspace_violation(res["x_final"][ok], res["polygons"].hs.subset(np.nonzero(ok)[0])), axis=1)
    ax.hist(viol, bins=30, color="tab:green")
    ax.set_xlabel("final max half-space violation (px)")
    ax.set_title("Final containment violation (0 = strictly inside)")
    fig.tight_layout()
    fig.savefig(plot_dir / "final_violation_hist.png", dpi=150)
    plt.close(fig)
    written.append("final_violation_hist.png")

    # examples: trigger prediction + polygon, and the final star inside the polygon
    idx = np.nonzero(ok)[0][:6]
    if idx.size:
        fig, axes = plt.subplots(2, idx.size, figsize=(3.0 * idx.size, 6.2))
        axes = np.atleast_2d(axes)
        for col, i in enumerate(idx.tolist()):
            poly = res["polygons"]
            verts = poly.vertices[i]
            trig_star = res["x0_raw_final"][i]
            final_star = res["x_final"][i]
            for row, (star, title) in enumerate((
                (trig_star, f"t_m prediction + P  (C={poly.collision_ratio[i]:.2f})"),
                (final_star, f"final (lambda=1, inside P)"),
            )):
                ax = axes[row, col]
                closed = np.vstack([verts, verts[:1]])
                ax.plot(closed[:, 0], closed[:, 1], "k-", lw=1.2)
                star_c = np.vstack([star, star[:1]])
                ax.plot(star_c[:, 0], star_c[:, 1], "-o", ms=2.5, lw=1.0, color="tab:orange")
                ax.scatter(*poly.hs.center[i], marker="+", color="tab:blue")
                ax.set_xlim(0, 128)
                ax.set_ylim(0, 128)
                ax.set_aspect("equal")
                ax.set_title(title, fontsize=7)
                ax.tick_params(labelsize=6)
        fig.suptitle("Delayed polygon-conditioned Gauge diffusion: trigger geometry and final sample", fontsize=9)
        fig.tight_layout()
        fig.savefig(plot_dir / "examples.png", dpi=150)
        plt.close(fig)
        written.append("examples.png")

    # shape distributions vs the dataset
    ref = load_split(dataset_dir / f"{split_name}.npz", 128.0)
    f_final = extract_star_features(res["x_final"][ok])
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



def _failure_analysis(res: dict, trig: int) -> dict:
    """Characterise the unusable samples and test whether retries would rescue them."""
    from .config import PolygonGeneratorConfig
    from .polygon_generator import generate_polygons as _gen

    poly = res["polygons"]
    ok = res["valid"]
    trig_pred = res["x0_history"][:, trig]
    all_feats = extract_star_features(trig_pred)
    failed = np.nonzero(~ok)[0]
    star_bad = np.nonzero([r.startswith("star_feature") for r in res["reasons"]])[0]
    poly_bad = np.nonzero([r.startswith("polygon") for r in res["reasons"]])[0]
    out = {
        "n_samples": int(len(ok)),
        "n_unusable": int((~ok).sum()),
        "n_trigger_degenerate": int(star_bad.size),
        "n_polygon_generation_failed": int(poly_bad.size),
        "trigger_scale_p50_all": float(np.percentile(all_feats.scale, 50)),
    }
    if failed.size:
        feats_failed = extract_star_features(trig_pred[failed])
        out["trigger_scale_p50_unusable"] = float(np.percentile(feats_failed.scale, 50))
        out["unusable_feature_residual_p50"] = float(np.percentile(feats_failed.residual, 50))
        retry = {}
        for attempts in (40, 400):
            cfg = PolygonGeneratorConfig(max_attempts=attempts)
            pb = _gen(trig_pred[failed], feats_failed, np.random.default_rng(1729 + attempts), cfg)
            retry[str(attempts)] = {"recovered_fraction": float(pb.valid.mean())}
        out["retry_recovery"] = retry
    return out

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

    print(f"[eval] checkpoint={args.checkpoint} split={args.split} n={args.n} steps={steps}")
    res = sample_split(model, diffusion, scaler, cfg, args.n, steps, args.seed, device)
    print(f"[eval] valid {int(res['valid'].sum())}/{len(res['valid'])}  "
          f"failure histogram {res['polygons'].failure_histogram()}")

    _write_per_step_csv(res, outdir / "sampling")

    # per-step Gauge-mapped clean predictions (section 11.7): the deterministic
    # image of the recorded raw predictions, identical to what the sampler fed to DDIM
    trig_idx = int(np.argmax(res["phases"] >= 1))
    hs_all = res["polygons"].hs
    x0mapped = np.full_like(res["x0_history"], np.nan)
    for k in range(len(res["phases"])):
        if res["phases"][k] >= 1:
            x0mapped[:, k] = gauge_map_lambda(res["x0_history"][:, k], hs_all, res["lambdas"][:, k])
    np.savez_compressed(
        outdir / "sampling" / "generated_samples.npz",
        x_final=res["x_final"],
        x0_raw_final=res["x0_raw_final"],
        x0_at_trigger=res["x0_history"][:, trig_idx],
        x0_mapped_history=x0mapped,
        trigger_center=res["trigger_center"],
        trigger_theta=res["trigger_theta"],
        trigger_scale=res["trigger_scale"],
        trigger_residual=res["trigger_residual"],
        lambdas=res["lambdas"],
        phases=res["phases"],
        timesteps=res["timesteps"],
        valid=res["valid"],
        polygon_normals=res["polygons"].hs.normals,
        polygon_d=res["polygons"].hs.d,
        polygon_center=res["polygons"].hs.center,
        polygon_mask=res["polygons"].hs.mask,
    )
    _write_per_sample_polygon_csv(res, outdir / "polygon_generation" / "per_sample_polygon.csv")
    dump_json(polygon_report(res, trig_idx), outdir / "polygon_generation" / "polygon_generation_report.json")
    examples = _write_examples(res, outdir)
    dump_json({"n_examples": len(examples), "examples": [e["sample"] for e in examples]},
              outdir / "polygon_generation" / "examples" / "index.json")

    dump_json(containment_report(res, args.split), outdir / "evaluation" / "polygon_containment.json")
    dump_json(shape_report(res, Path(args.dataset), args.split, cfg.canvas_size),
              outdir / "evaluation" / "shape_metrics.json")
    plots = make_plots(res, outdir, Path(args.dataset), args.split)
    dump_json({"plots": plots}, outdir / "evaluation" / "plots" / "index.json")

    # per-step aggregate, also written as a compact JSON for the report
    trig = int(np.argmax(res["phases"] >= 1))
    ok = res["valid"]
    steps_summary = []
    for k in range(len(res["phases"])):
        steps_summary.append({
            "step": k,
            "timestep": int(res["timesteps"][k]),
            "phase": PHASE_LABELS[int(res["phases"][k])],
            "lambda_median": _nanmed(res["lambdas"][ok, k]),
            "gauge_before_median": _nanmed(res["gauge_before"][ok, k]),
            "gauge_after_median": _nanmed(res["gauge_after"][ok, k]),
            "violation_after_median": _nanmed(res["violation_after"][ok, k]),
            "rel_displacement_median": _nanmed(res["rel_displacement"][ok, k]),
        })
    manifest = {
        "experiment": "delayed_polygon_gauge_diffusion",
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
        "trigger_timestep": int(cfg.delayed.trigger_timestep),
        "trigger_step_index": trig,
        "trigger_timestep_actual": int(res["timesteps"][trig]),
        "config": cfg.to_dict(),
        "scaler": scaler.to_dict(),
        "environment": python_environment(),
        "per_step_summary": steps_summary,
        "phase_layout": [PHASE_LABELS[int(p)] for p in res["phases"]],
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
