"""Phase 4: recompute the error decomposition with proper four-level alignment.

The previous round reported ``1 - aligned/raw`` as a "rotation share", which is
not an additive decomposition and also mixed rotation with scale.  Here every
prediction is scored with

    raw / translation-only / rigid (Kabsch, det R = +1) / similarity (no reflection)

plus the separate component errors (centroid, rotation angle, scale ratio, tip
direction, principal axis, residual shape).

Predictions are regenerated with the repaired sampler at a fixed step count and
seed, so the numbers are reproducible; nothing is overwritten.

    python -m experiments.gauge_polygon_star.repair.procrustes --dataset <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..data.dataset import load_split  # noqa: E402
from ..diffusion.methods import DecodeContext, decode  # noqa: E402
from ..diffusion.sample import load_bundle  # noqa: E402
from ..utils import dump_json, EXPERIMENT_ROOT, OUTPUT_DIR  # noqa: E402
from .alignment import ALIGNMENT_KEYS, align_and_score  # noqa: E402
from .ddim_sweep import methods_for, sample_with_mode  # noqa: E402

REPAIR_DIR = OUTPUT_DIR.with_name("repair_no_retrain")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4 Procrustes decomposition")
    ap.add_argument("--dataset", default=str(OUTPUT_DIR / "data" / "dataset_20261203_181659"))
    ap.add_argument("--runs", default=str(OUTPUT_DIR / "runs"))
    ap.add_argument("--outdir", default=str(REPAIR_DIR / "procrustes"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--alpha-prev-mode", default="next_timestep")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir).resolve()
    (outdir / "plots").mkdir(parents=True, exist_ok=True)
    split = load_split(Path(args.dataset) / f"{args.split}.npz")
    if args.n < split.n:
        split = split.subset(np.arange(args.n))
    ctx = DecodeContext.from_split(split)
    gt_all = np.asarray(split.arrays["star_vertices"], dtype=np.float64)
    ids = [str(x) for x in split.arrays["sample_id"]]

    rows: list[dict] = []
    for run_dir in sorted(Path(args.runs).iterdir()):
        ckpt = run_dir / "best.pt"
        if not ckpt.is_file():
            continue
        bundle = load_bundle(ckpt, device=args.device)
        meta = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        z = sample_with_mode(bundle, split, args.alpha_prev_mode, args.steps, args.seed)
        for method in methods_for(bundle.method):
            stars, _ = decode(method, z, bundle.scaler, ctx)
            for i in range(split.n):
                sc = align_and_score(stars[i], gt_all[i])
                rows.append({
                    "run": run_dir.name, "method": method, "seed": int(meta["seed"]),
                    "steps": args.steps, "sample_id": ids[i],
                    "edge_count": int(split.arrays["edge_count"][i]),
                    **sc,
                })
        print(f"[procrustes] {run_dir.name:28s} done", flush=True)

    with (outdir / "per_sample.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # ---------------- summary
    summary: dict = {
        "definition": {
            "raw_rmse": "no alignment",
            "translation_rmse": "centroids aligned only",
            "rigid_rmse": "Kabsch rotation, det(R)=+1, no scaling, no reflection",
            "similarity_rmse": "rotation + uniform scale, no reflection",
            "relative_reduction_*": ("1 - aligned/raw. NOT an additive decomposition and NOT a "
                                     "'rotation share'; the components below are reported separately"),
            "steps": args.steps, "seed": args.seed, "alpha_prev_mode": args.alpha_prev_mode,
        },
        "by_method": {},
    }
    for method in sorted({r["method"] for r in rows}):
        sel = [r for r in rows if r["method"] == method]
        def m(k):
            return float(np.mean([r[k] for r in sel]))
        def med(k):
            return float(np.median([r[k] for r in sel]))
        summary["by_method"][method] = {
            "n_samples": len(sel),
            "raw_rmse_mean_px": m("raw_rmse"),
            "raw_rmse_median_px": med("raw_rmse"),
            "translation_rmse_mean_px": m("translation_rmse"),
            "rigid_rmse_mean_px": m("rigid_rmse"),
            "similarity_rmse_mean_px": m("similarity_rmse"),
            "relative_reduction_translation": m("relative_reduction_translation"),
            "relative_reduction_rigid": m("relative_reduction_rigid"),
            "relative_reduction_similarity": m("relative_reduction_similarity"),
            "centroid_error_mean_px": m("centroid_error_px"),
            "abs_rotation_mean_deg": m("abs_rotation_deg"),
            "abs_rotation_p95_deg": float(np.percentile([r["abs_rotation_deg"] for r in sel], 95)),
            "similarity_scale_mean": m("similarity_scale"),
            "similarity_scale_p5": float(np.percentile([r["similarity_scale"] for r in sel], 5)),
            "similarity_scale_p50": float(np.percentile([r["similarity_scale"] for r in sel], 50)),
            "similarity_scale_p95": float(np.percentile([r["similarity_scale"] for r in sel], 95)),
            "similarity_scale_rms_dev": float(np.sqrt(np.mean(
                [(r["similarity_scale"] - 1.0) ** 2 for r in sel]))),
            "scale_ratio_radial_mean": m("scale_ratio_radial"),
            "scale_ratio_radial_p5": float(np.percentile([r["scale_ratio_radial"] for r in sel], 5)),
            "scale_ratio_radial_p95": float(np.percentile([r["scale_ratio_radial"] for r in sel], 95)),
            "tip_angle_error_mean_deg": m("tip_angle_error_deg"),
            "tip_angle_mod72_mean_deg": m("tip_angle_error_mod72_deg"),
            "principal_axis_error_mean_deg": m("principal_axis_error_deg"),
            "rotation_det_min": float(np.min([r["rotation_det"] for r in sel])),
            "rotation_det_max": float(np.max([r["rotation_det"] for r in sel])),
        }
    dump_json(summary, outdir / "summary.json")

    # ---------------- plots
    methods = sorted(summary["by_method"])
    levels = ("raw_rmse", "translation_rmse", "rigid_rmse", "similarity_rmse")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ax = axes[0]
    width = 0.8 / max(len(methods), 1)
    for j, method in enumerate(methods):
        vals = [np.mean([r[k] for r in rows if r["method"] == method]) for k in levels]
        ax.bar(np.arange(len(levels)) + j * width, vals, width=width, label=method)
    ax.set_xticks(np.arange(len(levels)) + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([k.replace("_rmse", "") for k in levels], fontsize=8)
    ax.set_ylabel("RMSE (px)")
    ax.set_title("error at four alignment levels", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    for method in methods:
        sel = [r for r in rows if r["method"] == method]
        ax.hist([r["abs_rotation_deg"] for r in sel], bins=60, alpha=0.55, label=method)
    ax.set_xlabel("|rotation| of the similarity fit (deg)")
    ax.set_title("rotation component (reported separately)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(outdir / "plots" / "alignment_levels.png", dpi=140, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
    for ax, key, label in ((axes[0], "centroid_error_px", "centroid error (px)"),
                           (axes[1], "scale_ratio_radial", "radial scale ratio (pred/gt)"),
                           (axes[2], "tip_angle_error_mod72_deg", "tip direction error mod 72° (deg)"),
                           (axes[3], "similarity_rmse", "residual shape error (px)")):
        data = [[r[key] for r in rows if r["method"] == method] for method in methods]
        ax.boxplot(data, tick_labels=methods, showfliers=False)
        ax.set_title(label, fontsize=8)
        ax.tick_params(labelsize=6)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "plots" / "components.png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"\n[procrustes] -> {outdir.relative_to(EXPERIMENT_ROOT)}")
    for method, v in summary["by_method"].items():
        print(f"  {method:15s} raw {v['raw_rmse_mean_px']:.3f} | transl {v['translation_rmse_mean_px']:.3f} "
              f"| rigid {v['rigid_rmse_mean_px']:.3f} | similarity {v['similarity_rmse_mean_px']:.3f} px | "
              f"rot {v['abs_rotation_mean_deg']:.2f}° | scale {v['similarity_scale_mean']:.3f} | "
              f"centroid {v['centroid_error_mean_px']:.2f}px | tip(mod72) {v['tip_angle_mod72_mean_deg']:.2f}°")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
