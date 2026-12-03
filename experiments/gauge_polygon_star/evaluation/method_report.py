"""Per-method report figures — one method at a time (default: Gauge Diffusion).

Produces, for a single trained method on a single split:

    gallery_<method>_<split>.png    predictions across edge counts / positions
    error_analysis_<method>.png     RMSE histogram, wall clearance, RMSE vs 1/(1-g)
    worst_<method>_<split>.png      the 8 worst samples (no cherry-picking)
    latent_space_<method>.png       why the latent space is stiff: x vs z = F_P^{-1}(x)
    training_curve_<run>.png        train/val loss of the checkpoint used

    python -m experiments.gauge_polygon_star.evaluation.method_report \
        --dataset <dir> --runs <dir> --method gauge --split test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..data.dataset import load_split
from ..diffusion.methods import DecodeContext, METHODS, decode, trained_method
from ..diffusion.sample import sample_conditions
from ..geometry.gauge import Gauge
from ..geometry.star_generator import RHO
from ..utils import dump_json, make_run_dir, OUTPUT_DIR
from .evaluate import find_best_run
from .metrics import MetricAccumulator, safety_metrics, shape_metrics, summarize
from .stress_test import safe_load_bundle
from .visualize import (
    figure_error_analysis,
    figure_latent_grid,
    figure_prediction_grid,
    figure_run_curve,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Figures for one method (default Gauge Diffusion)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--method", default="gauge", choices=list(METHODS))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=500, help="samples used for the statistics")
    ap.add_argument("--gallery", type=int, default=24, help="panels in the gallery figure")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args(argv)

    outdir = Path(args.outdir) if args.outdir else make_run_dir(
        OUTPUT_DIR / "method_report", f"{args.method}_{args.split}")
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    print(f"[method_report] {args.method} on {args.split} -> {outdir}")

    ckpt = find_best_run(Path(args.runs), trained_method(args.method))
    if ckpt is None:
        print(f"[method_report] no checkpoint for {args.method}")
        return 1
    bundle, epoch = safe_load_bundle(ckpt, args.device)
    print(f"[method_report] checkpoint {ckpt.parent.name} epoch={epoch} val={bundle.val_loss:.5f}")

    split = load_split(Path(args.dataset) / f"{args.split}.npz")
    n = min(args.n, split.n)
    sub = split.subset(np.arange(n))
    ctx = DecodeContext.from_split(sub)
    z = sample_conditions(bundle, sub.edge_feats, sub.edge_mask, sub.globals,
                          steps=args.steps, seed=args.seed)
    stars, decode_report = decode(args.method, z, bundle.scaler, ctx)

    acc = MetricAccumulator()
    rows = []
    for i in range(n):
        hs = ctx.halfspaces[i]
        m = int(sub.arrays["edge_count"][i])
        gauge = Gauge(hs)
        star = np.asarray(sub.arrays["star_vertices"][i], dtype=float)
        g = np.atleast_1d(gauge.gauge_points(star))
        metrics = safety_metrics(hs.normals[:m], hs.offsets[:m], hs, gauge, stars[i])
        metrics.update(shape_metrics(stars[i], star, RHO))
        acc.add(metrics)
        rows.append({
            "index": i,
            "edge_count": m,
            "rmse_px": metrics["rmse_px"],
            "hausdorff_px": metrics["hausdorff_px"],
            "ratio_error": metrics["ratio_error"],
            "is_simple": metrics["is_simple"],
            "max_violation_px": metrics["max_violation_px"],
            "min_margin_px": metrics["min_boundary_margin_px"],
            "mean_amplification": float((1.0 / (1.0 - g)).mean()),
            "min_gauge_complement": float((1.0 - g).min()),
        })
    agg = summarize(acc.to_arrays())
    print(f"[method_report] RMSE mean {agg['shape_rmse_px']:.2f}px median "
          f"{agg['shape_rmse_px_median']:.2f}px | violations "
          f"{agg['safety_fraction_samples_any_violation']*100:.2f}% | "
          f"min clearance {agg['safety_min_boundary_margin_px']:.2f}px")

    # ---------------- gallery: spread over edge counts, then the rest
    buckets = [(3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 16)]
    picked: list[int] = []
    per_bucket = max(1, args.gallery // len(buckets))
    for lo, hi in buckets:
        idx = np.where((sub.arrays["edge_count"] >= lo) & (sub.arrays["edge_count"] <= hi))[0]
        picked.extend(idx[:per_bucket].tolist())
    picked = picked[: args.gallery]
    cases = []
    for i in picked:
        m = int(sub.arrays["edge_count"][i])
        hs = ctx.halfspaces[i]
        cases.append({
            "polygon": sub.arrays["polygon_vertices"][i][:m],
            "gt": sub.arrays["star_vertices"][i],
            "pred": stars[i],
            "violating": np.atleast_2d(hs.signed_margins(stars[i])).min(axis=1) < 0,
            "label": f"m={m}  rmse={rows[i]['rmse_px']:.2f}px",
        })
    figure_prediction_grid(
        cases, outdir / "figures" / f"gallery_{args.method}_{args.split}.png",
        title=f"{args.method} — {args.split} split, epoch {epoch} · "
              f"mean RMSE {agg['shape_rmse_px']:.2f} px · "
              f"max violation {agg['safety_max_violation_px']:.3g} px",
    )

    # ---------------- error analysis
    figure_error_analysis(
        rows, outdir / "figures" / f"error_analysis_{args.method}.png",
        title=f"{args.method} — {args.split}, n={n}: error structure",
    )

    # ---------------- worst cases (honesty: never only successes)
    worst = sorted(rows, key=lambda r: -r["rmse_px"])[:8]
    cases = []
    for r in worst:
        i = r["index"]
        m = int(sub.arrays["edge_count"][i])
        hs = ctx.halfspaces[i]
        cases.append({
            "polygon": sub.arrays["polygon_vertices"][i][:m],
            "gt": sub.arrays["star_vertices"][i],
            "pred": stars[i],
            "violating": np.atleast_2d(hs.signed_margins(stars[i])).min(axis=1) < 0,
            "label": f"m={m}  rmse={r['rmse_px']:.2f}px",
        })
    figure_prediction_grid(
        cases, outdir / "figures" / f"worst_{args.method}_{args.split}.png",
        title=f"{args.method} — worst 8 of {n} samples on {args.split} "
              f"(max {worst[0]['rmse_px']:.2f} px)",
    )

    # ---------------- latent space (gauge only)
    if trained_method(args.method) == "gauge":
        items = []
        for i in picked[:4]:
            m = int(sub.arrays["edge_count"][i])
            from ..geometry.polygon import canonicalize_polygon

            poly = canonicalize_polygon(sub.arrays["polygon_vertices"][i][:m])
            gauge = poly.to_gauge()
            items.append({
                "poly": poly,
                "gauge": gauge,
                "star_latent": np.asarray(sub.arrays["latent_vertices"][i]),
            })
        figure_latent_grid(
            items, outdir / "figures" / "latent_space_gauge.png",
            title="Gauge Diffusion: points inside P vs their latent images z = F_P^{-1}(x) "
                  "(the map stretches towards the wall)",
        )

    # ---------------- training curve of the checkpoint used
    log = ckpt.parent / "train_log.csv"
    if log.exists():
        figure_run_curve(log, outdir / "figures" / f"training_curve_{ckpt.parent.name}.png",
                         title=f"{args.method} — {ckpt.parent.name}")

    dump_json({"method": args.method, "split": args.split, "n": n, "epoch": epoch,
               "checkpoint": str(ckpt), "val_loss": bundle.val_loss,
               "summary": agg, "per_sample": rows,
               "decode_report": {k: v for k, v in decode_report.items()
                                 if not isinstance(v, list)}},
              outdir / "method_report.json")
    print(f"[method_report] wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
