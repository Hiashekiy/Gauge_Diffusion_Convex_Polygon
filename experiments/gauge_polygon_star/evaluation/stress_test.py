"""Stress test + method overlay (Phase D extension).

Two questions that the IID/OOD tables alone do not answer:

1. **Does the gauge safety guarantee matter in practice?**  The dataset always
   keeps the star away from the wall (α ≤ 0.85), which flatters an unsafe model.
   Here the *same* polygons and θ are reused while α is swept towards 1.0, so the
   star approaches the boundary.  α is part of the conditioning, so raising it is
   a legitimate (out-of-distribution) conditioning test.
2. **What do the three methods actually look like side by side?**  Overlay figure
   with out-of-polygon vertices marked and the post-hoc projection shown.

    python -m experiments.gauge_polygon_star.evaluation.stress_test \
        --dataset <dataset dir> --runs <runs dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import load_split
from ..diffusion.methods import DecodeContext, METHODS, decode
from ..diffusion.sample import load_bundle, sample_conditions
from ..geometry.gauge import Gauge
from ..geometry.polygon import canonicalize_polygon
from ..geometry.star_generator import RHO, generate_star
from ..utils import dump_json, git_sha, make_run_dir, OUTPUT_DIR
from .evaluate import find_best_run, user_split_from_polygons
from .metrics import safety_metrics, shape_metrics
from .visualize import figure_method_overlay, figure_stress_curves


def safe_load_bundle(path: Path, device: str = "auto"):
    """Load a checkpoint even while a training job may still be writing it."""
    tmp = path.parent / f".{path.stem}_snapshot.pt"
    for _ in range(6):
        try:
            shutil.copy2(path, tmp)
            bundle = load_bundle(tmp, device=device)
            epoch = torch.load(tmp, map_location="cpu", weights_only=False).get("epoch")
            return bundle, int(epoch) if epoch is not None else -1
        except Exception:
            time.sleep(1.0)
    raise RuntimeError(f"could not load checkpoint {path}")


def make_alpha_items(test, alpha: float, n: int) -> list[dict]:
    items = []
    for i in range(n):
        m = int(test.arrays["edge_count"][i])
        poly = canonicalize_polygon(test.arrays["polygon_vertices"][i][:m])
        theta = float(test.arrays["star_controls"][i][0])
        star = generate_star(poly.to_gauge(), theta, alpha, min_radius=0.0)
        items.append({"id": f"t{i:03d}", "poly": poly, "theta": theta,
                      "alpha": alpha, "star": star})
    return items


def score(stars: np.ndarray, split, ctx: DecodeContext) -> dict[str, np.ndarray]:
    n = stars.shape[0]
    rmse = np.zeros(n)
    viol = np.zeros(n)
    margin = np.zeros(n)
    outside = np.zeros(n)
    for i in range(n):
        hs = ctx.halfspaces[i]
        m = int(split.arrays["edge_count"][i])
        rmse[i] = shape_metrics(stars[i], split.arrays["star_vertices"][i], RHO)["rmse_px"]
        saf = safety_metrics(hs.normals[:m], hs.offsets[:m], hs, Gauge(hs), stars[i])
        viol[i] = saf["max_violation_px"]
        margin[i] = saf["min_boundary_margin_px"]
        outside[i] = float(np.mean(np.atleast_2d(hs.signed_margins(stars[i])).min(axis=1) < 0))
    return {"rmse_px": rmse, "max_violation_px": viol,
            "min_margin_px": margin, "frac_vertices_outside": outside}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Alpha stress test and method overlay")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--alphas", default="0.80,0.85,0.90,0.95")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args(argv)

    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_DIR / "stress", "alpha_sweep")
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    print(f"[stress] -> {outdir}")

    bundles = {}
    for method in ("gauge", "raw"):
        ckpt = find_best_run(Path(args.runs), method)
        if ckpt is None:
            print(f"[stress] missing {method} checkpoint")
            return 1
        bundle, epoch = safe_load_bundle(ckpt, args.device)
        bundles[method] = bundle
        print(f"[stress] {method}: {ckpt.parent.name} epoch={epoch} val={bundle.val_loss:.5f}")

    test = load_split(Path(args.dataset) / f"{args.split}.npz")
    n = min(args.n, test.n)
    rows: list[dict] = []
    examples: dict[float, dict] = {}
    for alpha in alphas:
        items = make_alpha_items(test, alpha, n)
        split = user_split_from_polygons(items)
        ctx = DecodeContext.from_split(split)
        preds = {}
        for method in METHODS:
            bundle = bundles["raw" if method.startswith("raw") else "gauge"]
            z = sample_conditions(bundle, split.edge_feats, split.edge_mask, split.globals,
                                  steps=args.steps, seed=0)
            stars, _ = decode(method, z, bundle.scaler, ctx)
            preds[method] = stars
            s = score(stars, split, ctx)
            rows.append({
                "alpha": alpha,
                "method": method,
                "n": n,
                "violation_rate": float(np.mean(s["max_violation_px"] > 1e-6)),
                "frac_vertices_outside": float(np.mean(s["frac_vertices_outside"])),
                "max_violation_px": float(np.max(s["max_violation_px"])),
                "mean_violation_px": float(np.mean(s["max_violation_px"])),
                "rmse_px": float(np.mean(s["rmse_px"])),
                "median_min_margin_px": float(np.median(s["min_margin_px"])),
                "min_min_margin_px": float(np.min(s["min_margin_px"])),
            })
        disp = np.linalg.norm(preds["raw_projection"] - preds["raw"], axis=2).max(axis=1)
        rows.append({
            "alpha": alpha, "method": "projection_effect", "n": n,
            "violation_rate": np.nan, "frac_vertices_outside": np.nan,
            "max_violation_px": np.nan, "mean_violation_px": np.nan,
            "rmse_px": np.nan, "median_min_margin_px": np.nan, "min_min_margin_px": np.nan,
            "max_projection_px": float(np.max(disp)),
            "mean_max_projection_px": float(np.mean(disp)),
            "n_vertices_moved": int(np.sum(disp > 1e-9)),
        })
        examples[alpha] = {"split": split, "ctx": ctx, "preds": preds, "items": items}
        g = [r for r in rows if r["alpha"] == alpha and r["method"] == "gauge"][0]
        r_ = [r for r in rows if r["alpha"] == alpha and r["method"] == "raw"][0]
        print(f"  alpha={alpha:.2f} | gauge {g['violation_rate']*100:5.1f}% viol, "
              f"{g['rmse_px']:5.2f}px | raw {r_['violation_rate']*100:5.1f}% viol, "
              f"max {r_['max_violation_px']:5.2f}px, {r_['rmse_px']:5.2f}px | "
              f"projection moves {np.mean(disp):.3f}px (max {np.max(disp):.2f}px)", flush=True)

    # ---- curves
    figure_stress_curves(rows, outdir / "figures" / "stress_alpha_curves.png",
                         title=f"stars pushed towards the wall (alpha sweep, {n} {args.split} polygons, "
                               f"DDIM {args.steps})")

    # ---- worst-case examples at the largest alpha
    alpha_hi = max(alphas)
    ex = examples[alpha_hi]
    split, ctx, preds = ex["split"], ex["ctx"], ex["preds"]
    raw_viol = np.array([np.max(np.atleast_1d(ctx.halfspaces[i].max_violation(preds["raw"][i])))
                         for i in range(split.n)])
    order = np.argsort(-raw_viol)[:6]
    cases = []
    for i in order:
        m = int(split.arrays["edge_count"][i])
        hs = ctx.halfspaces[i]
        cases.append({
            "polygon": split.arrays["polygon_vertices"][i][:m],
            "gt": split.arrays["star_vertices"][i],
            "curves": {meth: preds[meth][i] for meth in METHODS},
            "outside": {meth: np.atleast_2d(hs.signed_margins(preds[meth][i])).min(axis=1) < 0
                        for meth in METHODS},
            "label": f"m={m}  raw viol {raw_viol[i]:.2f}px",
        })
    figure_method_overlay(
        cases, outdir / "figures" / f"stress_examples_alpha{alpha_hi:.2f}.png",
        title=f"alpha={alpha_hi:.2f}: worst raw violations (x = vertex outside P) — "
              f"gauge stays inside, projection lands on the wall",
    )

    # ---- overlay on the evaluation split as well
    sub = test.subset(np.arange(min(12, n)))
    sctx = DecodeContext.from_split(sub)
    curves = {}
    for method in METHODS:
        bundle = bundles["raw" if method.startswith("raw") else "gauge"]
        z = sample_conditions(bundle, sub.edge_feats, sub.edge_mask, sub.globals,
                              steps=args.steps, seed=0)
        stars, _ = decode(method, z, bundle.scaler, sctx)
        curves[method] = stars
    overlay = []
    for i in range(sub.n):
        m = int(sub.arrays["edge_count"][i])
        hs = sctx.halfspaces[i]
        overlay.append({
            "polygon": sub.arrays["polygon_vertices"][i][:m],
            "gt": sub.arrays["star_vertices"][i],
            "curves": {meth: curves[meth][i] for meth in METHODS},
            "outside": {meth: np.atleast_2d(hs.signed_margins(curves[meth][i])).min(axis=1) < 0
                        for meth in METHODS},
            "label": f"m={m}",
        })
    figure_method_overlay(
        overlay, outdir / "figures" / f"overlay_{args.split}.png",
        title=f"three methods on the same {args.split} polygons (in-distribution alpha)",
    )

    dump_json({"git_sha": git_sha(), "dataset": args.dataset, "runs": args.runs,
               "split": args.split, "n": n, "alphas": alphas, "steps": args.steps,
               "rows": rows}, outdir / "stress.json")
    with (outdir / "stress.csv").open("w", newline="", encoding="utf-8") as fh:
        keys: list[str] = []
        for row in rows:
            for k in row:
                if k not in keys:
                    keys.append(k)
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[stress] wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
