"""Analysis required by spec section 12 when shape learning is imperfect.

1. **Latent conditioning.**  Per test sample: the local amplification
   ``1/(1-g_P)`` and the condition number of ``J_{F^{-1}}`` at the star vertices,
   correlated with the achieved shape error.
2. **Regression ceiling.**  The same encoder plus a plain MLP regressor trained on
   (a) the gauge latent variable and (b) the physical variable.  This separates
   "the space is hard to model" from "the diffusion sampler is bad".
3. **DDIM step sweep.**  Quality/safety vs number of sampling steps.

Outputs JSON + CSV + figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data.dataset import SplitData, load_split
from ..diffusion.methods import DecodeContext, METHODS, decode, target_from_split
from ..diffusion.sample import load_bundle, sample_conditions
from ..geometry.gauge import Gauge
from ..geometry.star_generator import RHO
from ..models.factory import build_encoder
from ..models.normalization import CoordScaler
from ..utils import dump_json, git_sha, load_yaml, make_run_dir, OUTPUT_DIR, set_seed
from .metrics import MetricAccumulator, safety_metrics, shape_metrics, summarize


def per_sample_metrics(split: SplitData, stars: np.ndarray, ctx: DecodeContext) -> dict:
    acc = MetricAccumulator()
    gt = np.asarray(split.arrays["star_vertices"], dtype=np.float64)
    for i in range(stars.shape[0]):
        hs = ctx.halfspaces[i]
        gauge = Gauge(hs)
        m = int(split.arrays["edge_count"][i])
        row = safety_metrics(hs.normals[:m], hs.offsets[:m], hs, gauge, stars[i])
        row.update(shape_metrics(stars[i], gt[i], RHO))
        acc.add(row)
    return acc.to_arrays()


def latent_conditioning(split: SplitData, ctx: DecodeContext) -> dict[str, np.ndarray]:
    """Amplification and Jacobian condition number at the *target* star vertices."""
    n = split.n
    amp = np.zeros(n)
    cond = np.zeros(n)
    comp = np.zeros(n)
    for i in range(n):
        gauge = Gauge(ctx.halfspaces[i])
        star = np.asarray(split.arrays["star_vertices"][i], dtype=np.float64)
        g = np.atleast_1d(gauge.gauge_points(star))
        comp[i] = float((1.0 - g).min())
        amp[i] = float((1.0 / (1.0 - g)).mean())
        j = gauge.jacobian_inverse(star)
        sv = np.linalg.svd(j, compute_uv=False)
        cond[i] = float((sv.max(axis=-1) / np.maximum(sv.min(axis=-1), 1e-300)).mean())
    return {"min_gauge_complement": comp, "mean_amplification": amp,
            "mean_condition_number": cond}


def train_regression_ceiling(method: str, train: SplitData, test: SplitData,
                             steps: int = 6000, hidden: int = 512, seed: int = 0,
                             device: str = "auto", lr: float = 3e-4) -> dict:
    """Deterministic cond -> x0 regressor: an upper bound for any conditional model."""
    dev = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(seed)
    tr = train.to(dev)
    te = test.to(dev)
    cfg_model = load_yaml("gauge_ddpm")["model"]
    target_tr = target_from_split(method, tr)
    scaler = CoordScaler.from_data(target_tr)
    ytr = torch.from_numpy(scaler.norm(target_tr).reshape(tr.n, -1).astype(np.float32)).to(dev)
    yte_np = scaler.norm(target_from_split(method, te))
    yte = torch.from_numpy(yte_np.reshape(te.n, -1).astype(np.float32)).to(dev)
    enc = build_encoder(cfg_model, n_global=tr.globals.shape[1]).to(dev)
    head = torch.nn.Sequential(
        torch.nn.Linear(cfg_model["cond_dim"], hidden), torch.nn.SiLU(),
        torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
        torch.nn.Linear(hidden, 20),
    ).to(dev)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    t0 = time.perf_counter()
    loss_val = float("nan")
    for _ in range(steps):
        idx = torch.randint(0, tr.n, (256,), device=dev)
        pred = head(enc(tr.edge_feats[idx], tr.edge_mask[idx], tr.globals[idx]))
        loss = F.mse_loss(pred, ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss_val = float(loss)
    with torch.no_grad():
        pred = head(enc(te.edge_feats, te.edge_mask, te.globals))
        test_mse = F.mse_loss(pred, yte).item()
    stars, _ = decode(method, pred.cpu().numpy().reshape(-1, 10, 2), scaler,
                      DecodeContext.from_split(test))
    gt = np.asarray(test.arrays["star_vertices"])
    rmse = np.sqrt(np.mean(np.sum((stars - gt) ** 2, axis=2), axis=1))
    return {
        "method": method,
        "steps": steps,
        "train_loss": loss_val,
        "test_mse_standardised": float(test_mse),
        "latent_rmse_in_std_units": float(np.sqrt(test_mse)),
        "physical_rmse_mean_px": float(rmse.mean()),
        "physical_rmse_median_px": float(np.median(rmse)),
        "physical_rmse_p95_px": float(np.percentile(rmse, 95)),
        "train_seconds": time.perf_counter() - t0,
        "scaler": scaler.to_dict(),
    }


def find_best_run(runs_dir: Path, family: str) -> Path | None:
    """Delegates to the evaluation helper (single definition)."""
    from .evaluate import find_best_run as _impl

    return _impl(runs_dir, family)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Latent / ceiling / sampling-step analysis")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--steps-list", default="10,20,50,100,200")
    ap.add_argument("--ceiling-steps", type=int, default=6000)
    ap.add_argument("--skip-ceiling", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    from .visualize import figure_amplification_vs_error, figure_steps_sweep

    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_DIR / "analysis", "latent_analysis")
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    print(f"[analysis] -> {outdir}")

    ds = Path(args.dataset)
    split = load_split(ds / f"{args.split}.npz")
    train_split = load_split(ds / "train.npz")
    if args.n and args.n < split.n:
        split = split.subset(np.arange(args.n))
    ctx = DecodeContext.from_split(split)
    report: dict = {"git_sha": git_sha(), "dataset": str(ds), "split": args.split,
                    "n_samples": split.n}

    # ---------------- 1. latent conditioning
    cond_stats = latent_conditioning(split, ctx)
    report["latent_conditioning"] = {
        k: {"min": float(v.min()), "p50": float(np.median(v)), "p99": float(np.percentile(v, 99)),
            "max": float(v.max()), "mean": float(v.mean())}
        for k, v in cond_stats.items()
    }
    latent_norm = np.linalg.norm(split.arrays["latent_vertices"], axis=2)
    report["latent_norm"] = {
        "per_vertex_mean": float(latent_norm.mean()),
        "per_sample_max_p50": float(np.median(latent_norm.max(axis=1))),
        "per_sample_max_p99": float(np.percentile(latent_norm.max(axis=1), 99)),
        "physical_per_vertex_mean": float(np.linalg.norm(
            split.arrays["star_vertices"] - split.arrays["gauge_center"][:, None, :], axis=2).mean()),
    }
    print(f"[analysis] latent amplification 1/(1-g): median {np.median(cond_stats['mean_amplification']):.2f}, "
          f"max {cond_stats['mean_amplification'].max():.1f}")

    # ---------------- 2. trained models: per-sample rows + step sweep
    runs = Path(args.runs)
    step_list = [int(s) for s in args.steps_list.split(",") if s.strip()]
    rows: list[dict] = []
    sweep: dict[str, list[tuple[int, float]]] = {}
    sweep_json: dict = {}
    for method in METHODS:
        family = "raw" if method in ("raw", "raw_projection") else "gauge"
        ckpt = find_best_run(runs, family)
        if ckpt is None:
            print(f"[analysis] no checkpoint for {family}")
            continue
        bundle = load_bundle(ckpt, device=args.device)
        for steps in step_list:
            z = sample_conditions(bundle, split.edge_feats, split.edge_mask, split.globals,
                                  steps=steps, seed=0)
            stars, decode_report = decode(method, z, bundle.scaler, ctx)
            m = per_sample_metrics(split, stars, ctx)
            agg = summarize(m)
            sweep_json[f"{method}|{steps}"] = {k: agg[k] for k in
                                              ("shape_rmse_px", "shape_hausdorff_px",
                                               "shape_fraction_simple_outline",
                                               "safety_fraction_samples_any_violation",
                                               "safety_max_violation_px",
                                               "safety_min_boundary_margin_px")}
            if steps == step_list[len(step_list) // 2]:
                for i in range(split.n):
                    rows.append({
                        "method": method,
                        "sample_index": i,
                        "edge_count": int(split.arrays["edge_count"][i]),
                        "min_gauge_complement": float(cond_stats["min_gauge_complement"][i]),
                        "mean_amplification": float(cond_stats["mean_amplification"][i]),
                        "mean_condition_number": float(cond_stats["mean_condition_number"][i]),
                        "rmse_px": float(m["rmse_px"][i]),
                        "hausdorff_px": float(m["hausdorff_px"][i]),
                        "max_violation_px": float(m["max_violation_px"][i]),
                    })
            print(f"[analysis] {method:15s} steps={steps:4d} rmse={agg['shape_rmse_px']:.2f}px "
                  f"viol={agg['safety_fraction_samples_any_violation']:.3f}", flush=True)
            sweep.setdefault(method, []).append((steps, agg["shape_rmse_px"]))
    report["steps_sweep"] = sweep_json

    if rows:
        with (outdir / "per_sample_analysis.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        figure_amplification_vs_error(rows, outdir / "figures" / "amplification_vs_error.png")
        # correlation between amplification and achieved error, per method
        corr = {}
        for method in {r["method"] for r in rows}:
            sel = [r for r in rows if r["method"] == method]
            if len(sel) < 10:
                continue
            a = np.array([r["mean_amplification"] for r in sel])
            e = np.array([r["rmse_px"] for r in sel])
            corr[method] = {
                "corr_amplification_rmse": float(np.corrcoef(a, e)[0, 1]),
                "corr_edgecount_rmse": float(np.corrcoef(
                    [r["edge_count"] for r in sel], e)[0, 1]),
                "rmse_when_amplification_top_quartile": float(
                    e[a >= np.percentile(a, 75)].mean()),
                "rmse_when_amplification_bottom_quartile": float(
                    e[a <= np.percentile(a, 25)].mean()),
            }
        report["error_vs_conditioning"] = corr
    if sweep:
        figure_steps_sweep(
            {method: {"shape_rmse_px": series} for method, series in sweep.items()},
            outdir / "figures" / "ddim_steps_sweep.png",
            title="shape error vs DDIM sampling steps",
        )

    # ---------------- 3. regression ceiling
    if not args.skip_ceiling:
        report["regression_ceiling"] = {}
        for method in ("gauge", "raw"):
            res = train_regression_ceiling(method, train_split, split, steps=args.ceiling_steps,
                                           device=args.device)
            report["regression_ceiling"][method] = res
            print(f"[analysis] ceiling {method:5s}: physical RMSE {res['physical_rmse_mean_px']:.2f} px "
                  f"(latent {res['latent_rmse_in_std_units']:.3f} std)", flush=True)

    dump_json(report, outdir / "analysis.json")
    print(f"[analysis] wrote {outdir/'analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
