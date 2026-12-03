"""Phase 1: re-evaluate the existing checkpoints with the repaired DDIM sampler.

For every checkpoint, every sampling-step count and both alpha-index conventions
(``prev_index`` = the historical off-by-one, ``next_timestep`` = repaired) this
records per-sample metrics on the same test set with the same sampling seed, then
writes a paired comparison.

No model is retrained; the two conventions share one sampler implementation.

    python -m experiments.gauge_polygon_star.repair.ddim_sweep --dataset <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..data.dataset import load_split  # noqa: E402
from ..diffusion.ddim import ddim_sample  # noqa: E402
from ..diffusion.methods import DecodeContext, decode  # noqa: E402
from ..diffusion.sample import load_bundle  # noqa: E402
from ..evaluation.evaluate import evaluate_predictions  # noqa: E402
from ..evaluation.metrics import summarize  # noqa: E402
from ..evaluation.visualize import _save  # noqa: E402
from ..utils import dump_json, EXPERIMENT_ROOT, OUTPUT_DIR  # noqa: E402

REPAIR_DIR = OUTPUT_DIR.with_name("repair_no_retrain")
MODES = ("prev_index", "next_timestep")  # legacy, repaired
MODE_LABEL = {"prev_index": "legacy(prev_index)", "next_timestep": "repaired(next_timestep)"}
PER_SAMPLE_KEYS = ("rmse_px", "chamfer_px", "hausdorff_px", "tip_error_px", "ratio_error",
                   "area_rel_error", "max_violation_px", "min_boundary_margin_px", "is_simple")


def methods_for(run_method: str) -> list[str]:
    return ["raw", "raw_projection"] if run_method == "raw" else ["gauge"]


def sample_with_mode(bundle, split, mode: str, steps: int, seed: int, batch: int = 512) -> np.ndarray:
    """Sample with an explicit alpha-index convention (repaired vs historical)."""
    n = split.n
    out = np.empty((n, 10, 2), dtype=np.float64)
    gen = torch.Generator(device=bundle.device).manual_seed(int(seed))
    for start in range(0, n, batch):
        sl = slice(start, min(start + batch, n))
        ef = split.edge_feats[sl].to(bundle.device)
        em = split.edge_mask[sl].to(bundle.device)
        gl = split.globals[sl].to(bundle.device)
        with torch.no_grad():
            cond = bundle.encoder(ef, em, gl)
            z = ddim_sample(bundle.denoise_fn(cond), (ef.shape[0], 20), bundle.diffusion,
                            steps=steps, eta=0.0, generator=gen, device=bundle.device,
                            alpha_prev_mode=mode)
        out[sl] = z.reshape(-1, 10, 2).cpu().numpy()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 1 DDIM sweep on old checkpoints")
    ap.add_argument("--dataset", default=str(OUTPUT_DIR / "data" / "dataset_20261203_181659"))
    ap.add_argument("--runs", default=str(OUTPUT_DIR / "runs"))
    ap.add_argument("--outdir", default=str(REPAIR_DIR / "ddim_repaired"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--steps", default="10,20,50,100,200")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--modes", default="prev_index,next_timestep")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)
    (outdir / "plots").mkdir(parents=True, exist_ok=True)
    step_list = [int(s) for s in args.steps.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    split = load_split(Path(args.dataset) / f"{args.split}.npz")
    if args.n < split.n:
        split = split.subset(np.arange(args.n))
    ctx = DecodeContext.from_split(split)
    ids = np.asarray([str(x) for x in split.arrays["sample_id"]])
    print(f"[sweep] split={args.split} n={split.n} steps={step_list} modes={modes} seed={args.seed}")

    rows: list[dict] = []
    summary_rows: list[dict] = []
    for run_dir in sorted(Path(args.runs).iterdir()):
        ckpt = run_dir / "best.pt"
        if not ckpt.is_file():
            continue
        bundle = load_bundle(ckpt, device=args.device)
        run_method = bundle.method
        meta = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        for mode in modes:
            for steps in step_list:
                t0 = time.perf_counter()
                z = sample_with_mode(bundle, split, mode, steps, args.seed)
                t_sample = time.perf_counter() - t0
                for method in methods_for(run_method):
                    t1 = time.perf_counter()
                    stars, _ = decode(method, z, bundle.scaler, ctx)
                    t_decode = time.perf_counter() - t1
                    per = evaluate_predictions(split, stars, ctx)
                    agg = summarize(per)
                    summary_rows.append({
                        "run": run_dir.name, "method": method, "seed": int(meta["seed"]),
                        "mode": mode, "mode_label": MODE_LABEL[mode], "steps": steps,
                        "n": split.n, "sampling_s": t_sample, "decode_s": t_decode,
                        **{k: agg[k] for k in agg if k != "n_samples"},
                    })
                    for i in range(split.n):
                        rows.append({
                            "run": run_dir.name, "method": method, "seed": int(meta["seed"]),
                            "mode": mode, "steps": steps, "sample_id": ids[i],
                            **{k: float(per[k][i]) for k in PER_SAMPLE_KEYS},
                        })
                print(f"  {run_dir.name:28s} {mode:13s} steps={steps:4d} "
                      f"{1000 * t_sample / split.n:6.1f} ms/sample")

    # ---------------- write outputs
    csv_path = outdir / "sampling_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["run"])
        writer.writeheader()
        writer.writerows(rows)
    with (outdir / "sampling_sweep_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        keys: list[str] = []
        for r in summary_rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary_rows)

    # ---------------- paired comparison legacy vs repaired
    paired: dict[str, list[dict]] = {}
    for r in rows:
        key = f"{r['run']}|{r['method']}|{r['steps']}|{r['sample_id']}"
        paired.setdefault(key, {})[r["mode"]] = r
    deltas: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for key, modes_d in paired.items():
        if len(modes_d) < 2:
            continue
        run, method, steps, _ = key.split("|")
        a = modes_d["prev_index"]["rmse_px"]
        b = modes_d["next_timestep"]["rmse_px"]
        if np.isfinite(a) and np.isfinite(b):
            deltas.setdefault((method, int(steps)), []).append((b, a))

    paired_summary = {
        "definition": {
            "mode_prev_index": "historical: x_{t'} uses abar_{t'-1} (alphas_cumprod_prev[t'])",
            "mode_next_timestep": "repaired: x_{t'} uses abar_{t'} (alphas_cumprod[t'])",
            "delta": "repaired - legacy (px); negative = repaired better",
            "eta": 0.0,
            "sampling_seed": args.seed,
            "note": ("Raw and Gauge live in different spaces, so an identical seed only makes the "
                     "run reproducible; it does not give the two methods the same initial noise."),
        },
        "by_method_steps": {},
    }
    for (method, steps), pairs in sorted(deltas.items()):
        rep = np.array([p[0] for p in pairs])
        leg = np.array([p[1] for p in pairs])
        diff = rep - leg
        try:
            p_val = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        except Exception:  # pragma: no cover
            p_val = float("nan")
        paired_summary["by_method_steps"].setdefault(method, {})[str(steps)] = {
            "n_samples": int(diff.size),
            "rmse_legacy_mean": float(leg.mean()),
            "rmse_repaired_mean": float(rep.mean()),
            "delta_mean_px": float(diff.mean()),
            "delta_median_px": float(np.median(diff)),
            "fraction_improved": float(np.mean(diff < 0)),
            "fraction_worse": float(np.mean(diff > 0)),
            "max_abs_delta_px": float(np.abs(diff).max()),
            "wilcoxon_p": p_val,
        }
    dump_json(paired_summary, outdir / "paired_summary.json")

    # ---------------- plots
    for metric, fname, ylabel in (("shape_rmse_px", "rmse_vs_steps.png", "RMSE vs oracle (px)"),
                                  ("safety_fraction_samples_any_violation",
                                   "violation_vs_steps.png", "fraction of samples with a violation")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, method in zip(axes, ("raw", "gauge")):
            for mode, style in (("prev_index", "--"), ("next_timestep", "-")):
                sel = [r for r in summary_rows if r["method"] == method and r["mode"] == mode]
                if not sel:
                    continue
                steps_sorted = sorted({r["steps"] for r in sel})
                mean = [np.mean([r[metric] for r in sel if r["steps"] == s]) for s in steps_sorted]
                std = [np.std([r[metric] for r in sel if r["steps"] == s]) for s in steps_sorted]
                ax.errorbar(steps_sorted, mean, yerr=std, marker="o", ms=4, ls=style,
                            capsize=3, label=MODE_LABEL[mode])
            ax.set_title(method, fontsize=9)
            ax.set_xlabel("DDIM steps")
            ax.set_ylabel(ylabel, fontsize=8)
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle(f"{ylabel}: legacy vs repaired ᾱ index (mean ± std over seeds)", fontsize=10)
        fig.tight_layout()
        _save(fig, outdir / "plots" / fname)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, method in zip(axes, ("raw", "gauge")):
        sel = [d for (m, _), ds in deltas.items() if m == method for d in ds]
        if sel:
            diff = np.array([p[0] - p[1] for p in sel])
            ax.hist(diff, bins=80)
            ax.axvline(0, color="k", lw=1)
            ax.set_title(f"{method}: per-sample ΔRMSE (repaired − legacy)", fontsize=9)
            ax.set_xlabel("ΔRMSE (px)")
    fig.tight_layout()
    _save(fig, outdir / "plots" / "delta_rmse_hist.png")

    print(f"\n[sweep] {len(rows)} per-sample rows -> {csv_path.relative_to(EXPERIMENT_ROOT)}")
    for method, per_steps in paired_summary["by_method_steps"].items():
        for steps, v in per_steps.items():
            print(f"  {method:15s} steps={steps:>4s} legacy {v['rmse_legacy_mean']:.3f} -> "
                  f"repaired {v['rmse_repaired_mean']:.3f} px  (Δ{v['delta_mean_px']:+.3f}, "
                  f"improved {100*v['fraction_improved']:.1f}%, p={v['wilcoxon_p']:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
