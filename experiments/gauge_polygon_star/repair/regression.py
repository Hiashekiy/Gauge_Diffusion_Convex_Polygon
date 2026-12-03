"""Phase 3: fair deterministic regression probes (no DDPM retraining).

Three probes share the *same* condition encoder, the *same* denoiser
architecture (parameter difference 0 %) and the same budget; only the loss and
the target space differ:

    raw_rep     L = ||Q̂ − Q0||²            standardised physical coordinates
    gauge_rep   L = ||Ẑ − Z0||²            standardised latent coordinates
    gauge_phys  L = ||F_P(Ẑ) − Q0||²       physical coordinates (decoded through F_P)

``gauge_phys`` answers whether latent-space MSE and final physical error agree
(plan §4.5 experiment B).  For Raw, representation space *is* physical space (the
standardisation is a fixed affine map), so a separate B is unnecessary.

Scalers are fitted on the **train split only** and stored with the run.

    python -m experiments.gauge_polygon_star.repair.regression --dataset <dir>
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..data.dataset import load_split  # noqa: E402
from ..diffusion.methods import DecodeContext, decode  # noqa: E402
from ..evaluation.evaluate import evaluate_predictions  # noqa: E402
from ..evaluation.metrics import summarize  # noqa: E402
from ..models.factory import build_denoiser, build_encoder  # noqa: E402
from ..models.normalization import CoordScaler  # noqa: E402
from ..utils import dump_json, EXPERIMENT_ROOT, OUTPUT_DIR, python_environment, set_seed  # noqa: E402
from .regressor import FixedTimestepRegressor, TorchGaugeMap  # noqa: E402

REPAIR_DIR = OUTPUT_DIR.with_name("repair_no_retrain")
EXPERIMENTS = {
    "raw_rep": {"space": "raw", "loss": "repr"},
    "gauge_rep": {"space": "gauge", "loss": "repr"},
    "gauge_phys": {"space": "gauge", "loss": "phys"},
}
MODEL_CFG = dict(cond_dim=256, hidden=512, n_blocks=8, time_dim=64, edge_hidden=128,
                 global_hidden=128, n_edge_layers=2, n_global_layers=2, dropout=0.0,
                 n_global=8, pool_mode="per_direction", n_directions=10,
                 direction_hidden=64, use_context=True, data_dim=20)


def gauge_map_for(split, idx: torch.Tensor, device) -> TorchGaugeMap:
    """Differentiable F_P for the samples selected by ``idx``."""
    a = split.arrays
    rows = idx.cpu().numpy()
    m = int(a["halfspace_normals"].shape[1])
    edge_mask = torch.from_numpy(np.arange(m)[None, :] < a["edge_count"][rows][:, None])
    return TorchGaugeMap(
        normals=torch.from_numpy(a["halfspace_normals"][rows]).float().to(device),
        offsets=torch.from_numpy(a["halfspace_offsets"][rows]).float().to(device),
        centers=torch.from_numpy(a["gauge_center"][rows]).float().to(device),
        edge_mask=edge_mask.to(device),
    )


def run_probe(name: str, spec: dict, splits, scalers, seeds, args, device) -> tuple[list, list]:
    train, val, test = splits
    train = train.to(device)
    val = val.to(device)
    test = test.to(device)
    raw_scaler, gauge_scaler = scalers
    star_train = torch.from_numpy(train.arrays["star_vertices"].astype(np.float32)).to(device)
    lat_train = torch.from_numpy(train.arrays["latent_vertices"].astype(np.float32)).to(device)
    if spec["space"] == "raw":
        target_train = torch.from_numpy(
            raw_scaler.norm(train.arrays["star_vertices"]).reshape(train.n, -1).astype(np.float32)
        ).to(device)
    else:
        target_train = torch.from_numpy(
            gauge_scaler.norm(train.arrays["latent_vertices"]).reshape(train.n, -1).astype(np.float32)
        ).to(device)

    # fixed validation subset so curves are comparable
    g = torch.Generator().manual_seed(4242)
    v_idx = torch.randperm(val.n, generator=g)[: min(1024, val.n)]
    v_idx_dev = v_idx.to(device)
    if spec["space"] == "raw":
        v_target = torch.from_numpy(
            raw_scaler.norm(val.arrays["star_vertices"]).reshape(val.n, -1).astype(np.float32)
        )[v_idx].to(device)
    else:
        v_target = torch.from_numpy(
            gauge_scaler.norm(val.arrays["latent_vertices"]).reshape(val.n, -1).astype(np.float32)
        )[v_idx].to(device)
    v_truth = torch.from_numpy(val.arrays["star_vertices"].astype(np.float32))[v_idx].to(device)
    v_map = gauge_map_for(val, v_idx, device) if spec["loss"] == "phys" else None

    rows, histories = [], []
    for seed in seeds:
        set_seed(seed)
        mcfg = dict(MODEL_CFG)
        encoder = build_encoder(mcfg, n_global=train.globals.shape[1]).to(device)
        denoiser = build_denoiser(mcfg).to(device)
        regressor = FixedTimestepRegressor(denoiser).to(device)
        params = [p for p in list(encoder.parameters()) + list(regressor.parameters())
                  if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        steps_per_epoch = int(np.ceil(train.n / args.batch_size))
        total = args.epochs * steps_per_epoch
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=total, eta_min=0.05 * args.lr)

        def loss_of(pred, idx, target_std, star_true, gmap):
            if spec["loss"] == "repr":
                return F.mse_loss(pred, target_std)
            if spec["space"] == "raw":
                q_hat = raw_scaler.torch_denorm(pred.reshape(-1, 10, 2))
            else:
                q_hat = gmap.forward(gauge_scaler.torch_denorm(pred.reshape(-1, 10, 2)))
            std = torch.as_tensor(raw_scaler.std, device=q_hat.device, dtype=q_hat.dtype)
            return F.mse_loss((q_hat - star_true) / std, torch.zeros_like(q_hat))

        best_val, best_epoch, best_state, history = float("inf"), -1, None, []
        t0 = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            perm = torch.randperm(train.n, device=device)
            running = 0.0
            nb = 0
            for start in range(0, train.n, args.batch_size):
                idx = perm[start:start + args.batch_size]
                cond = encoder(train.edge_feats[idx], train.edge_mask[idx], train.globals[idx])
                pred = regressor(cond)
                gmap = gauge_map_for(train, idx, device) if spec["loss"] == "phys" else None
                loss = loss_of(pred, idx, target_train[idx], star_train[idx], gmap)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                opt.step()
                sched.step()
                running += loss.item()
                nb += 1
            with torch.no_grad():
                cond = encoder(val.edge_feats[v_idx_dev], val.edge_mask[v_idx_dev],
                               val.globals[v_idx_dev])
                pred = regressor(cond)
                val_loss = float(loss_of(pred, v_idx_dev, v_target, v_truth, v_map))
            history.append({"epoch": epoch, "train_loss": running / max(nb, 1),
                            "val_loss": val_loss, "lr": opt.param_groups[0]["lr"]})
            if val_loss < best_val - args.min_delta:
                best_val, best_epoch = val_loss, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in
                              {**{f"e.{k}": v for k, v in encoder.state_dict().items()},
                               **{f"r.{k}": v for k, v in regressor.state_dict().items()}}.items()}
            if epoch - best_epoch >= args.patience:
                break

        # ---- evaluate the best checkpoint on the test split
        encoder.load_state_dict({k[2:]: v for k, v in best_state.items() if k.startswith("e.")})
        regressor.load_state_dict({k[2:]: v for k, v in best_state.items() if k.startswith("r.")})
        encoder.eval()
        regressor.eval()
        with torch.no_grad():
            cond = encoder(test.edge_feats.to(device), test.edge_mask.to(device),
                          test.globals.to(device))
            pred = regressor(cond)
        ctx = DecodeContext.from_split(test)
        if spec["space"] == "raw":
            stars = raw_scaler.denorm(pred.cpu().numpy().reshape(-1, 10, 2))
            method = "raw"
        else:
            stars, _ = decode("gauge", pred.cpu().numpy().reshape(-1, 10, 2), gauge_scaler, ctx)
            method = "gauge"
        per = evaluate_predictions(test, stars, ctx)
        agg = summarize(per)
        repr_mse = float(np.mean((pred.cpu().numpy() - _target_std(spec, test, scalers)) ** 2))
        phys_mse = float(np.mean(((stars - test.arrays["star_vertices"]) /
                                  raw_scaler.std[None, None, :]) ** 2))
        rows.append({
            "experiment": name, "seed": seed, "space": spec["space"], "loss": spec["loss"],
            "epochs_run": len(history), "best_epoch": best_epoch, "best_val_loss": best_val,
            "params_encoder": sum(p.numel() for p in encoder.parameters()),
            "params_denoiser": denoiser.num_parameters(),
            "params_total": int(sum(p.numel() for p in params)),
            "train_time_s": time.perf_counter() - t0,
            "repr_mse_standardised": repr_mse,
            "physical_mse_raw_std": phys_mse,
            "test_repr_rmse_std": float(np.sqrt(repr_mse)),
            "test_physical_rmse_px": agg["shape_rmse_px"],
            "test_physical_rmse_median_px": agg["shape_rmse_px_median"],
            "test_hausdorff_px": agg["shape_hausdorff_px"],
            "test_chamfer_px": agg["shape_chamfer_px"],
            "test_ratio_error": agg["shape_ratio_error"],
            "test_area_rel_error": agg["shape_area_rel_error"],
            "test_tip_error_px": agg["shape_tip_error_px"],
            "test_violation_fraction": agg["safety_fraction_samples_any_violation"],
            "test_max_violation_px": agg["safety_max_violation_px"],
            "test_min_margin_px": agg["safety_min_boundary_margin_px"],
        })
        histories.append({"experiment": name, "seed": seed, "history": history})
        print(f"  [{name:10s} seed={seed}] best ep {best_epoch:3d} val {best_val:.5f} | "
              f"repr {np.sqrt(repr_mse):.4f} std | physical {agg['shape_rmse_px']:.3f} px | "
              f"viol {100*agg['safety_fraction_samples_any_violation']:.2f}%",
              flush=True)
    return rows, histories


def _target_std(spec: dict, split, scalers) -> np.ndarray:
    raw_scaler, gauge_scaler = scalers
    if spec["space"] == "raw":
        return raw_scaler.norm(split.arrays["star_vertices"]).reshape(split.n, -1)
    return gauge_scaler.norm(split.arrays["latent_vertices"]).reshape(split.n, -1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3 matched-capacity regression probes")
    ap.add_argument("--dataset", default=str(OUTPUT_DIR / "data" / "dataset_20261203_181659"))
    ap.add_argument("--outdir", default=str(REPAIR_DIR / "regression"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--min-delta", type=float, default=1e-6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--experiments", default="raw_rep,gauge_rep,gauge_phys")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    outdir = Path(args.outdir).resolve()
    (outdir / "plots").mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    ds = Path(args.dataset)
    train = load_split(ds / "train.npz")
    val = load_split(ds / "val.npz")
    test = load_split(ds / "test.npz")

    # scalers: train split only (plan §4.3)
    raw_scaler = CoordScaler.from_data(train.arrays["star_vertices"])
    gauge_scaler = CoordScaler.from_data(train.arrays["latent_vertices"])
    print(f"[regression] raw scaler  mean={raw_scaler.mean.round(3)} std={raw_scaler.std.round(3)}")
    print(f"[regression] gauge scaler mean={gauge_scaler.mean.round(3)} std={gauge_scaler.std.round(3)}")

    all_rows, all_hist = [], []
    for name in [s.strip() for s in args.experiments.split(",") if s.strip()]:
        print(f"[regression] {name}: {EXPERIMENTS[name]}")
        rows, hists = run_probe(name, EXPERIMENTS[name], (train, val, test),
                                (raw_scaler, gauge_scaler), seeds, args, device)
        all_rows.extend(rows)
        all_hist.extend(hists)

    # ---------------- outputs
    with (outdir / "regression_runs.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with (outdir / "regression_history.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["experiment", "seed", "epoch", "train_loss", "val_loss", "lr"])
        for h in all_hist:
            for r in h["history"]:
                writer.writerow([h["experiment"], h["seed"], r["epoch"],
                                 f"{r['train_loss']:.8f}", f"{r['val_loss']:.8f}", f"{r['lr']:.3e}"])

    # ---------------- summary with per-experiment aggregation
    summary: dict = {"environment": python_environment(),
                     "scaler": {"raw": raw_scaler.to_dict(), "gauge": gauge_scaler.to_dict()},
                     "protocol": {
                         "architecture": "unchanged MLPDenoiser (t fixed to 0) + unchanged ConditionEncoder",
                         "parameter_difference_vs_ddpm": 0.0,
                         "budget": {"epochs_max": args.epochs, "patience": args.patience,
                                    "batch_size": args.batch_size, "lr": args.lr,
                                    "weight_decay": args.weight_decay, "grad_clip": args.grad_clip},
                         "scalers_fitted_on": "train split only",
                         "seeds": seeds},
                     "experiments": {}}
    for name in sorted({r["experiment"] for r in all_rows}):
        sel = [r for r in all_rows if r["experiment"] == name]
        summary["experiments"][name] = {
            "space": sel[0]["space"], "loss": sel[0]["loss"],
            "n_seeds": len(sel),
            "params_total": sel[0]["params_total"],
            "rounds": sel,
            "mean": {k: float(np.mean([r[k] for r in sel])) for k in
                     ("repr_mse_standardised", "test_physical_rmse_px", "test_hausdorff_px",
                      "test_ratio_error", "test_violation_fraction")},
            "std": {k: float(np.std([r[k] for r in sel])) for k in
                    ("repr_mse_standardised", "test_physical_rmse_px", "test_hausdorff_px")},
            "best_epochs": [r["best_epoch"] for r in sel],
        }
    dump_json(summary, outdir / "regression_summary.json")

    # ---------------- plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for name in sorted({h["experiment"] for h in all_hist}):
        for h in [x for x in all_hist if x["experiment"] == name]:
            ep = [r["epoch"] for r in h["history"]]
            axes[0].plot(ep, [r["train_loss"] for r in h["history"]], lw=0.9,
                         label=name if h["seed"] == seeds[0] else None)
            axes[1].plot(ep, [r["val_loss"] for r in h["history"]], lw=0.9,
                         label=name if h["seed"] == seeds[0] else None)
    for ax, t in zip(axes, ("train loss", "validation loss")):
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.set_title(t, fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle("deterministic regression probes (one line per seed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / "plots" / "regression_curves.png", dpi=140, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    names = sorted({r["experiment"] for r in all_rows})
    for ax, key, label in ((axes[0], "test_physical_rmse_px", "physical RMSE (px)"),
                           (axes[1], "test_repr_rmse_std", "representation RMSE (std units)"),
                           (axes[2], "test_hausdorff_px", "Hausdorff (px)")):
        vals = [[r[key] for r in all_rows if r["experiment"] == n] for n in names]
        ax.bar(range(len(names)), [np.mean(v) for v in vals],
               yerr=[np.std(v) for v in vals], capsize=4)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=12, fontsize=7)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("regression probes: representation vs physical error (mean ± std over seeds)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(outdir / "plots" / "regression_comparison.png", dpi=140, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)

    print(f"\n[regression] -> {outdir.relative_to(EXPERIMENT_ROOT)}")
    for name, v in summary["experiments"].items():
        print(f"  {name:11s} repr {v['mean']['repr_mse_standardised']**0.5:.4f} std | "
              f"physical {v['mean']['test_physical_rmse_px']:.3f} ± "
              f"{v['std']['test_physical_rmse_px']:.3f} px | "
              f"hausdorff {v['mean']['test_hausdorff_px']:.2f} | best ep {v['best_epochs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
