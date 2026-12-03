"""Phase 3: train the unconditional Gauge / Raw diffusion models.

The training batch contains **only** the diffusion target ``z0`` (or ``p0``): no
polygon tensor, no theta, no alpha, no mask reaches the model or the loss.

    python -m experiments.gauge_polygon_star.uncond.train --method gauge --seed 0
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

from ..data.dataset import load_split
from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..models.normalization import CoordScaler
from ..utils import dump_json, EXPERIMENT_ROOT, git_sha, OUTPUT_DIR, python_environment, set_seed, sha256_file
from .model import UnconditionalDenoiser, build_unconditional

ABLATION_DIR = OUTPUT_DIR.with_name("unconditional_gauge_ablation")

DEFAULT_CFG = {
    "diffusion": {"num_timesteps": 1000, "schedule": "cosine", "cosine_s": 0.008,
                  "abar_min": 1e-3, "ddim_steps": 50},
    "model": {"data_dim": 20, "hidden": 512, "n_blocks": 8, "time_dim": 64, "dropout": 0.0},
    "train": {"batch_size": 256, "epochs": 400, "lr": 1e-4, "lr_floor_fraction": 0.05,
              "weight_decay": 1e-4, "grad_clip": 1.0, "val_every": 1, "val_samples": 1024,
              "early_stop_patience": 60, "early_stop_min_delta": 1e-6},
}


def target_of(method: str, split) -> np.ndarray:
    """The only quantity the trainer may read from the dataset."""
    key = "latent_vertices" if method == "gauge" else "star_vertices"
    return np.asarray(split.arrays[key], dtype=np.float64)


def pick_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train an unconditional diffusion model")
    ap.add_argument("--method", required=True, choices=["gauge", "raw"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default=str(ABLATION_DIR / "dataset"))
    ap.add_argument("--outdir", default=str(ABLATION_DIR / "checkpoints"))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    cfg = json.loads(json.dumps(DEFAULT_CFG))
    epochs = int(args.epochs or cfg["train"]["epochs"])
    device = pick_device(args.device)
    set_seed(args.seed)

    ds = Path(args.dataset)
    train = load_split(ds / "train.npz")
    val = load_split(ds / "val.npz")

    # ---------------- the ONLY data the model/trainer sees
    x0_train_np = target_of(args.method, train)
    x0_val_np = target_of(args.method, val)
    scaler = CoordScaler.from_data(x0_train_np)  # train split only, global, per-polygon = no
    x0_train = torch.from_numpy(
        scaler.norm(x0_train_np).reshape(train.n, -1).astype(np.float32)).to(device)
    x0_val_full = torch.from_numpy(
        scaler.norm(x0_val_np).reshape(val.n, -1).astype(np.float32)).to(device)

    g = torch.Generator().manual_seed(1234)
    n_val = min(int(cfg["train"]["val_samples"]), val.n)
    v_idx = torch.randperm(val.n, generator=g)[:n_val].to(device)
    x0_val = x0_val_full[v_idx]
    v_t = torch.randint(0, cfg["diffusion"]["num_timesteps"], (n_val,), generator=g).to(device)
    v_eps = torch.randn((n_val, x0_val.shape[1]), generator=g).to(device)

    model = build_unconditional(cfg).to(device)
    diffusion = GaussianDiffusion(
        num_timesteps=cfg["diffusion"]["num_timesteps"],
        schedule=cfg["diffusion"]["schedule"],
        cosine_s=cfg["diffusion"]["cosine_s"],
        abar_min=cfg["diffusion"]["abar_min"],
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    bs = int(cfg["train"]["batch_size"])
    steps_per_epoch = int(np.ceil(train.n / bs))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps_per_epoch,
        eta_min=cfg["train"]["lr_floor_fraction"] * cfg["train"]["lr"])

    outdir = Path(args.outdir).resolve() / f"{args.method}_unconditional" / f"seed_{args.seed}"
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "train_log.csv"

    best_val, best_epoch, history = float("inf"), -1, []
    t0 = time.perf_counter()
    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr", "grad_norm", "elapsed_s"])
        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(train.n, device=device)
            running, nb = 0.0, 0
            for start in range(0, train.n, bs):
                idx = perm[start:start + bs]
                x0 = x0_train[idx]                      # <- only the diffusion target
                b = x0.shape[0]
                t = torch.randint(0, diffusion.num_timesteps, (b,), device=device)
                noise = torch.randn_like(x0)
                xt = diffusion.q_sample(x0, t, noise)
                eps = model(xt, t)                      # <- (z_t, t) and nothing else
                loss = F.mse_loss(eps, noise)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                      cfg["train"]["grad_clip"])
                opt.step()
                scheduler.step()
                running += loss.item()
                nb += 1
            model.eval()
            with torch.no_grad():
                xt = diffusion.q_sample(x0_val, v_t, v_eps)
                val_loss = float(F.mse_loss(model(xt, v_t), v_eps))
            model.train()
            history.append({"epoch": epoch, "train_loss": running / max(nb, 1),
                            "val_loss": val_loss, "lr": opt.param_groups[0]["lr"],
                            "elapsed_s": time.perf_counter() - t0})
            writer.writerow([epoch, f"{history[-1]['train_loss']:.8f}", f"{val_loss:.8f}",
                             f"{opt.param_groups[0]['lr']:.3e}", f"{float(gnorm):.4f}",
                             f"{history[-1]['elapsed_s']:.2f}"])
            fh.flush()
            if val_loss < best_val - cfg["train"]["early_stop_min_delta"]:
                best_val, best_epoch = val_loss, epoch
                torch.save({"model": model.state_dict(), "method": args.method,
                            "seed": args.seed, "epoch": epoch, "val_loss": val_loss,
                            "config": cfg, "scaler": scaler.to_dict(),
                            "data_dim": x0_train.shape[1]}, outdir / "best.pt")
            if epoch % 25 == 0 or epoch == 1:
                print(f"    ep {epoch:4d} train {history[-1]['train_loss']:.5f} "
                      f"val {val_loss:.5f} best {best_val:.5f}@{best_epoch} "
                      f"({history[-1]['elapsed_s']:.1f}s)", flush=True)
            if epoch - best_epoch >= cfg["train"]["early_stop_patience"]:
                print(f"    early stop @ {epoch} (best {best_val:.5f} @ {best_epoch})", flush=True)
                break

    summary = {
        "method": args.method, "seed": args.seed, "epochs_run": len(history),
        "best_epoch": best_epoch, "best_val_loss": best_val,
        "final_train_loss": history[-1]["train_loss"], "train_time_s": time.perf_counter() - t0,
        "params_total": model.num_parameters(), "data_dim": int(x0_train.shape[1]),
        "n_train": train.n, "n_val": val.n, "batch_size": bs,
        "steps_per_epoch": steps_per_epoch,
        "config": cfg, "scaler": scaler.to_dict(),
        "dataset": str(Path(args.dataset).resolve().relative_to(EXPERIMENT_ROOT)),
        "dataset_train_sha256": sha256_file(Path(args.dataset) / "train.npz"),
        "network_inputs": ["z_t", "t"],
        "conditions_used": [],
        "git_sha": git_sha(), "environment": python_environment(),
        "checkpoint_sha256": sha256_file(outdir / "best.pt"),
        "no_nan_or_inf": bool(all(np.isfinite(h["train_loss"]) and np.isfinite(h["val_loss"])
                                  for h in history)),
        "outdir": str(outdir),
    }
    dump_json(summary, outdir / "summary.json")
    dump_json(history, outdir / "history.json")
    print(f"  [{args.method} seed={args.seed}] {len(history)} ep, best {best_val:.6f} @ {best_epoch}, "
          f"{summary['params_total']/1e6:.2f} M params, {summary['train_time_s']:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
