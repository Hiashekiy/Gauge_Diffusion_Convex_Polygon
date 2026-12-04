"""Train one denoiser (raw DDPM or Gauge Diffusion) for one seed.

    python -m experiments.gauge_polygon_star.diffusion.train \
        --config gauge_ddpm --method gauge --seed 0 --dataset <dir>

The three comparison methods share this trainer; ``raw`` and
``raw_projection`` share a checkpoint because projection is post-processing.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data.dataset import SplitData, load_split
from ..models.condition_encoder import ConditionEncoder
from ..models.denoiser import MLPDenoiser
from ..models.factory import build_denoiser, build_encoder
from ..models.normalization import CoordScaler
from ..utils import (
    dump_json,
    git_sha,
    load_yaml,
    make_run_dir,
    OUTPUT_DIR,
    python_environment,
    set_seed,
    sha256_file,
)
from .gauge_schedule import calibrate_time_varying_gauge
from .gaussian_diffusion import GaussianDiffusion
from .methods import TRAINED_METHODS, target_from_split, trained_method
from .time_varying import METHOD as TIME_VARYING_METHOD, make_prepare_fn


def pick_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(spec)


def build_models(cfg: dict, n_global: int) -> tuple[ConditionEncoder, MLPDenoiser]:
    mcfg = cfg["model"]
    return build_encoder(mcfg, n_global=n_global), build_denoiser(mcfg)


def fixed_validation_batch(
    split: SplitData,
    target_norm: torch.Tensor,
    n: int = 1024,
    seed: int = 12345,
    num_timesteps: int = 1000,
) -> dict:
    """A *fixed* subset + fixed (t, noise) so val loss is comparable across epochs."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = min(n, split.n)
    idx = torch.randperm(split.n, generator=g)[:n]
    t = torch.randint(0, int(num_timesteps), (n,), generator=g)
    noise = torch.randn((n, 20), generator=g)
    return {
        "idx": idx,
        "t": t,
        "noise": noise,
        "x0": target_norm[idx],
    }


@torch.no_grad()
def validation_loss(
    model: MLPDenoiser,
    encoder: ConditionEncoder,
    split: SplitData,
    batch: dict,
    diffusion: GaussianDiffusion,
    device: torch.device,
    chunk: int = 1024,
    prepare=None,
) -> float:
    model.eval()
    encoder.eval()
    total = 0.0
    n = batch["idx"].shape[0]
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        idx = batch["idx"][sl].to(device)
        t = batch["t"][sl].to(device)
        noise = batch["noise"][sl].to(device)
        x0 = batch["x0"][sl].to(device)
        cond = encoder(split.edge_feats[idx], split.edge_mask[idx], split.globals[idx])
        q_t = diffusion.q_sample(x0, t, noise)
        if prepare is None:
            eps = model(q_t, t, cond)
        else:
            # identical preprocessing to training, on the *same* idx / t / noise
            batch_q = q_t.shape[0]
            u_t, progress, _ = prepare(
                q_t.reshape(batch_q, -1, 2),
                t,
                split.edge_feats[idx],
                split.edge_mask[idx],
                split.globals[idx],
            )
            eps = model(u_t.reshape(batch_q, -1), t, cond, progress)
        total += F.mse_loss(eps, noise, reduction="sum").item()
    model.train()
    encoder.train()
    return total / (n * batch["noise"].shape[1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train a conditional DDPM denoiser")
    ap.add_argument("--config", type=str, default="gauge_ddpm")
    ap.add_argument("--method", type=str, default=None, choices=list(TRAINED_METHODS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", type=str, required=True, help="dataset directory from generate_dataset")
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--no-early-stop", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    method = args.method or cfg.get("method", "gauge")
    cfg["method"] = method
    data_cfg = load_yaml("data")
    canvas_size = float(data_cfg.get("canvas_size", 128.0))
    dataset_dir = Path(args.dataset)
    tag = args.tag or f"{method}_s{args.seed}"
    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_DIR / "runs", tag)
    outdir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = pick_device(args.device)
    train_cfg = cfg["train"]
    epochs = int(args.epochs or train_cfg["epochs"])

    print(f"[train] method={method} seed={args.seed} device={device} out={outdir}")
    train_split = load_split(dataset_dir / "train.npz", canvas_size).to(device)
    val_split = load_split(dataset_dir / "val.npz", canvas_size).to(device)
    print(f"[train] train n={train_split.n}  val n={val_split.n}")

    # ---- standardisation of the diffusion variable (fit on train only)
    target = target_from_split(method, train_split)  # (N,10,2) canvas px or latent
    scaler = CoordScaler.from_data(target)
    print(f"[train] scaler over {trained_method(method)} variable: "
          f"mean={scaler.mean.round(3)} std={scaler.std.round(3)}")

    target_norm_t = torch.from_numpy(
        scaler.norm(target).reshape(target.shape[0], -1).astype(np.float32)
    ).to(device)
    val_target = target_from_split(method, val_split)
    val_target_norm_t = torch.from_numpy(
        scaler.norm(val_target).reshape(val_target.shape[0], -1).astype(np.float32)
    ).to(device)

    # ---- diffusion
    dcfg = cfg["diffusion"]
    diffusion = GaussianDiffusion(
        num_timesteps=dcfg["num_timesteps"],
        schedule=dcfg["schedule"],
        cosine_s=dcfg.get("cosine_s", 0.008),
        abar_min=dcfg.get("abar_min", 1e-3),
    ).to(device)

    # ---- time-varying gauge: the schedule scale and the physical input scaler are
    # ---- calibrated on the *training* split only, before a single step is taken.
    gauge_schedule = None
    gauge_input_scaler = None
    gauge_diagnostics: dict = {}
    prepare = None
    if method == TIME_VARYING_METHOD:
        dataset_train_sha = sha256_file(dataset_dir / "train.npz")
        latent_norm_np = scaler.norm(target).reshape(target.shape[0], -1).astype(np.float32)
        calib = calibrate_time_varying_gauge(
            diffusion,
            train_split,
            latent_norm_np,
            scaler,
            cfg.get("gauge_time_varying") or {},
            dataset_sha256=dataset_train_sha,
            canvas_size=canvas_size,
            device=torch.device("cpu"),
            batch_size=512,
        )
        gauge_schedule = calib["gauge_schedule"]
        gauge_input_scaler = calib["gauge_input_scaler"]
        gauge_diagnostics = calib["diagnostics"]
        prepare = make_prepare_fn(scaler, gauge_input_scaler, gauge_schedule, canvas_size)
        diag = gauge_diagnostics["schedule"]
        print(f"[train] lambda_max={gauge_schedule.lambda_max:.4f} "
              f"(quantile G={diag['gauge_quantile']:.4f} @ q={diag['calibration_quantile']}, "
              f"shrinkage={diag['shrinkage_at_quantile']:.4f}) "
              f"gamma={gauge_schedule.gamma} floor_applied={diag['lambda_max_floor_applied']}")
        dump_json(gauge_diagnostics, outdir / "gauge_time_varying_calibration.json")

    # ---- models
    encoder, model = build_models(cfg, n_global=train_split.globals.shape[1])
    encoder.to(device)
    model.to(device)
    n_params_model = model.num_parameters()
    n_params_enc = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"[train] params: denoiser={n_params_model/1e6:.3f}M encoder={n_params_enc/1e6:.3f}M")

    opt = torch.optim.AdamW(
        list(model.parameters()) + list(encoder.parameters()),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    batch_size = int(train_cfg["batch_size"])
    steps_per_epoch = int(np.ceil(train_split.n / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=epochs * steps_per_epoch,
        eta_min=float(train_cfg.get("lr_floor_fraction", 0.05)) * float(train_cfg["lr"]),
    )

    val_batch = fixed_validation_batch(
        val_split,
        val_target_norm_t,
        n=int(train_cfg.get("val_samples", 1024)),
        seed=12345,
        num_timesteps=diffusion.num_timesteps,
    )

    history: list[dict] = []
    best_val = float("inf")
    best_epoch = -1
    patience = int(train_cfg.get("early_stop_patience", 40))
    min_delta = float(train_cfg.get("early_stop_min_delta", 1e-5))
    t0 = time.perf_counter()
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    def checkpoint_payload(epoch: int, val_loss: float) -> dict:
        payload = {
            "model": model.state_dict(),
            "encoder": encoder.state_dict(),
            "method": method,
            "epoch": epoch,
            "val_loss": val_loss,
            "config": cfg,
            "scaler": scaler.to_dict(),
            "seed": args.seed,
            "n_global": int(encoder.global_mlp[0].in_features),
        }
        if method == TIME_VARYING_METHOD:
            payload["latent_scaler"] = scaler.to_dict()  # alias: "scaler" is not replaced
            payload["gauge_input_scaler"] = gauge_input_scaler.to_dict()
            payload["gauge_schedule"] = gauge_schedule.to_dict()
        return payload

    log_path = outdir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr", "grad_norm", "elapsed_s"])
        for epoch in range(1, epochs + 1):
            model.train()
            encoder.train()
            perm = torch.randperm(train_split.n, device=device)
            running, nb = 0.0, 0
            t_epoch = time.perf_counter()
            for start in range(0, train_split.n, batch_size):
                idx = perm[start : start + batch_size]
                ef = train_split.edge_feats[idx]
                em = train_split.edge_mask[idx]
                gl = train_split.globals[idx]
                cond = encoder(ef, em, gl)
                x0 = target_norm_t[idx]
                b = x0.shape[0]
                t = torch.randint(0, diffusion.num_timesteps, (b,), device=device)
                noise = torch.randn_like(x0)
                q_t = diffusion.q_sample(x0, t, noise)
                if prepare is None:
                    eps = model(q_t, t, cond)
                else:
                    u_t, progress, _ = prepare(q_t.reshape(b, -1, 2), t, ef, em, gl)
                    eps = model(u_t.reshape(b, -1), t, cond, progress)
                loss = F.mse_loss(eps, noise)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(
                    list(model.parameters()) + list(encoder.parameters()), grad_clip
                )
                opt.step()
                scheduler.step()
                running += loss.item()
                nb += 1
            train_loss = running / max(nb, 1)
            val_loss = validation_loss(
                model, encoder, val_split, val_batch, diffusion, device, prepare=prepare
            )
            lr = opt.param_groups[0]["lr"]
            elapsed = time.perf_counter() - t0
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr": lr,
                    "grad_norm": float(gnorm),
                    "elapsed_s": elapsed,
                    "epoch_s": time.perf_counter() - t_epoch,
                }
            )
            writer.writerow([epoch, f"{train_loss:.8f}", f"{val_loss:.8f}", f"{lr:.3e}",
                             f"{float(gnorm):.4f}", f"{elapsed:.2f}"])
            fh.flush()

            if val_loss < best_val - min_delta:
                best_val, best_epoch = val_loss, epoch
                torch.save(checkpoint_payload(epoch, val_loss), outdir / "best.pt")
            if epoch % 10 == 0 or epoch == 1:
                print(f"  epoch {epoch:4d}/{epochs}  train {train_loss:.5f}  val {val_loss:.5f}  "
                      f"best {best_val:.5f}@{best_epoch}  {history[-1]['epoch_s']:.2f}s/ep")
            if not args.no_early_stop and epoch - best_epoch >= patience:
                print(f"  early stop at epoch {epoch} (best {best_val:.5f} @ {best_epoch})")
                break

    torch.save(checkpoint_payload(history[-1]["epoch"], history[-1]["val_loss"]), outdir / "last.pt")
    total_s = time.perf_counter() - t0
    final = history[-1]
    summary = {
        "method": method,
        "trained_method": trained_method(method),
        "seed": args.seed,
        "device": str(device),
        "dataset": str(dataset_dir),
        "dataset_train_sha256": sha256_file(dataset_dir / "train.npz"),
        "n_train": train_split.n,
        "n_val": val_split.n,
        "epochs_run": len(history),
        "epochs_max": epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "final_train_loss": final["train_loss"],
        "final_val_loss": final["val_loss"],
        "train_time_s": total_s,
        "seconds_per_epoch": total_s / max(len(history), 1),
        "params_denoiser": n_params_model,
        "params_encoder": n_params_enc,
        "params_total": n_params_model + n_params_enc,
        "steps_per_epoch": steps_per_epoch,
        "config": cfg,
        "scaler": scaler.to_dict(),
        "git_sha": git_sha(),
        "environment": python_environment(),
        "checkpoint_best_sha256": sha256_file(outdir / "best.pt"),
        "checkpoint_last_sha256": sha256_file(outdir / "last.pt"),
        "no_nan_or_inf": bool(all(np.isfinite(h["train_loss"]) and np.isfinite(h["val_loss"]) for h in history)),
        "outdir": str(outdir),
    }
    if method == TIME_VARYING_METHOD:
        summary["gauge_schedule"] = gauge_schedule.to_dict()
        summary["gauge_input_scaler"] = gauge_input_scaler.to_dict()
        summary["gauge_calibration"] = gauge_diagnostics
    dump_json(summary, outdir / "summary.json")
    dump_json(history, outdir / "history.json")
    dump_json(cfg, outdir / "config_resolved.json")
    print(f"[train] done in {total_s:.1f}s  best val {best_val:.6f} @ epoch {best_epoch}")
    print(f"[train] checkpoints: {outdir/'best.pt'} (sha256 {summary['checkpoint_best_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
