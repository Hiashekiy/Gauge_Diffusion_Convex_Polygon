"""Pre-implementation audit (plan section 12, discipline 1) and trigger audit.

The plan forbids guessing the data layout, the noise schedule or the trigger
timestep:

* ``dataset_audit``   - star vertex order, tensors, and the *exact* recovery of the
  dataset's own ``(theta, centre, outer_radius)`` fields by
  :func:`..delayed.star_features.extract_star_features`;
* ``schedule_audit``  - the project's cosine schedule (with ``abar_min`` clamp), its
  log-SNR, the DDIM grid, and how many of the sampling steps fall after a
  candidate trigger;
* ``checkpoint_audit`` - shape compatibility of the existing checkpoints with the
  shared denoiser (warm-start eligibility only);
* ``trigger_audit``   - early-phase recovery: for candidate ``t_m`` values, the
  vertex RMSE of the Null-conditioned ``X0_hat^(m)`` and the resulting pentagram
  fit residual / feature validity rate.  This is what chose ``trigger_timestep``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import load_split
from ..diffusion.ddim import ddim_timesteps
from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..models.normalization import CoordScaler
from ..utils import EXPERIMENT_ROOT, dump_json, python_environment, sha256_file
from .config import ExperimentConfig
from .gauge_schedule import log_snr, progress_u
from .model import DelayedDenoiser, audit_backbone_state
from .star_features import extract_star_features

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"
CANDIDATE_TRIGGERS = (900, 800, 750, 700, 650, 600, 500, 400, 300)


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {k: float(v) for k, v in {
        "min": x.min(), "mean": x.mean(), "p50": np.percentile(x, 50),
        "p90": np.percentile(x, 90), "p99": np.percentile(x, 99), "max": x.max(),
    }.items()}


def dataset_audit(dataset_dir: Path, canvas_size: float, cfg: ExperimentConfig) -> dict:
    train = load_split(dataset_dir / "train.npz", canvas_size)
    arr = train.arrays
    star = np.asarray(arr["star_vertices"], dtype=np.float64)
    feats = extract_star_features(star[: min(4096, star.shape[0])], cfg.delayed.star_features)
    gt_center = np.asarray(arr["gauge_center"], dtype=np.float64)[: feats.center.shape[0]]
    gt_theta = np.asarray(arr["star_controls"], dtype=np.float64)[: feats.center.shape[0], 0]
    gt_r = np.asarray(arr["outer_radius"], dtype=np.float64)[: feats.center.shape[0]]
    d_theta = np.abs(np.mod(feats.theta - gt_theta + np.pi, 2.0 * np.pi) - np.pi)
    return {
        "dataset_dir": str(dataset_dir),
        "train_npz_sha256": sha256_file(dataset_dir / "train.npz"),
        "split_sizes": {k: int(v) for k, v in
                        ((name, load_split(dataset_dir / f"{name}.npz", canvas_size).n)
                         for name in ("train", "val", "test", "ood"))},
        "star_vertices": {"shape": list(star.shape), "n_vertices": int(star.shape[1])},
        "diffusion_variable_dim": int(star.shape[1] * star.shape[2]),
        "vertex_order": "contour order, k = 0..9, even k = outer tip, odd k = inner notch (RHO)",
        "feature_recovery": {
            "center_max_abs_error_px": float(np.abs(feats.center - gt_center).max()),
            "theta_max_abs_error_rad": float(d_theta.max()),
            "scale_max_abs_error_px": float(np.abs(feats.scale - gt_r).max()),
            "fit_residual_max": float(feats.residual.max()),
            "inner_ratio_mean": float(feats.inner_ratio.mean()),
            "valid_fraction": float(feats.valid.mean()),
        },
        "gauge_reference_point": "Chebyshev centre of the polygon (geometry/halfspace.py)",
        "canvas_size": float(canvas_size),
    }


def schedule_audit(diffusion: GaussianDiffusion, steps: int) -> dict:
    abar = diffusion.alphas_cumprod.detach().cpu().numpy().astype(np.float64)
    ts = ddim_timesteps(diffusion.num_timesteps, steps).numpy()
    table = []
    for t in CANDIDATE_TRIGGERS:
        post = [int(i) for i, s in enumerate(ts[:-1]) if s <= t]
        table.append({
            "trigger_timestep": int(t),
            "abar": float(abar[t]),
            "log_snr": float(log_snr(abar[t])),
            "post_trigger_steps": len(post),
            "first_post_step_index": post[0] if post else None,
            "u_at_first_post_step": float(progress_u(ts[post[0]], t, abar)) if post else None,
            "log_snr_fraction_post": float((log_snr(abar[0]) - log_snr(abar[t])) /
                                          (log_snr(abar[0]) - log_snr(abar[int(ts[0])]))),
        })
    return {
        "schedule": diffusion.schedule,
        "num_timesteps": diffusion.num_timesteps,
        "abar_min": diffusion.abar_min,
        "abar_first": float(abar[0]),
        "abar_last": float(abar[-1]),
        "log_snr_first": float(log_snr(abar[0])),
        "log_snr_last": float(log_snr(abar[-1])),
        "ddim_steps": int(steps),
        "ddim_timesteps": ts.astype(int).tolist(),
        "alpha_prev_mode": "next_timestep (see diffusion/ddim.py)",
        "candidates": table,
    }


def checkpoint_audit(cfg: ExperimentConfig, checkpoint: str | None) -> dict:
    model = DelayedDenoiser(cfg.model, cfg.delayed.star_condition, cfg.delayed.polygon_condition)
    out: dict = {"candidate_checkpoint": checkpoint}
    if not checkpoint:
        return out
    path = Path(checkpoint)
    if not path.is_absolute():
        path = EXPERIMENT_ROOT / path
    if not path.exists():
        out["missing"] = str(path)
        return out
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    report = audit_backbone_state(model, ckpt["model"])
    out.update({
        "path": str(path),
        "sha256": sha256_file(path),
        "source_method": ckpt.get("method"),
        "source_epoch": ckpt.get("epoch"),
        "source_val_loss": ckpt.get("val_loss"),
        "source_diffusion_variable": "physical star vertices (raw method) -> same as this experiment",
        "source_scaler": ckpt.get("scaler"),
        "backbone_compatibility": report.as_dict(),
        "condition_encoder_reused": False,
        "notes": ("Only the shared MLPDenoiser body is shape compatible; the polygon/star "
                  "condition encoders of the existing runs do not exist in this design and "
                  "are trained from scratch (plan section 8, checkpoint paragraph)."),
    })
    return out


@torch.no_grad()
def trigger_audit(
    model: DelayedDenoiser,
    star: np.ndarray,
    scaler: CoordScaler,
    diffusion: GaussianDiffusion,
    cfg: ExperimentConfig,
    device: torch.device,
    seed: int = 0,
    n: int = 1024,
) -> dict:
    model.eval()
    star = star[: min(n, star.shape[0])]
    x0n = torch.from_numpy(scaler.norm(star).reshape(star.shape[0], 20).astype(np.float32)).to(device)
    rows = []
    for t_m in CANDIDATE_TRIGGERS:
        g = torch.Generator(device=device).manual_seed(seed + t_m)
        noise = torch.randn(x0n.shape, generator=g, device=device)
        t = torch.full((x0n.shape[0],), int(t_m), device=device, dtype=torch.long)
        xt = diffusion.q_sample(x0n, t, noise)
        eps = model(xt, t, model.condition(x0n.shape[0]))
        x0_hat = diffusion.predict_x0_from_eps(xt, t, eps).cpu().numpy().reshape(-1, 10, 2)
        x0_hat = scaler.denorm(x0_hat)
        feats = extract_star_features(x0_hat, cfg.delayed.star_features)
        rmse = np.linalg.norm(x0_hat - star, axis=2).mean(axis=1)
        rows.append({
            "trigger_timestep": int(t_m),
            "abar": float(diffusion.alphas_cumprod[int(t_m)]),
            "vertex_rmse_px": _stats(rmse),
            "feature_valid_fraction": float(feats.valid.mean()),
            "fit_residual": _stats(feats.residual),
            "scale_error_px": _stats(np.abs(feats.scale - np.linalg.norm(
                star.reshape(-1, 10, 2) - star.reshape(-1, 10, 2).mean(axis=1, keepdims=True), axis=2
            )[:, ::2].mean(axis=1))),
            "failure_reasons": {r: int(sum(1 for x in feats.reasons if x == r))
                                for r in sorted(set(feats.reasons)) if r},
        })
    return {"n_samples": int(star.shape[0]), "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Audit the repo conventions and the trigger timestep")
    ap.add_argument("--config", default="delayed_polygon_gauge")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--checkpoint", default=None,
                    help="delayed checkpoint for the trigger audit (default: config warm start)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = ExperimentConfig.load(args.config)
    device = torch.device(args.device if args.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    outdir = Path(args.outdir) if args.outdir else OUTPUT_ROOT
    outdir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.dataset)

    diffusion = GaussianDiffusion(
        num_timesteps=int(cfg.diffusion["num_timesteps"]),
        schedule=cfg.diffusion["schedule"],
        cosine_s=float(cfg.diffusion.get("cosine_s", 0.008)),
        abar_min=float(cfg.diffusion.get("abar_min", 1e-3)),
    ).to(device)

    data = dataset_audit(dataset_dir, cfg.canvas_size, cfg)
    sched = schedule_audit(diffusion, int(cfg.diffusion.get("ddim_steps", 50)))
    # backbone compatibility is a property of the *warm-start source* checkpoint
    ckpt = checkpoint_audit(cfg, cfg.train.get("init_from_checkpoint"))
    if args.checkpoint:
        trained = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
        probe = DelayedDenoiser(cfg.model, cfg.delayed.star_condition, cfg.delayed.polygon_condition)
        try:
            probe.load_state_dict(trained["model"], strict=True)
            loads = True
        except Exception as exc:  # pragma: no cover
            loads = False
            ckpt["delayed_checkpoint_error"] = str(exc)
        ckpt["delayed_checkpoint"] = {
            "path": str(args.checkpoint),
            "sha256": sha256_file(args.checkpoint),
            "epoch": trained.get("epoch"),
            "trigger_timestep": trained.get("trigger_timestep"),
            "loads_into_DelayedDenoiser_strictly": loads,
            "backbone_init": trained.get("backbone_init"),
        }
    dump_json(data, outdir / "dataset_audit.json")
    dump_json(sched, outdir / "schedule_audit.json")
    dump_json(ckpt, outdir / "checkpoint_audit.json")

    # trigger audit with whatever model is available
    model = DelayedDenoiser(cfg.model, cfg.delayed.star_condition, cfg.delayed.polygon_condition).to(device)
    source = "random_init"
    if args.checkpoint:
        ckpt_obj = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_obj["model"], strict=True)
        source = f"delayed_checkpoint:{args.checkpoint}"
        scaler = CoordScaler.from_dict(ckpt_obj["scaler"])
    else:
        from .model import load_backbone_from_checkpoint

        init = cfg.train.get("init_from_checkpoint")
        if init:
            path = Path(init) if Path(init).is_absolute() else EXPERIMENT_ROOT / init
            if path.exists():
                load_backbone_from_checkpoint(model, str(path))
                source = f"warm_start_backbone_only:{path} (untrained condition path)"
    train_split = load_split(dataset_dir / "train.npz", cfg.canvas_size)
    star = np.asarray(train_split.arrays["star_vertices"], dtype=np.float64)
    if args.checkpoint:
        scaler_used = CoordScaler.from_dict(torch.load(Path(args.checkpoint), map_location="cpu",
                                                      weights_only=False)["scaler"])
    else:
        scaler_used = CoordScaler.from_data(star)
    trig = trigger_audit(model, star, scaler_used, diffusion, cfg, device, seed=args.seed)
    trig["model_source"] = source
    trig["scaler"] = scaler_used.to_dict()
    dump_json(trig, outdir / "trigger_audit.json")

    md = [
        "# Delayed polygon-conditioned Gauge diffusion - audit",
        "",
        f"* dataset: `{dataset_dir}` (train sha256 `{data['train_npz_sha256'][:16]}...`)",
        f"* diffusion variable: {data['diffusion_variable_dim']}-d = {data['star_vertices']['n_vertices']} x 2",
        "* feature recovery vs the dataset's own parameters: "
        f"centre {data['feature_recovery']['center_max_abs_error_px']:.2e} px, "
        f"theta {data['feature_recovery']['theta_max_abs_error_rad']:.2e} rad, "
        f"scale {data['feature_recovery']['scale_max_abs_error_px']:.2e} px",
        f"* schedule: {sched['schedule']}, T={sched['num_timesteps']}, abar_min={sched['abar_min']}, "
        f"log-SNR {sched['log_snr_last']:.3f} -> {sched['log_snr_first']:.3f}",
        f"* warm-start compatibility: {ckpt.get('backbone_compatibility', {}).get('compatible')}",
        "",
        "## Candidate trigger timesteps",
        "",
        "| t_m | abar | log-SNR | DDIM steps after t_m | post log-SNR share | valid features | residual p50 | vertex RMSE (px) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cand, tr in zip(sched["candidates"], trig["rows"]):
        md.append(
            f"| {cand['trigger_timestep']} | {cand['abar']:.4f} | {cand['log_snr']:.3f} | "
            f"{cand['post_trigger_steps']} | {cand['log_snr_fraction_post']:.2f} | "
            f"{tr['feature_valid_fraction']:.3f} | {tr['fit_residual'].get('p50', float('nan')):.3f} | "
            f"{tr['vertex_rmse_px'].get('mean', float('nan')):.2f} |"
        )
    md += [
        "",
        f"Model used for the recovery column: `{source}`.",
        "",
        "The frozen trigger is `trigger_timestep` in `configs/delayed_polygon_gauge.yaml`; the "
        "choice is recorded in `REPORT.md` together with this table.",
        "",
        f"Environment: {python_environment()}",
    ]
    (outdir / "AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[audit] wrote {outdir/'AUDIT.md'}")
    for row in trig["rows"]:
        print(f"  t_m={row['trigger_timestep']:4d} valid={row['feature_valid_fraction']:.3f} "
              f"resid_p50={row['fit_residual'].get('p50', float('nan')):.3f} "
              f"rmse={row['vertex_rmse_px'].get('mean', float('nan')):.2f}px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
