#!/usr/bin/env python
"""Train the map-conditioned pointwise time-varying gauge trajectory diffusion model.

    PYTHONPATH=src python scripts/train_maze_trajectory.py --data outputs/maze_dataset_full \
        --out outputs/trajectory_training --epochs 1000 --batch-size 32 --device cuda

The script fits both scalers and the gauge schedule on the training split only, then
trains with the loss combination from ``configs/trajectory``.  Validation reports the
epsilon loss plus decoded geometry: RMSE in metres, gauge violation rate, exact
segment collisions and endpoint error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion  # noqa: E402
from gauge_trajectory_diffusion.data.maze_dataset import (  # noqa: E402
    MazeTrajectoryDataset,
    ResolutionBucketBatchSampler,
    resolution_buckets,
)
from gauge_trajectory_diffusion.data.maze_samples import (  # noqa: E402
    collate_maze_samples,
    load_sample,
    map_level_split,
    sample_arrays,
    scan_samples,
)
from gauge_trajectory_diffusion.diffusion.gauge_schedule import build_schedule  # noqa: E402
from gauge_trajectory_diffusion.diffusion.process import (  # noqa: E402
    LossConfig,
    LossNotFinite,
    TrajectoryDiffusionProcess,
)
from gauge_trajectory_diffusion.diffusion.sample import (  # noqa: E402
    SamplingError,
    sample as ddim_sample_trajectory,
)
from gauge_trajectory_diffusion.diffusion.scalers import (  # noqa: E402
    fit_gauge_input_scaler,
    fit_latent_scaler,
)
from gauge_trajectory_diffusion.diffusion.train import (  # noqa: E402
    GradientNotFinite,
    TrainingConfig,
    TrajectoryTrainer,
)
from gauge_trajectory_diffusion.geometry.pointwise_gauge import (  # noqa: E402
    gauge_values,
    inverse,
)
from gauge_trajectory_diffusion.models.model import MapConditionedTrajectoryModel  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "trajectory" / "map_conditioned_pointwise_gauge.yaml"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", default=str(ROOT / "outputs" / "maze_dataset_full"))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "trajectory_training"))
    parser.add_argument("--epochs", type=int, default=0, help="0 = take the config value")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0, help="0 = take the config value")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0, help="cap the number of training samples")
    parser.add_argument("--max-steps", type=int, default=0, help="stop after N optimiser steps")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--sample-every", type=int, default=100)
    parser.add_argument("--n-samples", type=int, default=8, help="val samples decoded per check")
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--allow-small-val", action="store_true",
                        help="accept a tiny validation split (smoke runs only)")
    parser.add_argument("--smooth-weight", type=float, default=None,
                        help="weight of the GT second-difference term; default reads the config")
    parser.add_argument("--target-mode", default=None, choices=("static", "time_varying"),
                        help="default reads the config; formal training uses time_varying")
    parser.add_argument("--gamma", type=float, default=None, help="schedule exponent; higher keeps lambda near 1 longer")
    parser.add_argument("--sizes", default="", help="keep only these map resolutions, e.g. 128 or 128,256")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--preflight-only", action="store_true",
                        help="run the acceptance checks and exit without stepping the optimiser")
    return parser.parse_args(argv)


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _load_weights(model, state: dict, path) -> None:
    """Load weights, ignoring only the next-frame conditioning a new run adds.

    A checkpoint trained on the epsilon label has no ``next_*`` maps, and its head means
    something else, so resuming it into the next-frame head would silently relabel the
    run.  Ignoring nothing else keeps every other mismatch loud.
    """
    if state.get("label_kind") == _label_kind("time_varying"):
        model.load_state_dict(state["model"])
        return
    report = model.load_state_dict(state["model"], strict=False)
    missing = [k for k in report.missing_keys if ".next_" not in k]
    unexpected = list(report.unexpected_keys)
    if missing or unexpected:
        raise SystemExit(
            f"{path} was trained for label {state.get('label_kind', 'epsilon')!r}; "
            f"its weights do not match this model (missing {missing[:4]}, "
            f"unexpected {unexpected[:4]}).  Start a fresh run instead of resuming."
        )
    print(f"note: {path} carries no next-frame conditioning; those maps start at zero",
          flush=True)


def _label_kind(target_mode: str) -> str:
    """What the network head predicts; a checkpoint is only valid for its own label."""
    return "next_frame_q0" if str(target_mode) == "time_varying" else "epsilon"


def _checkpoint(model, cfg, latent_scaler, gauge_scaler, schedule, seed, epoch, step, val_loss,
                target_mode: str = "static", loss_config: dict | None = None,
                config_used: dict | None = None):
    """Self-contained checkpoint: model, both scalers, the resolved loss and config."""

    return {
        "model": model.state_dict(),
        "model_config": model.config(),
        "diffusion": {
            "num_timesteps": int(cfg["diffusion"]["train_timesteps"]),
            "schedule": str(cfg["diffusion"]["beta_schedule"]),
            "abar_min": float(cfg["diffusion"]["alpha_bar_min"]),
        },
        "scalers": {
            "latent": {"mean": latent_scaler.mean.tolist(), "std": latent_scaler.std.tolist()},
            "gauge_input": {"mean": gauge_scaler.mean.tolist(),
                            "std": gauge_scaler.std.tolist()},
            "schedule": {"lambda_max": float(schedule.lambda_max),
                         "gamma": float(schedule.gamma)},
        },
        "target_mode": str(target_mode),
        "label_kind": _label_kind(target_mode),
        "loss_config": dict(loss_config or {}),
        "config": config_used,
        "seed": int(seed),
        "epoch": int(epoch),
        "step": int(step),
        "val_loss": None if val_loss == float("inf") else float(val_loss),
    }


def build_model(cfg: dict) -> MapConditionedTrajectoryModel:
    model_cfg = cfg["model"]
    return MapConditionedTrajectoryModel(
        hidden=int(model_cfg["hidden_dim"]),
        layers=int(model_cfg["layers"]),
        heads=int(model_cfg["heads"]),
        ff_mult=int(model_cfg["ff_multiplier"]),
        map_base=int(cfg["map"].get("base_channels", 32)),
        map_scales=tuple(int(v) for v in cfg["map"]["multi_scale"]),
    )


def prepare_scalers(dirs, diffusion, device, max_fit: int = 768, seed: int = 20261205,
                    gamma: float = 1.0, target_mode: str = "static"):
    """Fit both scalers and the schedule on a training subset (never on val/test).

    In time-varying mode the denoiser sees ``x_t = F(z_t, lambda_t)`` where
    ``z_t`` is built from ``Z_0^(t) = F^{-1}(X_GT, lambda_t)``, so the gauge-input
    scaler is fitted on that same target distribution.  The latent scaler and the
    ``lambda_max`` calibration stay on the static ``Z_0``; changing them would move
    the schedule that defines the time-varying targets in the first place.

    Each map size is collated and fitted on its own, then the statistics are pooled:
    mixing sizes in one batch is impossible, and fitting on whichever size happens to
    come first would condition the other sizes with the wrong geometry.
    """

    from gauge_trajectory_diffusion.data.maze_dataset import resolution_buckets
    from gauge_trajectory_diffusion.diffusion.gauge_schedule import (
        gauge_max_at_terminal,
        lambda_max_from_gauge,
    )
    from gauge_trajectory_diffusion.diffusion.scalers import combine_coord_scalers
    from gauge_trajectory_diffusion.geometry.pointwise_gauge import inverse

    rng = np.random.default_rng(seed)
    groups = resolution_buckets(dirs)
    keys = sorted(groups)
    if not keys:
        raise ValueError("no training samples to fit the scalers on")
    # Every map size contributes the same number of fit samples, so a 512 bucket with
    # fewer files does not vanish behind a large 128 bucket.
    quota = max(1, int(max_fit) // len(keys))
    staged = []
    per_map = []
    for key in keys:
        paths = groups[key]
        pick = rng.permutation(len(paths))[: min(quota, len(paths))]
        items = [sample_arrays(load_sample(paths[i])) for i in pick]
        if not items:
            continue
        z0_parts = []
        for start in range(0, len(items), 64):
            batch = collate_maze_samples(items[start:start + 64]).to(device)
            z0_parts.append(inverse(batch.trajectory_gt, batch.polys(), lam=1.0))
        full = collate_maze_samples(items).to(device)
        staged.append((key, full, torch.cat(z0_parts, 0)))
        per_map.append({"map": list(key), "num_samples": len(items)})
    if not staged:
        raise ValueError("no training sample could be collated")

    z0 = torch.cat([part for _, _, part in staged], 0)
    latent_scaler = fit_latent_scaler(z0)
    gmax_parts = []
    for key, full, z0_group in staged:
        q0 = latent_scaler.torch_norm(z0_group)
        g_max, _map_diag = gauge_max_at_terminal(
            diffusion, q0, latent_scaler, full.polys()
        )
        gmax_parts.append(g_max)
        print(
            f"  map {key[0]}x{key[1]}@{key[2]:g}m: {len(z0_group)} fit samples, "
            f"gauge max q99={float(np.quantile(g_max, 0.99)):.3f}",
            flush=True,
        )
    # One lambda for every map size: pooling the maxima before the quantile keeps the
    # schedule a single monotone map from t to lambda for the whole training set.
    lambda_max, diag = lambda_max_from_gauge(
        np.concatenate(gmax_parts), diagnostics={"per_map": per_map}
    )
    schedule = build_schedule(
        diffusion, lambda_max,
        gamma=float(gamma) if gamma is not None else 1.0,
        diagnostics=diag,
    )
    time_varying = str(target_mode) == "time_varying"
    gauge_parts = []
    for key, full, z0_group in staged:
        scaler, gdiag = fit_gauge_input_scaler(
            diffusion, schedule, latent_scaler, z0_group, full.polys(), timesteps=32,
            time_varying=time_varying, trajectory_gt=full.trajectory_gt,
        )
        gauge_parts.append((scaler, int(gdiag["num_points"])))
    gauge_scaler = combine_coord_scalers(gauge_parts)
    return latent_scaler, gauge_scaler, schedule, {
        "lambda_max": float(lambda_max),
        "gamma": float(schedule.gamma),
        "target_mode": str(target_mode),
        "calibration": diag,
        "gauge_input": {
            "mean": [float(v) for v in gauge_scaler.mean],
            "std": [float(v) for v in gauge_scaler.std],
            "num_points": int(sum(n for _, n in gauge_parts)),
            "fitted_per_map": True,
        },
        "num_fit_samples": int(z0.shape[0]),
        "per_map": per_map,
    }


def cli_or_config(args, name: str, config_value):
    """The CLI wins only when it was given; ``0.0`` is a legal weight, not an absent one."""
    value = getattr(args, name, None)
    return config_value if value is None else value


def build_process(cfg, args, diffusion, latent_scaler, gauge_scaler, schedule) -> TrajectoryDiffusionProcess:
    loss_cfg = cfg.get("loss", {})
    return TrajectoryDiffusionProcess(
        diffusion=diffusion,
        schedule=schedule,
        latent_scaler=latent_scaler,
        gauge_input_scaler=gauge_scaler,
        losses=LossConfig(
            epsilon_weight=float(loss_cfg.get("epsilon_weight", 1.0)),
            gt_weight=float(loss_cfg.get("gt_weight", 0.1)),
            map_weight=float(loss_cfg.get("map_weight", 0.1)),
            snr_weighting=bool(loss_cfg.get("snr_weighting", True)),
            snr_reference=float(loss_cfg.get("snr_reference", 1.0)),
            robot_radius=float(loss_cfg.get("robot_radius", 0.25)),
            safe_clearance=float(loss_cfg.get("safe_clearance", 0.1)),
            map_samples_per_segment=int(loss_cfg.get("map_samples_per_segment", 4)),
            huber_delta=float(loss_cfg.get("huber_delta", 1.0)),
            smoothness_weight=float(
                cli_or_config(args, "smooth_weight", float(loss_cfg.get("smoothness_weight", 0.0)))
            ),
            smoothness_beta=float(loss_cfg.get("smoothness_beta", 1.0)),
            target_mode=str(
                cli_or_config(
                    args, "target_mode", str(loss_cfg.get("target_mode", "time_varying"))
                )
            ),
        ),
    )


@torch.no_grad()
def decode_metrics(model, process, batch, steps: int, generator) -> dict:
    """Sample a batch and score the decoded geometry in physical space."""

    from maze_pilot.coords import physical_to_image_xy
    from maze_pilot.validate import segment_collisions

    # The dispatcher reads the chain from the process, so this call cannot pick the
    # static sampler for a time-varying checkpoint.
    result = ddim_sample_trajectory(
        model, process, batch, batch.polys(), steps=steps,
        generator=generator, restore_endpoints=False,
    )
    traj = result.trajectory
    gt = batch.trajectory_gt
    mask = batch.sample_mask
    rmse = torch.sqrt(((traj - gt) ** 2).sum(-1).masked_fill(~mask, 0.0).sum() / mask.sum())
    gauge = gauge_values(traj, batch.polys())
    violation = (gauge > 1.0) & mask
    endpoint_err = (traj[:, 0] - batch.start_goal[:, 0]).norm(dim=-1)
    goal_err = (traj[:, -1] - batch.start_goal[:, 1]).norm(dim=-1)

    blocked = (batch.map_occ[:, 0] > 0.5).cpu().numpy()
    resolution = float(batch.map_meta.resolution)
    height = int(blocked.shape[1])
    # segment_collisions walks the occupancy grid, which lives in the image frame;
    # the decoded trajectory is physical y-up, so convert before the exact check.
    traj_np = physical_to_image_xy(
        traj.cpu().numpy().reshape(-1, 2), resolution, height
    ).reshape(traj.shape[0], traj.shape[1], 2)
    bad_segments = 0
    seg_total = 0
    for b in range(traj_np.shape[0]):
        _bad, n_bad = segment_collisions(blocked[b], traj_np[b], resolution)
        bad_segments += int(n_bad)
        seg_total += traj_np.shape[1] - 1
    # Same net-distance definition as the map loss and the GT audit: robot_radius +
    # safe_clearance.  A point-collision check alone cannot claim physical safety.
    hard = traj.clone()
    hard[:, 0] = gt[:, 0]
    hard[:, -1] = gt[:, -1]
    residual = ((hard[:, 2:] - 2.0 * hard[:, 1:-1] + hard[:, :-2])
                - (gt[:, 2:] - 2.0 * gt[:, 1:-1] + gt[:, :-2])).norm(dim=-1)
    interior = mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
    if bool(interior.any()):
        values = residual[interior]
        second_mean = float(values.mean())
        second_p95 = float(torch.quantile(values, 0.95))
    else:
        second_mean = second_p95 = float("nan")
    return {
        "rmse_m": float(rmse),
        "gauge_violation_rate": float(violation.float().sum() / mask.sum()),
        "max_gauge": float(gauge.masked_fill(~mask, 0.0).max()),
        "start_error_m": float(endpoint_err.mean()),
        "goal_error_m": float(goal_err.mean()),
        "colliding_segments": int(bad_segments),
        "segment_total": int(seg_total),
        "collision_rate": float(bad_segments / max(1, seg_total)),
        "min_clearance_m": _clearance_of(traj, batch, process.losses.map_samples_per_segment),
        "required_clearance_m": float(process.losses.required_clearance),
        "second_difference_mean_m": second_mean,
        "second_difference_p95_m": second_p95,
    }


def _bucket_key(height, width, resolution) -> tuple:
    # Metadata stores the resolution as float32, so 0.4 arrives as 0.4000000059604645.
    # Rounding to micrometres keeps the loader key equal to the sampler key.
    return (int(height), int(width), round(float(resolution), 6))


def _first_batch_per_bucket(loader, keys) -> list:
    """Collect one batch per map size from an epoch of a bucketed val loader."""

    seen = {}
    want = {_bucket_key(*key) for key in keys}
    for batch in loader:
        key = _bucket_key(
            batch.map_occ.shape[-2], batch.map_occ.shape[-1], batch.map_meta.resolution
        )
        if key in seen or key not in want:
            continue
        seen[key] = batch
        if len(seen) == len(want):
            break
    return [seen[key] for key in sorted(seen)]


def evaluate_buckets(trainer, batches) -> dict:
    """Validation loss over every map size, weighted by the number of points seen."""

    totals = {}
    weight = 0.0
    for batch in batches:
        row = trainer.evaluate(batch)
        w = float(batch.trajectory_gt.shape[0])
        weight += w
        for key, value in row.items():
            # target_mode is a label, not a metric: averaging it would crash.
            if not isinstance(value, (int, float)):
                continue
            totals[key] = totals.get(key, 0.0) + float(value) * w
    if weight <= 0.0:
        return {}
    return {key: value / weight for key, value in totals.items()}


def decode_buckets(model, process, batches, steps: int, generator) -> dict:
    """Decode one batch per map size and pool the geometry metrics."""

    merged = {}
    sse = 0.0
    weight = 0.0
    rejected = 0
    for batch in batches:
        try:
            row = decode_metrics(model, process, batch, steps, generator)
        except SamplingError as exc:
            # A malformed batch or an illegal endpoint is recorded, never silently patched.
            rejected += 1
            merged.setdefault("rejections", []).append(
                f"{int(batch.map_occ.shape[-2])}x{int(batch.map_occ.shape[-1])}: {exc}"
            )
            continue
        w = float(batch.sample_mask.sum())
        weight += w
        sse += w * float(row["rmse_m"]) ** 2
        for key in ("gauge_violation_rate", "start_error_m", "goal_error_m",
                    "second_difference_mean_m"):
            merged[key] = merged.get(key, 0.0) + float(row[key]) * w
        for key in ("max_gauge", "second_difference_p95_m"):
            merged[key] = max(merged.get(key, 0.0), float(row[key]))
        clearance = float(row["min_clearance_m"])
        if math.isnan(clearance):
            clearance = float("inf")
        merged["min_clearance_m"] = min(merged.get("min_clearance_m", clearance), clearance)
        merged["required_clearance_m"] = float(row["required_clearance_m"])
        merged["collision_rate"] = merged.get("collision_rate", 0.0) + float(
            row["collision_rate"]) * w
        merged["colliding_segments"] = merged.get("colliding_segments", 0) + int(
            row["colliding_segments"]
        )
        merged["segment_total"] = merged.get("segment_total", 0) + int(row["segment_total"])
        merged["per_map"] = merged.get("per_map", []) + [
            {"height": int(batch.map_occ.shape[-2]),
             "width": int(batch.map_occ.shape[-1]),
             "resolution_m": float(batch.map_meta.resolution),
             "rmse_m": float(row["rmse_m"])}
        ]
    merged["rejected_batches"] = rejected
    if weight <= 0.0:
        return merged
    for key in ("gauge_violation_rate", "start_error_m", "goal_error_m",
                "second_difference_mean_m", "collision_rate"):
        merged[key] = merged[key] / weight
    # Pooled RMSE, not the mean of per-batch RMSEs: the per-batch value is a root mean
    # square over its own points, so the squared error is what pools exactly.
    merged["rmse_m"] = float(np.sqrt(sse / weight))
    merged["num_maps"] = len(batches) - rejected
    return merged


def _clearance_of(trajectory, batch, samples_per_segment: int = 4) -> float:
    """Smallest SDF value along a polyline, in the units the map loss uses."""
    from gauge_trajectory_diffusion.losses.map_collision_loss import polyline_samples
    from gauge_trajectory_diffusion.utils.map_sampling import sdf_with_outside_continuation

    points, valid = polyline_samples(trajectory, batch.sample_mask, samples_per_segment)
    values, _inside = sdf_with_outside_continuation(batch.map_sdf, points, batch.map_meta)
    if not bool(valid.any()):
        return float("nan")
    return float(values[valid].min())


def audit_clearance(dirs, required: float, samples_per_segment: int = 4) -> dict:
    """Net-distance audit over every sample that will be trained on."""
    worst = float("inf")
    offenders = []
    for path in dirs:
        batch = collate_maze_samples([sample_arrays(load_sample(path))])
        clearance = _clearance_of(batch.trajectory_gt, batch, samples_per_segment)
        worst = min(worst, clearance)
        if not clearance >= required:
            offenders.append({"sample": path.name, "min_clearance_m": clearance})
    return {
        "samples": len(dirs),
        "required_m": required,
        "min_clearance_m": worst if dirs else None,
        "n_offenders": len(offenders),
        "offenders": offenders[:20],
    }


class _GTOracle:
    """Perfect denoiser for one batch, used only to smoke-test the sampling chain.

    It returns the label exactly: the clean latent state of the next sampling frame,
    ``Norm_L(F^{-1}_{P, lambda_{t'}}(GT))``.  The chain changes frames only through the
    network, so a perfect network must reproduce the ground-truth curve at the end.
    """

    def __init__(self, process, batch):
        self.process = process
        self.gt = batch.trajectory_gt.detach()
        self.polys = batch.polys()

    def __call__(self, u_t, x_t, t, progress, occupancy, sdf, start_goal, map_meta, mask,
                 *, t_next=None, progress_next=None):
        if t_next is None:
            raise AssertionError("the time-varying chain must ask for the next frame")
        lam_next = self.process.lambda_and_progress(t_next)[0].to(u_t.dtype).reshape(-1)
        return self.process.standardise(inverse(self.gt, self.polys, lam=lam_next))

def run_preflight(model, process, trainer, batches, *, cfg, latent_scaler, gauge_scaler,
                  schedule, seed: int, out_dir, audit_dirs, steps: int = 3,
                  generator=None) -> dict:
    """The pre-training acceptance gate.  Never steps the optimiser."""
    report = {"checks": [], "ok": True}

    def record(name: str, ok: bool, detail: dict) -> None:
        report["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        if not ok:
            report["ok"] = False

    required = float(process.losses.required_clearance)
    for batch in batches:
        label = (f"{int(batch.map_occ.shape[-2])}x{int(batch.map_occ.shape[-1])}"
                 f"@{float(batch.map_meta.resolution):g}m")
        valid = batch.sample_mask
        gauge = gauge_values(batch.trajectory_gt, batch.polys())
        worst_gauge = float(gauge.masked_fill(~valid, 0.0).max())
        record(f"geometry:GT inside its own polygons [{label}]", worst_gauge <= 1.0,
               {"max_gauge": worst_gauge})
        start_gap = float((batch.trajectory_gt[:, 0] - batch.start_goal[:, 0]).abs().max())
        goal_gap = float((batch.trajectory_gt[:, -1] - batch.start_goal[:, 1]).abs().max())
        record(f"geometry:endpoints are the effective GT endpoints [{label}]",
               max(start_gap, goal_gap) <= 1e-5,
               {"start_gap_m": start_gap, "goal_gap_m": goal_gap})
        clearance = _clearance_of(batch.trajectory_gt, batch, process.losses.map_samples_per_segment)
        record(f"geometry:GT net distance >= {required:g} m [{label}]", clearance >= required,
               {"min_clearance_m": clearance, "required_m": required})

    audit = audit_clearance(audit_dirs, required, process.losses.map_samples_per_segment)
    report["clearance_audit"] = audit
    record("geometry:whole-dataset net distance", audit["n_offenders"] == 0,
           {"samples": audit["samples"], "min_clearance_m": audit["min_clearance_m"],
            "n_offenders": audit["n_offenders"], "offenders": audit["offenders"]})

    device = next(model.parameters()).device
    batch = batches[0].to(device)
    model.train()
    scalar = trainer.evaluate(batch)
    record("loss:four terms finite", all(np.isfinite(scalar[k]) for k in
           ("loss", "loss_epsilon", "loss_gt", "loss_map", "loss_smooth")), scalar)
    record("loss:target mode is time varying", process.losses.target_mode == "time_varying",
           {"target_mode": process.losses.target_mode})

    weights = {
        "loss_epsilon_weighted": process.losses.epsilon_weight,
        "loss_gt_weighted": process.losses.gt_weight,
        "loss_map_weighted": process.losses.map_weight,
        "loss_smooth_weighted": process.losses.smoothness_weight,
    }
    for key, weight in weights.items():
        trainer.optimizer.zero_grad(set_to_none=True)
        term = trainer.loss(batch)[key]
        term.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = all(bool(torch.isfinite(g).all()) for g in grads)
        total = float(torch.sqrt(sum((g.double() ** 2).sum() for g in grads))) if grads else 0.0
        record(f"gradient:{key}",
               finite and (total > 0.0 or float(weight) == 0.0),
               {"grad_norm": total, "weight": float(weight), "finite": finite})
    trainer.optimizer.zero_grad(set_to_none=True)

    model.eval()
    label0 = (f"{int(batch.map_occ.shape[-2])}x{int(batch.map_occ.shape[-1])}"
              f"@{float(batch.map_meta.resolution):g}m")
    with torch.no_grad():
        try:
            random_result = ddim_sample_trajectory(
                model, process, batch, batch.polys(), steps=steps,
                generator=generator, restore_endpoints=False,
            )
            random_detail = {"outcome": "sampled", "steps": int(random_result.steps),
                             "finite": bool(torch.isfinite(random_result.trajectory).all())}
            random_ok = random_detail["finite"]
        except Exception as exc:  # a plain crash is not an acceptable failure mode
            random_detail = {"outcome": type(exc).__name__, "message": str(exc)[:400]}
            random_ok = False
    record(f"ddim:untrained model returns a finite trajectory [{label0}]",
           random_ok, random_detail)

    # The last sampling step labels the frame lambda_0 = 1, so a perfect predictor must
    # decode to the ground-truth curve with no residual frame gap.
    for target in batches:
        target = target.to(device)
        oracle = _GTOracle(process, target)
        polys_t = target.polys()
        with torch.no_grad():
            exact = ddim_sample_trajectory(
                oracle, process, target, polys_t, steps=steps,
                generator=generator, restore_endpoints=False,
            )
            recovered = process.decode(exact.q0, polys_t)
        drift = float((recovered - target.trajectory_gt).abs().max())
        label_t = (f"{int(target.map_occ.shape[-2])}x{int(target.map_occ.shape[-1])}"
                   f"@{float(target.map_meta.resolution):g}m")
        record(f"ddim:{steps}-step oracle recovers the GT curve [{label_t}]",
               drift <= 1e-4 and int(exact.steps) == int(steps),
               {"max_abs_decode_drift_m": drift, "last_step_t": 0,
                "last_lambda": 1.0, "steps": int(exact.steps)})

    with torch.no_grad():
        for points in (128, 256):
            dense = torch.nn.functional.interpolate(
                batch.trajectory_gt.transpose(1, 2), size=points, mode="linear", align_corners=True
            ).transpose(1, 2)
            mask_n = torch.ones(batch.batch, points, dtype=torch.bool, device=dense.device)
            t = torch.full((batch.batch,), process.num_timesteps // 2, dtype=torch.long,
                           device=dense.device)
            lam, progress = process.lambda_and_progress(t)
            u_in = process.gauge_input_scaler.torch_norm(dense)
            eps_hat = model(u_in, dense, t, progress.to(dense.dtype), batch.map_occ,
                            batch.map_sdf, batch.start_goal, batch.map_meta, mask_n)
            record(f"forward:N={points}", tuple(eps_hat.shape) == (batch.batch, points, 2)
                   and bool(torch.isfinite(eps_hat).all()),
                   {"shape": list(eps_hat.shape)})

    path = Path(out_dir) / "preflight_checkpoint.pt"
    payload = _checkpoint(model, cfg, latent_scaler, gauge_scaler, schedule, seed, 0, 0,
                          float("inf"), target_mode=process.losses.target_mode,
                          loss_config=process.describe()["losses"], config_used=cfg)
    torch.save(payload, path)
    reloaded = torch.load(path, map_location="cpu", weights_only=False)
    keys_ok = all(k in reloaded for k in ("target_mode", "loss_config", "config", "scalers"))
    missing = model.load_state_dict(reloaded["model"])
    record("checkpoint:round trip", keys_ok and not missing.missing_keys
           and reloaded["target_mode"] == process.losses.target_mode,
           {"keys": sorted(k for k in ("target_mode", "loss_config", "config", "scalers")
                           if k in reloaded),
            "target_mode": reloaded.get("target_mode"),
            "loss_config": reloaded.get("loss_config")})
    report["process"] = process.describe()
    report["target_diagnostics"] = process.target_diagnostics(batch)
    return report


def _resolution_of(sample_id: str) -> int:
    try:
        n = int(sample_id.split("__")[0].split("_")[1])
    except Exception:
        return 0
    if n <= 100:
        return 128
    if n <= 500:
        return 256
    return 512


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = load_config(Path(args.config))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dirs = scan_samples(Path(args.data))
    if getattr(args, "sizes", ""):
        want = {int(x) for x in str(args.sizes).replace(",", " ").split()}
        dirs = [d for d in dirs if _resolution_of(d.name) in want]
    if not dirs:
        print("no samples found", file=sys.stderr)
        return 2
    splits = map_level_split([d.name for d in dirs], seed=args.seed)
    by_split = {name: [d for d in dirs if d.name.split("__")[0] in maps]
                for name, maps in splits.items()}
    train_dirs = by_split["train"]
    if args.limit:
        order = np.random.default_rng(args.seed).permutation(len(train_dirs))
        train_dirs = [train_dirs[i] for i in order[: args.limit]]
    val_dirs = by_split["val"]
    print(f"samples: train {len(train_dirs)} val {len(val_dirs)} "
          f"test {len(by_split['test'])} (maps {len(splits['train'])}/"
          f"{len(splits['val'])}/{len(splits['test'])})", flush=True)
    if len(val_dirs) < 4 and not args.allow_small_val:
        print("validation split too small; refusing to train", file=sys.stderr)
        return 2

    device = torch.device(args.device)
    diffusion = GaussianDiffusion(num_timesteps=int(cfg["diffusion"]["train_timesteps"]),
                                  schedule=str(cfg["diffusion"]["beta_schedule"]),
                                  abar_min=float(cfg["diffusion"]["alpha_bar_min"]),
                                  device=str(device))
    started = time.time()
    target_mode = str(cli_or_config(
        args, "target_mode", str(cfg.get("loss", {}).get("target_mode", "time_varying"))
    ))
    gamma = float(cli_or_config(args, "gamma", float(cfg.get("gauge", {}).get("gamma", 1.0))))
    latent_scaler, gauge_scaler, schedule, scaler_diag = prepare_scalers(
        train_dirs, diffusion, device, seed=args.seed, gamma=gamma, target_mode=target_mode,
    )
    print(f"scalers fitted in {time.time() - started:.1f}s; "
          f"lambda_max={scaler_diag['lambda_max']:.1f}", flush=True)

    process = build_process(cfg, args, diffusion, latent_scaler, gauge_scaler, schedule)
    model = build_model(cfg)
    train_cfg = cfg.get("training", {})
    training = TrainingConfig(
        lr=args.lr or float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        epochs=args.epochs or int(train_cfg.get("epochs", 1200)),
        batch_size=args.batch_size,
        grad_clip=float(train_cfg.get("grad_clip", 1.0)),
        lr_floor_fraction=float(train_cfg.get("lr_floor_fraction", 0.05)),
        warmup_epochs=int(train_cfg.get("warmup_epochs", 0)),
        seed=args.seed,
    )
    trainer = TrajectoryTrainer(model, process, training, device=str(device))
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        _load_weights(trainer.model, state, args.resume)
        print(f"resumed weights from {args.resume}", flush=True)

    train_ds = MazeTrajectoryDataset(train_dirs)
    if not val_dirs:
        print("warning: empty validation split, reusing a few training samples for the metrics",
              flush=True)
        val_dirs = train_dirs[: max(2, min(args.n_samples, len(train_dirs)))]
    val_ds = MazeTrajectoryDataset(val_dirs)
    loader_kwargs = dict(collate_fn=collate_maze_samples,
                         num_workers=args.workers, pin_memory=device.type == "cuda")
    # Map sizes cannot be mixed inside one batch: collate stacks the occupancy/SDF
    # tensors.  Bucket the sampler by (height, width, resolution) instead of silently
    # crashing as soon as 128/256/512 are enabled together.
    train_sampler = ResolutionBucketBatchSampler(
        train_dirs, args.batch_size, shuffle=True, drop_last=True, seed=args.seed
    )
    val_sampler = ResolutionBucketBatchSampler(
        val_dirs, args.batch_size, shuffle=False, drop_last=False, seed=args.seed
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, **loader_kwargs)

    def _describe(buckets) -> str:
        return ", ".join(
            f"{key[0]}x{key[1]}@{key[2]:g}m={len(indices)}"
            for key, indices in sorted(buckets.items())
        )

    print(f"train buckets: {_describe(train_sampler.buckets)}", flush=True)
    print(f"val buckets: {_describe(val_sampler.buckets)}", flush=True)

    # One fixed batch per map size: a single "first batch" evaluates whichever bucket
    # the sampler happened to yield first and silently ignores the other map sizes.
    fixed_val = [b.to(device) for b in _first_batch_per_bucket(val_loader, val_sampler.buckets)]
    if not fixed_val:
        raise SystemExit(
            "no validation batch matched the sampler buckets; refusing to train blind"
        )
    per_map_samples = max(1, int(args.n_samples) // max(1, len(val_sampler.buckets)))
    sample_batches = [
        collate_maze_samples([
            sample_arrays(load_sample(path)) for path in paths[:per_map_samples]
        ]).to(device)
        for _, paths in sorted(resolution_buckets(val_ds.directories).items())
    ]

    (out / "scalers.json").write_text(json.dumps({
        "latent": {"mean": latent_scaler.mean.tolist(), "std": latent_scaler.std.tolist()},
        "gauge_input": {"mean": gauge_scaler.mean.tolist(), "std": gauge_scaler.std.tolist()},
        "schedule": {"lambda_max": float(schedule.lambda_max), "gamma": float(schedule.gamma)},
        "diagnostics": scaler_diag,
    }, indent=2, default=float), encoding="utf-8")
    # The audit needs the configuration that actually took effect, not the raw YAML:
    # CLI overrides, the calibrated lambda_max and the resolved loss block must survive
    # into the checkpoint so a reload reproduces the run.
    resolved_cfg = json.loads(json.dumps(cfg, default=str))
    resolved_cfg.setdefault("loss", {}).update(process.describe()["losses"])
    resolved_cfg.setdefault("gauge", {})
    resolved_cfg["gauge"]["gamma"] = float(schedule.gamma)
    resolved_cfg["gauge"]["lambda_max"] = float(schedule.lambda_max)
    resolved_cfg.setdefault("training", {}).update({
        "epochs": int(training.epochs), "batch_size": int(training.batch_size),
        "lr": float(training.lr), "grad_clip": float(training.grad_clip),
        "device": str(device), "seed": int(args.seed), "ddim_steps": int(args.ddim_steps),
        "data": str(args.data),
    })
    (out / "config_used.yaml").write_text(
        yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8"
    )

    if args.preflight_only:
        unique = {}
        for batch in fixed_val + sample_batches:
            unique[(int(batch.map_occ.shape[-2]), int(batch.map_occ.shape[-1]),
                    float(batch.map_meta.resolution))] = batch
        report = run_preflight(
            model, process, trainer, list(unique.values()), cfg=resolved_cfg,
            latent_scaler=latent_scaler, gauge_scaler=gauge_scaler, schedule=schedule,
            seed=int(args.seed), out_dir=out,
        audit_dirs=list(train_dirs) + list(val_dirs) + list(by_split["test"]),
            steps=3, generator=torch.Generator(device="cpu").manual_seed(args.seed),
        )
        (out / "preflight.json").write_text(
            json.dumps(report, indent=2, default=float), encoding="utf-8"
        )
        for check in report["checks"]:
            print(("PASS " if check["ok"] else "FAIL ") + check["check"], flush=True)
        print(json.dumps({"ok": report["ok"],
                          "failed": [c["check"] for c in report["checks"] if not c["ok"]]},
                         indent=2), flush=True)
        return 0 if report["ok"] else 1

    metrics_path = out / "metrics.jsonl"
    best = float("inf")
    history = []
    step = 0
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    for epoch in range(1, training.epochs + 1):
        model.train()
        t0 = time.time()
        total, count = 0.0, 0
        parts = {}
        for batch in train_loader:
            try:
                step_loss = trainer.train_step(batch.to(device))
            except (LossNotFinite, GradientNotFinite) as exc:
                # Do not skip the batch or scale the loss: stop and report the state that
                # produced it, so a diverging run never looks like a converging one.
                (out / "failure.json").write_text(json.dumps(
                    {"epoch": epoch, "step": step, "kind": type(exc).__name__,
                     "reason": str(exc)}, indent=2
                ), encoding="utf-8")
                print(f"training stopped at epoch {epoch} step {step}: {exc}",
                      file=sys.stderr, flush=True)
                return 3
            total += float(step_loss["loss"])
            count += 1
            step += 1
            for key, value in step_loss.items():
                # step/lr are per-step counters, already written on the row below.
                if key in ("loss", "step", "lr") or not isinstance(value, (int, float)):
                    continue
                parts[key] = parts.get(key, 0.0) + float(value)
            if args.max_steps and step >= args.max_steps:
                break
        lr = trainer.on_epoch_end()
        row = {"epoch": epoch, "step": step, "lr": lr, "train_loss": total / max(1, count),
               "train_s": time.time() - t0}
        for key, value in parts.items():
            row[key] = value / max(1, count)
        if epoch % args.eval_every == 0 or epoch == 1:
            row["val"] = evaluate_buckets(trainer, fixed_val)
        if epoch % args.sample_every == 0:
            model.eval()
            row["val_geometry"] = decode_buckets(
                model, process, sample_batches, args.ddim_steps, gen
            )
            model.train()
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
        if "val" in row:
            print(f"epoch {epoch:4d} step {step:6d} loss {row['train_loss']:.4f} "
                  f"val {row['val']['loss']:.4f} lr {lr:.2e} {row['train_s']:.1f}s", flush=True)
            if row["val"]["loss"] < best:
                best = row["val"]["loss"]
                torch.save(_checkpoint(trainer.model, resolved_cfg, latent_scaler, gauge_scaler,
                                       schedule, args.seed, epoch, step, best,
                                       target_mode=target_mode,
                                       loss_config=process.describe()["losses"],
                                       config_used=resolved_cfg),
                           out / "best.pt")
        torch.save(_checkpoint(trainer.model, resolved_cfg, latent_scaler, gauge_scaler,
                               schedule, args.seed, epoch, step, best,
                               target_mode=target_mode,
                               loss_config=process.describe()["losses"],
                               config_used=resolved_cfg), out / "last.pt")
        if args.max_steps and step >= args.max_steps:
            print("max steps reached", flush=True)
            break

    (out / "summary.json").write_text(json.dumps({
        "args": vars(args), "samples": {"train": len(train_dirs), "val": len(val_dirs)},
        "steps": step, "best_val_loss": None if best == float("inf") else float(best),
        "lambda_max": float(schedule.lambda_max), "params": model.num_parameters(),
    }, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"steps": step, "best_val_loss": best,
                      "params": model.num_parameters()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
