#!/usr/bin/env python
"""Evaluate a trained maze trajectory model on the held-out map split.

    PYTHONPATH=src python scripts/evaluate_maze_trajectory.py \
        --checkpoint outputs/trajectory_training/best.pt --split test --n 32
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gauge_trajectory_diffusion.data.maze_samples import (  # noqa: E402
    collate_maze_samples,
    load_sample,
    map_level_split,
    sample_arrays,
    scan_samples,
)
from maze_pilot.coords import physical_to_image_xy  # noqa: E402
from gauge_trajectory_diffusion.diffusion.gauge_schedule import build_schedule  # noqa: E402
from gauge_trajectory_diffusion.diffusion.process import LossConfig, TrajectoryDiffusionProcess  # noqa: E402
from gauge_trajectory_diffusion.diffusion.sample import (  # noqa: E402
    RewrapError,
    SamplingError,
    sample,
    sample_time_varying,
)
from gauge_trajectory_diffusion.diffusion.scalers import TrajectoryScalers  # noqa: E402
from gauge_trajectory_diffusion.geometry.pointwise_gauge import gauge_values  # noqa: E402
from gauge_trajectory_diffusion.models.model import MapConditionedTrajectoryModel  # noqa: E402
from gauge_polygon_star.models.normalization import CoordScaler  # noqa: E402
from gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def build_process(state: dict, target_mode: str = "static") -> TrajectoryDiffusionProcess:
    scalers = state["scalers"]
    diffusion = GaussianDiffusion(num_timesteps=int(state["diffusion"]["num_timesteps"]),
                                  schedule=str(state["diffusion"]["schedule"]),
                                  abar_min=float(state["diffusion"]["abar_min"]))
    schedule_record = scalers["schedule"]
    # The training script saves lambda_max and gamma together.  Dropping gamma here
    # silently rebuilds a different Gauge family (default 1.0) and invalidates every
    # sampled metric, so restore it explicitly and keep the value in the diagnostics.
    gamma = float(schedule_record.get("gamma", 1.0))
    schedule = build_schedule(
        diffusion,
        float(schedule_record["lambda_max"]),
        gamma=gamma,
        diagnostics={
            "source": "checkpoint",
            "gamma": gamma,
            "lambda_max": float(schedule_record["lambda_max"]),
        },
    )
    latent = CoordScaler(np.asarray(scalers["latent"]["mean"], np.float32),
                         np.asarray(scalers["latent"]["std"], np.float32))
    gauge = CoordScaler(np.asarray(scalers["gauge_input"]["mean"], np.float32),
                        np.asarray(scalers["gauge_input"]["std"], np.float32))
    return TrajectoryDiffusionProcess(
        diffusion, schedule, latent, gauge, LossConfig(target_mode=target_mode)
    )


def mean_curvature_per_m(trajectory: np.ndarray) -> float:
    """Mean turning angle per unit arc length, in 1/m.

    The discrete second difference is a displacement (metres), not a curvature, so it
    is reported separately.  This estimator uses the angle between adjacent chords
    divided by the mean chord length and therefore has the right units for comparing
    paths with different station spacing.
    """
    step = np.diff(np.asarray(trajectory, dtype=np.float64), axis=0)
    if len(step) < 2:
        return 0.0
    step_len = np.linalg.norm(step, axis=1)
    cross = step[:-1, 0] * step[1:, 1] - step[:-1, 1] * step[1:, 0]
    dot = (step[:-1] * step[1:]).sum(axis=1)
    turning = np.abs(np.arctan2(cross, dot))
    chord = 0.5 * (step_len[:-1] + step_len[1:])
    good = chord > 1e-9
    return float((turning[good] / chord[good]).mean()) if bool(good.any()) else 0.0


def metrics(trajectory: np.ndarray, gt: np.ndarray, occupancy: np.ndarray, polys, resolution: float,
            start_goal: np.ndarray) -> dict:
    from maze_pilot.validate import segment_collisions

    displacement = np.linalg.norm(trajectory - gt, axis=1)
    with torch.no_grad():
        g = gauge_values(torch.as_tensor(trajectory, dtype=torch.float32)[None], polys).numpy()[0]
    # ``trajectory`` is in the physical y-up frame, but the occupancy raster and
    # ``segment_collisions`` use the image frame.  Convert before the raster lookup or
    # every collision statistic is sampled at the vertically mirrored position.
    image_trajectory = physical_to_image_xy(
        trajectory, resolution, int(occupancy.shape[0])
    )
    _, colliding = segment_collisions(occupancy.astype(bool), image_trajectory, resolution)
    # The old "curvature" was the mean magnitude of the discrete second difference,
    # which has units of metres.  Keep it as a diagnostic under an honest name and
    # report the geometric curvature (turning angle per unit arc length, 1/m).
    second = trajectory[2:] - 2.0 * trajectory[1:-1] + trajectory[:-2]
    mean_second_difference = float(np.linalg.norm(second, axis=1).mean())
    mean_curvature = mean_curvature_per_m(trajectory)
    return {
        "rmse_m": float(np.sqrt(np.mean(displacement ** 2))),
        "mean_error_m": float(displacement.mean()),
        "max_error_m": float(displacement.max()),
        "gauge_max": float(g.max()),
        "gauge_violation_rate": float(np.mean(g > 1.0 + 1e-4)),
        # Gauge violation is a property of the final F_{P,1} map, not independent
        # evidence of environment safety; colliding_segments is that evidence.
        "gauge_violation_is_independent": False,
        "colliding_segments": int(colliding),
        "start_error_m": float(np.linalg.norm(trajectory[0] - start_goal[0])),
        "goal_error_m": float(np.linalg.norm(trajectory[-1] - start_goal[1])),
        "length_m": float(np.linalg.norm(np.diff(trajectory, axis=0), axis=1).sum()),
        "mean_second_difference_m": mean_second_difference,
        "mean_curvature_per_m": mean_curvature,
    }


def render(path: Path, items: list, predictions: list) -> None:
    columns = min(4, len(items))
    rows = int(np.ceil(len(items) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.1 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, item, pred in zip(axes, items, predictions):
        occupancy = item["occupancy"]
        height, width = occupancy.shape
        res = item["resolution_m"]
        # Physical y-up frame: row 0 is the top of the image and y grows upward.
        # ``imshow(origin="upper")`` maps row 0 to y = height*r, so trajectories are
        # plotted directly in metres instead of being divided by the resolution.
        ax.imshow(occupancy, cmap="gray_r", interpolation="nearest", origin="upper",
                  extent=(0.0, width * res, 0.0, height * res))
        gt = item["trajectory"]
        ax.plot(gt[:, 0], gt[:, 1], color="#1f77b4", lw=1.6, label="ground truth")
        q = pred
        ax.plot(q[:, 0], q[:, 1], color="#d62728", lw=1.6, label="prediction")
        ax.set_title(f"{item['map_id']}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(items):]:
        ax.axis("off")
    axes[0].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "outputs" / "maze_dataset_full"))
    parser.add_argument("--checkpoint", default=str(ROOT / "outputs" / "trajectory_training" / "best.pt"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--sizes", default="",
                        help="keep only these map resolutions, e.g. 128")
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--target-mode", default=None, choices=("static", "time_varying"),
                        help="defaults to the mode recorded in the checkpoint")
    parser.add_argument("--out", default=str(ROOT / "outputs" / "trajectory_training" / "eval"))
    args = parser.parse_args(argv)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if args.target_mode is None:
        args.target_mode = str(state.get("target_mode", "static"))
    import inspect

    ctor = inspect.signature(MapConditionedTrajectoryModel.__init__).parameters
    model_kwargs = {k: v for k, v in state["model_config"].items() if k in ctor}
    model = MapConditionedTrajectoryModel(**model_kwargs)
    model.load_state_dict(state["model"])
    model.eval()
    process = build_process(state, target_mode=args.target_mode)

    dirs = scan_samples(Path(args.data))
    if getattr(args, "sizes", ""):
        want = {int(x) for x in str(args.sizes).replace(",", " ").split()}
        dirs = [d for d in dirs if _resolution_of(d.name) in want]
    splits = map_level_split([d.name for d in dirs], seed=int(state.get("seed", 20261206)))
    chosen = set(splits[args.split])
    pool = [d for d in dirs if d.name.split("__")[0] in chosen]
    rng = np.random.default_rng(args.seed)
    if len(pool) > args.n:
        pool = [pool[i] for i in rng.permutation(len(pool))[: args.n]]
    print(f"evaluating {len(pool)} samples from the {args.split} split", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records, items, predictions = [], [], []
    for directory in pool:
        sample_data = load_sample(directory)
        batch = collate_maze_samples([sample_arrays(sample_data)])
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        restored = True
        restore_attempted = True
        sampler = (lambda **kw: sample_time_varying(
            model, process, batch, batch.polys(), steps=args.ddim_steps,
            generator=generator, **kw)) if args.target_mode == "time_varying" else (
            lambda **kw: sample(model, process, batch, batch.polys(), steps=args.ddim_steps,
                                eta=0.0, generator=generator, **kw))
        try:
            result = sampler()
        except RewrapError as exc:
            print(f"  re-wrap failed, sample rejected: {exc}", flush=True)
            records.append({
                "sample": directory.name, "map": sample_data.map_id,
                "status": "rejected", "reason": str(exc),
            })
            continue
        except SamplingError as exc:
            restored = False
            print(f"  endpoint restore failed ({exc}); sampling without endpoint restore", flush=True)
            try:
                result = sampler(restore_endpoints=False)
            except RewrapError as inner:
                print(f"  re-wrap failed without endpoint restore, sample rejected: {inner}", flush=True)
                records.append({
                    "sample": directory.name, "map": sample_data.map_id,
                    "status": "rejected", "reason": str(inner),
                })
                continue
            except SamplingError as inner:
                print(f"  sampling failed without endpoint restore, sample rejected: {inner}", flush=True)
                records.append({
                    "sample": directory.name, "map": sample_data.map_id,
                    "status": "rejected", "reason": str(inner),
                })
                continue
        trajectory = result.trajectory[0].detach().cpu().numpy()
        row = {
            "sample": directory.name, "map": sample_data.map_id,
            "status": "ok",
            "endpoint_restore_attempted": restore_attempted,
            "endpoint_restored": restored,
            "endpoint_restore_fallback": not restored,
        }
        if getattr(result, "rewrap_failures", None) is not None:
            row["rewrap_failures"] = int(result.rewrap_failures.sum())
            row["rewrap_recoveries"] = int(result.rewrap_recoveries.sum())
        row.update(metrics(trajectory, sample_data.trajectory, sample_data.occupancy,
                           batch.polys(), sample_data.resolution_m, sample_data.start_goal))
        records.append(row)
        arrays = sample_arrays(sample_data)
        items.append({"occupancy": arrays["occupancy"][0], "trajectory": sample_data.trajectory,
                      "resolution_m": sample_data.resolution_m, "map_id": sample_data.map_id})
        predictions.append(trajectory)
        print(f"{row['sample']}: rmse {row['rmse_m']:.3f} m gauge {row['gauge_max']:.3f} "
              f"collisions {row['colliding_segments']}", flush=True)

    (out / f"{args.split}_metrics.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    if items:
        render(out / f"{args.split}_samples.png", items, predictions)
    ok_records = [r for r in records if r.get("status") == "ok"]
    keys = ["rmse_m", "mean_error_m", "max_error_m", "gauge_max", "gauge_violation_rate",
            "colliding_segments", "start_error_m", "goal_error_m",
            "mean_second_difference_m", "mean_curvature_per_m"]
    summary = (
        {key: float(np.mean([r[key] for r in ok_records])) for key in keys}
        if ok_records else {}
    )
    if ok_records:
        summary["collision_free_rate"] = float(np.mean([r["colliding_segments"] == 0 for r in ok_records]))
        summary["endpoint_restore_success_rate"] = float(
            np.mean([bool(r["endpoint_restored"]) for r in ok_records])
        )
        summary["endpoint_restore_fallback_count"] = int(
            sum(bool(r["endpoint_restore_fallback"]) for r in ok_records)
        )
    summary["n"] = len(records)
    summary["n_ok"] = len(ok_records)
    summary["n_rejected"] = len(records) - len(ok_records)
    summary["gamma"] = float(process.schedule.gamma)
    summary["lambda_max"] = float(process.schedule.lambda_max)
    summary["target_mode"] = str(args.target_mode)
    summary["ddim_steps"] = int(args.ddim_steps)
    (out / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
