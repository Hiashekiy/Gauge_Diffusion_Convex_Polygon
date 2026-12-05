"""Forward-only smoke test for the map-conditioned trajectory denoiser.

Runs no optimiser step and writes no checkpoint: it measures shapes, parameter count and
wall-clock cost of one denoising call at N=128 and N=256, then runs a short DDIM sample
through the same network so the whole q-space chain is exercised at full width.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion

from gauge_trajectory_diffusion.data.synthetic import make_synthetic_batch
from gauge_trajectory_diffusion.diffusion.gauge_schedule import (
    build_schedule,
    calibrate_lambda_max,
)
from gauge_trajectory_diffusion.diffusion.process import TrajectoryDiffusionProcess
from gauge_trajectory_diffusion.diffusion.sample import sample
from gauge_trajectory_diffusion.diffusion.scalers import fit_gauge_input_scaler, fit_latent_scaler
from gauge_trajectory_diffusion.geometry.pointwise_gauge import inverse
from gauge_trajectory_diffusion.models import MapConditionedTrajectoryModel
from gauge_trajectory_diffusion.utils import MapGeometry


def build(num_points: int, seed: int = 0):
    geom = MapGeometry(width=256, height=256, resolution=0.05)
    batch = make_synthetic_batch(
        num_samples=2,
        num_points=num_points,
        height=geom.height,
        width=geom.width,
        resolution=geom.resolution,
        seed=seed,
    )
    diffusion = GaussianDiffusion(num_timesteps=1000, schedule="cosine", abar_min=1e-3)
    polys = batch.polys()
    z0 = inverse(batch.trajectory_gt, polys, lam=1.0)
    latent = fit_latent_scaler(z0)
    q0 = latent.torch_norm(z0)
    lambda_max, diagnostics = calibrate_lambda_max(diffusion, q0, latent, polys)
    schedule = build_schedule(diffusion, lambda_max, diagnostics=diagnostics)
    gauge_input, scaler_diagnostics = fit_gauge_input_scaler(
        diffusion, schedule, latent, z0, polys, timesteps=8, max_samples=2048
    )
    process = TrajectoryDiffusionProcess(
        diffusion=diffusion,
        schedule=schedule,
        latent_scaler=latent,
        gauge_input_scaler=gauge_input,
    )
    return geom, batch, process, lambda_max


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()

    model = MapConditionedTrajectoryModel(hidden=256, layers=8, heads=8, map_base=32).eval()
    report: dict = {"params": model.num_parameters(), "points": {}}

    for num_points in (128, 256):
        geom, batch, process, lambda_max = build(num_points)
        torch.manual_seed(0)
        t = torch.randint(0, 1000, (2,))
        q_t = torch.randn(2, num_points, 2)

        start = time.perf_counter()
        with torch.no_grad():
            u_t, x_t, lam, progress = process.denoise_input(q_t, t, batch.polys())
            eps = model(
                u_t, x_t, t, progress, batch.map_occ, batch.map_sdf,
                batch.start_goal, batch.map_meta,
            )
        elapsed_ms = (time.perf_counter() - start) * 1e3

        result = sample(model, process, batch, batch.polys(), steps=args.steps)
        report["points"][num_points] = {
            "u_t": list(u_t.shape),
            "x_t": list(x_t.shape),
            "eps": list(eps.shape),
            "map_tokens": 1344 if geom.width == 256 else None,
            "lambda_max": lambda_max,
            "lambda_range": [float(lam.min()), float(lam.max())],
            "forward_ms": round(elapsed_ms, 2),
            "finite": bool(torch.isfinite(eps).all()),
            "sample": list(result.trajectory.shape),
            "sample_steps": args.steps,
            "sample_finite": bool(torch.isfinite(result.trajectory).all()),
        }

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
