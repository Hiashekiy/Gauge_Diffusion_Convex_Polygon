"""Plot the first denoising step before and after the gauge map.

For each sample the figure shows three panels, all in map coordinates:

1. the latent clean estimate ``z0`` (what the network's prediction means as numbers),
2. ``F_{P, lambda_t}(z0)`` -- the frame of the step being taken (time-varying output),
3. ``F_{P, 1}(z0)`` -- the static frame used by the final decode.

Panels 2 and 3 are the "after gauge" views; panel 1 is "before gauge".  The line in
panel 1 only follows the point order, it is not a path.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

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
    TrajectoryDiffusionProcess,
)
from gauge_trajectory_diffusion.diffusion.scalers import TrajectoryScalers  # noqa: E402
from gauge_trajectory_diffusion.geometry.pointwise_gauge import (  # noqa: E402
    forward,
    gauge_values,
    inverse,
)
from gauge_trajectory_diffusion.models.model import MapConditionedTrajectoryModel  # noqa: E402
from gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion  # noqa: E402
from gauge_polygon_star.models.normalization import CoordScaler  # noqa: E402


def build(ckpt_path: str, device: str = "cpu", target_mode: str | None = None):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    diff_cfg = state["diffusion"]
    diffusion = GaussianDiffusion(
        num_timesteps=int(diff_cfg["num_timesteps"]),
        schedule=str(diff_cfg["schedule"]),
        abar_min=float(diff_cfg["abar_min"]),
    )
    scalers = TrajectoryScalers(
        latent=CoordScaler.from_dict(state["scalers"]["latent"]),
        gauge_input=CoordScaler.from_dict(state["scalers"]["gauge_input"]),
    )
    schedule = build_schedule(
        diffusion,
        float(state["scalers"]["schedule"]["lambda_max"]),
        gamma=float(state["scalers"]["schedule"].get("gamma", 1.0)),
    )
    kwargs = {
        k: v
        for k, v in state["model_config"].items()
        if k in inspect.signature(MapConditionedTrajectoryModel.__init__).parameters
    }
    model = MapConditionedTrajectoryModel(**kwargs)
    model.load_state_dict(state["model"])
    model.eval().to(device)
    process = TrajectoryDiffusionProcess(
        diffusion=diffusion,
        schedule=schedule,
        latent_scaler=scalers.latent,
        gauge_input_scaler=scalers.gauge_input,
        losses=LossConfig(
            target_mode=str(
                target_mode or state.get("target_mode", "static")
            )
        ),
    )
    return model, process


def render(sample, model, process, index, out_path: Path, seed: int = 20261206, t_step: int | None = None):
    batch = collate_maze_samples([sample_arrays(sample)])
    device = next(model.parameters()).device
    batch = batch.to(device)
    polys = batch.polys()

    t_value = process.diffusion.num_timesteps - 1 if t_step is None else int(t_step)
    t = torch.full((1,), t_value, dtype=torch.long, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed + index)
    # DDPM starts from q0 = Norm(Z0).  In time-varying mode the clean target is
    # Z0^(t) = F^{-1}(X_GT, lambda_t), not the static inverse, and it must be
    # standardised before q_sample; the old code fed the raw static latent.
    lam, _ = process.lambda_and_progress(t)
    if process.losses.target_mode == "time_varying":
        z0_true = inverse(batch.trajectory_gt, polys, lam=lam)
    else:
        z0_true = process.encode_target(batch)
    q0_true = process.standardise(z0_true)
    eps = torch.randn(1, batch.num_points, 2, generator=g)
    q = process.diffusion.q_sample(q0_true, t, eps.to(device))
    u_t, x_t, lam, progress = process.denoise_input(q, t, polys)
    with torch.no_grad():
        eps_hat = model(
            u_t, x_t, t, progress,
            batch.map_occ.to(device), batch.map_sdf.to(device),
            batch.start_goal.to(device), batch.map_meta, batch.sample_mask.to(device),
        )
    a_t = process.diffusion.alphas_cumprod[t].view(1, 1, 1).to(device)
    q0 = (q - (1.0 - a_t).sqrt() * eps_hat) / a_t.sqrt()
    z0 = process.unstandardise(q0)
    x_lam = forward(z0, polys, lam)
    x_static = forward(z0, polys, lam=1.0)

    z = z0[0].detach().cpu().numpy()
    xl = x_lam[0].detach().cpu().numpy()
    xs = x_static[0].detach().cpu().numpy()
    gt = batch.trajectory_gt[0].detach().cpu().numpy()
    occ = batch.map_occ[0, 0].detach().cpu().numpy()
    geom = batch.map_meta
    extent = [geom.origin_x, geom.origin_x + geom.width * geom.resolution,
              geom.origin_y, geom.origin_y + geom.height * geom.resolution]

    lam_value = float(lam[0])
    gauge_lam = float(gauge_values(x_lam, polys)[0].max())
    gauge_static = float(gauge_values(x_static, polys)[0].max())

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    titles = [
        f"latent ẑ0 (before gauge)\n|z0| max {np.abs(z).max():.0f} m, view zoomed to the latent",
        f"after gauge at this step\nλ_t = {lam_value:.0f}, max g = {gauge_lam:.2f}",
        f"after static gauge (λ = 1)\nmax g = {gauge_static:.2f}",
    ]
    for ax, title in zip(axes, titles):
        ax.imshow(np.where(occ > 0.5, 0.0, 1.0), cmap="gray", origin="upper",
                  extent=extent, zorder=1, interpolation="nearest")
        ax.plot(gt[:, 0], gt[:, 1], color="#2ca02c", lw=1.4, ls="--", zorder=4, label="label")
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)

    axes[0].plot(z[:, 0], z[:, 1], color="#d62728", lw=0.8, alpha=0.7, zorder=3)
    pad_x = 0.05 * max(1.0, float(z[:, 0].max() - z[:, 0].min()))
    pad_y = 0.05 * max(1.0, float(z[:, 1].max() - z[:, 1].min()))
    axes[0].set_xlim(float(z[:, 0].min()) - pad_x, float(z[:, 0].max()) + pad_x)
    axes[0].set_ylim(float(z[:, 1].min()) - pad_y, float(z[:, 1].max()) + pad_y)
    axes[0].scatter(z[:, 0], z[:, 1], s=6, color="#d62728", zorder=3, label="ẑ0")

    axes[1].plot(xl[:, 0], xl[:, 1], color="#d62728", lw=1.6, zorder=3, label="F_{P,λ}(ẑ0)")
    # Keep the map extent union the points: at high lambda the map is almost the identity
    # and clipping to the corridor would fake a path that is not there.
    pad_x = 0.05 * max(1.0, float(np.ptp(xl[:, 0])))
    pad_y = 0.05 * max(1.0, float(np.ptp(xl[:, 1])))
    axes[1].set_xlim(min(extent[0], float(xl[:, 0].min())) - pad_x,
                     max(extent[1], float(xl[:, 0].max())) + pad_x)
    axes[1].set_ylim(min(extent[2], float(xl[:, 1].min())) - pad_y,
                     max(extent[3], float(xl[:, 1].max())) + pad_y)
    axes[1].scatter(xl[:, 0], xl[:, 1], s=6, color="#d62728", zorder=3)

    axes[2].plot(xs[:, 0], xs[:, 1], color="#d62728", lw=1.6, zorder=3, label="F_{P,1}(ẑ0)")
    axes[2].scatter(xs[:, 0], xs[:, 1], s=6, color="#d62728", zorder=3)

    for ax in axes:
        ax.legend(loc="lower right", fontsize=7)

    fig.suptitle(
        f"{sample.sample_id}   step t={t_value}   "
        f"mean |ẑ0 − F_1(ẑ0)| {np.linalg.norm(z - xs, axis=1).mean():.1f} m   "
        f"mean |F_λ(ẑ0) − F_1(ẑ0)| {np.linalg.norm(xl - xs, axis=1).mean():.2f} m   "
        f"mean |F_λ(ẑ0) − ẑ0| {np.linalg.norm(xl - z, axis=1).mean():.2f} m",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return {
        "sample": sample.sample_id,
        "lambda": lam_value,
        "gauge_varying": gauge_lam,
        "gauge_static": gauge_static,
        "latent_to_static_m": float(np.linalg.norm(z - xs, axis=1).mean()),
        "varying_to_static_m": float(np.linalg.norm(xl - xs, axis=1).mean()),
        "varying_to_latent_m": float(np.linalg.norm(xl - z, axis=1).mean()),
        "latent_abs_max": float(np.abs(z).max()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="outputs/maze_dataset_full")
    parser.add_argument("--checkpoint", default="outputs/train_128_tv_g65/best.pt")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--sizes", default="128")
    parser.add_argument("--out", default="outputs/first_step_gauge")
    parser.add_argument("--t", type=int, default=None, help="denoising step to inspect")
    parser.add_argument("--indices", default="", help="comma separated positions inside the split")
    parser.add_argument("--target-mode", default=None, choices=("static", "time_varying"))
    args = parser.parse_args(argv)

    dirs = scan_samples(args.data)
    if args.sizes:
        keep = {int(s) for s in args.sizes.split(",")}
        dirs = [d for d in dirs if load_sample(d).occupancy.shape[0] in keep]
    split = map_level_split([d.name for d in dirs], seed=20261206)
    if args.split != "train":
        dirs = [d for d in dirs if d.name.split("__")[0] in split[args.split]]
    if args.indices:
        picks = [int(v) for v in args.indices.split(",")]
        dirs = [dirs[i] for i in picks if 0 <= i < len(dirs)]
    else:
        dirs = dirs[: args.n]

    model, process = build(args.checkpoint, target_mode=args.target_mode)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, d in enumerate(dirs):
        step = args.t if args.t is not None else process.diffusion.num_timesteps - 1
        rows.append(render(load_sample(d), model, process, i,
                           out / f"{d.name}__t{step}.png", t_step=args.t))
        print(rows[-1], flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
