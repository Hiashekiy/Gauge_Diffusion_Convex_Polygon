#!/usr/bin/env python
"""Visualise generated trajectories together with their pointwise constraints.

    PYTHONPATH=src python scripts/visualize_maze_samples.py \
        --checkpoint outputs/train_128_smooth/best.pt --split test --n 4

Each panel shows the occupancy grid, every k-th convex region ``P_i`` used as a
constraint, the ground-truth trajectory and the generated one.  The right panel
plots the gauge value of both trajectories against the index, with the safety
threshold ``g = 1`` marked.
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
from gauge_trajectory_diffusion.diffusion.sample import SamplingError, sample  # noqa: E402
from gauge_trajectory_diffusion.geometry.pointwise_gauge import gauge_values  # noqa: E402
from gauge_trajectory_diffusion.models.model import MapConditionedTrajectoryModel  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon as MplPolygon  # noqa: E402

from evaluate_maze_trajectory import _resolution_of, build_process  # noqa: E402


def load_model(path: Path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    import inspect

    ctor = inspect.signature(MapConditionedTrajectoryModel.__init__).parameters
    model = MapConditionedTrajectoryModel(**{k: v for k, v in state["model_config"].items() if k in ctor})
    model.load_state_dict(state["model"])
    model.eval()
    return state, model, build_process(state)


def region_vertices(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        from ellipsenet.geometry.polytopes import polygon_from_halfspaces
    except Exception:  # pragma: no cover - package layout changed
        return np.zeros((0, 2))
    return np.asarray(polygon_from_halfspaces(A, b), dtype=float)


def to_pixel(points: np.ndarray, resolution: float) -> np.ndarray:
    """Metres -> matplotlib coordinates of the occupancy image (row 0 on top)."""
    points = np.asarray(points, dtype=float)
    return np.stack([points[..., 0] / resolution - 0.5, points[..., 1] / resolution - 0.5], axis=-1)


def render(sample_data, trajectory, polys, out_path: Path, stride: int = 8) -> dict:
    resolution = sample_data.resolution_m
    occ = sample_data.occupancy
    h, w = occ.shape
    gt = sample_data.trajectory

    z = np.load(sample_data.directory / "intersection.npz")
    A, b = np.asarray(z["region_A"], float), np.asarray(z["region_b"], float)
    n_planes = np.asarray(z["region_n_planes"], int)
    zs = np.load(sample_data.directory / "polytopes.npz")
    sA, sb = np.asarray(zs["region_A"], float), np.asarray(zs["region_b"], float)
    sn = np.asarray(zs["region_n_planes"], int)

    with torch.no_grad():
        g_gt = gauge_values(torch.as_tensor(gt, dtype=torch.float32)[None], polys).numpy()[0]
        g_pred = gauge_values(torch.as_tensor(trajectory, dtype=torch.float32)[None], polys).numpy()[0]

    vertices = [region_vertices(A[i, :int(n_planes[i])], b[i, :int(n_planes[i])]) for i in range(len(A))]
    station_vertices = [region_vertices(sA[i, :int(sn[i])], sb[i, :int(sn[i])]) for i in range(len(sA))]
    gt_px, pred_px = to_pixel(gt, resolution), to_pixel(trajectory, resolution)

    fig = plt.figure(figsize=(17.5, 6.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.18)

    # -- full map -------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(occ, cmap="Greys", vmin=-0.25, vmax=1.0, extent=(-0.5, w - 0.5, h - 0.5, -0.5),
              interpolation="nearest")
    drawn = list(range(0, len(sA), 4))
    for i in drawn:
        if len(station_vertices[i]) < 3:
            continue
        ax.add_patch(MplPolygon(to_pixel(station_vertices[i], resolution), closed=True,
                                facecolor="#2f6fb0", edgecolor="#2f6fb0", alpha=0.10, lw=0.6, zorder=3))
    ax.plot(gt_px[:, 0], gt_px[:, 1], color="#1f77b4", lw=2.4, label="ground truth", zorder=5)
    ax.plot(pred_px[:, 0], pred_px[:, 1], color="#d62728", lw=2.4, label="generated", zorder=6)
    ax.scatter(*pred_px[0], marker="o", s=80, color="#d62728", edgecolor="white", zorder=7)
    ax.scatter(*pred_px[-1], marker="X", s=100, color="#d62728", edgecolor="white", zorder=7)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{sample_data.sample_id}\nstation regions $R_i$ light blue, every 4th of {len(sA)}",
                 fontsize=9)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    # -- zoom on the tightest point -------------------------------------
    axz = fig.add_subplot(gs[0, 1])
    centre = int(np.argmax(g_pred))
    lo, hi = max(0, centre - 12), min(len(A), centre + 13)
    axz.imshow(occ, cmap="Greys", vmin=-0.25, vmax=1.0, extent=(-0.5, w - 0.5, h - 0.5, -0.5),
               interpolation="nearest")
    for i in range(lo, hi):
        if len(vertices[i]) < 3:
            continue
        colour = "tab:cyan" if i != centre else "tab:red"
        axz.add_patch(MplPolygon(to_pixel(vertices[i], resolution), closed=True,
                                 facecolor=colour, edgecolor=colour,
                                 alpha=0.22 if i != centre else 0.30, lw=1.1, zorder=3))
    axz.plot(gt_px[lo:hi, 0], gt_px[lo:hi, 1], color="#1f77b4", lw=2.2, zorder=5)
    axz.plot(pred_px[lo:hi, 0], pred_px[lo:hi, 1], color="#d62728", lw=2.2, zorder=6)
    axz.plot(pred_px[lo:hi, 0], pred_px[lo:hi, 1], "o", ms=3.5, color="#d62728", zorder=6)
    cx, cy = pred_px[centre]
    axz.scatter(cx, cy, s=140, facecolor="none", edgecolor="tab:red", lw=1.6, zorder=8)
    pad = 14.0
    axz.set_xlim(cx - pad, cx + pad)
    axz.set_ylim(cy + pad, cy - pad)
    axz.set_xticks([])
    axz.set_yticks([])
    axz.set_title(f"stations {lo}-{hi - 1}; red region = P_{centre} of the tightest point\n"
                  f"generated $g$={g_pred[centre]:.3f}, truth $g$={g_gt[centre]:.3f}", fontsize=8.5)

    # -- gauge curves ----------------------------------------------------
    ax_g = fig.add_subplot(gs[0, 2])
    steps = np.arange(len(g_gt))
    ax_g.plot(steps, g_gt, color="#1f77b4", lw=1.8, label="ground truth")
    ax_g.plot(steps, g_pred, color="#d62728", lw=1.8, label="generated")
    ax_g.axhline(1.0, color="black", ls="--", lw=1.0)
    ax_g.axhspan(1.0, max(1.12, float(g_pred.max()) * 1.05), color="#d62728", alpha=0.08)
    ax_g.axvline(centre, color="tab:red", lw=0.8, alpha=0.5)
    ax_g.set_xlabel("station index")
    ax_g.set_ylabel(r"gauge  $g_{P_i}(x_i)$")
    ax_g.set_ylim(0, max(1.12, float(g_pred.max()) * 1.05))
    ax_g.grid(alpha=0.25)
    ax_g.legend(loc="upper left", fontsize=8)
    ax_g.set_title(f"max gauge: truth {g_gt.max():.3f} / generated {g_pred.max():.3f}", fontsize=9)

    fig.suptitle(f"map {sample_data.map_id}   resolution {resolution:g} m/cell   "
                 f"gauge > 1 leaves the corridor", fontsize=10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=115, bbox_inches="tight")
    plt.close(fig)
    return {"sample": sample_data.sample_id, "max_gauge_gt": float(g_gt.max()),
            "max_gauge_pred": float(g_pred.max()), "n_regions": int(len(A)),
            "rmse_m": float(np.sqrt(np.mean(np.sum((trajectory - gt) ** 2, axis=1))))}


def contact_sheet(images, out_path: Path) -> None:
    n = len(images)
    cols = 2
    rows = (n + cols - 1) // cols
    first = plt.imread(images[0])
    aspect = first.shape[0] / first.shape[1]
    width = 13.0
    cell_w = width / cols
    fig, axes = plt.subplots(rows, cols, figsize=(width, cell_w * aspect * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, path in zip(axes, images):
        ax.imshow(plt.imread(path))
    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "outputs" / "maze_dataset_full"))
    parser.add_argument("--checkpoint", default=str(ROOT / "outputs" / "train_128_smooth" / "best.pt"))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--sizes", default="128")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "viz_samples"))
    args = parser.parse_args(argv)

    state, model, process = load_model(Path(args.checkpoint))
    dirs = scan_samples(Path(args.data))
    if args.sizes:
        want = {int(x) for x in args.sizes.replace(",", " ").split()}
        dirs = [d for d in dirs if _resolution_of(d.name) in want]
    splits = map_level_split([d.name for d in dirs], seed=int(state.get("seed", 20261206)))
    chosen = set(splits[args.split])
    pool = [d for d in dirs if d.name.split("__")[0] in chosen]
    rng = np.random.default_rng(args.seed)
    pool = [pool[i] for i in rng.permutation(len(pool))[: args.n]]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records, files = [], []
    for directory in pool:
        sample_data = load_sample(directory)
        batch = collate_maze_samples([sample_arrays(sample_data)])
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        try:
            result = sample(model, process, batch, batch.polys(), steps=args.ddim_steps,
                            eta=0.0, generator=generator)
        except SamplingError:
            result = sample(model, process, batch, batch.polys(), steps=args.ddim_steps,
                            eta=0.0, generator=generator, restore_endpoints=False)
        trajectory = result.trajectory[0].detach().cpu().numpy()
        path = out / f"{sample_data.sample_id}.png"
        records.append(render(sample_data, trajectory, batch.polys(), path, stride=args.stride))
        files.append(path)
        print(f"{sample_data.sample_id}: rmse {records[-1]['rmse_m']:.3f} m, "
              f"max gauge {records[-1]['max_gauge_pred']:.3f}", flush=True)

    contact_sheet(files, out / "contact_sheet.png")
    (out / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"wrote {len(records)} figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
