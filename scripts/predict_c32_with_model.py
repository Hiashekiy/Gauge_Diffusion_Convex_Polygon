#!/usr/bin/env python
"""Run the trained 0.4 m/128-point model on the rescaled 160 m c32 maps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ellipsenet.data.sdf import signed_distance_m  # noqa: E402

from gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion  # noqa: E402
from gauge_polygon_star.models.normalization import CoordScaler  # noqa: E402
from gauge_trajectory_diffusion.data.batch import TrajectoryBatch  # noqa: E402
from gauge_trajectory_diffusion.utils.coordinate_transform import MapGeometry
from gauge_trajectory_diffusion.data.c32_scale import (  # noqa: E402
    PAD_CELLS,
    TARGET_CELLS,
    TARGET_RESOLUTION_M,
    alm_to_pointwise,
    build_map,
    regions_from_path,
    load_c32,
    normalised_to_metres,
    padded_occupancy,
    target_geometry,
)
from gauge_trajectory_diffusion.diffusion.gauge_schedule import build_schedule  # noqa: E402
from gauge_trajectory_diffusion.diffusion.process import LossConfig, TrajectoryDiffusionProcess  # noqa: E402
from gauge_trajectory_diffusion.diffusion.sample import SamplingError, sample  # noqa: E402
from gauge_trajectory_diffusion.diffusion.scalers import TrajectoryScalers  # noqa: E402
from gauge_trajectory_diffusion.geometry.pointwise_gauge import (  # noqa: E402
    PointwisePolygons,
    gauge_values,
)
from gauge_trajectory_diffusion.models.model import MapConditionedTrajectoryModel  # noqa: E402
from maze_pilot.validate import segment_collisions  # noqa: E402


def colliding_segments(blocked: np.ndarray, points: np.ndarray, geom) -> int:
    """Segments that touch a blocked cell, in the model's y-up map frame."""
    res = float(geom.resolution)
    bad = 0
    for i in range(points.shape[0] - 1):
        p0, p1 = points[i].astype(float), points[i + 1].astype(float)
        steps = max(2, int(np.linalg.norm(p1 - p0) / (0.25 * res)) + 2)
        t = np.linspace(0.0, 1.0, steps)[:, None]
        q = p0 * (1.0 - t) + p1 * t
        rows = np.floor(geom.height - (q[:, 1] - geom.origin_y) / res - 0.5).astype(int)
        cols = np.floor((q[:, 0] - geom.origin_x) / res - 0.5).astype(int)
        ok = (rows >= 0) & (rows < geom.height) & (cols >= 0) & (cols < geom.width)
        if (~ok).any() or bool(blocked[rows[ok], cols[ok]].any()):
            bad += 1
    return bad

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


_ADAPTER = None


def pse_pointwise(blocked, path_m, resolution, margin=0.02, geom=None):
    """PSENet ellipses -> package polytopes -> per-point intersections (training scheme).

    ``ellipsenet`` works in image coordinates: metric ``y`` grows with the row index and
    cell ``(0, 0)`` owns ``[0, res)^2``.  Our map frame is the opposite way round, so the
    occupancy is flipped and the result is shifted back by ``(origin + res / 2)``.
    """
    global _ADAPTER
    from maze_pilot.pse_adapter import PSEAdapter
    from maze_pilot.regions import build_regions
    from gauge_trajectory_diffusion.data.maze_samples import chebyshev_centres

    if _ADAPTER is None:
        _ADAPTER = PSEAdapter(resolution_m=resolution, device="cpu")
    if geom is None:
        geom = MapGeometry(blocked.shape[0], blocked.shape[1], resolution)
    package_map = np.ascontiguousarray(np.asarray(blocked, dtype=bool)[::-1])
    shift = np.array([geom.origin_x + 0.5 * resolution, geom.origin_y + 0.5 * resolution])
    chain = _ADAPTER.infer(package_map, np.asarray(path_m, dtype=float) - shift)
    regions = build_regions(chain, package_map, resolution, region_margin_m=margin)
    a_all, b_all, n = regions.A, regions.b, regions.n_planes
    count = a_all.shape[0]
    jmax = max(2 * int(n.max()), 4)
    out_a = np.zeros((1, count, jmax, 2))
    out_b = np.zeros((1, count, jmax))
    out_m = np.zeros((1, count, jmax), dtype=bool)
    for i in range(count):
        parts = [0] if i == 0 else ([count - 2] if i == count - 1 else [i - 1, i])
        aa = np.concatenate([a_all[k, : n[k]] for k in parts])
        bb = np.concatenate([b_all[k, : n[k]] for k in parts])
        m = min(len(bb), jmax)
        out_a[0, i, :m] = aa[:m]
        out_b[0, i, :m] = bb[:m] + aa[:m] @ shift
        out_m[0, i, :m] = True
    centres = chebyshev_centres(out_a[0], out_b[0], out_m[0].sum(axis=1))
    distances = out_b - np.einsum("npc,nc->np", out_a[0], centres)
    distances = np.maximum(distances, 1e-3) * np.where(out_m, 1.0, 0.0)
    return centres[None], out_a, distances, out_m


def blocked_cells_in_regions(blocked: np.ndarray, polys, geom) -> int:
    """Blocked cell centres that fall inside any region (model frame)."""
    res = float(geom.resolution)
    centres = polys.centers[0].numpy()
    normals = polys.normals[0].numpy()
    distances = polys.distances[0].numpy()
    mask = polys.mask[0].numpy()
    rows, cols = np.nonzero(blocked)
    x = geom.origin_x + (cols + 0.5) * res
    y = geom.origin_y + (geom.height - rows - 0.5) * res
    pts = np.stack([x, y], axis=1)
    count = 0
    for i in range(centres.shape[0]):
        ok = mask[i]
        if ok.sum() < 3:
            continue
        a = normals[i][ok]
        b = distances[i][ok] + a @ centres[i]
        inside = (pts @ a.T <= b + 1e-9).all(axis=1)
        count += int(inside.sum())
    return count


def build(ckpt: Path, device: torch.device):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    import inspect

    accepted = set(inspect.signature(MapConditionedTrajectoryModel.__init__).parameters)
    cfg = {k: v for k, v in state["model_config"].items() if k in accepted}
    model = MapConditionedTrajectoryModel(**cfg).to(device).eval()
    model.load_state_dict(state["model"])
    scalers = state["scalers"]
    diffusion = GaussianDiffusion(
        num_timesteps=int(state["diffusion"]["num_timesteps"]),
        schedule=str(state["diffusion"]["schedule"]),
        abar_min=float(state["diffusion"]["abar_min"]),
    )
    schedule = build_schedule(diffusion, float(scalers["schedule"]["lambda_max"]))
    latent = CoordScaler(np.asarray(scalers["latent"]["mean"], np.float32),
                         np.asarray(scalers["latent"]["std"], np.float32))
    gauge = CoordScaler(np.asarray(scalers["gauge_input"]["mean"], np.float32),
                        np.asarray(scalers["gauge_input"]["std"], np.float32))
    process = TrajectoryDiffusionProcess(diffusion, schedule, latent, gauge, LossConfig())
    return model, process


def build_batch(data, index: int, device: torch.device, resolution: float = 0.4, regions: str = "alm"):
    occ, geom = build_map(data.occupancy[index], resolution)
    occ = occ.astype(np.float32)
    sdf = signed_distance_m(occ > 0.5, resolution).astype(np.float32)
    path = normalised_to_metres(data.path[index])
    curve = normalised_to_metres(data.curve[index])
    start_goal = normalised_to_metres(data.conditions[index])
    if regions == "pse":
        centres, normals, distances, mask = pse_pointwise(occ > 0.5, path, resolution, geom=geom)
    elif regions == "pse_native":
        native = data.occupancy[index] > 0.5
        native_geom = MapGeometry(native.shape[0], native.shape[1], 0.625)
        centres, normals, distances, mask = pse_pointwise(native, path, 0.625, geom=native_geom)
    elif regions == "ray":
        centres, normals, distances, mask = regions_from_path(path, occ, resolution)
    else:
        centres, normals, distances, mask = alm_to_pointwise(
            data.alm_a[index:index + 1], data.alm_b[index:index + 1], data.alm_valid[index:index + 1]
        )
    batch = TrajectoryBatch(
        trajectory_gt=torch.as_tensor(path, dtype=torch.float32)[None],
        polygon_center=torch.as_tensor(centres, dtype=torch.float32),
        polygon_normals=torch.as_tensor(normals, dtype=torch.float32),
        polygon_distances=torch.as_tensor(distances, dtype=torch.float32),
        polygon_mask=torch.as_tensor(mask),
        sample_mask=torch.ones(1, path.shape[0], dtype=torch.bool),
        map_occ=torch.as_tensor(occ)[None, None],
        map_sdf=torch.as_tensor(sdf)[None, None],
        start_goal=torch.as_tensor(start_goal, dtype=torch.float32)[None],
        map_meta=geom,
    )
    polys = PointwisePolygons(
        centers=batch.polygon_center,
        normals=batch.polygon_normals,
        distances=batch.polygon_distances,
        mask=batch.polygon_mask,
    )
    return batch.to(device), polys.to(device), path, curve, start_goal


def cpu_polys(polys):
    return PointwisePolygons(
        centers=polys.centers.detach().cpu(),
        normals=polys.normals.detach().cpu(),
        distances=polys.distances.detach().cpu(),
        mask=polys.mask.detach().cpu(),
    )


def metrics(pred, ref, occ, polys, start_goal, resolution: float = 0.4, geom=None):
    disp = np.linalg.norm(pred - ref, axis=1)
    with torch.no_grad():
        g = gauge_values(torch.as_tensor(pred, dtype=torch.float32)[None], polys).numpy()[0]
    bad = colliding_segments(occ > 0.5, pred, geom) if geom is not None else 0
    return {
        "rmse_m": float(np.sqrt(np.mean(disp ** 2))),
        "mean_error_m": float(disp.mean()),
        "max_error_m": float(disp.max()),
        "gauge_max": float(g.max()),
        "gauge_mean": float(g.mean()),
        "gauge_violation_rate": float(np.mean(g > 1.0 + 1e-4)),
        "colliding_segments": int(bad),
        "start_error_m": float(np.linalg.norm(pred[0] - start_goal[0])),
        "goal_error_m": float(np.linalg.norm(pred[-1] - start_goal[1])),
        "length_m": float(np.linalg.norm(np.diff(pred, axis=0), axis=1).sum()),
        "mean_curvature_m": float(np.linalg.norm(pred[2:] - 2 * pred[1:-1] + pred[:-2], axis=1).mean()),
        "gauge_curve": g.tolist(),
    }


RES = [0.4]


def draw_regions(ax, polys, stride: int = 8, colour: str = "#1f77b4", alpha: float = 0.16,
                 edge_lw: float = 0.8, indices=None):
    from ellipsenet.geometry.polytopes import polygon_from_halfspaces

    centres = polys.centers[0].numpy()
    normals = polys.normals[0].numpy()
    distances = polys.distances[0].numpy()
    mask = polys.mask[0].numpy()
    order = indices if indices is not None else range(0, centres.shape[0], stride)
    for i in order:
        ok = mask[i]
        if ok.sum() < 3:
            continue
        a = normals[i][ok]
        b = distances[i][ok] + a @ centres[i]
        verts = polygon_from_halfspaces(a, b)
        if len(verts) < 3:
            continue
        face = "none" if alpha <= 0 else colour
        ax.add_patch(plt.Polygon(verts, closed=True, facecolor=face, edgecolor=colour,
                                 alpha=1.0 if alpha <= 0 else alpha, lw=edge_lw, zorder=2))


def _union(polys):
    from ellipsenet.geometry.polytopes import polygon_from_halfspaces
    from shapely.geometry import Polygon as SPolygon
    from shapely.ops import unary_union

    centres = polys.centers[0].numpy()
    normals = polys.normals[0].numpy()
    distances = polys.distances[0].numpy()
    mask = polys.mask[0].numpy()
    shapes = []
    for i in range(centres.shape[0]):
        ok = mask[i]
        if ok.sum() < 3:
            continue
        a = normals[i][ok]
        b = distances[i][ok] + a @ centres[i]
        verts = polygon_from_halfspaces(a, b)
        if len(verts) >= 3:
            shapes.append(SPolygon(verts))
    return unary_union(shapes) if shapes else None


def draw_band(ax, polys, colour: str = "#2b7bba", alpha: float = 0.20):
    band = _union(polys)
    if band is None or band.is_empty:
        return
    geoms = [band] if band.geom_type == "Polygon" else list(getattr(band, "geoms", []))
    for g in geoms:
        x, y = g.exterior.xy
        ax.fill(x, y, facecolor=colour, edgecolor="none", alpha=alpha, zorder=2)
        ax.plot(x, y, color=colour, lw=1.0, alpha=0.85, zorder=3)


def render(path: Path, occ, pred, ref, curve, start_goal, gauge, index: int, m: dict,
           polys=None) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.4),
                             gridspec_kw={"width_ratios": [1.15, 1.0, 0.95]})
    ax = axes[0]
    ax.imshow(occ, cmap="Greys", origin="upper", extent=[0, 160, 160, 0], zorder=1)
    if polys is not None:
        draw_band(ax, polys, alpha=0.22)
        draw_regions(ax, polys, stride=1, alpha=0.05, edge_lw=0.45)
    ax.plot(ref[:, 0], ref[:, 1], color="#2ca02c", lw=1.6, ls="--", label="PDG label")
    ax.plot(curve[:, 0], curve[:, 1], color="#1f77b4", lw=1.0, alpha=0.7, label="teacher")
    ax.plot(pred[:, 0], pred[:, 1], color="#d62728", lw=2.0, label="model")
    ax.scatter(*start_goal[0], s=70, marker="o", facecolor="white", edgecolor="black", zorder=5)
    ax.scatter(*start_goal[1], s=70, marker="*", facecolor="orange", edgecolor="black", zorder=5)
    ax.set_xlim(0, 160)
    ax.set_ylim(160, 0)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"c32 test[{index}] scaled to {RES[0]:.2f} m/cell", fontsize=9)

    zoom = axes[1]
    k = int(np.argmax(gauge))
    if polys is not None:
        radii = np.full(polys.centers.shape[1], np.inf)
        for i in range(polys.centers.shape[1]):
            ok = polys.mask[0, i].numpy()
            if ok.sum() >= 3:
                radii[i] = float(np.min(polys.distances[0, i].numpy()[ok]))
        if np.isfinite(radii).any():
            k = int(np.argmin(radii))
    half = 9.0
    cx, cy = pred[k]
    zoom.imshow(occ, cmap="Greys", origin="upper", extent=[0, 160, 160, 0], zorder=1,
                interpolation="nearest")
    if polys is not None:
        near = [i for i in (k - 1, k, k + 1) if 0 <= i < polys.centers.shape[1]]
        for j, i in enumerate(near):
            draw_regions(zoom, polys, alpha=(0.20 if j == 1 else 0.0),
                         colour=("#d62728", "#2ca02c", "#1f77b4")[j % 3],
                         edge_lw=1.4, indices=[i])
    zoom.plot(ref[:, 0], ref[:, 1], color="#2ca02c", lw=1.2, ls="--", label="PDG label")
    zoom.plot(pred[:, 0], pred[:, 1], color="#d62728", lw=1.8, label="model")
    zoom.set_xlim(cx - half, cx + half)
    zoom.set_ylim(cy + half, cy - half)
    zoom.set_aspect("equal")
    zoom.set_title(f"stations {near[0]}-{near[-1]}: consecutive regions overlap", fontsize=9)
    zoom.legend(loc="lower right", fontsize=7)

    ax2 = axes[2]
    ax2.plot(gauge, color="#d62728", label="model gauge")
    ax2.axhline(1.0, color="black", ls=":", lw=1)
    ax2.set_xlabel("station")
    ax2.set_ylabel("gauge")
    ax2.set_title(
        f"RMSE {m['rmse_m']:.2f} m · max {m['max_error_m']:.2f} · collisions {m['colliding_segments']}"
        f" · gauge max {m['gauge_max']:.2f}",
        fontsize=9,
    )
    ax2.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=115)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/160m-k4p-c32q64")
    ap.add_argument("--split", default="test")
    ap.add_argument("--checkpoint", default="outputs/train_128_smooth/best.pt")
    ap.add_argument("--indices", default="41,313,325")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--resolution", type=float, default=0.4)
    ap.add_argument("--regions", default="pse", choices=["alm", "ray", "pse", "pse_native"])
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--out", default="outputs/viz_c32_model")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, process = build(Path(args.checkpoint), device)
    data = load_c32(Path(args.data), args.split)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    indices = [int(v) for v in args.indices.split(",") if v.strip()]

    rows = []
    for index in indices:
        batch, polys, path, curve, start_goal = build_batch(data, index, device, args.resolution, args.regions)
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        with torch.no_grad():
            result = sample(model, process, batch, polys, steps=args.steps,
                            generator=generator, restore_endpoints=False)
        pred = result.trajectory[0].detach().cpu().numpy()

        cpu = cpu_polys(polys)
        with torch.no_grad():
            g = gauge_values(torch.as_tensor(pred, dtype=torch.float32)[None], cpu).numpy()[0]
        occ, geom_used = build_map(data.occupancy[index], args.resolution)
        m = metrics(pred, path, occ, cpu, start_goal, args.resolution, geom=geom_used)
        with torch.no_grad():
            g_ref = gauge_values(torch.as_tensor(path, dtype=torch.float32)[None], cpu).numpy()[0]
        m["region_blocked_cells"] = blocked_cells_in_regions(occ > 0.5, cpu, geom_used)
        m["reference_gauge_max"] = float(g_ref.max())
        m["reference_gauge_mean"] = float(g_ref.mean())
        RES[0] = args.resolution
        render(out / f"sample_{index}.png", occ, pred, path, curve, start_goal, g, index, m,
               polys=cpu if args.regions in ("ray", "pse", "pse_native") else None)
        m.pop("gauge_curve")
        m["index"] = index
        rows.append(m)
        print(f"index {index}: rmse {m['rmse_m']:.2f} m, collisions {m['colliding_segments']}, "
              f"gauge max {m['gauge_max']:.2f}", flush=True)

    (out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # contact sheet
    n = len(indices)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.2))
    if n == 1:
        axes = [axes]
    for ax, index in zip(axes, indices):
        img = plt.imread(out / f"sample_{index}.png")
        ax.imshow(img)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "contact_sheet.png", dpi=110)
    plt.close(fig)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
