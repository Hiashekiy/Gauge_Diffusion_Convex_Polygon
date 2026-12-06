#!/usr/bin/env python
"""Visualise a few samples of the ``160m-k4p-c32q64`` label set.

For each requested index the figure shows the occupancy grid, the teacher
prediction (``curve_gt``), the searched PDG path (``pdg_path_points``, the label),
the four candidate branch samples, the 32 control points, the start/goal pair and,
optionally, the predicted ellipses.

    PYTHONPATH=src python scripts/visualize_c32_labels.py --split test --indices 0,7,23,41
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, Polygon  # noqa: E402

SCENE_M = 80.0  # scene spans [-1, 1] at 80 m half-width
ROBOT_CELLS = 1.76  # 0.8 m robot + 0.3 m margin on a 0.625 m cell


def load(split_dir: Path) -> dict:
    keys = ["occupancy", "curve_gt", "pdg_path_points", "control_gt", "conditions",
            "candidate_xy", "candidate_mask", "ellipse_shape4_gt", "shape_valid",
            "alm_cell_a", "alm_cell_b", "alm_cell_valid", "sample_id", "episode_id"]
    out = {}
    for key in keys:
        path = split_dir / f"{key}.npy"
        if path.exists():
            out[key] = np.load(path, allow_pickle=True)
    return out


def ellipse_params(row: np.ndarray) -> tuple[float, float, float]:
    # labels store log semi-axes already in normalised scene units ([-1, 1] = +-80 m)
    a = float(np.exp(row[0]))
    b = float(np.exp(row[1]))
    theta = 0.5 * float(np.arctan2(row[3], row[2]))
    return a, b, theta


def halfspace_vertices(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vertices of {x : A x <= b} by intersecting every pair of boundary lines."""
    pts = []
    for i in range(len(A)):
        for j in range(i + 1, len(A)):
            M = np.stack([A[i], A[j]])
            if abs(np.linalg.det(M)) < 1e-9:
                continue
            x = np.linalg.solve(M, np.array([b[i], b[j]]))
            if np.all(A @ x <= b + 1e-9):
                pts.append(x)
    if len(pts) < 3:
        return np.zeros((0, 2))
    pts = np.asarray(pts)
    centre = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    return pts[np.argsort(ang)]


def render(data: dict, index: int, out: Path, ellipses: int = 0, alm: int = 0) -> dict:
    occ = data["occupancy"][index]
    curve = data["curve_gt"][index]
    pdg = data["pdg_path_points"][index]
    controls = data["control_gt"][index]
    start, goal = data["conditions"][index]
    cand = data["candidate_xy"][index]
    cand_mask = data["candidate_mask"][index]

    fig, (ax, axz) = plt.subplots(1, 2, figsize=(19.0, 9.2))
    for a in (ax, axz):
        a.imshow(occ, cmap="Greys", vmin=-0.25, vmax=1.0, extent=(-1, 1, 1, -1),
                 interpolation="nearest")

    for k in range(cand.shape[0]):
        if not cand_mask[k]:
            continue
        for a in (ax, axz):
            a.plot(cand[k, :, 0], cand[k, :, 1], color="tab:green", lw=0.8, alpha=0.35, zorder=3)
    for a in (ax, axz):
        a.plot(curve[:, 0], curve[:, 1], color="#1f77b4", lw=2.0, label="teacher curve_gt", zorder=5)
        a.plot(pdg[:, 0], pdg[:, 1], color="#2ca02c", lw=2.2, label="PDG path (label)", zorder=6)
        a.scatter(controls[:, 0], controls[:, 1], s=18, color="darkorange", zorder=7,
                  label=f"control points (C={len(controls)})")

    if ellipses:
        ev = data.get("shape_valid")
        es = data.get("ellipse_shape4_gt")
        if ev is not None and es is not None:
            for i in range(0, len(es[index]), max(1, len(es[index]) // ellipses)):
                if not ev[index][i]:
                    continue
                a, b, th = ellipse_params(es[index][i])
                c = es[index][i]
                centre = pdg[i] if i < len(pdg) else curve[min(i, len(curve) - 1)]
                for a_ in (ax, axz):
                    a_.add_patch(Ellipse(centre, 2 * a, 2 * b, angle=np.degrees(th), fill=False,
                                         edgecolor="tab:purple", lw=0.8, alpha=0.40, zorder=4))

    if alm:
        va = data.get("alm_cell_valid")
        A_all, b_all = data.get("alm_cell_a"), data.get("alm_cell_b")
        if va is not None and A_all is not None:
            for i in range(0, len(A_all[index]), max(1, len(A_all[index]) // alm)):
                if not va[index][i]:
                    continue
                A = A_all[index][i].astype(float)
                b = b_all[index][i].astype(float)
                ok = np.isfinite(b)
                v = halfspace_vertices(A[ok], b[ok])
                if len(v) < 3:
                    continue
                ax.add_patch(Polygon(v, closed=True, facecolor="tab:orange", edgecolor="tab:orange",
                                     alpha=0.10, lw=0.8, zorder=3))

    for a in (ax, axz):
        a.scatter(*start, marker="o", s=110, facecolor="white", edgecolor="black", lw=1.5, zorder=9,
                  label="start")
        a.scatter(*goal, marker="X", s=130, color="black", zorder=9, label="goal")
        a.set_xticks([])
        a.set_yticks([])
    ax.set_xlim(-1, 1)
    ax.set_ylim(1, -1)
    H, W = occ.shape
    from scipy.ndimage import binary_dilation, generate_binary_structure, iterate_structure

    disk = iterate_structure(generate_binary_structure(2, 2), int(np.ceil(ROBOT_CELLS)))
    safe_blocked = binary_dilation(occ > 0, structure=disk)
    col = np.clip(((curve[:, 0] + 1) * W / 2).astype(int), 0, W - 1)
    row = np.clip(((curve[:, 1] + 1) * H / 2).astype(int), 0, H - 1)
    blocked = safe_blocked[row, col]
    for a in (ax, axz):
        a.scatter(curve[blocked, 0], curve[blocked, 1], marker="x", s=26, color="tab:red",
                  lw=1.4, zorder=8, label="teacher in inflated-blocked cell")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=8,
              framealpha=0.9, borderaxespad=0.0)

    dev = np.linalg.norm(pdg - curve, axis=1)
    hot = int(np.argmax(dev))
    span = 0.16
    axz.set_xlim(pdg[hot, 0] - span, pdg[hot, 0] + span)
    axz.set_ylim(pdg[hot, 1] + span, pdg[hot, 1] - span)
    axz.scatter(pdg[hot, 0], pdg[hot, 1], s=150, facecolor="none", edgecolor="tab:red", lw=1.4, zorder=10)
    axz.set_title(f"zoom at the largest gap (station {hot}, |PDG-curve| = {dev[hot] * SCENE_M:.2f} m)",
                  fontsize=9)

    length = float(np.linalg.norm(np.diff(pdg, axis=0), axis=1).sum() * SCENE_M)
    dev = float(np.linalg.norm(pdg - curve, axis=1).mean() * SCENE_M)
    fig.suptitle(f"sample {int(data['sample_id'][index])}  episode {int(data['episode_id'][index])}  "
                 f"| PDG path {length:.1f} m, mean |PDG-curve| {dev:.2f} m, "
                 f"candidates {int(cand_mask.sum())}/{len(cand_mask)}, "
                 f"teacher blocked points {int(blocked.sum())}/{len(curve)}", fontsize=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=115, bbox_inches="tight")
    plt.close(fig)
    return {"index": int(index), "sample_id": int(data["sample_id"][index]),
            "episode_id": int(data["episode_id"][index]),
            "pdg_length_m": length, "mean_dev_m": dev}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data" / "160m-k4p-c32q64"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--indices", default="0,7,23,41")
    parser.add_argument("--ellipses", type=int, default=0, help="number of ellipses to draw")
    parser.add_argument("--alm", type=int, default=0, help="number of ALM regions to draw")
    parser.add_argument("--out", default=str(ROOT / "outputs" / "viz_c32"))
    args = parser.parse_args(argv)

    split_dir = Path(args.data) / args.split
    data = load(split_dir)
    out = Path(args.out)
    indices = [int(x) for x in args.indices.replace(",", " ").split()]
    images = []
    for index in indices:
        path = out / f"sample_{int(data['sample_id'][index]):05d}_{args.split}{index}.png"
        stats = render(data, index, path, ellipses=args.ellipses, alm=args.alm)
        images.append(path)
        print(stats, flush=True)

    first = plt.imread(images[0])
    aspect = first.shape[0] / first.shape[1]
    fig, axes = plt.subplots(2, 2, figsize=(16, 16 * aspect))
    for ax, path in zip(axes.ravel(), images):
        ax.imshow(plt.imread(path))
        ax.axis("off")
    fig.tight_layout(pad=0.15)
    fig.savefig(out / "contact_sheet.png", dpi=110, bbox_inches="tight")
    print(f"wrote {len(images)} figures to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
