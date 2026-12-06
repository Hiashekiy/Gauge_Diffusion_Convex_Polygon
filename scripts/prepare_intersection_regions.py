#!/usr/bin/env python
"""Build the per-point convex regions as intersections of neighbouring station regions.

The design is: point ``i`` is constrained to ``P_i``; the segment between points ``i`` and
``i + 1`` is then guaranteed to stay inside the station region ``R_i`` because both
endpoints lie in ``R_i`` (``P_i = R_{i-1} ∩ R_i`` for interior points, ``P_1 = R_1`` and
``P_N = R_{N-1}``).  Training data already satisfies this: the corridor QP pinned both
endpoints of every segment to the same region.

Writes ``intersection.npz`` next to ``polytopes.npz`` with ``region_A``, ``region_b``,
``region_n_planes`` and ``region_center``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gauge_trajectory_diffusion.data.maze_samples import chebyshev_centres  # noqa: E402


def build(sample_dir: Path) -> dict:
    z = np.load(sample_dir / "polytopes.npz")
    A = z["region_A"].astype(np.float64)
    b = z["region_b"].astype(np.float64)
    n = z["region_n_planes"].astype(np.int64)
    N, P, _ = A.shape

    max_planes = int(n.max()) * 2
    out_A = np.zeros((N, max_planes, 2), np.float64)
    out_b = np.zeros((N, max_planes), np.float64)
    out_n = np.zeros(N, np.int64)
    for i in range(N):
        if i == 0:
            parts = [0]
        elif i == N - 1:
            parts = [N - 2]
        else:
            parts = [i - 1, i]
        a_parts, b_parts = [], []
        for k in parts:
            a_parts.append(A[k, : n[k]])
            b_parts.append(b[k, : n[k]])
        Ai = np.concatenate(a_parts, axis=0)
        bi = np.concatenate(b_parts, axis=0)
        out_A[i, : len(bi)] = Ai
        out_b[i, : len(bi)] = bi
        out_n[i] = len(bi)

    mask = np.arange(max_planes)[None, :] < out_n[:, None]
    centres = chebyshev_centres(out_A, out_b, out_n)
    traj = np.load(sample_dir / "sample.npz")["trajectory_xy"]
    slack = np.einsum("njc,nc->nj", np.where(mask[..., None], out_A, 0.0), traj) - out_b
    worst = float(np.max(np.where(mask, slack, -np.inf)))
    return {
        "region_A": out_A.astype(np.float32),
        "region_b": out_b.astype(np.float32),
        "region_n_planes": out_n,
        "region_center": centres.astype(np.float32),
        "gt_max_violation": np.float32(worst),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "outputs" / "maze_dataset_full"))
    parser.add_argument("--sizes", default="128")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    want = {int(x) for x in args.sizes.replace(",", " ").split()}
    dirs = []
    for metric in Path(args.data).glob("maps/*/samples/*/metadata.json"):
        name = metric.parent.name
        try:
            verts = int(name.split("__")[0].split("_")[1])
        except Exception:
            continue
        res = 128 if verts <= 100 else 256 if verts <= 500 else 512
        if res in want and (metric.parent / "polytopes.npz").exists():
            dirs.append(metric.parent)
    dirs.sort()
    if args.limit:
        dirs = dirs[: args.limit]
    print(f"preparing intersections for {len(dirs)} samples", flush=True)

    bad = 0
    worst_all = -np.inf
    for k, d in enumerate(dirs):
        if (d / "intersection.npz").exists():
            continue
        try:
            arrays = build(d)
        except Exception as exc:  # noqa: BLE001
            bad += 1
            print(f"  {d.name}: failed ({exc})", flush=True)
            continue
        worst_all = max(worst_all, float(arrays["gt_max_violation"]))
        np.savez_compressed(d / "intersection.npz", **arrays)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(dirs)}", flush=True)
    print(f"done, failures {bad}, worst GT violation {worst_all:.3e} m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
