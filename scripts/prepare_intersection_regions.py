#!/usr/bin/env python
"""Build the per-point convex regions as intersections of neighbouring station regions.

The design is: point ``i`` is constrained to ``P_i``; the segment between points ``i`` and
``i + 1`` is then guaranteed to stay inside the station region ``R_i`` because both
endpoints lie in ``R_i``.  Training data already satisfies this: the corridor QP pinned
both endpoints of every segment to the same region, so ``P_0 = R_0``,
``P_i = R_{i-1} ∩ R_i`` and ``P_{N-1} = R_{N-2} ∩ R_{N-1}`` (the last point is the end of
segment ``N - 2`` and additionally carries its own final region).

Writes ``intersection.npz`` next to ``polytopes.npz`` with ``region_A``, ``region_b``,
``region_n_planes``, ``region_center`` and an explicit ``coordinate_frame``.  Samples
whose GT violates its corridor by more than ``--tolerance`` are rejected (and any stale
``intersection.npz`` is removed) instead of being written.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gauge_trajectory_diffusion.data.maze_samples import (  # noqa: E402
    PHYSICAL_FRAME,
    chebyshev_centres,
    load_sample,
)


def region_parts(i: int, n_points: int) -> list:
    # Station regions the corridor QP pinned point ``i`` to (P_i = intersection).
    if i == 0:
        return [0]
    if i == n_points - 1:
        # Segment N-2 pins both of its endpoints to R_{N-2}; the final point is also
        # constrained by its own region, so dropping one of the two would widen it.
        return [n_points - 2, n_points - 1]
    return [i - 1, i]


def build(sample_dir: Path) -> dict:
    # Load through the dataset adapter so legacy y-down samples are converted before
    # the intersection is built.  The station regions in ``sample.npz`` are exactly the
    # per-point polytopes the QP used.
    sample = load_sample(sample_dir)
    A = np.asarray(sample.region_A, dtype=np.float64)
    b = np.asarray(sample.region_b, dtype=np.float64)
    n = np.asarray(sample.region_n, dtype=np.int64)
    N, P, _ = A.shape

    max_planes = int(n.max()) * 2
    out_A = np.zeros((N, max_planes, 2), np.float64)
    out_b = np.zeros((N, max_planes), np.float64)
    out_n = np.zeros(N, np.int64)
    for i in range(N):
        parts = region_parts(i, N)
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
    traj = sample.trajectory
    slack = np.einsum("njc,nc->nj", np.where(mask[..., None], out_A, 0.0), traj) - out_b
    worst = float(np.max(np.where(mask, slack, -np.inf)))
    return {
        "region_A": out_A.astype(np.float32),
        "region_b": out_b.astype(np.float32),
        "region_n_planes": out_n,
        "region_center": centres.astype(np.float32),
        "gt_max_violation": np.float32(worst),
        "coordinate_frame": np.array(PHYSICAL_FRAME),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "outputs" / "maze_dataset_full"))
    parser.add_argument("--sizes", default="128")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--tolerance", type=float, default=1e-3,
        help="maximum GT half-space violation in metres; larger samples are rejected",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="rebuild existing intersection.npz files (needed after the frame fix)",
    )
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
    rejected = 0
    worst_all = -np.inf
    for k, d in enumerate(dirs):
        if (d / "intersection.npz").exists() and not args.overwrite:
            continue
        try:
            arrays = build(d)
        except Exception as exc:  # noqa: BLE001
            bad += 1
            # A failed rebuild must not leave the previous file behind: the loader
            # cannot tell a stale intersection from a freshly built one.
            (d / "intersection.npz").unlink(missing_ok=True)
            print(f"  {d.name}: failed ({exc})", flush=True)
            continue
        violation = float(arrays["gt_max_violation"])
        worst_all = max(worst_all, violation)
        if violation > args.tolerance:
            rejected += 1
            # Do not leave a stale file from a previous run behind: the loader would
            # happily keep using its unmarked legacy arrays after this sample failed.
            (d / "intersection.npz").unlink(missing_ok=True)
            print(
                f"  {d.name}: rejected, GT violates its corridor by {violation:.3e} m "
                f"(tolerance {args.tolerance:.1e})",
                flush=True,
            )
            continue
        np.savez_compressed(d / "intersection.npz", **arrays)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(dirs)}", flush=True)
    print(
        f"done, failures {bad}, rejected {rejected}, "
        f"worst GT violation {worst_all:.3e} m",
        flush=True,
    )
    return 1 if bad or rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
