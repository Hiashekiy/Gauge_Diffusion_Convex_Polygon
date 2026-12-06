#!/usr/bin/env python
"""Re-solve each pilot sample's QP inside a gauge-margin-shrunk corridor.

The pilot's QP pulls every point onto the half-space boundary, so ``g`` approaches 1
and the gauge latent ``z = c + (x - c) / (1 - g)`` explodes (observed lambda_max in the
millions).  This pass shrinks each region by ``--margin-fraction`` of its own
Chebyshev radius, re-solves the same QP against the stored reference path, and keeps
the QP solution itself as the ground-truth trajectory.  Every sample is re-validated:
point containment in the shrunk region, exact segment collisions, endpoint budget.

    PYTHONPATH=src python scripts/postprocess_maze_samples.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maze_pilot.coords import physical_to_image_xy  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "pilot" / "maze_pilot.yaml"
_STATE: dict = {}


@dataclass
class _Regions:
    A: np.ndarray
    b: np.ndarray
    n: np.ndarray

    def __len__(self) -> int:
        return int(self.A.shape[0])

    def region(self, index: int):
        k = int(self.n[index])
        return self.A[index, :k], self.b[index, :k]


def _chebyshev(A_k: np.ndarray, b_k: np.ndarray) -> np.ndarray:
    from scipy.optimize import linprog

    res = linprog(
        c=np.array([0.0, 0.0, -1.0]),
        A_ub=np.hstack([A_k, np.ones((A_k.shape[0], 1))]),
        b_ub=b_k,
        bounds=[(None, None), (None, None), (0.0, None)],
        method="highs",
    )
    if res.status != 0:
        raise RuntimeError(f"Chebyshev centre infeasible: {res.message}")
    return res.x[:2]


def _shrink(region_A, region_b, region_n, margin: float):
    A = region_A.copy()
    b = region_b.copy()
    for i in range(region_A.shape[0]):
        k = int(region_n[i])
        c = _chebyshev(A[i, :k], b[i, :k])
        # Shrink along each plane by ``margin`` of the distance from the centre.
        b[i, :k] = b[i, :k] - margin * (b[i, :k] - A[i, :k] @ c)
    return A, b


def _solve(reference, centres, A2, b2, region_n, start_xy, goal_xy, cfg, weights):
    """Minimum-jerk QP that keeps the path midway between the walls.

    Same constraints as the pilot QP (station i lives in region i, and the segment
    between stations i and i+1 also stays in region i), plus a weak pull towards each
    region's Chebyshev centre so the ground truth is not glued to the wall.
    """

    import cvxpy as cp

    w_ref, w_smooth, w_len, w_centre = weights
    n = len(reference)
    q = cp.Variable((n, 2))
    delta = float(cfg.endpoint_delta_m)
    ref = cp.Constant(np.asarray(reference, dtype=np.float64))
    cen = cp.Constant(np.asarray(centres, dtype=np.float64))

    cost = w_ref * cp.sum_squares(q - ref)
    cost += w_smooth * cp.sum_squares(q[2:] - 2 * q[1:-1] + q[:-2])
    cost += w_len * cp.sum_squares(q[1:] - q[:-1])
    cost += w_centre * cp.sum_squares(q - cen)

    constraints = []
    for i in range(n):
        k = int(region_n[i])
        A_k = cp.Constant(A2[i, :k])
        b_k = cp.Constant(b2[i, :k])
        constraints.append(A_k @ q[i] <= b_k)
        if i + 1 < n:
            constraints.append(A_k @ q[i + 1] <= b_k)
    if delta <= 0:
        constraints.append(q[0] == start_xy)
        constraints.append(q[-1] == goal_xy)
    else:
        constraints.append(cp.norm(q[0] - start_xy, 2) <= delta)
        constraints.append(cp.norm(q[-1] - goal_xy, 2) <= delta)

    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve(solver=cp.CLARABEL, verbose=False)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        return None, problem.status
    return np.asarray(q.value, dtype=np.float64), problem.status


def _mark_rejected(directory: Path, reason: str) -> None:
    path = directory / "validation.json"
    try:
        validation = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except Exception:
        validation = {}
    validation["ok"] = False
    validation["postprocess_rejection"] = reason
    path.write_text(json.dumps(validation, indent=2, default=str), encoding="utf-8")


def _worker_init(config_path: str, ladder) -> None:
    from maze_pilot.config import load_config

    _STATE["cfg"] = load_config(config_path)
    _STATE["ladder"] = tuple(ladder)
    _STATE["weights"] = (float(os.environ.get("PP_W_REF", 1.0)),
                         float(os.environ.get("PP_W_SMOOTH", 8.0)),
                         float(os.environ.get("PP_W_LEN", 0.2)),
                         float(os.environ.get("PP_W_CENTRE", 10.0)))


def _process(directory: str) -> dict:
    from maze_pilot.validate import segment_collisions

    directory = Path(directory)
    ladder = _STATE["ladder"]
    try:
        data = np.load(directory / "sample.npz")
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        region_A = np.asarray(data["region_A"], dtype=np.float64)
        region_b = np.asarray(data["region_b"], dtype=np.float64)
        region_n = np.asarray(data["region_n_planes"], dtype=np.int64)
        resolution = float(meta["map"]["resolution_m"])
        blocked = np.asarray(data["occupancy"]).astype(bool)
        frame = str(meta.get("coordinate_frame", "")).strip()
        if not frame:
            frame = (str(data["coordinate_frame"].item())
                     if "coordinate_frame" in data.files else "image_y_down_integer_cell")
        start_xy = np.asarray(meta["pair"]["start_xy_m"], dtype=np.float64)
        goal_xy = np.asarray(meta["pair"]["goal_xy_m"], dtype=np.float64)
        reference = np.asarray(data["raw_path_xy"], dtype=np.float64)
        centres = np.stack([_chebyshev(region_A[i, : int(region_n[i])], region_b[i, : int(region_n[i])])
                            for i in range(len(region_A))])
        delta = float(_STATE["cfg"].optimization.endpoint_delta_m) + 1e-3

        trajectory = None
        chosen = None
        worst = None
        reason = "no margin in the ladder produced a feasible trajectory"
        for attempt_margin in ladder:
            A2, b2 = _shrink(region_A, region_b, region_n, attempt_margin)
            candidate, status = _solve(reference, centres, A2, b2, region_n,
                                       start_xy, goal_xy, _STATE["cfg"].optimization,
                                       _STATE["weights"])
            if candidate is None:
                reason = f"qp_failed ({status}) at margin {attempt_margin}"
                continue
            if not np.all(np.isfinite(candidate)):
                reason = "non_finite"
                continue
            worst_here = -np.inf
            for i in range(len(candidate)):
                k = int(region_n[i])
                worst_here = max(worst_here, float(np.max(A2[i, :k] @ candidate[i] - b2[i, :k])))
            if worst_here > 1e-6:
                reason = f"halfspace_violation {worst_here:.2e} at margin {attempt_margin}"
                continue
            candidate_image = (
                candidate if frame == "image_y_down_integer_cell"
                else physical_to_image_xy(candidate, resolution, blocked.shape[0])
            )
            _, n_bad = segment_collisions(blocked, candidate_image, resolution)
            if n_bad:
                reason = f"collisions {n_bad} at margin {attempt_margin}"
                continue
            if (np.linalg.norm(candidate[0] - start_xy) > delta
                    or np.linalg.norm(candidate[-1] - goal_xy) > delta):
                reason = f"endpoint displacement at margin {attempt_margin}"
                continue
            trajectory, chosen, worst = candidate, attempt_margin, worst_here
            break

        if trajectory is None:
            _mark_rejected(directory, f"postprocess:{reason}")
            return {"id": directory.name, "status": "rejected", "reason": reason}

        # Gauge is evaluated against the ORIGINAL corridor, so a trajectory solved inside
        # the shrunk region satisfies g <= 1 - chosen.
        g = np.zeros(len(trajectory))
        for i in range(len(trajectory)):
            k = int(region_n[i])
            d = np.maximum(region_b[i, :k] - region_A[i, :k] @ centres[i], 1e-9)
            g[i] = np.max(region_A[i, :k] @ (trajectory[i] - centres[i]) / d)

        payload = {
            key: data[key] for key in data.files
            if key not in ("region_A", "region_b", "region_center",
                           "trajectory_xy", "gauge", "coordinate_frame")
        }
        np.savez_compressed(
            directory / "sample.npz",
            **payload,
            coordinate_frame=np.array(frame),
            region_A=region_A.astype(np.float32),
            region_b=region_b.astype(np.float32),
            region_center=centres.astype(np.float32),
            trajectory_xy=trajectory.astype(np.float32),
            gauge=g.astype(np.float32),
        )
        meta["coordinate_frame"] = frame
        meta["gauge_margin"] = {"fraction": float(chosen), "gauge_max": float(g.max()),
                                "gauge_mean": float(g.mean())}
        meta["postprocess"] = {"reference": "raw_path_xy",
                               "max_violation_m": float(worst)}
        (directory / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        validation_path = directory / "validation.json"
        validation = (json.loads(validation_path.read_text(encoding="utf-8"))
                      if validation_path.is_file() else {})
        validation["ok"] = True
        validation["postprocess"] = {"margin_fraction": float(chosen),
                                     "gauge_max": float(g.max()),
                                     "segment_collisions": 0,
                                     "halfspace_worst_m": float(worst)}
        validation_path.write_text(json.dumps(validation, indent=2, default=str), encoding="utf-8")
        return {"id": directory.name, "status": "ok", "margin": float(chosen),
                "gauge_max": float(g.max()), "gauge_mean": float(g.mean())}
    except Exception as exc:
        return {"id": directory.name, "status": "error",
                "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", default=str(ROOT / "outputs" / "maze_dataset_full"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--margin-fraction", type=float, default=0.15)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-done", action="store_true",
                        help="only process samples that have no gauge_margin yet")
    args = parser.parse_args(argv)

    os.environ.setdefault("MPLBACKEND", "Agg")
    from maze_pilot.config import load_config

    load_config(args.config)  # fail fast on a bad config
    root = Path(args.data)
    dirs = sorted((root / "maps").glob("*/samples/*/sample.npz"))
    if args.skip_done:
        pending = []
        for d in dirs:
            meta_path = d.parent / "metadata.json"
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pending.append(d)
                continue
            if "gauge_margin" not in meta:
                try:
                    if d.stat().st_mtime > time.time() - 120:
                        continue  # a collector may still be writing this sample
                except OSError:
                    continue
                pending.append(d)
        print(f"skipping {len(dirs) - len(pending)} already-postprocessed samples", flush=True)
        dirs = pending
    if args.limit:
        dirs = dirs[: args.limit]
    print(f"postprocessing {len(dirs)} samples with margin {args.margin_fraction}", flush=True)

    top = float(args.margin_fraction)
    args.ladder = tuple(m for m in (top, 0.10, 0.075, 0.05, 0.04) if 0 < m <= top + 1e-12)
    tasks = [str(d.parent) for d in dirs]
    rows: List[dict] = []
    with mp.get_context("spawn").Pool(args.workers, initializer=_worker_init,
                                      initargs=(str(args.config), args.ladder)) as pool:
        for index, result in enumerate(pool.imap_unordered(_process, tasks, chunksize=4), 1):
            rows.append(result)
            if index % 25 == 0 or index == len(tasks):
                ok = sum(1 for r in rows if r["status"] == "ok")
                print(f"[{index}/{len(tasks)}] ok {ok} rejected {index - ok}", flush=True)

    summary = {
        "n": len(rows),
        "ok": sum(1 for r in rows if r["status"] == "ok"),
        "status_counts": {s: sum(1 for r in rows if r["status"] == s)
                          for s in {r["status"] for r in rows}},
        "gauge_max_median": float(np.median([r["gauge_max"] for r in rows if r["status"] == "ok"]))
        if any(r["status"] == "ok" for r in rows) else None,
        "gauge_max_p99": float(np.quantile([r["gauge_max"] for r in rows if r["status"] == "ok"], 0.99))
        if any(r["status"] == "ok" for r in rows) else None,
    }
    (root / "postprocess_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (root / "postprocess_failures.json").write_text(
        json.dumps([r for r in rows if r["status"] != "ok"], indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
