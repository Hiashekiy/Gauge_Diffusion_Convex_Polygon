"""Replay the retired generator's failures with the deterministic constructor.

Plan §9 Phase 5 asks for a per-sample replay of the 148 ``max_attempts_exceeded``
samples of the old evaluation run.  This script reads the *stored* trigger
predictions of that run (``x0_at_trigger``) and feeds them to the current
constructor, then reports, per old failure label:

* how many samples now get a valid polygon (and with which ``C`` / ``tau``);
* which label the new constructor reports for the ones that still fail, together
  with the numerical diagnostics (vertices, normals, support distances, centre) so
  nothing is hidden behind a generic "generation failed".

Trigger-geometry failures (a collapsed / non-pentagram prediction) are *not*
polygon-construction failures and are reported separately, as plan §5.3 requires.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..utils import EXPERIMENT_ROOT, dump_json
from .config import GaugeScheduleConfig, PolygonGeneratorConfig
from .polygon_generator import FAIL_LABELS, generate_polygons
from .star_features import extract_star_features

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"


def _read_old_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _diagnostics(vertices: np.ndarray, features, pb, idx: int) -> dict:
    from .halfspace_ops import HalfspaceSet

    hs = pb.hs.subset(np.array([idx]))
    rel = vertices - hs.center[0]
    support = (rel @ hs.normals[0].T).max(axis=0)
    return {
        "vertices": vertices.tolist(),
        "star_features": {
            "center": features.center[idx].tolist(),
            "scale": float(features.scale[idx]),
            "residual": float(features.residual[idx]),
            "valid": bool(features.valid[idx]),
            "reason": features.reasons[idx],
        },
        "new_label": FAIL_LABELS[int(pb.failure[idx])],
        "normals": hs.normals[0][hs.mask[0]].tolist(),
        "d": hs.d[0][hs.mask[0]].tolist(),
        "center": hs.center[0].tolist(),
        "support_h": support[hs.mask[0]].tolist(),
        "scale_used": float(pb.scale[idx]) if pb.scale is not None else None,
        "collision_ratio": float(pb.collision_ratio[idx]),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay the old polygon failures with the new constructor")
    ap.add_argument("--old-eval", default=str(OUTPUT_ROOT / "eval_test"),
                    help="directory of the previous evaluation run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args(argv)

    old = Path(args.old_eval)
    npz = np.load(old / "sampling" / "generated_samples.npz")
    rows = _read_old_rows(old / "polygon_generation" / "per_sample_polygon.csv")
    trigger = np.asarray(npz["x0_at_trigger"], dtype=np.float64)
    old_failure = np.array([r["failure"] for r in rows])
    old_reason = np.array([r.get("reason", "") for r in rows])
    if old_failure.size != trigger.shape[0]:
        raise SystemExit(f"csv rows {old_failure.size} != npz samples {trigger.shape[0]}")

    groups = sorted(set(old_failure))
    summary: dict = {
        "old_eval_dir": str(old),
        "n_samples": int(trigger.shape[0]),
        "old_label_counts": {g: int((old_failure == g).sum()) for g in groups},
        "old_polygon_failures": int(np.sum([r.startswith("polygon") for r in old_reason])),
        "old_star_feature_failures": int(np.sum([r.startswith("star_feature") for r in old_reason])),
        "replay": {},
        "remaining_failures": [],
        "note": ("the replay feeds the *stored* trigger predictions of the old run to the "
                 "current deterministic constructor; no checkpoint is retrained and no ground "
                 "truth is used"),
    }

    cfg = PolygonGeneratorConfig()
    sched = GaugeScheduleConfig()
    for label in groups:
        sel = np.nonzero(old_failure == label)[0]
        if sel.size == 0:
            continue
        v = trigger[sel]
        feats = extract_star_features(v)
        pb = generate_polygons(v, feats, np.random.default_rng(args.seed), cfg, sched)
        ok = pb.valid
        entry = {
            "n": int(sel.size),
            "n_recovered": int(ok.sum()),
            "recovered_fraction": float(ok.mean()),
            "trigger_star_valid": int(feats.valid.sum()),
            "new_label_counts": pb.failure_histogram(),
            "collision_ratio": _stats(pb.collision_ratio[ok]),
            "cut_depth_tau": _stats(pb.cut_depth_tau[ok]) if pb.cut_depth_tau is not None else {},
            "num_cut_edges": {str(int(k)): int(v2) for k, v2 in
                              zip(*np.unique(pb.cut_mask[ok].sum(axis=1), return_counts=True))} if ok.any() else {},
            "collision_target_rate": float(np.mean(
                (pb.collision_ratio[ok] >= cfg.collision_ratio_min)
                & (pb.collision_ratio[ok] <= cfg.collision_ratio_max))) if ok.any() else 0.0,
        }
        summary["replay"][label] = entry
        for j in np.nonzero(~ok)[0]:
            summary["remaining_failures"].append({
                "old_label": label,
                "new_sample_index": int(sel[j]),
                **_diagnostics(v[j], feats, pb, int(j)),
            })

    out = Path(args.out) if args.out else old / "polygon_generation" / "old_failure_replay.json"
    dump_json(summary, out)
    print(f"[replay] old labels {summary['old_label_counts']}")
    for label, entry in summary["replay"].items():
        print(f"[replay] {label:24s} n={entry['n']:5d} recovered={entry['n_recovered']:5d} "
              f"({entry['recovered_fraction']*100:5.1f}%) labels={entry['new_label_counts']}")
    print(f"[replay] written to {out}")
    return 0


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {"count": int(x.size), "min": float(x.min()), "mean": float(x.mean()),
            "p50": float(np.percentile(x, 50)), "max": float(x.max())}


if __name__ == "__main__":
    raise SystemExit(main())
