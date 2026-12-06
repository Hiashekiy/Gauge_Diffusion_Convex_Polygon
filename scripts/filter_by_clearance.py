"""Exclude samples whose ground-truth path breaks the required net distance.

The net distance is the same quantity the map loss and the acceptance gate use:
robot_radius + safe_clearance, measured against the raw occupancy SDF.  Samples that
come closer than that are moved out of maps/<map>/samples/ so the training loader never
sees them; nothing is deleted and the report records every sample.

Run without --apply first: it only writes the report.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gauge_trajectory_diffusion.data.maze_samples import (  # noqa: E402
    collate_maze_samples,
    load_sample,
    map_level_split,
    sample_arrays,
    scan_samples,
)
from gauge_trajectory_diffusion.losses.map_collision_loss import polyline_samples  # noqa: E402
from gauge_trajectory_diffusion.utils.map_sampling import (  # noqa: E402
    sdf_with_outside_continuation,
)

DEFAULT_REQUIRED_M = 0.35


def min_clearance(sample_dir: Path, samples_per_segment: int = 4) -> float:
    """Smallest SDF value along the ground-truth polyline, in metres."""
    batch = collate_maze_samples([sample_arrays(load_sample(sample_dir))])
    points, valid = polyline_samples(
        batch.trajectory_gt, batch.sample_mask, samples_per_segment
    )
    values, _inside = sdf_with_outside_continuation(
        batch.map_sdf, points, batch.map_meta
    )
    if not bool(valid.any()):
        return float("nan")
    return float(values[valid].min())


def partition(rows, required: float):
    """Split rows into (kept, offenders); a missing clearance counts as an offender."""
    kept, offenders = [], []
    for row in rows:
        value = row["min_clearance_m"]
        if value is not None and value == value and value >= required:
            kept.append(row)
        else:
            offenders.append(row)
    return kept, offenders


def count_by_resolution(rows) -> dict:
    counts: dict[str, int] = {}
    for row in rows:
        shape = row.get("shape")
        key = f"{shape[0]}x{shape[1]}" if shape else "unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="outputs/maze_dataset_full")
    parser.add_argument("--required", type=float, default=DEFAULT_REQUIRED_M)
    parser.add_argument("--samples-per-segment", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--report", default="")
    parser.add_argument("--excluded-dir", default="")
    parser.add_argument("--apply", action="store_true",
                        help="move offending samples out of the dataset")
    args = parser.parse_args(argv)

    data = Path(args.data)
    dirs = scan_samples(data)
    if not dirs:
        print("no samples found", file=sys.stderr)
        return 2

    rows = []
    for index, path in enumerate(dirs, start=1):
        clearance = min_clearance(path, args.samples_per_segment)
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        map_meta = meta.get("map", {})
        shape = ([map_meta.get("height"), map_meta.get("width")]
                 if map_meta.get("height") else None)
        rows.append({
            "sample": path.name,
            "map": path.name.split("__")[0],
            "path": str(path.relative_to(data)),
            "min_clearance_m": clearance,
            "shape": shape,
        })
        if index % 200 == 0:
            print(f"  measured {index}/{len(dirs)}", flush=True)

    kept, offenders = partition(rows, args.required)
    splits = map_level_split([row["sample"] for row in kept], seed=args.seed)
    by_split = {
        name: sum(1 for row in kept if row["map"] in maps)
        for name, maps in splits.items()
    }
    values = [row["min_clearance_m"] for row in rows if row["min_clearance_m"] is not None]
    report = {
        "data": str(data),
        "required_m": args.required,
        "samples": len(rows),
        "kept": len(kept),
        "offenders": len(offenders),
        "min_clearance_m": min(values) if values else None,
        "kept_by_split": by_split,
        "kept_by_shape": count_by_resolution(kept),
        "offenders_by_shape": count_by_resolution(offenders),
        "offender_rows": offenders[:50],
    }

    if args.apply and offenders:
        excluded = Path(args.excluded_dir) if args.excluded_dir else data / "excluded"
        excluded.mkdir(parents=True, exist_ok=True)
        for row in offenders:
            source = data / row["path"]
            target = excluded / row["sample"]
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(source), str(target))
        report["moved_to"] = str(excluded)

    out = Path(args.report) if args.report else data / "clearance_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"samples {len(rows)} kept {len(kept)} offenders {len(offenders)} "
          f"required {args.required:g} m min {report['min_clearance_m']}")
    print(f"kept by split {by_split} by shape {report['kept_by_shape']}")
    print(f"report written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())