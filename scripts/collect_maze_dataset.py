#!/usr/bin/env python
"""Collect trajectory samples over many orthogonal mazes.

Each map runs in its own subprocess (``scripts/run_one_map.py``) under a hard timeout.
A pooled worker that hangs or dies therefore costs one map, not the whole run.  A map
whose directory already holds ``pilot_metrics.csv`` is skipped, so an interrupted run
resumes where it stopped.

    PYTHONPATH=src python scripts/collect_maze_dataset.py --workers 6 --out outputs/maze_dataset_full

Per-map results are appended to ``<out>/collection_manifest.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_CONFIG = ROOT / "configs" / "pilot" / "maze_pilot.yaml"
RUN_ONE = ROOT / "scripts" / "run_one_map.py"
FIELDS = ["instance", "status", "elapsed_s", "n", "accepted", "rejected", "error"]


def _read_maze_sizes(dataset_root: Path) -> dict:
    """Return ``{instance: (num_vertices, grid_size)}`` from the metadata summary."""

    summary = Path(dataset_root) / "metadata" / "dataset_summary.csv"
    sizes = {}
    with open(summary, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["maze_file"][:-5] if row["maze_file"].endswith(".json") else row["maze_file"]
            sizes[name] = (int(float(row["num_vertices"])), 0)
    return sizes


def _select_specs(dataset_root: Path, tiers, per_tier: int, offset: int) -> list:
    sizes = _read_maze_sizes(dataset_root)
    by_tier: dict = {}
    for name, (vertices, _grid) in sizes.items():
        by_tier.setdefault(vertices, []).append(name)
    specs = []
    for tier in tiers:
        for name in sorted(by_tier.get(tier, []))[offset:offset + per_tier]:
            specs.append({"instance": name, "num_vertices": tier})
    return specs


def _run_one(instance: str, args, env) -> dict:
    command = [
        sys.executable, str(RUN_ONE),
        "--config", str(args.config),
        "--instance", instance,
        "--out", str(args.out),
        "--per-pair", str(args.per_pair),
    ]
    started = time.perf_counter()
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout_s,
                              env=env, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        return {"instance": instance, "status": "timeout", "elapsed_s": time.perf_counter() - started,
                "n": 0, "accepted": 0, "rejected": 0, "error": f">{args.timeout_s}s"}
    record = None
    for line in done.stdout.splitlines():
        if line.startswith("PILOT_ONE "):
            record = json.loads(line[len("PILOT_ONE "):])
    if record is None:
        return {"instance": instance, "status": "failed", "elapsed_s": time.perf_counter() - started,
                "n": 0, "accepted": 0, "rejected": 0,
                "error": (done.stderr or done.stdout or "")[-500:]}
    return {
        "instance": instance,
        "status": record.get("status", "failed"),
        "elapsed_s": round(float(record.get("elapsed_s", 0.0)), 1),
        "n": int(record.get("n", 0)),
        "accepted": int(record.get("accepted", 0)),
        "rejected": int(record.get("rejected", 0)),
        "error": str(record.get("error", ""))[:300],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "maze_dataset_full"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout-s", type=float, default=420.0)
    parser.add_argument("--per-pair", type=int, default=2)
    parser.add_argument("--tiers", default="50,60,70,80,90,100,200,500,600,700,800,1000,2000,5000")
    parser.add_argument("--per-tier", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0, help="skip the first N maps of each tier")
    parser.add_argument("--limit", type=int, default=0, help="stop after N maps (0 = all)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("MPLBACKEND", "Agg")
    from maze_pilot.config import load_config

    cfg = load_config(args.config)
    tiers = [int(t) for t in args.tiers.split(",") if t.strip()]
    specs = _select_specs(cfg.dataset_root, tiers, args.per_tier, args.offset)
    if args.limit:
        specs = specs[: args.limit]
    out_root = Path(args.out)
    (out_root / "maps").mkdir(parents=True, exist_ok=True)
    pending = [s["instance"] for s in specs
               if not (out_root / "maps" / s["instance"] / "pilot_metrics.csv").is_file()]
    print(f"selected {len(specs)} maps, {len(pending)} pending, workers {args.workers}", flush=True)
    if args.dry_run or not pending:
        return 0

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"

    rows = []
    started = time.perf_counter()
    manifest = out_root / "collection_manifest.csv"
    with open(manifest, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if handle.tell() == 0:
            writer.writeheader()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run_one, instance, args, env): instance for instance in pending}
            for index, future in enumerate(as_completed(futures), 1):
                row = future.result()
                rows.append(row)
                writer.writerow({key: row.get(key, "") for key in FIELDS})
                handle.flush()
                accepted = sum(int(r["accepted"]) for r in rows)
                print(f"[{index}/{len(pending)}] {row['instance']}: {row['status']} "
                      f"n={row['n']} accepted={row['accepted']} {row['elapsed_s']}s "
                      f"(total accepted {accepted}, {time.perf_counter() - started:.0f}s)",
                      flush=True)

    summary = {
        "n_maps": len(pending),
        "status_counts": {s: sum(1 for r in rows if r["status"] == s)
                          for s in {r["status"] for r in rows}},
        "n_accepted": sum(int(r["accepted"]) for r in rows),
        "n_rejected": sum(int(r["rejected"]) for r in rows),
        "elapsed_s": round(time.perf_counter() - started, 1),
    }
    (out_root / "collection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
