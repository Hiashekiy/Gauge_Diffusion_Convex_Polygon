#!/usr/bin/env python
"""Run the orthogonal-maze pilot: sampling, ellipses, regions, QP GT, validation, report.

Usage
-----
    PYTHONPATH=src python scripts/run_maze_pilot.py --config configs/pilot/maze_pilot.yaml

The pilot stops after Phase 5 by design: it does not train, does not touch existing
checkpoints and does not start the 1000-map generation.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maze_pilot.config import ConfigError, load_config  # noqa: E402
from maze_pilot.pipeline import PilotError, PilotPipeline  # noqa: E402
from maze_pilot.report import write_report  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "pilot" / "maze_pilot.yaml"))
    parser.add_argument("--only", default=None, help="comma-separated map instance ids")
    parser.add_argument("--clean", action="store_true", help="remove the output directory first")
    parser.add_argument("--no-report", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    if args.only:
        wanted = {part.strip() for part in args.only.split(",") if part.strip()}
        cfg = replace(
            cfg, map_specs=[spec for spec in cfg.map_specs if spec["instance"] in wanted]
        )
        if not cfg.map_specs:
            print(f"no map matches --only {sorted(wanted)}", file=sys.stderr)
            return 2

    if args.clean and cfg.output_dir.exists():
        shutil.rmtree(cfg.output_dir)

    try:
        pipeline = PilotPipeline(cfg)
    except PilotError as exc:
        print(f"pilot precondition failed: {exc}", file=sys.stderr)
        return 3

    summary = pipeline.run()
    if not args.no_report:
        write_report(
            cfg.output_dir,
            summary,
            config_path=str(Path(args.config).resolve()),
            adapter_info=pipeline.adapter.describe(),
        )
    printable = {k: v for k, v in summary.items() if k != "records"}
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
