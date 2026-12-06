#!/usr/bin/env python
"""Collect one maze instance.  Designed to be launched as a subprocess with a timeout.

    PYTHONPATH=src python scripts/run_one_map.py --config configs/pilot/maze_pilot.yaml \
        --instance maze_100_1 --out outputs/maze_dataset_full
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_CONFIG = ROOT / "configs" / "pilot" / "maze_pilot.yaml"


def _spec(config_path: str, instance: str) -> dict:
    import dataclasses

    from maze_pilot.config import load_config

    cfg = load_config(config_path)
    num_vertices = int(instance.split("_")[1])
    maze_path = Path(cfg.dataset_root) / "mazes" / f"maze_{num_vertices}_{instance.split('_')[2]}.json"
    size = int(json.loads(maze_path.read_text(encoding="utf-8"))["size"])
    return {"instance": instance, "num_vertices": num_vertices, "resolution": size}


def build_config(config_path: str, instance: str, out_root: str, per_pair: int):
    import dataclasses

    from maze_pilot.config import load_config

    cfg = load_config(config_path)
    return dataclasses.replace(
        cfg,
        map_specs=[_spec(config_path, instance)],
        output_dir=Path(out_root) / "maps" / instance,
        search=dataclasses.replace(cfg.search, max_paths_per_pair=per_pair),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--instance", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-pair", type=int, default=2)
    args = parser.parse_args(argv)

    os.environ.setdefault("MPLBACKEND", "Agg")
    started = time.perf_counter()
    try:
        import torch

        torch.set_num_threads(int(os.environ.get("PILOT_TORCH_THREADS", "1")))
    except Exception:  # pragma: no cover - torch is present in the target env
        pass

    try:
        from maze_pilot.pipeline import PilotPipeline

        cfg = build_config(args.config, args.instance, args.out, args.per_pair)
        summary = PilotPipeline(cfg).run()
        accepted = int(summary.get("n_accepted", 0)) if isinstance(summary, dict) else 0
        record = {"instance": args.instance, "status": "ok", "accepted": accepted,
                  "elapsed_s": time.perf_counter() - started}
    except Exception as exc:  # noqa: BLE001
        record = {"instance": args.instance, "status": "failed",
                  "elapsed_s": time.perf_counter() - started,
                  "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()[-3000:]}
    print("PILOT_ONE " + json.dumps(record), flush=True)
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
