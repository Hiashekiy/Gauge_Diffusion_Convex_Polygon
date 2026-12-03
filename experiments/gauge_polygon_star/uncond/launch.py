"""Launch the 6 unconditional trainings (2 spaces x 3 seeds) in parallel.

    python -m experiments.gauge_polygon_star.uncond.launch [--epochs N] [--parallel 6]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from ..utils import EXPERIMENT_ROOT, OUTPUT_DIR

ABLATION_DIR = OUTPUT_DIR.with_name("unconditional_gauge_ablation")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train all unconditional models")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--dataset", default=str(ABLATION_DIR / "dataset"))
    ap.add_argument("--logs", default=str(ABLATION_DIR / "training" / "logs"))
    args = ap.parse_args(argv)

    logs = Path(args.logs).resolve()
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(EXPERIMENT_ROOT), "PYTHONIOENCODING": "utf-8"})

    jobs = [(m, s) for m in ("gauge", "raw") for s in (0, 1, 2)]
    running, pending, failed = [], list(jobs), []
    while pending or running:
        while pending and len(running) < args.parallel:
            method, seed = pending.pop(0)
            out = open(logs / f"{method}_seed{seed}.log", "w", encoding="utf-8")
            err = open(logs / f"{method}_seed{seed}.log.err", "w", encoding="utf-8")
            cmd = [sys.executable, "-m", "experiments.gauge_polygon_star.uncond.train",
                   "--method", method, "--seed", str(seed), "--epochs", str(args.epochs),
                   "--dataset", args.dataset]
            proc = subprocess.Popen(cmd, cwd=str(EXPERIMENT_ROOT), env=env,
                                    stdout=out, stderr=err)
            running.append((method, seed, proc, out, err))
            print(f"[launch] {method} seed {seed} pid {proc.pid}", flush=True)
        time.sleep(5)
        still = []
        for method, seed, proc, out, err in running:
            code = proc.poll()
            if code is None:
                still.append((method, seed, proc, out, err))
            else:
                out.close()
                err.close()
                print(f"[done] {method} seed {seed} exit {code}", flush=True)
                if code != 0:
                    failed.append((method, seed, code))
        running = still
    print(f"[launch] finished, failures={failed}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
