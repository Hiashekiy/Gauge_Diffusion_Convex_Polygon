"""Export the delayed polygon-conditioned evidence into ``results/``.

Same contract as the other exporters in this repository: only small, text-diffable
files that let every number in ``REPORT.md`` be checked, plus an ``index.json``
recording the source path, SHA256 and byte count of each exported file together
with the git SHA and the python environment.

The earlier (random-rejection) revision keeps its own export at the results root;
this one writes into a sub-directory so no historical artifact is overwritten.

    python -m experiments.gauge_polygon_star.delayed.export \
        --run training/v2_rawtarget_20261204_111953 --eval eval_test_v2
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ..utils import EXPERIMENT_ROOT, dump_json, git_sha, python_environment, sha256_file

OUTPUT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"
RESULTS = (EXPERIMENT_ROOT / "results" / "delayed_polygon_gauge_diffusion"
           / "v3_gauge_bridge")

FIGURES = {
    "figures/raw_vs_decoded_gauge.png": "evaluation/plots/raw_vs_decoded_gauge.png",
    "figures/raw_gauge_trace.png": "evaluation/plots/raw_gauge_trace.png",
    "figures/examples.png": "evaluation/plots/examples.png",
    "figures/lambda_m_hist.png": "evaluation/plots/lambda_m_hist.png",
    "figures/gauge_max_at_trigger_hist.png": "evaluation/plots/gauge_max_at_trigger_hist.png",
    "figures/decoded_violation_hist.png": "evaluation/plots/decoded_violation_hist.png",
    "figures/shape_distributions.png": "evaluation/plots/shape_distributions.png",
    "figures/predictions_grid.png": "preview/predictions_grid.png",
    "figures/predictions_zoom_sample02.png": "preview/predictions_zoom_02.png",
    "figures/predictions_trajectory_sample02.png": "preview/predictions_trajectory_02.png",
    "figures/switch_sample01.png": "visualization/switch_01.png",
    "figures/strip_sample01.png": "visualization/strip_01.png",
    "figures/trace_sample01.png": "visualization/trace_01.png",
    "figures/final_sample01.png": "visualization/final_01.png",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export the delayed polygon-conditioned evidence")
    ap.add_argument("--output-dir", default=str(OUTPUT))
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--run", required=True, help="training run dir, relative to the output root")
    ap.add_argument("--eval", required=True, help="evaluation dir, relative to the output root")
    args = ap.parse_args(argv)
    src_root = Path(args.output_dir).resolve()
    dst_root = Path(args.results).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    run, ev = args.run, args.eval

    text = [
        ("REPORT.md", f"{ev}/REPORT.md"),
        ("experiment_manifest.json", f"{ev}/experiment_manifest.json"),
        ("checkpoint_info.json", f"{ev}/checkpoint_info.json"),
        ("config_resolved.yaml", f"{ev}/config_resolved.yaml"),
        ("config/delayed_polygon_gauge.yaml", "configs/delayed_polygon_gauge.yaml"),
        ("training/summary.json", f"{run}/summary.json"),
        ("training/history.json", f"{run}/history.json"),
        ("training/loss_pre_bridge.json", f"{run}/loss_pre_bridge.json"),
        ("training/polygon_generation_report.json", f"{run}/polygon_generation_report.json"),
        ("polygon_generation/polygon_generation_report.json",
         f"{ev}/polygon_generation/polygon_generation_report.json"),
        ("polygon_generation/old_failure_replay.json",
         f"{ev}/polygon_generation/old_failure_replay.json"),
        ("evaluation/polygon_containment.json", f"{ev}/evaluation/polygon_containment.json"),
        ("evaluation/shape_metrics.json", f"{ev}/evaluation/shape_metrics.json"),
        ("evaluation/step_trace_sample01.json", f"{ev}/visualization/steps_01.json"),
    ]
    figures = {k: f"{ev}/{v}" for k, v in FIGURES.items()}

    index = {
        "git_sha": git_sha(),
        "note": ("delayed Gauge diffusion v3: physical DDPM in front, polygon built from the "
                 "prediction at t_m, exact hand-off into F^{-1}_{P_m,lam_m}, time-varying "
                 "conditional Gauge bridge (Heun), single final decode F_{P_m,1}"),
        "run_dir": run,
        "eval_dir": ev,
        "environment": python_environment(),
        "files": [],
    }

    def record(dest: Path, src: Path) -> None:
        index["files"].append({
            "file": str(dest.relative_to(dst_root)).replace("\\", "/"),
            "source": str(src.relative_to(src_root)).replace("\\", "/"),
            "sha256": sha256_file(dest),
            "bytes": dest.stat().st_size,
        })

    for dest_rel, src_rel in text + list(figures.items()):
        src, dst = src_root / src_rel, dst_root / dest_rel
        if not src.exists():
            print(f"[export] MISSING {src_rel}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        record(dst, src)
        print(f"[export] {dest_rel:52s} <- {src_rel}")

    dump_json(index, dst_root / "index.json")
    print(f"[export] {len(index['files'])} files -> {dst_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
