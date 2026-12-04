"""Export the delayed polygon-conditioned evidence into ``results/delayed_polygon_gauge_diffusion/``.

Same contract as the other exporters in this repository: only small, text-diffable
files that let every number in ``REPORT.md`` be checked, plus an ``index.json``
recording the source path, SHA256 and byte count of each exported file together
with the git SHA and the python environment.

    python -m experiments.gauge_polygon_star.delayed.export
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ..utils import EXPERIMENT_ROOT, dump_json, git_sha, python_environment, sha256_file

OUTPUT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"
RESULTS = EXPERIMENT_ROOT / "results" / "delayed_polygon_gauge_diffusion"

#: (destination inside results/, path relative to the experiment output root)
TEXT = [
    ("REPORT.md", "REPORT.md"),
    ("AUDIT.md", "AUDIT.md"),
    ("dataset_audit.json", "dataset_audit.json"),
    ("schedule_audit.json", "schedule_audit.json"),
    ("checkpoint_audit.json", "checkpoint_audit.json"),
    ("trigger_audit.json", "trigger_audit.json"),
    ("experiment_manifest.json", "experiment_manifest.json"),
    ("checkpoint_info.json", "checkpoint_info.json"),
    ("config_resolved.yaml", "config_resolved.yaml"),
    ("config/delayed_polygon_gauge.yaml", "configs/delayed_polygon_gauge.yaml"),
    ("training/summary.json", "training/delayed_s0/summary.json"),
    ("training/loss_pre_post.json", "training/delayed_s0/loss_pre_post.json"),
    ("training/switch_mismatch.json", "training/delayed_s0/switch_mismatch.json"),
    ("training/polygon_generation_report.json", "training/delayed_s0/polygon_generation_report.json"),
    ("polygon_generation/polygon_generation_report.json",
     "eval_test/polygon_generation/polygon_generation_report.json"),
    ("evaluation/polygon_containment.json", "eval_test/evaluation/polygon_containment.json"),
    ("evaluation/shape_metrics.json", "eval_test/evaluation/shape_metrics.json"),
    ("evaluation/step_trace_sample01.json", "eval_test/visualization/steps_01.json"),
]

#: (destination, source) figures: the ones quoted in REPORT.md
FIGURES = {
    "figures/lambda_contraction.png": "eval_test/evaluation/plots/lambda_contraction.png",
    "figures/gauge_contraction.png": "eval_test/evaluation/plots/gauge_contraction.png",
    "figures/examples.png": "eval_test/evaluation/plots/examples.png",
    "figures/collision_ratio_hist.png": "eval_test/evaluation/plots/collision_ratio_hist.png",
    "figures/final_violation_hist.png": "eval_test/evaluation/plots/final_violation_hist.png",
    "figures/shape_distributions.png": "eval_test/evaluation/plots/shape_distributions.png",
    "figures/switch_sample01.png": "eval_test/visualization/switch_01.png",
    "figures/strip_sample01.png": "eval_test/visualization/strip_01.png",
    "figures/trace_sample01.png": "eval_test/visualization/trace_01.png",
    "figures/final_step_sample01.png": "eval_test/visualization/final_01.png",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export the delayed polygon-conditioned evidence")
    ap.add_argument("--output-dir", default=str(OUTPUT))
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)
    src_root = Path(args.output_dir).resolve()
    dst_root = Path(args.results).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    index = {
        "git_sha": git_sha(),
        "note": "delayed polygon-conditioned Gauge diffusion (implementation plan v1.0)",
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

    for dest_rel, src_rel in TEXT + [(k, v) for k, v in FIGURES.items()]:
        src, dst = src_root / src_rel, dst_root / dest_rel
        if not src.exists():
            print(f"[export] MISSING {src_rel}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        record(dst, src)
        print(f"[export] {dest_rel:48s} <- {src_rel}")

    dump_json(index, dst_root / "index.json")
    print(f"[export] {len(index['files'])} files -> {dst_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
