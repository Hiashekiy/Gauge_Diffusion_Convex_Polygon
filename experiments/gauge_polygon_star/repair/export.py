"""Export the repair-round evidence into ``results/repair/`` (committable).

Mirrors ``evaluation/export_results.py``: big per-sample tables are gzipped, the
large working artefacts stay in ``outputs/repair_no_retrain/``.

    python -m experiments.gauge_polygon_star.repair.export
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

from ..utils import dump_json, EXPERIMENT_ROOT, git_sha, OUTPUT_DIR, sha256_file

REPAIR_DIR = OUTPUT_DIR.with_name("repair_no_retrain")
RESULTS = EXPERIMENT_ROOT / "results" / "repair"

TEXT = [
    ("REPORT.md", "REPORT.md", False),
    ("noise_schedule_audit.md", "noise_schedule_audit.md", False),
    ("checkpoint_inventory.csv", "checkpoint_inventory.csv", False),
    ("run_manifest.json", "run_manifest.json", False),
    ("schedule_audit.json", "schedule/schedule_audit.json", False),
    ("ddim_paired_summary.json", "ddim_repaired/paired_summary.json", False),
    ("ddim_sweep_summary.csv", "ddim_repaired/sampling_sweep_summary.csv", False),
    ("ddim_sampling_sweep.csv.gz", "ddim_repaired/sampling_sweep.csv", True),
    ("latent_geometry_summary.json", "latent_analysis/latent_geometry_summary.json", False),
    ("latent_geometry_per_sample.csv.gz",
     "latent_analysis/latent_geometry_per_sample.csv", True),
    ("boundary_stress.csv", "latent_analysis/boundary_stress.csv", False),
    ("regression_runs.csv", "regression/regression_runs.csv", False),
    ("regression_history.csv", "regression/regression_history.csv", False),
    ("regression_summary.json", "regression/regression_summary.json", False),
    ("procrustes_summary.json", "procrustes/summary.json", False),
    ("procrustes_per_sample.csv.gz", "procrustes/per_sample.csv", True),
]

FIGURES = {
    "fig_ddim_rmse_vs_steps.png": "ddim_repaired/plots/rmse_vs_steps.png",
    "fig_ddim_violation_vs_steps.png": "ddim_repaired/plots/violation_vs_steps.png",
    "fig_ddim_delta_hist.png": "ddim_repaired/plots/delta_rmse_hist.png",
    "fig_latent_radial_gain.png": "latent_analysis/plots/radial_gain_hist.png",
    "fig_latent_sigma_max.png": "latent_analysis/plots/sigma_max_hist.png",
    "fig_latent_condition_number.png": "latent_analysis/plots/condition_number_hist.png",
    "fig_latent_boundary_stress.png": "latent_analysis/plots/boundary_stress.png",
    "fig_regression_curves.png": "regression/plots/regression_curves.png",
    "fig_regression_comparison.png": "regression/plots/regression_comparison.png",
    "fig_procrustes_levels.png": "procrustes/plots/alignment_levels.png",
    "fig_procrustes_components.png": "procrustes/plots/components.png",
}


def _copy(src: Path, dst: Path, compress: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if compress:
        with src.open("rb") as fin, gzip.open(dst, "wb", compresslevel=9) as fout:
            shutil.copyfileobj(fin, fout)
    else:
        shutil.copy2(src, dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export repair-round evidence")
    ap.add_argument("--repair-dir", default=str(REPAIR_DIR))
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)
    repair = Path(args.repair_dir).resolve()
    results = Path(args.results).resolve()
    results.mkdir(parents=True, exist_ok=True)

    index = {"git_sha": git_sha(), "note": "repair round evidence, see REPORT.md", "files": []}
    for dest, rel, compress in TEXT:
        src = repair / rel
        if not src.exists():
            print(f"[export] MISSING {rel}")
            continue
        dst = results / dest
        _copy(src, dst, compress)
        index["files"].append({"file": dest, "source": f"outputs/repair_no_retrain/{rel}",
                               "sha256": sha256_file(dst), "bytes": dst.stat().st_size})
        print(f"[export] {dest:34s} <- {rel}")

    for dest, rel in FIGURES.items():
        src = repair / rel
        if not src.exists():
            print(f"[export] MISSING figure {rel}")
            continue
        dst = results / "figures" / dest
        _copy(src, dst, False)
        index["files"].append({"file": f"figures/{dest}",
                               "source": f"outputs/repair_no_retrain/{rel}",
                               "sha256": sha256_file(dst), "bytes": dst.stat().st_size})

    dump_json(index, results / "index.json")
    total = sum(f["bytes"] for f in index["files"])
    print(f"[export] {len(index['files'])} files, {total/1e6:.2f} MB -> {results.relative_to(EXPERIMENT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
