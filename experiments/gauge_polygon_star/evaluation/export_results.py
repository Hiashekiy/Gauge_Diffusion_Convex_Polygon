"""Export the small, text-diffable evidence bundle into ``results/``.

Datasets, checkpoints and the full figure set stay in ``outputs/`` (git-ignored).
What gets committed here is everything needed to *verify the numbers in
``REPORT.md``*: per-stage JSON/CSV summaries, the (gzipped) per-sample metric
table, and the hand-picked figures quoted in the report.

    python -m experiments.gauge_polygon_star.evaluation.export_results
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
from pathlib import Path

from ..utils import EXPERIMENT_ROOT, dump_json, git_sha, python_environment, sha256_file

OUT = EXPERIMENT_ROOT / "outputs" / "gauge_polygon_star"
RESULTS = EXPERIMENT_ROOT / "results"

#: (stable name in results/, stage glob, relative file inside the stage dir, gzip?)
TEXT_EXPORTS = [
    ("geometry_tests.json", "phase_a/geometry_tests_*/geometry_tests.json", False),
    ("dataset_meta.json", "data/dataset_*/meta.json", False),
    ("dataset_report_train.json", "dataset_report/train_*/summary.json", False),
    ("eval_summary.json", "eval/evaluation_*/summary.json", False),
    ("eval_summary.csv", "eval/evaluation_*/summary.csv", False),
    ("eval_summary_table.csv", "eval/evaluation_*/summary_table.csv", False),
    ("eval_failure_cases.json", "eval/evaluation_*/failure_cases.json", False),
    ("eval_per_sample_metrics.csv.gz", "eval/evaluation_*/per_sample_metrics.csv", True),
    ("stress.json", "stress/alpha_sweep_*/stress.json", False),
    ("stress.csv", "stress/alpha_sweep_*/stress.csv", False),
    ("analysis.json", "analysis/latent_analysis_*/analysis.json", False),
    ("method_report_gauge_test.json", "method_report/gauge_test_*/method_report.json", False),
    ("method_report_raw_test.json", "method_report/raw_test_*/method_report.json", False),
    ("method_report_gauge_ood.json", "method_report/gauge_ood_*/method_report.json", False),
    ("ablation_pooling_perdirection.json",
     "ablation_report/perdirection/method_report.json", False),
    ("ablation_pooling_globalpool.json", "ablation_report/globalpool/method_report.json", False),
]

#: figures quoted in REPORT.md, keyed by a stable output name
FIGURE_EXPORTS = {
    "fig_geometry_gauge_field.png":
        "phase_a/geometry_tests_*/figures/gauge_field_and_forward_map.png",
    "fig_geometry_jacobian.png":
        "phase_a/geometry_tests_*/figures/jacobian_analytic_vs_finite_difference.png",
    "fig_geometry_star_examples.png":
        "phase_a/geometry_tests_*/figures/star_examples.png",
    "fig_dataset_500_samples.png":
        "dataset_report/train_*/figures/train_500_samples.png",
    "fig_dataset_distributions.png":
        "dataset_report/train_*/figures/train_distributions.png",
    "fig_gauge_gallery.png":
        "method_report/gauge_test_*/figures/gallery_gauge_test.png",
    "fig_gauge_error_analysis.png":
        "method_report/gauge_test_*/figures/error_analysis_gauge.png",
    "fig_gauge_latent_space.png":
        "method_report/gauge_test_*/figures/latent_space_gauge.png",
    "fig_gauge_worst_cases.png":
        "method_report/gauge_test_*/figures/worst_gauge_test.png",
    "fig_raw_gallery.png":
        "method_report/raw_test_*/figures/gallery_raw_test.png",
    "fig_eval_metrics_ood.png":
        "eval/evaluation_*/figures/metrics_ood.png",
    "fig_eval_metrics_iid.png":
        "eval/evaluation_*/figures/metrics_test_iid.png",
    "fig_eval_decomposition_iid.png":
        "eval/evaluation_*/figures/decomposition_test_iid.png",
    "fig_stress_alpha_curves.png":
        "stress/alpha_sweep_*/figures/stress_alpha_curves.png",
    "fig_stress_examples_alpha095.png":
        "stress/alpha_sweep_*/figures/stress_examples_alpha0.95.png",
    "fig_analysis_amplification.png":
        "analysis/latent_analysis_*/figures/amplification_vs_error.png",
    "fig_analysis_ddim_steps.png":
        "analysis/latent_analysis_*/figures/ddim_steps_sweep.png",
    "fig_user_polygon_demo.png":
        "user_polygon_demo/result.png",
}


def _latest(pattern: str) -> Path | None:
    matches = sorted(OUT.glob(pattern))
    return matches[-1] if matches else None


def _copy(src: Path, dst: Path, compress: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if compress:
        with src.open("rb") as fin, gzip.open(dst, "wb", compresslevel=9) as fout:
            shutil.copyfileobj(fin, fout)
    else:
        shutil.copy2(src, dst)


def write_runs_summary(path: Path) -> int:
    rows = []
    for d in sorted((OUT / "runs").iterdir()):
        f = d / "summary.json"
        if not f.exists():
            continue
        s = json.load(open(f, encoding="utf-8"))
        rows.append({
            "run": d.name,
            "method": s["method"],
            "seed": s["seed"],
            "epochs_run": s["epochs_run"],
            "best_epoch": s["best_epoch"],
            "best_val_loss": s["best_val_loss"],
            "final_train_loss": s["final_train_loss"],
            "train_time_s": round(s["train_time_s"], 1),
            "params_total": s["params_total"],
            "n_train": s["n_train"],
            "checkpoint_sha256": s["checkpoint_best_sha256"],
            "no_nan_or_inf": s["no_nan_or_inf"],
        })
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["run"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export the committed evidence bundle")
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)
    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)

    index: dict = {
        "git_sha": git_sha(),
        "environment": python_environment(),
        "note": ("Generated by evaluation/export_results.py from outputs/. "
                 "Datasets (*.npz), checkpoints (*.pt) and the full figure set stay in outputs/."),
        "files": [],
    }

    for name, pattern, compress in TEXT_EXPORTS:
        src = _latest(pattern)
        if src is None:
            print(f"[export] MISSING {name} <- {pattern}")
            continue
        dst = results / name
        _copy(src, dst, compress)
        index["files"].append({"file": name, "source": str(src.relative_to(EXPERIMENT_ROOT)),
                               "sha256": sha256_file(dst), "bytes": dst.stat().st_size})
        print(f"[export] {name:42s} <- {src.relative_to(EXPERIMENT_ROOT)}")

    data_json = OUT / "report_data.json"
    if data_json.exists():
        dst = results / "report_data.json"
        _copy(data_json, dst)
        index["files"].append({"file": dst.name, "source": str(data_json.relative_to(EXPERIMENT_ROOT)),
                               "sha256": sha256_file(dst), "bytes": dst.stat().st_size})
        print(f"[export] report_data.json")

    n_runs = write_runs_summary(results / "runs_summary.csv")
    index["files"].append({"file": "runs_summary.csv", "source": "outputs/gauge_polygon_star/runs/*/summary.json",
                           "sha256": sha256_file(results / "runs_summary.csv"),
                           "bytes": (results / "runs_summary.csv").stat().st_size})
    print(f"[export] runs_summary.csv ({n_runs} runs)")

    figdir = results / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    for name, pattern in FIGURE_EXPORTS.items():
        src = _latest(pattern)
        if src is None:
            print(f"[export] MISSING figure {name} <- {pattern}")
            continue
        dst = figdir / name
        _copy(src, dst)
        index["files"].append({"file": f"figures/{name}",
                               "source": str(src.relative_to(EXPERIMENT_ROOT)),
                               "sha256": sha256_file(dst), "bytes": dst.stat().st_size})

    dump_json(index, results / "index.json")
    total = sum(f["bytes"] for f in index["files"])
    print(f"[export] {len(index['files'])} files, {total/1e6:.2f} MB -> {results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
