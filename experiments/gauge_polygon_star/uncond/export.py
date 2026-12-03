"""Export the unconditional-ablation evidence into ``results/ablation_unconditional/``."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
from pathlib import Path

from ..utils import dump_json, EXPERIMENT_ROOT, git_sha, OUTPUT_DIR, sha256_file

ABLATION = OUTPUT_DIR.with_name("unconditional_gauge_ablation")
RESULTS = EXPERIMENT_ROOT / "results" / "ablation_unconditional"

TEXT = [
    ("REPORT.md", "REPORT.md", False),
    ("audit_record.md", "dataset_audit/audit_record.md", False),
    ("current_state.json", "dataset_audit/current_state.json", False),
    ("dataset_manifest.json", "dataset_audit/dataset_manifest.json", False),
    ("polygon_split_manifest.json", "dataset_audit/polygon_split_manifest.json", False),
    ("gauge_roundtrip.json", "dataset_audit/gauge_roundtrip.json", False),
    ("scaler.json", "dataset_audit/scaler.json", False),
]

FIGURES = {
    "fig_training_curves.png": "fig_training_curves.png",
    "fig_feature_distributions.png": "fig_feature_distributions.png",
    "fig_examples_gauge.png": "fig_examples_gauge.png",
    "fig_examples_raw.png": "fig_examples_raw.png",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export unconditional-ablation evidence")
    ap.add_argument("--ablation-dir", default=str(ABLATION))
    ap.add_argument("--results", default=str(RESULTS))
    args = ap.parse_args(argv)
    ab = Path(args.ablation_dir).resolve()
    results = Path(args.results).resolve()
    results.mkdir(parents=True, exist_ok=True)
    index = {"git_sha": git_sha(), "note": "unconditional diffusion ablation (plan v2.1)", "files": []}

    for dest, rel, compress in TEXT:
        src = ab / rel
        if not src.exists():
            print(f"[export] MISSING {rel}")
            continue
        dst = results / dest
        dst.parent.mkdir(parents=True, exist_ok=True)
        if compress:
            with src.open("rb") as fin, gzip.open(dst, "wb", compresslevel=9) as fout:
                shutil.copyfileobj(fin, fout)
        else:
            shutil.copy2(src, dst)
        index["files"].append({"file": dest, "source": f"outputs/unconditional_gauge_ablation/{rel}",
                               "sha256": sha256_file(dst), "bytes": dst.stat().st_size})
        print(f"[export] {dest:32s} <- {rel}")

    # training summaries (one row per run) + per-polygon CSV + distribution metrics
    runs = []
    for f in sorted((ab / "checkpoints").glob("*_unconditional/seed_*/summary.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        runs.append({k: s[k] for k in ("method", "seed", "epochs_run", "best_epoch", "best_val_loss",
                                       "train_time_s", "params_total", "data_dim", "n_train",
                                       "checkpoint_sha256", "no_nan_or_inf")})
    if runs:
        p = results / "training_runs.csv"
        with p.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(runs[0].keys()))
            writer.writeheader()
            writer.writerows(runs)
        index["files"].append({"file": p.name, "source": "checkpoints/*/summary.json",
                               "sha256": sha256_file(p), "bytes": p.stat().st_size})
        print(f"[export] {p.name} ({len(runs)} runs)")

    base = ab / "evaluation"
    cands = [d for d in base.iterdir()
             if d.is_dir() and (d / "distribution_metrics.json").exists()] if base.exists() else []
    ev = sorted(cands)[-1] if cands else (
        base if (base / "distribution_metrics.json").exists() else None)
    if ev is not None:
        for name, rel, compress in (("distribution_metrics.json", "distribution_metrics.json", False),
                                    ("per_polygon.csv.gz", "per_polygon.csv", True)):
            src = ev / rel
            if not src.exists():
                continue
            dst = results / name
            if compress:
                with src.open("rb") as fin, gzip.open(dst, "wb", compresslevel=9) as fout:
                    shutil.copyfileobj(fin, fout)
            else:
                shutil.copy2(src, dst)
            index["files"].append({"file": name, "source": str(src.relative_to(EXPERIMENT_ROOT)),
                                   "sha256": sha256_file(dst), "bytes": dst.stat().st_size})
            print(f"[export] {name:32s} <- {rel}")
        figdir = results / "figures"
        figdir.mkdir(parents=True, exist_ok=True)
        for dest, rel in FIGURES.items():
            src = ev / "figures" / rel
            if not src.exists():
                continue
            dst = figdir / dest
            shutil.copy2(src, dst)
            index["files"].append({"file": f"figures/{dest}",
                                   "source": str(src.relative_to(EXPERIMENT_ROOT)),
                                   "sha256": sha256_file(dst), "bytes": dst.stat().st_size})

    dump_json(index, results / "index.json")
    total = sum(f["bytes"] for f in index["files"])
    print(f"[export] {len(index['files'])} files, {total/1e6:.2f} MB -> {results.relative_to(EXPERIMENT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
