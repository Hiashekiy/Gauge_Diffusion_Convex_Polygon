"""Re-render the (previously mis-labelled) metric bar charts from summary.csv."""
import csv
from pathlib import Path

from experiments.gauge_polygon_star.evaluation.visualize import figure_metric_bars

d = sorted(Path("outputs/gauge_polygon_star/eval").iterdir())[-1]
rows = []
with open(d / "summary.csv", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        out = {}
        for k, v in row.items():
            if k in ("method", "method_label", "run", "subset", "checkpoint_sha256"):
                out[k] = v
            else:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
        rows.append(out)
print(f"{len(rows)} rows from {d}")

keys = ["safety_fraction_samples_any_violation", "safety_max_violation_px",
        "safety_min_boundary_margin_px", "shape_rmse_px", "shape_hausdorff_px",
        "shape_ratio_error"]
for subset in sorted({r["subset"] for r in rows}):
    sel = [r for r in rows if r["subset"] == subset]
    p = figure_metric_bars(sel, d / "figures" / f"metrics_{subset}.png", keys,
                           title=f"method comparison on {subset} (3 seeds, mean ± std)")
    print("rewrote", p.name)

# also expose the error-decomposition comparison
keys2 = ["shape_abs_rotation_deg", "shape_rotation_share", "shape_rmse_after_alignment_px",
         "shape_rmse_px", "shape_aligned_scale", "shape_area_rel_error"]
for subset in ("test_iid", "ood"):
    sel = [r for r in rows if r["subset"] == subset]
    p = figure_metric_bars(sel, d / "figures" / f"decomposition_{subset}.png", keys2,
                           title=f"error decomposition on {subset} (Procrustes)")
    print("wrote", p.name)
