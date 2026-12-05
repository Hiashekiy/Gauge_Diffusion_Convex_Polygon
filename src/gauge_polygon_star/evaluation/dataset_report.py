"""Dataset report: distributions + a 500-sample visual grid (Phase B acceptance)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..data.dataset import load_split
from ..utils import dump_json, make_run_dir, numpy_summary, OUTPUT_DIR
from .visualize import figure_dataset_grid, figure_histograms


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Visualise and summarise a dataset split")
    ap.add_argument("--dataset", required=True, help="dataset directory")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n-viz", type=int, default=500)
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args(argv)

    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_DIR / "dataset_report", args.split)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    split = load_split(Path(args.dataset) / f"{args.split}.npz")
    a = split.arrays
    n = split.n
    print(f"[dataset_report] {args.split}: n={n}")

    m_max = int(a["edge_count"].max())
    records = []
    for i in range(n):
        m = int(a["edge_count"][i])
        records.append({"polygon": a["polygon_vertices"][i][:m], "star": a["star_vertices"][i]})
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    picked = [records[i] for i in order[: min(args.n_viz, n)]]
    figure_dataset_grid(picked, outdir / "figures" / f"{args.split}_{len(picked)}_samples.png",
                        n=len(picked), cols=25)

    latent_norm = np.linalg.norm(a["latent_vertices"], axis=2).max(axis=1)
    figure_histograms(
        {
            "edge_count": a["edge_count"],
            "inradius_px": a["inradius"],
            "aspect_ratio": a["aspect_ratio"],
            "polygon_area_px2": a["polygon_area"],
            "star_outer_radius_px": a["outer_radius"],
            "star_area_px2": a["star_area"],
            "min_boundary_margin_px": a["min_boundary_margin"],
            "max_latent_norm_px": latent_norm,
            "theta_deg": np.rad2deg(a["star_controls"][:, 0]),
            "alpha": a["star_controls"][:, 1],
            "irregularity": a["irregularity"],
            "min_gauge_complement": a["min_gauge_complement"],
        },
        outdir / "figures" / f"{args.split}_distributions.png",
        title=f"{args.split} split distributions (n={n})",
    )

    edge_hist = {str(int(k)): int(v) for k, v in zip(*np.unique(a["edge_count"], return_counts=True))}
    summary = {
        "split": args.split,
        "n_samples": n,
        "edge_histogram": edge_hist,
        "n_iid_like": int(a["iid_like"].sum()),
        "stats": {
            k: numpy_summary(a[k])
            for k in ("inradius", "aspect_ratio", "polygon_area", "outer_radius", "star_area",
                      "min_boundary_margin", "max_latent_norm", "min_gauge_complement",
                      "irregularity", "tau")
        },
        "controls": {
            "theta_deg": numpy_summary(np.rad2deg(a["star_controls"][:, 0])),
            "alpha": numpy_summary(a["star_controls"][:, 1]),
        },
        "latent_norm_p99": float(np.percentile(latent_norm, 99)),
        "figures": {"grid": str(outdir / "figures" / f"{args.split}_{len(picked)}_samples.png"),
                    "distributions": str(outdir / "figures" / f"{args.split}_distributions.png")},
    }
    dump_json(summary, outdir / "summary.json")
    print(f"[dataset_report] edge counts: {edge_hist}")
    print(f"[dataset_report] latent |z| p50={np.median(latent_norm):.1f} "
          f"p99={np.percentile(latent_norm, 99):.1f} max={latent_norm.max():.1f}")
    print(f"[dataset_report] wrote {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
