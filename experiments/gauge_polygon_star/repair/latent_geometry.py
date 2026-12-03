"""Phase 2: corrected latent-space geometry analysis.

Fixes the coordinate-basis error of the previous round and separates three
distinct Jacobian quantities, plus train-distribution statistics (A) from
artificial near-boundary probes (B).

Correct basis (§3.1 of the repair plan): ``latent_vertices`` are **absolute**
canvas coordinates, so every radial quantity must be centre-relative:

    z_rel = z - c,  x_rel = x - c
    G_rad = |z_rel| / |x_rel| = 1 / (1 - g_P(x_rel))

Three quantities that must not be conflated (§3.3), for unique active face:

    G_rad = 1 / (1 - g_P(u))          radial gain
    G_abs = sigma_max(J_{F^-1})       largest singular value
    kappa = sigma_max / sigma_min     condition number

Identity checks (§3.2): max_k g_P(s_k - c) == alpha, and g_P(s_k - c) <= alpha.

    python -m experiments.gauge_polygon_star.repair.latent_geometry --dataset <dir>
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..data.dataset import load_split  # noqa: E402
from ..diffusion.methods import DecodeContext  # noqa: E402
from ..geometry.gauge import Gauge  # noqa: E402
from ..geometry.star_generator import RHO  # noqa: E402
from ..utils import dump_json, EXPERIMENT_ROOT, OUTPUT_DIR  # noqa: E402

REPAIR_DIR = OUTPUT_DIR.with_name("repair_no_retrain")
DELTAS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)


def per_sample_geometry(split, ctx) -> list[dict]:
    """A: statistics on the actual training/validation/test star vertices."""
    rows = []
    for i in range(split.n):
        hs = ctx.halfspaces[i]
        gauge = Gauge(hs)
        star = np.asarray(split.arrays["star_vertices"][i], dtype=np.float64)
        latent = np.asarray(split.arrays["latent_vertices"][i], dtype=np.float64)
        u = star - hs.center
        z_rel = latent - hs.center
        r_x = np.linalg.norm(u, axis=1)
        r_z = np.linalg.norm(z_rel, axis=1)
        g = np.atleast_1d(gauge.gauge_points(star))
        jac = gauge.jacobian_inverse(star)                 # (10, 2, 2)
        sv = np.linalg.svd(jac, compute_uv=False)          # (10, 2)
        cond = sv[:, 0] / np.maximum(sv[:, 1], 1e-300)
        gap = np.atleast_1d(gauge.face_gaps(u))            # distance to the active-face switch
        with np.errstate(invalid="ignore", divide="ignore"):
            gain_from_ratio = np.where(r_x > 1e-12, r_z / np.maximum(r_x, 1e-12), np.nan)
        gain_theory = 1.0 / (1.0 - g)
        rows.append({
            "sample_id": str(split.arrays["sample_id"][i]),
            "edge_count": int(split.arrays["edge_count"][i]),
            "alpha": float(split.arrays["star_controls"][i][1]),
            "max_g_over_vertices": float(g.max()),
            "alpha_minus_max_g": float(split.arrays["star_controls"][i][1] - g.max()),
            "min_gauge_complement": float((1.0 - g).min()),
            "mean_radial_gain": float(np.nanmean(gain_from_ratio)),
            "max_radial_gain": float(np.nanmax(gain_from_ratio)),
            "mean_radial_gain_theory": float(gain_theory.mean()),
            "max_radial_gain_theory": float(gain_theory.max()),
            "rel_err_gain_vs_theory": float(
                np.nanmax(np.abs(gain_from_ratio - gain_theory) / gain_theory)),
            "mean_sigma_max": float(sv[:, 0].mean()),
            "max_sigma_max": float(sv[:, 0].max()),
            "mean_condition_number": float(cond.mean()),
            "max_condition_number": float(cond.max()),
            "min_face_gap_rel": float((gap / np.maximum(np.abs(g), 1e-12)).min()),
            "mean_latent_norm_rel": float(r_z.mean()),
            "mean_physical_norm_rel": float(r_x.mean()),
            "latent_norm_abs_mean": float(np.linalg.norm(latent, axis=1).mean()),
            "center_norm": float(np.linalg.norm(hs.center)),
            "inradius": float(hs.inradius),
        })
    return rows


def boundary_stress(ctx, sample_ids, deltas=DELTAS) -> list[dict]:
    """B: artificial interior points with g = 1 - delta, growing towards the wall."""
    rows = []
    n_rays = 64
    th = np.linspace(0.0, 2 * np.pi, n_rays, endpoint=False)
    dirs = np.stack([np.cos(th), np.sin(th)], axis=1)
    for i in range(len(ctx)):
        hs = ctx.halfspaces[i]
        gauge = Gauge(hs)
        r = hs.ray_distances(dirs)
        for delta in deltas:
            pts = hs.center + ((1.0 - delta) * r)[:, None] * dirs  # g = 1 - delta on each ray
            jac = gauge.jacobian_inverse(pts)
            sv = np.linalg.svd(jac, compute_uv=False)
            cond = sv[:, 0] / np.maximum(sv[:, 1], 1e-300)
            g_pts = np.atleast_1d(gauge.gauge_points(pts))
            rows.append({
                "sample_id": str(sample_ids[i]) if sample_ids is not None else str(i),
                "delta": delta,
                "mean_g": float(g_pts.mean()),
                "max_g": float(g_pts.max()),
                "mean_radial_gain": float((1.0 / (1.0 - g_pts)).mean()),
                "max_radial_gain": float((1.0 / (1.0 - g_pts)).max()),
                "mean_sigma_max": float(sv[:, 0].mean()),
                "max_sigma_max": float(sv[:, 0].max()),
                "mean_condition_number": float(cond.mean()),
                "max_condition_number": float(cond.max()),
                "latent_norm_rel_mean": float(
                    np.linalg.norm(gauge.inverse(pts) - hs.center, axis=1).mean()),
            })
    return rows


def _summary(rows: list[dict], keys) -> dict:
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            continue
        out[k] = {"min": float(vals.min()), "p50": float(np.percentile(vals, 50)),
                  "p95": float(np.percentile(vals, 95)), "p99": float(np.percentile(vals, 99)),
                  "max": float(vals.max()), "mean": float(vals.mean())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2 corrected latent geometry")
    ap.add_argument("--dataset", default=str(OUTPUT_DIR / "data" / "dataset_20261203_181659"))
    ap.add_argument("--splits", default="train,val,test,ood")
    ap.add_argument("--limit", type=int, default=None, help="cap samples per split")
    ap.add_argument("--outdir", default=str(REPAIR_DIR / "latent_analysis"))
    args = ap.parse_args(argv)

    outdir = Path(args.outdir).resolve()
    (outdir / "plots").mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    stress_rows: list[dict] = []
    per_split: dict[str, dict] = {}
    keys = ("max_g_over_vertices", "alpha_minus_max_g", "min_gauge_complement",
            "mean_radial_gain", "max_radial_gain", "mean_sigma_max", "max_sigma_max",
            "mean_condition_number", "max_condition_number", "rel_err_gain_vs_theory",
            "min_face_gap_rel", "mean_latent_norm_rel", "mean_physical_norm_rel",
            "latent_norm_abs_mean")
    for name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        path = Path(args.dataset) / f"{name}.npz"
        if not path.exists():
            continue
        split = load_split(path)
        if args.limit:
            split = split.subset(np.arange(min(args.limit, split.n)))
        ctx = DecodeContext.from_split(split)
        rows = per_sample_geometry(split, ctx)
        for r in rows:
            r["split"] = name
        all_rows.extend(rows)
        per_split[name] = {"n": len(rows), **_summary(rows, keys),
                           "identity_max_g_equals_alpha": {
                               "max_abs_deviation": float(max(abs(r["alpha_minus_max_g"]) for r in rows)),
                               "all_within_1e_8": bool(all(abs(r["alpha_minus_max_g"]) < 1e-8 for r in rows)),
                           }}
        if name == "test":
            ids = [str(x) for x in split.arrays["sample_id"]]
            stress = boundary_stress(ctx, ids)
            stress_rows.extend(stress)
        print(f"[latent] {name}: n={len(rows)} "
              f"max_g={per_split[name]['max_g_over_vertices']['max']:.4f} "
              f"G_rad mean={per_split[name]['mean_radial_gain']['mean']:.3f} "
              f"max={per_split[name]['max_radial_gain']['max']:.3f} | "
              f"sigma_max max={per_split[name]['max_sigma_max']['max']:.3f} | "
              f"kappa max={per_split[name]['max_condition_number']['max']:.3f}")

    # ---------------- CSV
    cols = ["split"] + [k for k in all_rows[0] if k != "split"] if all_rows else ["split"]
    with (outdir / "latent_geometry_per_sample.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(all_rows)
    stress_cols = list(stress_rows[0].keys()) if stress_rows else ["delta"]
    with (outdir / "boundary_stress.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=stress_cols)
        writer.writeheader()
        writer.writerows(stress_rows)

    # ---------------- summary
    stress_summary = {}
    for delta in DELTAS:
        sel = [r for r in stress_rows if abs(r["delta"] - delta) < 1e-15]
        if sel:
            stress_summary[f"{delta:g}"] = {
                "mean_radial_gain": float(np.mean([r["mean_radial_gain"] for r in sel])),
                "max_radial_gain": float(np.max([r["max_radial_gain"] for r in sel])),
                "mean_sigma_max": float(np.mean([r["mean_sigma_max"] for r in sel])),
                "max_sigma_max": float(np.max([r["max_sigma_max"] for r in sel])),
                "mean_condition_number": float(np.mean([r["mean_condition_number"] for r in sel])),
                "max_condition_number": float(np.max([r["max_condition_number"] for r in sel])),
                "latent_norm_rel_mean": float(np.mean([r["latent_norm_rel_mean"] for r in sel])),
            }
    alpha_bounds = {
        "alpha_range_in_data": [float(min(r["alpha"] for r in all_rows)),
                                float(max(r["alpha"] for r in all_rows))],
        "theoretical_gain_upper_bound_from_alpha": float(
            1.0 / max(1e-12, 1.0 - max(r["alpha"] for r in all_rows))),
        "observed_max_radial_gain": float(max(r["max_radial_gain"] for r in all_rows)),
        "note": ("Train/val/test/ood targets use alpha in [0.55, 0.85]; the 1/(1-alpha) bound is "
                 "therefore ~6.67 and is a *bound*, not an observed value. Near-boundary values in "
                 "boundary_stress.csv are artificial probes (g = 1 - delta) and must not be used to "
                 "explain the error on training-distribution targets."),
    }
    summary = {
        "coordinate_basis": {
            "latent_vertices": "absolute canvas coordinates",
            "radial_gain_definition": "|z - c| / |x - c| = 1 / (1 - g_P(x - c))",
            "bug_fixed": ("the previous round compared |z| (absolute) with |x - c| (centre-relative), "
                          "overstating the amplification; all quantities here are centre-relative"),
        },
        "splits": per_split,
        "boundary_stress": stress_summary,
        "alpha_bounds": alpha_bounds,
        "rho": RHO,
    }
    dump_json(summary, outdir / "latent_geometry_summary.json")

    # ---------------- plots
    def hist(key, fname, xlabel, logx=False):
        vals = np.array([r[key] for r in all_rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        ax.hist(vals, bins=80, color="#4c72b0")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("count")
        if logx:
            ax.set_xscale("log")
        ax.set_title(f"{key}: p50={np.percentile(vals, 50):.3f} "
                     f"p99={np.percentile(vals, 99):.3f} max={vals.max():.3f}", fontsize=9)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / "plots" / fname, dpi=140, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    hist("mean_radial_gain", "radial_gain_hist.png", "mean radial gain 1/(1-g)")
    hist("max_sigma_max", "sigma_max_hist.png", "max sigma_max(J_F^-1)")
    hist("mean_condition_number", "condition_number_hist.png", "mean condition number")
    hist("min_gauge_complement", "gauge_complement_hist.png", "min (1 - g) over the 10 vertices")
    hist("min_face_gap_rel", "face_gap_hist.png", "min relative distance to an active-face switch",
         logx=True)

    if stress_rows:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
        for ax, key, label in ((axes[0], "mean_radial_gain", "radial gain 1/(1-g)"),
                               (axes[1], "max_sigma_max", "sigma_max(J_F^-1)"),
                               (axes[2], "mean_condition_number", "condition number")):
            ys = [stress_summary.get(f"{d:g}", {}).get(key, np.nan) for d in DELTAS]
            ax.plot(DELTAS, ys, marker="o")
            ax.set_xscale("log")
            ax.invert_xaxis()
            ax.set_xlabel("delta  (g = 1 - delta, towards the wall)")
            ax.set_ylabel(label, fontsize=8)
            ax.grid(alpha=0.3)
        fig.suptitle("B. artificial near-boundary probes (NOT training-distribution targets)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(outdir / "plots" / "boundary_stress.png", dpi=140, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)

    print(f"\n[latent] identity max_k g == alpha: "
          f"max deviation {min(v['identity_max_g_equals_alpha']['max_abs_deviation'] for v in per_split.values()):.3e}")
    print("[latent] boundary stress (mean radial gain): " +
          ", ".join(f"delta={k}: {v['mean_radial_gain']:.1f}"
                    for k, v in sorted(stress_summary.items(), key=lambda kv: -float(kv[0]))))
    print(f"[latent] -> {outdir.relative_to(EXPERIMENT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
