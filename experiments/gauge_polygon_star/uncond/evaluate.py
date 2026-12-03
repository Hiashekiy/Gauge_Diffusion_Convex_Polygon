"""Phase 4: evaluation of the unconditional models on held-out polygons.

Design (plan §9-§11):
* generation is unconditional, so there is **no per-sample RMSE against a
  specified (theta, alpha) core**; everything is distributional;
* the Gauge model's samples are decoded with the *unmodified* forward map of each
  held-out polygon (one batch per polygon), and the raw model's samples are checked
  against those polygons without any projection;
* metrics: Gauge-space distribution distance (energy distance / MMD / moments),
  physical shape validity and feature distributions, safety (vertex + dense
  outline), diversity, per-polygon rows, cluster bootstrap over ``polygon_id``.

    python -m experiments.gauge_polygon_star.uncond.evaluate
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

from ..evaluation.metrics import polygon_signed_area, sample_outline, self_intersection_count  # noqa: E402
from ..geometry.gauge import Gauge  # noqa: E402
from ..geometry.halfspace import Halfspaces  # noqa: E402
from ..utils import dump_json, EXPERIMENT_ROOT, OUTPUT_DIR  # noqa: E402
from .sample import load_uncond, sample_unconditional  # noqa: E402

ABLATION_DIR = OUTPUT_DIR.with_name("unconditional_gauge_ablation")


# ---------------------------------------------------------------- distributions
def energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    """2 E|x-y| - E|x-x'| - E|y-y'| (0 for identical distributions)."""
    d_xy = cdist(x, y).mean()
    d_xx = cdist(x, x).mean()
    d_yy = cdist(y, y).mean()
    return float(2.0 * d_xy - d_xx - d_yy)


def mmd_rbf(x: np.ndarray, y: np.ndarray) -> float:
    z = np.concatenate([x, y], axis=0)
    d2 = cdist(z, z, "sqeuclidean")
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    k = np.exp(-d2 / (2.0 * med))
    n = len(x)
    kxx = k[:n, :n].mean()
    kyy = k[n:, n:].mean()
    kxy = k[:n, n:].mean()
    return float(kxx + kyy - 2 * kxy)


def moment_gap(x: np.ndarray, y: np.ndarray) -> dict:
    return {
        "mean_abs_gap": float(np.abs(x.mean(0) - y.mean(0)).mean()),
        "std_abs_gap": float(np.abs(x.std(0) - y.std(0)).mean()),
        "cov_rel_frobenius": float(
            np.linalg.norm(np.cov(x, rowvar=False) - np.cov(y, rowvar=False))
            / max(np.linalg.norm(np.cov(y, rowvar=False)), 1e-12)),
    }


# ---------------------------------------------------------------- shape features
def shape_features(stars: np.ndarray) -> dict[str, np.ndarray]:
    """Polygon-independent shape descriptors of 10-vertex stars."""
    n = stars.shape[0]
    area = np.zeros(n)
    validity = np.zeros(n)
    alternation = np.zeros(n)
    outer_r = np.zeros(n)
    inner_r = np.zeros(n)
    direction = np.zeros(n)
    for i in range(n):
        s = stars[i]
        area[i] = abs(polygon_signed_area(s))
        validity[i] = float(self_intersection_count(s) == 0)
        c = s.mean(axis=0)
        r = np.linalg.norm(s - c, axis=1)
        outer_r[i] = r[0::2].mean()
        inner_r[i] = r[1::2].mean()
        alternation[i] = float(np.all(r[0::2] > r[1::2]))
        direction[i] = float(np.rad2deg(np.arctan2(*(s[0] - c)[::-1])))
    return {
        "area": area, "valid_simple": validity, "alternating": alternation,
        "outer_radius": outer_r, "inner_outer_ratio": inner_r / np.maximum(outer_r, 1e-12),
        "direction_deg": direction,
    }


def safety_against_polygon(stars: np.ndarray, hs: Halfspaces,
                           outline_per_edge: int = 4) -> dict:
    """Vertex + dense-outline violation of generated stars against one polygon."""
    m = hs.m
    n = stars.shape[0]
    v_viol = np.zeros(n)
    o_viol = np.zeros(n)
    margin = np.zeros(n)
    for i in range(n):
        margins = np.asarray(hs.signed_margins(stars[i]))
        v_viol[i] = max(0.0, -margins.min())
        margin[i] = margins.min()
        outline = sample_outline(stars[i], outline_per_edge)
        o_viol[i] = max(0.0, -np.asarray(hs.signed_margins(outline)).min())
    return {"vertex_violation_px": v_viol, "outline_violation_px": o_viol,
            "min_margin_px": margin}


def halfspaces_of(split, i: int) -> Halfspaces:
    m = int(split.arrays["edge_count"][i])
    return Halfspaces(
        normals=np.asarray(split.arrays["halfspace_normals"][i, :m]),
        offsets=np.asarray(split.arrays["halfspace_offsets"][i, :m]),
        center=np.asarray(split.arrays["gauge_center"][i]),
        inradius=float(split.arrays["inradius"][i]),
    )


# ---------------------------------------------------------------- bootstrap
def cluster_bootstrap(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000,
                      seed: int = 0) -> dict:
    """Bootstrap the mean by resampling **polygon ids** (not samples)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    means = {g: float(values[groups == g].mean()) for g in uniq}
    arr = np.array([means[g] for g in uniq])
    boot = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return {"mean": float(arr.mean()), "ci95": [float(np.percentile(boot, 2.5)),
                                                float(np.percentile(boot, 97.5))],
            "n_clusters": int(arr.size)}


# ---------------------------------------------------------------- main
def evaluate_method(method: str, ckpt: Path, dataset: Path, split_name: str,
                    steps: int, device: str, seed: int = 0) -> dict:
    bundle = load_uncond(ckpt, device)
    split = __import__("experiments.gauge_polygon_star.data.dataset", fromlist=["load_split"]).load_split(
        dataset / f"{split_name}.npz")
    poly_ids = np.asarray(split.arrays["polygon_id"])
    uniq_polys = list(dict.fromkeys(poly_ids.tolist()))
    counts = np.array([int((poly_ids == p).sum()) for p in uniq_polys])
    if counts.min() != counts.max():
        raise RuntimeError(f"ragged per-polygon counts {counts.min()}..{counts.max()}; the "
                           "chunked decoding assumes a uniform count")
    per_poly = int(counts[0])
    rng = np.random.default_rng(seed)

    # samples in the model space: Gauge latent (absolute coords) or physical stars
    gen_samples = sample_unconditional(bundle, n=len(uniq_polys) * per_poly, steps=steps,
                                          seed=seed)
    feats_gen = shape_features(gen_samples) if method == "raw" else None
    rows, decoded, violations = [], [], []
    for k, pid in enumerate(uniq_polys):
        idx = np.where(poly_ids == pid)[0]
        hs = halfspaces_of(split, idx[0])
        chunk = gen_samples[k * per_poly:(k + 1) * per_poly]
        if method == "gauge":
            stars = Gauge(hs).forward(chunk)          # unmodified forward map
        else:
            stars = chunk                             # physical output, no projection
        decoded.append(stars)
        saf = safety_against_polygon(stars, hs)
        feats = shape_features(stars)
        real = np.asarray(split.arrays["star_vertices"][idx], dtype=np.float64)
        real_feats = shape_features(real)
        violations.append(saf)
        rows.append({
            "polygon_id": pid, "edge_count": int(split.arrays["edge_count"][idx[0]]),
            "n_samples": int(stars.shape[0]),
            "vertex_violation_rate": float(np.mean(saf["vertex_violation_px"] > 1e-9)),
            "outline_violation_rate": float(np.mean(saf["outline_violation_px"] > 1e-9)),
            "max_violation_px": float(max(saf["vertex_violation_px"].max(),
                                          saf["outline_violation_px"].max())),
            "min_margin_px": float(saf["min_margin_px"].min()),
            "gen_area_mean": float(feats["area"].mean()),
            "real_area_mean": float(real_feats["area"].mean()),
            "gen_outer_r_mean": float(feats["outer_radius"].mean()),
            "real_outer_r_mean": float(real_feats["outer_radius"].mean()),
            "gen_ratio_mean": float(feats["inner_outer_ratio"].mean()),
            "real_ratio_mean": float(real_feats["inner_outer_ratio"].mean()),
            "valid_rate": float(feats["valid_simple"].mean()),
            "area_energy_distance": energy_distance(feats["area"][:, None],
                                                    real_feats["area"][:, None]),
            "shape_energy_distance": energy_distance(
                np.stack([feats["outer_radius"], feats["inner_outer_ratio"],
                          feats["area"] / max(feats["area"].mean(), 1e-9)], axis=1),
                np.stack([real_feats["outer_radius"], real_feats["inner_outer_ratio"],
                          real_feats["area"] / max(real_feats["area"].mean(), 1e-9)], axis=1)),
        })

    stars_all = np.concatenate(decoded, axis=0)
    vertex_v = np.concatenate([v["vertex_violation_px"] for v in violations])
    outline_v = np.concatenate([v["outline_violation_px"] for v in violations])
    margin_all = np.concatenate([v["min_margin_px"] for v in violations])
    feats_gen = shape_features(stars_all)
    real_stars = np.asarray(split.arrays["star_vertices"], dtype=np.float64)
    feats_real = shape_features(real_stars)

    groups = np.repeat(np.array(uniq_polys), per_poly)
    worst = np.maximum(vertex_v, outline_v)
    safety = {
        "method": method, "split": split_name, "n_samples": int(stars_all.shape[0]),
        "n_polygons": len(uniq_polys),
        "vertex_violation_rate": float(np.mean(vertex_v > 1e-9)),
        "outline_violation_rate": float(np.mean(outline_v > 1e-9)),
        "max_violation_px": float(worst.max()),
        "p99_violation_px": float(np.percentile(worst, 99)),
        "min_margin_px": float(margin_all.min()),
        "mean_margin_px": float(margin_all.mean()),
        "nan_or_inf_rate": float(np.mean(~np.isfinite(stars_all))),
        "decode_failures": 0,
        "clustered_vertex_violation_rate": cluster_bootstrap(
            (vertex_v > 1e-9).astype(float), groups),
        "clustered_min_margin_mean": cluster_bootstrap(margin_all, groups),
        "post_processing": "none (no projection, no clipping)",
    }
    poly_area_gen = np.array([r["gen_area_mean"] for r in rows])
    shape = {
        "method": method, "split": split_name,
        "valid_simple_rate": float(feats_gen["valid_simple"].mean()),
        "alternating_rate": float(feats_gen["alternating"].mean()),
        "area_mean_gen": float(feats_gen["area"].mean()),
        "area_mean_real": float(feats_real["area"].mean()),
        "area_std_gen": float(feats_gen["area"].std()),
        "outer_radius_mean_gen": float(feats_gen["outer_radius"].mean()),
        "outer_radius_mean_real": float(feats_real["outer_radius"].mean()),
        "inner_outer_ratio_mean_gen": float(feats_gen["inner_outer_ratio"].mean()),
        "inner_outer_ratio_mean_real": float(feats_real["inner_outer_ratio"].mean()),
        "rho_reference": 0.3819660112501051,
        "direction_std_deg": float(feats_gen["direction_deg"].std()),
        "direction_std_real_deg": float(feats_real["direction_deg"].std()),
        "feature_energy_distance": {
            k: energy_distance(np.asarray(feats_gen[k], dtype=float)[:, None],
                               np.asarray(feats_real[k], dtype=float)[:, None])
            for k in ("area", "outer_radius", "inner_outer_ratio", "direction_deg")
        },
        "clustered_area_mean": cluster_bootstrap(
            poly_area_gen, np.array(uniq_polys)),
    }
    # Gauge-space distribution fit (only meaningful for the Gauge model)
    dist = {}
    if method == "gauge":
        real_z = np.asarray(split.arrays["latent_vertices"], dtype=np.float64).reshape(split.n, -1)
        gen_z = np.asarray(gen_samples, dtype=np.float64).reshape(-1, 20)
        dist = {
            "space": "gauge (absolute canvas coordinates)",
            "energy_distance": energy_distance(gen_z, real_z),
            "mmd_rbf": mmd_rbf(gen_z, real_z),
            **moment_gap(gen_z, real_z),
            "gen_norm_mean": float(np.linalg.norm(gen_z, axis=1).mean()),
            "real_norm_mean": float(np.linalg.norm(real_z, axis=1).mean()),
        }
    # diversity on a 200-sample subsample: pairwise distance of the 20-D vertices
    sub = stars_all[np.random.default_rng(0).choice(len(stars_all),
                                                    size=min(200, len(stars_all)), replace=False)]
    flat = sub.reshape(len(sub), -1)
    d = cdist(flat, flat)
    iu = np.triu_indices(len(sub), k=1)
    nn_to_real = np.sort(cdist(stars_all.reshape(len(stars_all), -1),
                               real_stars.reshape(len(real_stars), -1)), axis=1)[:, 0]
    diversity = {
        "method": method,
        "mean_pairwise_rmse_px": float(np.sqrt((d[iu] ** 2).mean())),
        "repeat_rate_1e-3": float(np.mean(d[iu] < 1e-3)),
        "median_nn_gap_to_real_px": float(np.median(nn_to_real)),
        "unique_area_2dp": int(np.unique(np.round(feats_gen["area"], 2)).size),
        "n_samples": int(stars_all.shape[0]),
    }

    return {"rows": rows, "safety": safety, "shape": shape, "distribution": dist,
            "diversity": diversity, "samples": stars_all,
            # one id per *sample*: consumers can pair stars[i] with sample_polygon_ids[i]
            # directly instead of re-deriving the chunking (this pairing bug produced a
            # completely misleading figure once).
            "sample_polygon_ids": np.repeat(np.array(uniq_polys), per_poly),
            "bundle": {"path": bundle.path, "seed": bundle.seed, "epoch": bundle.epoch,
                       "val_loss": bundle.val_loss},
            "polygon_ids": uniq_polys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4 evaluation of unconditional models")
    ap.add_argument("--dataset", default=str(ABLATION_DIR / "dataset"))
    ap.add_argument("--checkpoints", default=str(ABLATION_DIR / "checkpoints"))
    ap.add_argument("--outdir", default=str(ABLATION_DIR / "evaluation"))
    ap.add_argument("--splits", default="test,test_ood")
    ap.add_argument("--methods", default="gauge,raw")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir).resolve()
    (outdir / "plots").mkdir(parents=True, exist_ok=True)
    (outdir / "generated_samples").mkdir(parents=True, exist_ok=True)
    summary: dict = {"config": {"steps": args.steps, "dataset": args.dataset,
                                "checkpoints": args.checkpoints},
                     "per_method_split": {}, "reference_full_condition": None}
    all_rows = []
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for method in methods:
        for seed_dir in sorted((Path(args.checkpoints) / f"{method}_unconditional").iterdir()):
            ckpt = seed_dir / "best.pt"
            if not ckpt.exists() or int(seed_dir.name.split("_")[-1]) not in seeds:
                continue
            for split_name in [s.strip() for s in args.splits.split(",") if s.strip()]:
                res = evaluate_method(method, ckpt, Path(args.dataset), split_name,
                                      args.steps, args.device)
                key = f"{method}|seed{res['bundle']['seed']}|{split_name}"
                summary["per_method_split"][key] = {
                    "safety": res["safety"], "shape": res["shape"],
                    "distribution": res["distribution"], "diversity": res["diversity"],
                    "bundle": res["bundle"],
                }
                for row in res["rows"]:
                    row.update({"method": method, "seed": res["bundle"]["seed"],
                                "split": split_name})
                    all_rows.append(row)
                assert len(res["sample_polygon_ids"]) == len(res["samples"])
                np.savez_compressed(
                    outdir / "generated_samples" / f"{method}_seed{res['bundle']['seed']}_{split_name}.npz",
                    stars=res["samples"], polygon_ids=res["sample_polygon_ids"],
                    unique_polygon_ids=np.array(res["polygon_ids"]))
                print(f"  {method:5s} seed{res['bundle']['seed']} {split_name:9s} "
                      f"valid {100*res['shape']['valid_simple_rate']:.1f}% "
                      f"vertex-viol {100*res['safety']['vertex_violation_rate']:.2f}% "
                      f"min-margin {res['safety']['min_margin_px']:+.2f}px "
                      f"area {res['shape']['area_mean_gen']:.0f}px² "
                      f"(real {res['shape']['area_mean_real']:.0f})", flush=True)

    with (outdir / "per_polygon.csv").open("w", newline="", encoding="utf-8") as fh:
        keys: list[str] = []
        for r in all_rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_rows)

    # reference: the existing full-condition model (not a strictly paired comparison)
    ref = sorted((OUTPUT_DIR / "eval").glob("evaluation_*/summary_table.json"))
    if ref:
        table = json.loads(ref[-1].read_text(encoding="utf-8"))["table"]
        summary["reference_full_condition"] = {
            "source": str(ref[-1].parent.relative_to(EXPERIMENT_ROOT)),
            "note": ("conditional generation is a different task (per-sample RMSE against a "
                     "specified theta/alpha); quoted only as a conditional-capability reference"),
            "rows": table,
        }
    dump_json(summary, outdir / "distribution_metrics.json")
    print(f"[evaluate] -> {outdir.relative_to(EXPERIMENT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
