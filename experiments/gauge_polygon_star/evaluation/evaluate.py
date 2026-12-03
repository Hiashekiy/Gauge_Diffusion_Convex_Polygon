"""Phase D evaluation: IID / OOD / user-polygon comparison of the three methods.

Produces
    per_sample_<split>.csv     raw per-sample metrics (every method x seed)
    summary.json               aggregate report
    summary.csv                method x split table
    failure_cases.json         worst samples per method/split (never only successes)
    figures/*.png              qualitative grids incl. worst cases, curves, bars
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from ..data.dataset import SplitData, load_split
from ..diffusion.methods import (
    DecodeContext,
    METHOD_LABELS,
    METHODS,
    decode,
)
from ..diffusion.sample import Bundle, load_bundle, sample_conditions
from ..geometry.gauge import Gauge
from ..geometry.polygon import CANVAS_SIZE, canonicalize_polygon
from ..geometry.star_generator import RHO, generate_star
from ..utils import dump_json, git_sha, make_run_dir, OUTPUT_DIR, python_environment, sha256_file
from .metrics import MetricAccumulator, safety_metrics, shape_metrics, summarize


# --------------------------------------------------------------------------
def load_runs(runs_root: Path) -> dict[str, list[Path]]:
    """Map trained method -> sorted list of run directories containing best.pt."""
    found: dict[str, list[Path]] = {}
    for ckpt in sorted(Path(runs_root).glob("*/best.pt")):
        run = ckpt.parent
        method = run.name.split("_s")[0]
        found.setdefault(method, []).append(run)
    for method in found:
        found[method].sort(key=lambda p: p.name)
    return found


def find_best_run(runs_dir: Path, family: str) -> Path | None:
    """Checkpoint of the seed with the lowest validation loss for one method family.

    Reads ``summary.json`` when the run has finished, and falls back to the
    ``val_loss`` stored inside the checkpoint while training is still running.
    """
    best = None
    for ckpt in sorted(Path(runs_dir).glob(f"{family}_s*/best.pt")):
        summary = ckpt.parent / "summary.json"
        val = None
        if summary.exists():
            try:
                val = float(json.loads(summary.read_text(encoding="utf-8"))["best_val_loss"])
            except Exception:
                val = None
        if val is None:
            import torch

            try:
                val = float(torch.load(ckpt, map_location="cpu", weights_only=False)["val_loss"])
            except Exception:
                continue
        if best is None or val < best[0]:
            best = (val, ckpt)
    return best[1] if best else None


def iid_mask(split: SplitData, train: SplitData) -> tuple[np.ndarray, dict]:
    """Samples inside the empirical support of the training distribution."""
    a, tr = split.arrays, train.arrays
    edge = a["edge_count"]
    tr_edge_lo = int(tr["edge_count"].min())
    tr_edge_hi = int(tr["edge_count"].max())
    aspect_cap = float(np.percentile(tr["aspect_ratio"], 99.5))
    inradius_floor = float(np.percentile(tr["inradius"], 0.5))
    tau_cap = float(np.percentile(tr["tau"], 99.5))
    mask = (
        (edge >= tr_edge_lo)
        & (edge <= tr_edge_hi)
        & (a["aspect_ratio"] <= aspect_cap)
        & (a["inradius"] >= inradius_floor)
        & (a["tau"] <= tau_cap)
    )
    return mask, {
        "edge_range": [tr_edge_lo, tr_edge_hi],
        "aspect_cap_p99_5": aspect_cap,
        "inradius_floor_p0_5": inradius_floor,
        "tau_cap_p99_5": tau_cap,
        "n_iid": int(mask.sum()),
        "n_ood": int((~mask).sum()),
    }


def evaluate_predictions(
    split: SplitData,
    stars: np.ndarray,
    ctx: DecodeContext,
    tolerange_px: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Per-sample safety + shape metrics for one prediction set."""
    acc = MetricAccumulator()
    gt_all = np.asarray(split.arrays["star_vertices"], dtype=np.float64)
    for i in range(stars.shape[0]):
        hs = ctx.halfspaces[i]
        gauge = Gauge(hs)
        m = int(split.arrays["edge_count"][i])
        row = {}
        row.update(
            safety_metrics(
                hs.normals[:m], hs.offsets[:m], hs, gauge, stars[i], tol_px=tolerange_px
            )
        )
        row.update(shape_metrics(stars[i], gt_all[i], RHO))
        acc.add(row)
    return acc.to_arrays()


# --------------------------------------------------------------------------
def benchmark_map_costs(ctx: DecodeContext, n: int = 2000) -> dict:
    """Timing of the gauge forward map, its inverse and the projection."""
    n = min(n, len(ctx))
    stars = []
    for i in range(n):
        star = generate_star(Gauge(ctx.halfspaces[i]), 0.3, 0.8, min_radius=0.0)
        stars.append(star.vertices)
    stars = np.asarray(stars)
    t0 = time.perf_counter()
    for i in range(n):
        Gauge(ctx.halfspaces[i]).forward(stars[i])
    t_fwd = time.perf_counter() - t0
    t0 = time.perf_counter()
    for i in range(n):
        Gauge(ctx.halfspaces[i]).inverse(stars[i])
    t_inv = time.perf_counter() - t0
    from ..geometry.polygon import project_points_to_polygon

    t0 = time.perf_counter()
    for i in range(n):
        project_points_to_polygon(ctx.polygons[i], stars[i])
    t_proj = time.perf_counter() - t0
    t0 = time.perf_counter()
    for i in range(n):
        hs = ctx.halfspaces[i]
        safety_metrics(hs.normals, hs.offsets, hs, Gauge(hs), stars[i])
    t_safety = time.perf_counter() - t0
    return {
        "n_benchmark": n,
        "forward_map_ms_per_sample": 1000 * t_fwd / n,
        "inverse_map_ms_per_sample": 1000 * t_inv / n,
        "projection_ms_per_sample": 1000 * t_proj / n,
        "safety_check_ms_per_sample": 1000 * t_safety / n,
    }


# --------------------------------------------------------------------------
def load_user_polygons(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    canvas = data.get("canvas_size", CANVAS_SIZE)
    canvas_size = float(canvas[0]) if isinstance(canvas, (list, tuple)) else float(canvas)
    out = []
    for entry in data["polygons"]:
        poly = canonicalize_polygon(entry["vertices"], canvas_size=canvas_size)
        theta = float(entry["theta_deg"]) * np.pi / 180.0
        alpha = float(entry["alpha"])
        star = generate_star(poly.to_gauge(), theta, alpha, min_radius=0.0)
        out.append({"id": entry["id"], "poly": poly, "theta": theta, "alpha": alpha, "star": star})
    return out


def user_split_from_polygons(items: list[dict], canvas_size: float = CANVAS_SIZE) -> SplitData:
    """Pack user polygons into a SplitData-compatible structure (conditions from geometry)."""
    from ..data.dataset import build_condition_single

    n = len(items)
    m_max = 32
    arrays: dict[str, np.ndarray] = {
        "polygon_vertices": np.zeros((n, m_max, 2)),
        "halfspace_normals": np.zeros((n, m_max, 2)),
        "halfspace_offsets": np.zeros((n, m_max)),
        "halfspace_d": np.zeros((n, m_max)),
        "gauge_center": np.zeros((n, 2)),
        "inradius": np.zeros(n),
        "edge_count": np.zeros(n, dtype=np.int64),
        "star_controls": np.zeros((n, 3)),
        "star_vertices": np.zeros((n, 10, 2)),
        "latent_vertices": np.zeros((n, 10, 2)),
        "polygon_area": np.zeros(n),
        "aspect_ratio": np.zeros(n),
        "irregularity": np.zeros(n),
        "tau": np.full(n, np.nan),
        "min_boundary_margin": np.zeros(n),
        "max_latent_norm": np.zeros(n),
        "outer_radius": np.zeros(n),
        "star_area": np.zeros(n),
        "sample_id": np.array([str(item["id"]) for item in items]),
    }
    edge_feats = np.zeros((n, m_max, 3), dtype=np.float32)
    edge_mask = np.zeros((n, m_max), dtype=bool)
    glob = np.zeros((n, 8), dtype=np.float32)
    for i, item in enumerate(items):
        poly, star = item["poly"], item["star"]
        hs = poly.to_halfspaces()
        srt = hs.sorted_by_normal_angle()
        m = poly.m
        arrays["polygon_vertices"][i, :m] = poly.vertices
        arrays["halfspace_normals"][i, :m] = srt.normals
        arrays["halfspace_offsets"][i, :m] = srt.offsets
        arrays["halfspace_d"][i, :m] = srt.d
        arrays["gauge_center"][i] = hs.center
        arrays["inradius"][i] = hs.inradius
        arrays["edge_count"][i] = m
        arrays["star_controls"][i] = [item["theta"], item["alpha"], RHO]
        arrays["star_vertices"][i] = star.vertices
        arrays["latent_vertices"][i] = Gauge(hs).inverse(star.vertices)
        arrays["polygon_area"][i] = poly.area()
        arrays["aspect_ratio"][i] = float(poly.meta.get("aspect_ratio", np.nan))
        arrays["irregularity"][i] = float(poly.meta.get("irregularity", np.nan))
        arrays["min_boundary_margin"][i] = float(np.atleast_2d(hs.signed_margins(star.vertices)).min())
        latent = arrays["latent_vertices"][i]
        arrays["max_latent_norm"][i] = float(np.linalg.norm(latent, axis=1).max())
        arrays["outer_radius"][i] = float(star.outer_radius)
        arrays["star_area"][i] = float(star.area())
        cond = build_condition_single(poly, item["theta"], item["alpha"], canvas_size)
        edge_feats[i] = cond["edge_feats"][0]
        edge_mask[i] = cond["edge_mask"][0]
        glob[i] = cond["globals"][0]
    import torch

    return SplitData(
        name="user",
        arrays=arrays,
        edge_feats=torch.from_numpy(edge_feats),
        edge_mask=torch.from_numpy(edge_mask),
        globals=torch.from_numpy(glob),
        canvas_size=canvas_size,
    )


# --------------------------------------------------------------------------
def run_method(
    bundle: Bundle,
    method: str,
    split: SplitData,
    steps: int,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, dict, float]:
    """Sample + decode for one method on one split. Returns (stars, decode report, seconds)."""
    t0 = time.perf_counter()
    z_norm = sample_conditions(
        bundle, split.edge_feats, split.edge_mask, split.globals,
        steps=steps, batch_size=batch_size, seed=seed,
    )
    t_sample = time.perf_counter() - t0
    ctx = DecodeContext.from_split(split)
    t0 = time.perf_counter()
    stars, report = decode(method, z_norm, bundle.scaler, ctx)
    t_decode = time.perf_counter() - t0
    report["sampling_s"] = t_sample
    report["decode_s"] = t_decode
    report["ms_per_sample_sampling"] = 1000 * t_sample / split.n
    report["ms_per_sample_decode"] = 1000 * t_decode / split.n
    return stars, report, t_sample + t_decode


def user_polygon_novelty(items: list[dict], train: SplitData, n_sample: int = 3000,
                         rng: np.random.Generator | None = None) -> dict:
    """Closest distance from every user polygon to the training polygons.

    Uses a symmetric Chamfer distance between densely sampled outlines, so a
    "very similar" training polygon would show up as a small distance.
    """
    from scipy.spatial.distance import cdist
    from .metrics import sample_outline

    rng = rng or np.random.default_rng(0)
    a = train.arrays
    n = min(n_sample, train.n)
    idx = rng.choice(train.n, size=n, replace=False)
    train_outlines = []
    for i in idx:
        m = int(a["edge_count"][i])
        train_outlines.append(sample_outline(a["polygon_vertices"][i][:m], 10))
    per_user = []
    for item in items:
        u = sample_outline(item["poly"].vertices, 10)
        best = np.inf
        for t in train_outlines:
            d = cdist(u, t)
            chamfer = 0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean())
            best = min(best, float(chamfer))
        per_user.append({"id": item["id"], "min_chamfer_to_train_px": best})
    vals = np.array([p["min_chamfer_to_train_px"] for p in per_user])
    return {
        "per_polygon": per_user,
        "min_px": float(vals.min()),
        "median_px": float(np.median(vals)),
        "n_train_sampled": n,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate the three methods")
    ap.add_argument("--dataset", required=True, help="dataset directory")
    ap.add_argument("--runs", required=True, help="directory containing training runs")
    ap.add_argument("--user-polygons", default=None)
    ap.add_argument("--splits", default="test,ood")
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps")
    ap.add_argument("--seed", type=int, default=777, help="sampling seed")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="cap samples per split (debug)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    from ..utils import PACKAGE_ROOT

    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_DIR / "eval", "evaluation")
    (outdir / "figures").mkdir(parents=True, exist_ok=True)
    print(f"[eval] -> {outdir}")

    dataset_dir = Path(args.dataset)
    canvas_size = 128.0
    meta = json.loads((dataset_dir / "meta.json").read_text(encoding="utf-8"))
    canvas_size = float(meta.get("canvas_size", 128.0))
    train_split = load_split(dataset_dir / "train.npz", canvas_size)
    runs = load_runs(Path(args.runs))
    print(f"[eval] runs found: " + ", ".join(f"{k}={len(v)}" for k, v in runs.items()))

    splits: dict[str, SplitData] = {}
    for name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if name == "user":
            continue  # built from the hand-authored polygon file below
        sp = load_split(dataset_dir / f"{name}.npz", canvas_size)
        if args.limit:
            sp = sp.subset(np.arange(min(args.limit, sp.n)))
        splits[name] = sp

    user_path = Path(args.user_polygons) if args.user_polygons else (PACKAGE_ROOT / "data" / "user_polygons.json")
    user_items = load_user_polygons(user_path) if user_path.exists() else []
    if user_items:
        splits["user"] = user_split_from_polygons(user_items, canvas_size)
        print(f"[eval] user polygons: {len(user_items)}")
    else:
        print(f"[eval] no user polygons at {user_path}")

    report: dict = {
        "git_sha": git_sha(),
        "environment": python_environment(),
        "dataset": str(dataset_dir),
        "dataset_train_sha256": sha256_file(dataset_dir / "train.npz"),
        "ddim_steps": args.steps,
        "sampling_seed": args.seed,
        "method_labels": METHOD_LABELS,
        "rho": RHO,
        "checkpoints": {},
        "splits": {},
        "runtime": {},
    }

    # how far the hand-authored polygons are from anything in the training set
    if user_items:
        report["user_polygon_novelty"] = user_polygon_novelty(user_items, train_split)
        print(f"[eval] user polygons closest to train: min "
              f"{report['user_polygon_novelty']['min_px']:.2f} px "
              f"(median {report['user_polygon_novelty']['median_px']:.2f} px)")

    # IID / OOD partition of the test split
    subsets: dict[str, list] = {}
    if "test" in splits:
        mask, info = iid_mask(splits["test"], train_split)
        report["iid_definition"] = info
        subsets["test_iid"] = (splits["test"], np.where(mask)[0])
        subsets["test_ood_like"] = (splits["test"], np.where(~mask)[0])
        report["splits"]["test_all"] = {"n": splits["test"].n}
    if "ood" in splits:
        subsets["ood"] = (splits["ood"], np.arange(splits["ood"].n))
    if "user" in splits:
        subsets["user"] = (splits["user"], np.arange(splits["user"].n))

    per_sample_rows: list[dict] = []
    summary_rows: list[dict] = []
    failure_cases: dict = {}
    # method -> seed -> subset -> predicted stars
    predictions: dict[str, dict[int, dict[str, np.ndarray]]] = {}

    for trained in ("raw", "gauge"):
        run_dirs = runs.get(trained, [])
        if not run_dirs:
            print(f"[eval] WARNING: no runs for {trained}")
            continue
        for run_dir in run_dirs:
            ckpt = run_dir / "best.pt"
            bundle = load_bundle(ckpt, device=args.device)
            run_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            methods_for_run = ["raw", "raw_projection"] if trained == "raw" else ["gauge"]
            for method in methods_for_run:
                for subset_name, (split, idx) in subsets.items():
                    sub = split.subset(idx, name=subset_name) if idx.size != split.n else split
                    if sub.n == 0:
                        continue
                    stars, decode_report, seconds = run_method(
                        bundle, method, sub, args.steps, args.batch_size, args.seed
                    )
                    ctx = DecodeContext.from_split(sub)
                    t0 = time.perf_counter()
                    per_sample = evaluate_predictions(sub, stars, ctx)
                    metric_s = time.perf_counter() - t0
                    agg = summarize(per_sample)
                    row = {
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "seed": run_summary["seed"],
                        "run": run_dir.name,
                        "subset": subset_name,
                        "checkpoint_sha256": run_summary["checkpoint_best_sha256"],
                        "params_total": run_summary["params_total"],
                        "train_time_s": run_summary["train_time_s"],
                        "inference_time_s": seconds,
                        "inference_ms_per_sample": 1000 * seconds / sub.n,
                        "metrics_time_s": metric_s,
                        **agg,
                    }
                    summary_rows.append(row)
                    predictions.setdefault(method, {}).setdefault(run_summary["seed"], {})[
                        subset_name
                    ] = stars
                    ids = sub.arrays.get("sample_id", np.array([str(i) for i in range(sub.n)]))
                    for i in range(sub.n):
                        per_sample_rows.append(
                            {
                                "method": method,
                                "seed": run_summary["seed"],
                                "subset": subset_name,
                                "sample_id": str(ids[i]) if i < len(ids) else str(i),
                                "edge_count": int(sub.arrays["edge_count"][i]),
                                "aspect_ratio": float(sub.arrays["aspect_ratio"][i]),
                                "min_boundary_margin_px": float(per_sample["min_boundary_margin_px"][i]),
                                "max_violation_px": float(per_sample["max_violation_px"][i]),
                                "n_violating_vertices": int(per_sample["n_violating_vertices"][i]),
                                "min_gauge_complement": float(per_sample["min_gauge_complement"][i]),
                                "rmse_px": float(per_sample["rmse_px"][i]),
                                "chamfer_px": float(per_sample["chamfer_px"][i]),
                                "hausdorff_px": float(per_sample["hausdorff_px"][i]),
                                "tip_error_px": float(per_sample["tip_error_px"][i]),
                                "ratio_error": float(per_sample["ratio_error"][i]),
                                "area_rel_error": float(per_sample["area_rel_error"][i]),
                                "is_simple": float(per_sample["is_simple"][i]),
                                "alternation_ok": float(per_sample["alternation_ok"][i]),
                                "rmse_best_shift_px": float(per_sample["rmse_best_shift_px"][i]),
                                "best_shift": int(per_sample["best_shift"][i]),
                                "rotation_deg": float(per_sample["rotation_deg"][i]),
                                "aligned_scale": float(per_sample["aligned_scale"][i]),
                                "rmse_after_alignment_px": float(
                                    per_sample["rmse_after_alignment_px"][i]
                                ),
                                "rotation_share": float(per_sample["rotation_share"][i]),
                            }
                        )
                    print(f"  {method:15s} seed {run_summary['seed']} {subset_name:11s} "
                          f"n={sub.n:5d} rmse={agg['shape_rmse_px']:.2f}px "
                          f"viol>1e-6={agg['safety_fraction_samples_any_violation']:.3f} "
                          f"({1000*seconds/sub.n:.1f} ms/sample)")
                    # worst-case bookkeeping
                    order = np.argsort(-per_sample["rmse_px"])[:10]
                    worst_viol = np.argsort(-per_sample["max_violation_px"])[:10]
                    failure_cases[f"{method}|s{run_summary['seed']}|{subset_name}"] = {
                        "worst_rmse_indices": order.tolist(),
                        "worst_rmse_values": per_sample["rmse_px"][order].tolist(),
                        "worst_violation_indices": worst_viol.tolist(),
                        "worst_violation_values": per_sample["max_violation_px"][worst_viol].tolist(),
                    }

    # ------------- geometry timing benchmarks
    if "test" in splits:
        bench_split = splits["test"]
        bench_ctx = DecodeContext.from_split(bench_split.subset(np.arange(min(2000, bench_split.n))))
        report["runtime"] = benchmark_map_costs(bench_ctx, n=2000)
    report["runtime"]["dataset_generation"] = {
        k: {"runtime_s": v.get("runtime_s"), "n_samples": v.get("n_samples")}
        for k, v in meta.get("splits", {}).items()
    }

    # ------------- write outputs
    dump_json(report, outdir / "summary.json")
    dump_json(failure_cases, outdir / "failure_cases.json")
    if per_sample_rows:
        with (outdir / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(per_sample_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_sample_rows)
    if summary_rows:
        keys: list[str] = []
        for row in summary_rows:
            for k in row:
                if k not in keys:
                    keys.append(k)
        with (outdir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(summary_rows)

    # ------------- figures
    from .visualize import (
        figure_metric_bars,
        figure_prediction_grid,
        figure_training_curves,
    )

    histories = {}
    for method, dirs in runs.items():
        hists = []
        for d in dirs:
            h = json.loads((d / "history.json").read_text(encoding="utf-8"))
            hists.append(h)
        histories[method] = hists
    if histories:
        figure_training_curves(histories, outdir / "figures" / "training_curves.png")

    metric_keys = [
        "safety_fraction_samples_any_violation",
        "safety_max_violation_px",
        "safety_min_boundary_margin_px",
        "shape_rmse_px",
        "shape_hausdorff_px",
        "shape_ratio_error",
    ]
    for subset_name in {r["subset"] for r in summary_rows}:
        rows = [r for r in summary_rows if r["subset"] == subset_name]
        figure_metric_bars(rows, outdir / "figures" / f"metrics_{subset_name}.png", metric_keys,
                           title=f"method comparison on {subset_name}")

    # qualitative grids (first seed per method)
    ctx_cache: dict[str, DecodeContext] = {}
    sub_cache: dict[str, SplitData] = {}

    def _sub_for(name: str) -> SplitData:
        if name not in sub_cache:
            split_, idx_ = subsets[name]
            sub_cache[name] = split_.subset(idx_) if idx_.size != split_.n else split_
        return sub_cache[name]

    def _ctx_for(name: str) -> DecodeContext:
        if name not in ctx_cache:
            ctx_cache[name] = DecodeContext.from_split(_sub_for(name))
        return ctx_cache[name]

    def _case(sub: SplitData, ctx: DecodeContext, i: int, pred: np.ndarray, extra: str = "") -> dict:
        m = int(sub.arrays["edge_count"][i])
        hs = ctx.halfspaces[i]
        outside = np.atleast_2d(hs.signed_margins(pred)).min(axis=1) < 0
        gt = sub.arrays["star_vertices"][i]
        rmse = float(np.sqrt(np.mean(np.sum((pred - gt) ** 2, axis=1))))
        viol = float(np.max(np.atleast_1d(hs.max_violation(pred))))
        return {
            "polygon": sub.arrays["polygon_vertices"][i][:m],
            "gt": gt,
            "pred": pred,
            "violating": outside,
            "label": f"m={m} rmse={rmse:.1f} viol={viol:.1f}{extra}",
        }

    for subset_name in subsets:
        if subset_name not in ("test_iid", "test_ood_like", "ood", "user"):
            continue
        sub, ctx = _sub_for(subset_name), _ctx_for(subset_name)
        n_show = min(12, sub.n)
        for method in METHODS:
            seeds = predictions.get(method, {})
            if not seeds:
                continue
            preds = seeds[min(seeds)].get(subset_name)
            if preds is None:
                continue
            cases = [_case(sub, ctx, i, preds[i]) for i in range(n_show)]
            figure_prediction_grid(
                cases,
                outdir / "figures" / f"qualitative_{subset_name}_{method}.png",
                title=f"{METHOD_LABELS[method]} — {subset_name} (seed {min(seeds)})",
            )

    # worst-case figures: never only successes
    for key, data in failure_cases.items():
        method, seed_tag, subset_name = key.split("|")
        if subset_name not in subsets:
            continue
        seed = int(seed_tag.lstrip("s"))
        preds = predictions.get(method, {}).get(seed, {}).get(subset_name)
        if preds is None:
            continue
        sub, ctx = _sub_for(subset_name), _ctx_for(subset_name)
        cases = [
            _case(sub, ctx, int(i), preds[int(i)])
            for i in data["worst_rmse_indices"][:8]
        ]
        if cases:
            figure_prediction_grid(
                cases, outdir / "figures" / f"worst_rmse_{key.replace('|', '_')}.png",
                title=f"worst RMSE — {METHOD_LABELS.get(method, method)} ({subset_name}, seed {seed})",
            )

    # ---------------- summary table
    print("\n=== summary (mean over seeds) ===")
    header = f"{'method':16s} {'subset':12s} {'rmse':>7s} {'hausd':>7s} {'viol>0':>7s} {'maxviol':>8s} {'margin':>7s} {'ms/smp':>7s}"
    print(header)
    table = []
    for subset_name in sorted({r["subset"] for r in summary_rows}):
        for method in METHODS:
            rows = [r for r in summary_rows if r["subset"] == subset_name and r["method"] == method]
            if not rows:
                continue
            line = {
                "method": method,
                "method_label": METHOD_LABELS[method],
                "subset": subset_name,
                "n_seeds": len(rows),
                "shape_rmse_px": float(np.nanmean([r["shape_rmse_px"] for r in rows])),
                "shape_rmse_px_std": float(np.nanstd([r["shape_rmse_px"] for r in rows])),
                "shape_hausdorff_px": float(np.nanmean([r["shape_hausdorff_px"] for r in rows])),
                "shape_chamfer_px": float(np.nanmean([r["shape_chamfer_px"] for r in rows])),
                "shape_tip_error_px": float(np.nanmean([r["shape_tip_error_px"] for r in rows])),
                "shape_ratio_error": float(np.nanmean([r["shape_ratio_error"] for r in rows])),
                "shape_area_rel_error": float(np.nanmean([r["shape_area_rel_error"] for r in rows])),
                "safety_fraction_samples_any_violation": float(
                    np.nanmean([r["safety_fraction_samples_any_violation"] for r in rows])
                ),
                "safety_fraction_vertices_outside": float(
                    np.nanmean([r["safety_fraction_vertices_outside"] for r in rows])
                ),
                "safety_max_violation_px": float(np.nanmax([r["safety_max_violation_px"] for r in rows])),
                "safety_min_boundary_margin_px": float(
                    np.nanmin([r["safety_min_boundary_margin_px"] for r in rows])
                ),
                "shape_fraction_simple_outline": float(
                    np.nanmean([r["shape_fraction_simple_outline"] for r in rows])
                ),
                "shape_abs_rotation_deg": float(
                    np.nanmean([r["shape_abs_rotation_deg"] for r in rows])
                ),
                "shape_rotation_p95_deg": float(
                    np.nanmean([r["shape_rotation_p95_deg"] for r in rows])
                ),
                "shape_aligned_scale": float(
                    np.nanmean([r["shape_aligned_scale"] for r in rows])
                ),
                "shape_rmse_after_alignment_px": float(
                    np.nanmean([r["shape_rmse_after_alignment_px"] for r in rows])
                ),
                "shape_rotation_share": float(
                    np.nanmean([r["shape_rotation_share"] for r in rows])
                ),
                "inference_ms_per_sample": float(
                    np.nanmean([r["inference_ms_per_sample"] for r in rows])
                ),
                "params_total": rows[0]["params_total"],
            }
            table.append(line)
            print(f"{line['method']:16s} {subset_name:12s} {line['shape_rmse_px']:7.2f} "
                  f"{line['shape_hausdorff_px']:7.2f} "
                  f"{line['safety_fraction_samples_any_violation']:7.3f} "
                  f"{line['safety_max_violation_px']:8.2f} "
                  f"{line['safety_min_boundary_margin_px']:7.2f} "
                  f"{line['inference_ms_per_sample']:7.2f}")
    dump_json({"table": table}, outdir / "summary_table.json")
    with (outdir / "summary_table.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0].keys()) if table else ["method"])
        writer.writeheader()
        writer.writerows(table)
    dump_json({"n_rows": len(summary_rows)}, outdir / "run_index.json")
    print(f"\n[eval] written to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
