"""Dataset generation for the Gauge-Diffusion experiment (spec section 3).

One .npz per split with padded arrays (M_MAX = 32 edges) plus a JSON meta file.
Coordinates are stored in canvas pixels (float64); the training code rescales
them consistently (see models/normalization.py).

Star placement is decoupled from the polygon: each polygon is drawn once and
then sampled stars_per_polygon times with a random interior centre, a random
size fraction and a random orientation (see geometry/star_placement.py).  Rows
that come from the same polygon share a polygon_id, so the number of distinct
constraints is reported separately from the number of stars and a split can be
grouped by polygon.

Each split is generated from its own seed sequence and every row records the
seed of its polygon, so any row can be regenerated exactly.
"""

from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path

import numpy as np

from ..geometry.gauge import InverseMapDomainError
from ..geometry.polygon import CANVAS_SIZE
from ..geometry.random_polygon import PROFILES, SamplerSpec, is_iid_like, sample_polygon
from ..geometry.star_generator import RHO, StarGenerationError
from ..geometry.star_placement import StarPlacementSpec, sample_star
from ..utils import dump_json, git_sha, make_run_dir, numpy_summary, OUTPUT_DIR, python_environment

M_MAX = 32
N_STAR = 10

SPLITS = {
    # split: (n_stars, base_seed, profile)
    "train": (20000, 1201, "train"),
    "val": (2000, 2202, "train"),
    "test": (2000, 3203, "test"),
    "ood": (2000, 4204, "ood"),
}

#: how many stars a single constraint may carry (inclusive range)
STARS_PER_POLYGON = (1, 4)
#: reject stars whose gauge value gets closer than this to the boundary of P
MIN_GAUGE_COMPLEMENT = 0.15
#: reject stars whose latent coordinates exceed this norm (canvas px)
MAX_LATENT_NORM = 400.0


def build_polygon_stars(
    seed: int,
    spec: SamplerSpec,
    canvas_size: float = CANVAS_SIZE,
    stars_per_polygon: tuple[int, int] = STARS_PER_POLYGON,
    theta_range: tuple[float, float] = (0.0, 2.0 * np.pi),
    alpha_range: tuple[float, float] = (0.25, 0.85),
    min_star_radius: float = 4.0,
    min_complement: float = MIN_GAUGE_COMPLEMENT,
    max_latent_norm: float = MAX_LATENT_NORM,
) -> tuple[list[dict], collections.Counter]:
    """Draw one polygon with the given seed and sample several stars inside it."""
    rng = np.random.default_rng(seed)
    reasons: collections.Counter = collections.Counter()
    poly = sample_polygon(rng, spec, canvas_size=canvas_size)
    if poly is None:
        reasons["polygon_sampling_failed"] += 1
        return [], reasons

    hs = poly.to_halfspaces()
    gauge = poly.to_gauge()
    placement = StarPlacementSpec(
        theta_range=theta_range,
        alpha_range=alpha_range,
        min_radius=min_star_radius,
        canvas_size=canvas_size,
    )
    bbox = np.stack([poly.vertices.min(axis=0), poly.vertices.max(axis=0)])
    polygon_id = f"{seed:012d}"
    n_stars = int(rng.integers(stars_per_polygon[0], stars_per_polygon[1] + 1))
    records: list[dict] = []
    attempts = 0
    while len(records) < n_stars and attempts < 6 * n_stars:
        attempts += 1
        try:
            star = sample_star(rng, gauge, placement, bbox=bbox)
        except StarGenerationError as exc:
            reasons[exc.reason] += 1
            continue
        rec, reason = _star_record(
            poly, hs, gauge, star,
            seed=seed,
            polygon_id=polygon_id,
            profile=spec.name,
            star_index=len(records),
            stars_in_polygon=n_stars,
            min_complement=min_complement,
            max_latent_norm=max_latent_norm,
        )
        reasons[reason] += 1
        if rec is not None:
            records.append(rec)
    return records, reasons


def _star_record(
    poly,
    hs,
    gauge,
    star,
    *,
    seed: int,
    polygon_id: str,
    profile: str,
    star_index: int,
    stars_in_polygon: int,
    min_complement: float,
    max_latent_norm: float,
) -> tuple[dict | None, str]:
    """Turn one star into a dataset row (or reject it with a reason)."""
    g_star = np.atleast_1d(gauge.gauge_points(star.vertices))
    complement = 1.0 - g_star
    if complement.min() < min_complement:
        return None, "gauge_complement_below_min"
    try:
        latent = gauge.inverse(star.vertices)
    except InverseMapDomainError:
        return None, "inverse_map_failed"
    if not np.all(np.isfinite(latent)):  # pragma: no cover - defensive
        return None, "latent_not_finite"
    latent_norm = float(np.linalg.norm(latent, axis=1).max())
    if latent_norm > max_latent_norm:
        return None, "latent_norm_above_max"

    hs_sorted = hs.sorted_by_normal_angle()
    margins = np.atleast_2d(hs.signed_margins(star.vertices))  # (10, M)
    rec = {
        "polygon_vertices": poly.vertices.astype(np.float64),
        "halfspace_normals": hs_sorted.normals.astype(np.float64),
        "halfspace_offsets": hs_sorted.offsets.astype(np.float64),
        "halfspace_d": hs_sorted.d.astype(np.float64),
        "gauge_center": hs.center.astype(np.float64),
        "inradius": np.float64(hs.inradius),
        "edge_count": np.int64(poly.m),
        "star_controls": np.array([star.theta, star.alpha, RHO], dtype=np.float64),
        "star_center": np.asarray(star.center, dtype=np.float64),
        "star_vertices": star.vertices.astype(np.float64),
        "latent_vertices": latent.astype(np.float64),
        "min_boundary_margin": np.float64(margins.min()),
        "max_latent_norm": np.float64(latent_norm),
        "outer_radius": np.float64(star.outer_radius),
        "star_area": np.float64(star.area()),
        "polygon_area": np.float64(poly.area()),
        "aspect_ratio": np.float64(poly.meta.get("aspect_ratio", np.nan)),
        "irregularity": np.float64(poly.meta.get("irregularity", np.nan)),
        "tau": np.float64(poly.meta.get("tau", np.nan)),
        "edge_bias": np.float64(poly.meta.get("edge_bias", np.nan)),
        "shear_draw": np.float64(poly.meta.get("shear_draw", np.nan)),
        "min_gauge_complement": np.float64(complement.min()),
        "seed": np.int64(seed),
        "sample_id": f"{polygon_id}-{star_index:02d}",
        "polygon_id": polygon_id,
        "star_index": np.int64(star_index),
        "stars_in_polygon": np.int64(stars_in_polygon),
        "profile": profile,
        "iid_like": bool(is_iid_like(poly)),
        "generator": poly.meta.get("generator", ""),
    }
    return rec, "ok"


def _pad(arr: np.ndarray, width: int, fill: float = 0.0) -> np.ndarray:
    out = np.full((width,) + arr.shape[1:], fill, dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


def generate_split(
    split: str,
    n_stars: int,
    base_seed: int,
    profile: str,
    canvas_size: float = CANVAS_SIZE,
    stars_per_polygon: tuple[int, int] = STARS_PER_POLYGON,
    theta_range: tuple[float, float] = (0.0, 2.0 * np.pi),
    alpha_range: tuple[float, float] = (0.25, 0.85),
    min_star_radius: float = 4.0,
    min_complement: float = MIN_GAUGE_COMPLEMENT,
    max_latent_norm: float = MAX_LATENT_NORM,
    max_polygon_factor: float = 4.0,
    verbose: bool = True,
) -> tuple[dict, dict]:
    """Generate one split: polygon-level seeds, several stars per polygon.

    Polygons are drawn until at least n_stars rows exist; the last polygon is
    kept whole, so the row count can exceed n_stars by up to
    stars_per_polygon[1] - 1.
    """
    spec = PROFILES[profile]
    rng = np.random.default_rng(base_seed)
    n_polygons_budget = int(n_stars * max_polygon_factor) + 8
    seeds_pool = rng.integers(0, 2**31 - 1, size=n_polygons_budget)
    records: list[dict] = []
    reasons: collections.Counter = collections.Counter()
    n_polygons = 0
    n_seen = 0
    t0 = time.perf_counter()
    next_report = 2000
    for seed in seeds_pool:
        if len(records) >= n_stars:
            break
        recs, why = build_polygon_stars(
            int(seed), spec, canvas_size,
            stars_per_polygon=stars_per_polygon,
            theta_range=theta_range,
            alpha_range=alpha_range,
            min_star_radius=min_star_radius,
            min_complement=min_complement,
            max_latent_norm=max_latent_norm,
        )
        reasons.update(why)
        n_seen += 1
        if recs:
            n_polygons += 1
            records.extend(recs)
        if verbose and len(records) >= next_report:
            print(f"  [{split}] {len(records)}/{n_stars} rows  {n_polygons} polygons  "
                  f"({time.perf_counter()-t0:.1f}s, {len(records)/max(n_seen,1):.2f} stars/polygon)")
            next_report += 2000
    if len(records) < n_stars:
        raise RuntimeError(
            f"split {split}: only {len(records)}/{n_stars} rows accepted; reasons={dict(reasons)}"
        )

    n = len(records)
    arrays: dict[str, np.ndarray] = {}
    arrays["polygon_vertices"] = np.stack([_pad(r["polygon_vertices"], M_MAX) for r in records])
    arrays["halfspace_normals"] = np.stack([_pad(r["halfspace_normals"], M_MAX) for r in records])
    arrays["halfspace_offsets"] = np.stack([_pad(r["halfspace_offsets"], M_MAX) for r in records])
    arrays["halfspace_d"] = np.stack([_pad(r["halfspace_d"], M_MAX) for r in records])
    for key in (
        "gauge_center", "inradius", "edge_count", "star_controls", "star_center",
        "star_vertices", "latent_vertices", "min_boundary_margin", "max_latent_norm",
        "outer_radius", "star_area", "polygon_area", "aspect_ratio", "irregularity",
        "tau", "edge_bias", "shear_draw", "min_gauge_complement", "seed",
        "star_index", "stars_in_polygon",
    ):
        arrays[key] = np.stack([np.asarray(r[key]) for r in records])
    arrays["sample_id"] = np.array([r["sample_id"] for r in records])
    arrays["polygon_id"] = np.array([r["polygon_id"] for r in records])
    arrays["profile"] = np.array([r["profile"] for r in records])
    arrays["generator"] = np.array([r["generator"] for r in records])
    arrays["iid_like"] = np.array([r["iid_like"] for r in records], dtype=bool)

    def _finite(name):
        return bool(np.all(np.isfinite(arrays[name])))

    center_offset = np.linalg.norm(arrays["star_center"] - arrays["gauge_center"], axis=1)
    radius_ratio = arrays["outer_radius"] / np.maximum(arrays["inradius"], 1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr_x = float(np.corrcoef(arrays["star_center"][:, 0], arrays["gauge_center"][:, 0])[0, 1])
        corr_y = float(np.corrcoef(arrays["star_center"][:, 1], arrays["gauge_center"][:, 1])[0, 1])
    meta = {
        "split": split,
        "n_samples": n,
        "n_polygons": n_polygons,
        "polygons_seen": n_seen,
        "stars_per_polygon": list(stars_per_polygon),
        "stars_per_polygon_mean": float(n / max(n_polygons, 1)),
        "base_seed": base_seed,
        "profile": profile,
        "canvas_size": canvas_size,
        "min_star_radius": min_star_radius,
        "min_gauge_complement": min_complement,
        "max_latent_norm": max_latent_norm,
        "alpha_range": list(alpha_range),
        "theta_range": list(theta_range),
        "rho": RHO,
        "m_max": M_MAX,
        "n_star": N_STAR,
        "placement": "random_interior_center",
        "reject_reasons": dict(reasons),
        "polygon_accept_rate": n_polygons / max(n_seen, 1),
        "stars_per_polygon_accept": n / max(n_seen, 1),
        "runtime_s": time.perf_counter() - t0,
        "all_finite": {k: _finite(k) for k in
                       ("polygon_vertices", "halfspace_normals", "star_vertices", "latent_vertices", "star_center")},
        "decoupling": {
            "star_center_offset_px": numpy_summary(center_offset),
            "star_radius_over_inradius": numpy_summary(radius_ratio),
            "corr_center_x": corr_x,
            "corr_center_y": corr_y,
        },
        "stats": {
            "inradius": numpy_summary(arrays["inradius"]),
            "aspect_ratio": numpy_summary(arrays["aspect_ratio"]),
            "outer_radius": numpy_summary(arrays["outer_radius"]),
            "latent_norm_max": numpy_summary(arrays["max_latent_norm"]),
            "min_boundary_margin": numpy_summary(arrays["min_boundary_margin"]),
            "min_gauge_complement": numpy_summary(arrays["min_gauge_complement"]),
            "star_area": numpy_summary(arrays["star_area"]),
            "star_center_offset_px": numpy_summary(center_offset),
        },
        "edge_histogram": {str(int(k)): int(v) for k, v in
                           zip(*np.unique(arrays["edge_count"], return_counts=True))},
        "n_iid_like": int(arrays["iid_like"].sum()),
    }
    return arrays, meta


def _parse_int_range(text: str) -> tuple[int, int]:
    """Parse '1-4' or '3' into an inclusive (lo, hi) pair."""
    parts = [p.strip() for p in str(text).split("-") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(f"empty range {text!r}")
    lo = int(parts[0])
    hi = int(parts[-1])
    if lo < 1 or hi < lo:
        raise argparse.ArgumentTypeError(f"invalid range {text!r}")
    return lo, hi


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate the gauge-star dataset")
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--canvas-size", type=float, default=CANVAS_SIZE)
    ap.add_argument("--min-star-radius", type=float, default=4.0)
    ap.add_argument("--stars-per-polygon", type=str, default="1-4")
    ap.add_argument("--min-complement", type=float, default=MIN_GAUGE_COMPLEMENT)
    ap.add_argument("--max-latent-norm", type=float, default=MAX_LATENT_NORM)
    ap.add_argument("--quick", action="store_true", help="tiny dataset for smoke testing")
    ap.add_argument("--splits", type=str, default="train,val,test,ood")
    args = ap.parse_args(argv)

    stars_per_polygon = _parse_int_range(args.stars_per_polygon)
    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_DIR / "data", "dataset")
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[dataset] -> {outdir}")
    summary = {
        "git_sha": git_sha(),
        "environment": python_environment(),
        "canvas_size": args.canvas_size,
        "min_star_radius": args.min_star_radius,
        "stars_per_polygon": list(stars_per_polygon),
        "min_gauge_complement": args.min_complement,
        "max_latent_norm": args.max_latent_norm,
        "placement": "random_interior_center",
        "coordinate_space": "canvas pixels, float64",
        "splits": {},
        "quick": bool(args.quick),
    }
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        n_stars, base_seed, profile = SPLITS[split]
        if args.quick:
            n_stars, base_seed = min(n_stars, 300), base_seed + 7
        print(f"[dataset] split={split} n={n_stars} seed={base_seed} profile={profile}")
        arrays, meta = generate_split(
            split, n_stars, base_seed, profile,
            canvas_size=args.canvas_size,
            stars_per_polygon=stars_per_polygon,
            min_star_radius=args.min_star_radius,
            min_complement=args.min_complement,
            max_latent_norm=args.max_latent_norm,
        )
        path = outdir / f"{split}.npz"
        np.savez_compressed(path, **arrays)
        meta["path"] = str(path)
        meta["file_bytes"] = path.stat().st_size
        summary["splits"][split] = meta
        print(f"    saved {path.name} ({path.stat().st_size/1e6:.2f} MB) rows={meta['n_samples']} "
              f"polygons={meta['n_polygons']} edges={meta['edge_histogram']}")
        print(f"    rejects: {meta['reject_reasons']}")

    dump_json(summary, outdir / "meta.json")
    print(f"[dataset] meta -> {outdir/'meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
