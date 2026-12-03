"""Dataset generation for the Gauge-Diffusion experiment (spec section 3).

One ``.npz`` per split with padded arrays (M_MAX = 32 edges) plus a JSON meta
file.  Coordinates are stored in **canvas pixels** (float64); the training code
rescales them consistently (see ``models/normalization.py``).

Each split is generated from its own seed sequence and every sample records the
per-sample seed it was drawn from, so any sample can be regenerated exactly.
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
from ..geometry.star_generator import RHO, StarGenerationError, generate_star
from ..utils import dump_json, git_sha, make_run_dir, numpy_summary, OUTPUT_DIR, python_environment

M_MAX = 32
N_STAR = 10

SPLITS = {
    # split: (n_samples, base_seed, profile)
    "train": (20000, 1201, "train"),
    "val": (2000, 2202, "train"),
    "test": (2000, 3203, "test"),
    "ood": (2000, 4204, "ood"),
}

SAMPLES_PER_BATCH = 256


def build_sample(
    seed: int,
    spec: SamplerSpec,
    canvas_size: float = CANVAS_SIZE,
    theta_range=(0.0, 2.0 * np.pi),
    alpha_range=(0.55, 0.85),
    min_star_radius: float = 6.0,
) -> tuple[dict | None, str]:
    """Build one (polygon, star, latent) sample from a single seed."""
    rng = np.random.default_rng(seed)
    poly = sample_polygon(rng, spec, canvas_size=canvas_size)
    if poly is None:
        return None, "polygon_sampling_failed"
    hs = poly.to_halfspaces()
    gauge = poly.to_gauge()
    theta = float(rng.uniform(*theta_range))
    alpha = float(rng.uniform(*alpha_range))
    try:
        star = generate_star(gauge, theta, alpha, min_radius=min_star_radius)
    except StarGenerationError as exc:
        return None, exc.reason

    g_star = np.atleast_1d(gauge.gauge_points(star.vertices))
    complement = 1.0 - g_star
    if complement.min() < 1e-6:  # would make the inverse map ill-conditioned
        return None, "latent_domain_too_close_to_boundary"
    try:
        latent = gauge.inverse(star.vertices)
    except InverseMapDomainError:
        return None, "inverse_map_failed"
    if not np.all(np.isfinite(latent)):  # pragma: no cover - defensive
        return None, "latent_not_finite"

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
        "star_controls": np.array([theta, alpha, RHO], dtype=np.float64),
        "star_vertices": star.vertices.astype(np.float64),
        "latent_vertices": latent.astype(np.float64),
        "min_boundary_margin": np.float64(margins.min()),
        "max_latent_norm": np.float64(np.linalg.norm(latent, axis=1).max()),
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
        "sample_id": f"{seed:012d}",
        "profile": spec.name,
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
    n_samples: int,
    base_seed: int,
    profile: str,
    canvas_size: float = CANVAS_SIZE,
    min_star_radius: float = 6.0,
    max_attempt_factor: float = 12.0,
    verbose: bool = True,
) -> tuple[dict, dict]:
    spec = PROFILES[profile]
    rng = np.random.default_rng(base_seed)
    seeds_pool = rng.integers(0, 2**31 - 1, size=int(n_samples * max_attempt_factor) + 8)
    records: list[dict] = []
    reasons: collections.Counter = collections.Counter()
    t0 = time.perf_counter()
    i = 0
    for seed in seeds_pool:
        if len(records) >= n_samples:
            break
        rec, reason = build_sample(int(seed), spec, canvas_size, min_star_radius=min_star_radius)
        reasons[reason] += 1
        if rec is not None:
            records.append(rec)
        i += 1
        if verbose and len(records) and len(records) % 2000 == 0 and len(records) % 2000 == 0:
            print(f"  [{split}] {len(records)}/{n_samples}  ({time.perf_counter()-t0:.1f}s, "
                  f"{len(records)/max(i,1):.1%} accept)")
    if len(records) < n_samples:
        raise RuntimeError(
            f"split {split}: only {len(records)}/{n_samples} samples accepted; reasons={dict(reasons)}"
        )

    n = len(records)
    arrays: dict[str, np.ndarray] = {}
    arrays["polygon_vertices"] = np.stack([_pad(r["polygon_vertices"], M_MAX) for r in records])
    arrays["halfspace_normals"] = np.stack([_pad(r["halfspace_normals"], M_MAX) for r in records])
    arrays["halfspace_offsets"] = np.stack([_pad(r["halfspace_offsets"], M_MAX) for r in records])
    arrays["halfspace_d"] = np.stack([_pad(r["halfspace_d"], M_MAX) for r in records])
    for key in ("gauge_center", "inradius", "edge_count", "star_controls", "star_vertices",
                "latent_vertices", "min_boundary_margin", "max_latent_norm", "outer_radius",
                "star_area", "polygon_area", "aspect_ratio", "irregularity", "tau",
                "edge_bias", "shear_draw", "min_gauge_complement", "seed"):
        arrays[key] = np.stack([np.asarray(r[key]) for r in records])
    arrays["sample_id"] = np.array([r["sample_id"] for r in records])
    arrays["profile"] = np.array([r["profile"] for r in records])
    arrays["generator"] = np.array([r["generator"] for r in records])
    arrays["iid_like"] = np.array([r["iid_like"] for r in records], dtype=bool)

    def _finite(name):
        return bool(np.all(np.isfinite(arrays[name])))

    meta = {
        "split": split,
        "n_samples": n,
        "base_seed": base_seed,
        "profile": profile,
        "canvas_size": canvas_size,
        "min_star_radius": min_star_radius,
        "rho": RHO,
        "m_max": M_MAX,
        "n_star": N_STAR,
        "reject_reasons": dict(reasons),
        "accept_rate": n / max(i, 1),
        "runtime_s": time.perf_counter() - t0,
        "all_finite": {k: _finite(k) for k in
                       ("polygon_vertices", "halfspace_normals", "star_vertices", "latent_vertices")},
        "stats": {
            "inradius": numpy_summary(arrays["inradius"]),
            "aspect_ratio": numpy_summary(arrays["aspect_ratio"]),
            "outer_radius": numpy_summary(arrays["outer_radius"]),
            "latent_norm_max": numpy_summary(arrays["max_latent_norm"]),
            "min_boundary_margin": numpy_summary(arrays["min_boundary_margin"]),
            "min_gauge_complement": numpy_summary(arrays["min_gauge_complement"]),
            "star_area": numpy_summary(arrays["star_area"]),
        },
        "edge_histogram": {str(int(k)): int(v) for k, v in
                           zip(*np.unique(arrays["edge_count"], return_counts=True))},
        "n_iid_like": int(arrays["iid_like"].sum()),
    }
    return arrays, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate the gauge-star dataset")
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--canvas-size", type=float, default=CANVAS_SIZE)
    ap.add_argument("--min-star-radius", type=float, default=6.0)
    ap.add_argument("--quick", action="store_true", help="tiny dataset for smoke testing")
    ap.add_argument("--splits", type=str, default="train,val,test,ood")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_DIR / "data", "dataset")
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[dataset] -> {outdir}")
    summary = {
        "git_sha": git_sha(),
        "environment": python_environment(),
        "canvas_size": args.canvas_size,
        "min_star_radius": args.min_star_radius,
        "coordinate_space": "canvas pixels, float64",
        "splits": {},
        "quick": bool(args.quick),
    }
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        n_samples, base_seed, profile = SPLITS[split]
        if args.quick:
            n_samples, base_seed = min(n_samples, 300), base_seed + 7
        print(f"[dataset] split={split} n={n_samples} seed={base_seed} profile={profile}")
        arrays, meta = generate_split(
            split, n_samples, base_seed, profile,
            canvas_size=args.canvas_size, min_star_radius=args.min_star_radius,
        )
        path = outdir / f"{split}.npz"
        np.savez_compressed(path, **arrays)
        meta["path"] = str(path)
        meta["file_bytes"] = path.stat().st_size
        summary["splits"][split] = meta
        print(f"    saved {path.name} ({path.stat().st_size/1e6:.2f} MB) "
              f"accept={meta['accept_rate']:.1%} edges={meta['edge_histogram']}")
        print(f"    rejects: {meta['reject_reasons']}")

    dump_json(summary, outdir / "meta.json")
    print(f"[dataset] meta -> {outdir/'meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
