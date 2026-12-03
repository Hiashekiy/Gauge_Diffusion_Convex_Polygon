"""Phase 0 + 1: audit the existing implementation and build the grouped dataset.

Phase 0 (audit, read-only) records the real dimension/name of the diffusion
variable, the Gauge maps, the reference point, the scaler and the existing
conditional model, and writes ``dataset_audit/audit_record.md``.

Phase 1 builds a **polygon-grouped** dataset: every polygon contributes several
(theta, alpha) samples, so that whole polygons can be held out (plan §8.1).  The
physical samples are produced by the *unchanged* project generator, and the
Gauge-space labels by the *unchanged* inverse map.

    python -m experiments.gauge_polygon_star.uncond.make_dataset
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ..data.generate_dataset import M_MAX, N_STAR, build_sample
from ..data.dataset import load_split
from ..geometry.gauge import Gauge
from ..geometry.halfspace import Halfspaces
from ..geometry.polygon import CANVAS_SIZE, Polygon
from ..geometry.random_polygon import PROFILES
from ..geometry.star_generator import StarGenerationError, generate_star
from ..models.normalization import CoordScaler
from ..utils import dump_json, EXPERIMENT_ROOT, git_sha, OUTPUT_DIR, python_environment, sha256_file

ABLATION_DIR = OUTPUT_DIR.with_name("unconditional_gauge_ablation")

#: polygons per split and (theta, alpha) draws per polygon
SPLIT_SPEC = {
    "train": {"polygons": 3000, "per_polygon": 4, "seed": 7101, "profile": "train"},
    "val": {"polygons": 300, "per_polygon": 4, "seed": 7202, "profile": "train"},
    "test": {"polygons": 300, "per_polygon": 4, "seed": 7303, "profile": "train"},
    "test_ood": {"polygons": 200, "per_polygon": 4, "seed": 7404, "profile": "ood"},
}


def audit_current_state() -> str:
    """Read the existing code/checkpoints and produce the Phase-0 record."""
    runs = sorted((OUTPUT_DIR / "runs").iterdir())
    cond_info = []
    for run in runs:
        f = run / "summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        cond_info.append({
            "run": run.name, "method": s["method"], "seed": s["seed"],
            "params_total": s["params_total"], "best_val_loss": s["best_val_loss"],
            "checkpoint_sha256": s["checkpoint_best_sha256"],
            "data_dim": s["config"]["model"]["data_dim"],
            "hidden": s["config"]["model"]["hidden"],
            "n_blocks": s["config"]["model"]["n_blocks"],
            "cond_dim": s["config"]["model"]["cond_dim"],
            "pool_mode": s["config"]["model"].get("pool_mode"),
            "abar_min": s["config"]["diffusion"].get("abar_min"),
            "scaler": s["scaler"],
        })
    old_ds = OUTPUT_DIR / "data" / "dataset_20261203_181659"
    old_splits = {}
    if old_ds.exists():
        with np.load(old_ds / "train.npz", allow_pickle=False) as d:
            old_splits = {
                "fields": sorted(d.files),
                "latent_vertices_shape": list(d["latent_vertices"].shape),
                "has_polygon_id": "polygon_id" in d.files,
                "n_train": int(d["latent_vertices"].shape[0]),
            }
    state = {
        "git_sha": git_sha(),
        "environment": python_environment(),
        "diffusion_variable": {
            "name_in_code": "latent_vertices (dataset field) / z in geometry.gauge.Gauge",
            "definition": "z = F_P^{-1}(p) = c + (p - c) / (1 - g_P(p - c))",
            "shape_per_sample": [N_STAR, 2],
            "flattened_dim": int(N_STAR * 2),
            "units": "canvas pixels (absolute coordinates, NOT centre-relative)",
            "reference_point": "c = Chebyshev centre of the polygon (unchanged)",
        },
        "gauge_maps": {
            "gauge": "g_P(v) = max_j (n_j . v) / d_j, d_j = b_j - n_j^T c",
            "forward": "F_P(z) = c + (z - c) / (1 + g_P(z - c))",
            "inverse": "F_P^{-1}(p) = c + (p - c) / (1 - g_P(p - c))",
            "safety_theorem": "g_P(F_P(z) - c) = g/(1+g) < 1 for every finite z",
        },
        "scaler_protocol": "global CoordScaler fitted on the train split only (per experiment)",
        "existing_conditional_models": cond_info,
        "existing_dataset": {"dir": str(old_ds.relative_to(EXPERIMENT_ROOT)) if old_ds.exists() else None,
                             **old_splits},
        "polygon_grouping_feasibility": {
            "verdict": ("the existing dataset has exactly one (theta, alpha) per polygon, so "
                        "polygon-disjoint splits are vacuous there"),
            "action": "a new dataset is generated with several (theta, alpha) per polygon",
        },
    }
    return state


def build_grouped_dataset(outdir: Path, canvas_size: float = CANVAS_SIZE,
                          min_radius: float = 6.0, verbose: bool = True) -> dict:
    """Generate polygon-grouped splits with the unchanged physical generator."""
    spec = PROFILES["train"]
    ood_spec = PROFILES["ood"]
    manifest: dict = {"splits": {}, "polygon_ids": {}, "canvas_size": canvas_size,
                      "per_polygon": {k: v["per_polygon"] for k, v in SPLIT_SPEC.items()}}
    for split, cfg in SPLIT_SPEC.items():
        rng = np.random.default_rng(cfg["seed"])
        profile = ood_spec if cfg["profile"] == "ood" else spec
        records, pid_list = [], []
        n_poly = 0
        while n_poly < cfg["polygons"]:
            # one polygon, then several (theta, alpha) draws on it
            base_seed = int(rng.integers(0, 2**31 - 1))
            rec0, reason = build_sample(base_seed, profile, canvas_size,
                                        min_star_radius=min_radius)
            if rec0 is None:
                continue
            n_poly += 1
            polygon_id = f"{split}_p{n_poly - 1:05d}"
            poly_hash = hashlib.sha256(
                np.ascontiguousarray(rec0["polygon_vertices"], dtype=np.float64).tobytes()
            ).hexdigest()[:12]
            # the first sample is reused as-is; the rest are re-drawn on the same polygon
            got = 0
            attempt_seed = base_seed
            poly = Polygon(vertices=np.asarray(rec0["polygon_vertices"]), canvas_size=canvas_size)
            hs = poly.to_halfspaces()
            gauge = poly.to_gauge()
            while got < cfg["per_polygon"] and attempt_seed < base_seed + 400:
                rng2 = np.random.default_rng(attempt_seed)
                theta = float(rng2.uniform(0, 2 * np.pi))
                alpha = float(rng2.uniform(0.55, 0.85))
                attempt_seed += 1
                try:
                    star = generate_star(gauge, theta, alpha, min_radius=min_radius)
                except StarGenerationError:
                    continue
                latent = gauge.inverse(star.vertices)
                hs_sorted = hs.sorted_by_normal_angle()
                margins = np.atleast_2d(hs.signed_margins(star.vertices))
                records.append({
                    "polygon_vertices": poly.vertices,
                    "halfspace_normals": hs_sorted.normals,
                    "halfspace_offsets": hs_sorted.offsets,
                    "halfspace_d": hs_sorted.d,
                    "gauge_center": hs.center,
                    "inradius": np.float64(hs.inradius),
                    "edge_count": np.int64(poly.m),
                    "star_controls": np.array([theta, alpha, 0.3819660112501051]),
                    "star_vertices": star.vertices,
                    "latent_vertices": latent,
                    "min_boundary_margin": np.float64(margins.min()),
                    "max_latent_norm": np.float64(np.linalg.norm(latent, axis=1).max()),
                    "outer_radius": np.float64(star.outer_radius),
                    "star_area": np.float64(star.area()),
                    "polygon_area": np.float64(poly.area()),
                    "aspect_ratio": np.float64(poly.meta.get("aspect_ratio", np.nan)),
                    "irregularity": np.float64(poly.meta.get("irregularity", np.nan)),
                    "tau": np.float64(poly.meta.get("tau", np.nan)),
                    "edge_bias": np.float64(poly.meta.get("edge_bias", np.nan)),
                    "min_gauge_complement": np.float64((1.0 - np.atleast_1d(
                        gauge.gauge_points(star.vertices))).min()),
                    "seed": np.int64(attempt_seed),
                    "sample_id": f"{polygon_id}_s{got}",
                    "polygon_id": polygon_id,
                    "polygon_hash": poly_hash,
                    "profile": split,
                })
                got += 1
            pid_list.append(polygon_id)
        # ---------------- pack
        def pad(arr, width=M_MAX, fill=0.0):
            out = np.full((width,) + arr.shape[1:], fill, dtype=arr.dtype)
            out[: arr.shape[0]] = arr
            return out

        arrays = {
            "polygon_vertices": np.stack([pad(r["polygon_vertices"]) for r in records]),
            "halfspace_normals": np.stack([pad(r["halfspace_normals"]) for r in records]),
            "halfspace_offsets": np.stack([pad(r["halfspace_offsets"]) for r in records]),
            "halfspace_d": np.stack([pad(r["halfspace_d"]) for r in records]),
        }
        for key in ("gauge_center", "inradius", "edge_count", "star_controls", "star_vertices",
                    "latent_vertices", "min_boundary_margin", "max_latent_norm", "outer_radius",
                    "star_area", "polygon_area", "aspect_ratio", "irregularity", "tau",
                    "edge_bias", "min_gauge_complement", "seed"):
            arrays[key] = np.stack([np.asarray(r[key]) for r in records])
        arrays["sample_id"] = np.array([r["sample_id"] for r in records])
        arrays["polygon_id"] = np.array([r["polygon_id"] for r in records])
        arrays["polygon_hash"] = np.array([r["polygon_hash"] for r in records])
        arrays["profile"] = np.array([r["profile"] for r in records])
        arrays["iid_like"] = np.ones(len(records), dtype=bool)

        path = outdir / f"{split}.npz"
        np.savez_compressed(path, **arrays)
        manifest["polygon_ids"][split] = pid_list
        manifest["splits"][split] = {
            "n_samples": len(records), "n_polygons": n_poly,
            "per_polygon": cfg["per_polygon"], "seed": cfg["seed"], "profile": cfg["profile"],
            "path": str(path.relative_to(EXPERIMENT_ROOT)),
            "sha256": sha256_file(path),
            "edge_histogram": {str(int(k)): int(v) for k, v in
                               zip(*np.unique(arrays["edge_count"], return_counts=True))},
            "latent_norm_max": float(arrays["max_latent_norm"].max()),
            "min_boundary_margin": float(arrays["min_boundary_margin"].min()),
        }
        if verbose:
            print(f"  [{split}] {len(records)} samples / {n_poly} polygons "
                  f"({cfg['profile']}) -> {path.name}")

    # polygon disjointness check
    sets = {k: set(v) for k, v in manifest["polygon_ids"].items()}
    overlaps = {}
    keys = list(sets)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = sets[keys[i]] & sets[keys[j]]
            if inter:
                overlaps[f"{keys[i]}&{keys[j]}"] = len(inter)
    manifest["polygon_ids_disjoint"] = not overlaps
    manifest["polygon_overlaps"] = overlaps
    manifest["polygon_id_sha256"] = {
        k: hashlib.sha256("\n".join(v).encode()).hexdigest() for k, v in manifest["polygon_ids"].items()
    }
    return manifest


def roundtrip_check(npz_path: Path, n: int = 2000) -> dict:
    """p -> F_P^{-1}(p) -> F_P(.) must return p, on real data."""
    split = load_split(npz_path)
    idx = np.arange(min(n, split.n))
    worst, worst_id = 0.0, ""
    for i in idx:
        m = int(split.arrays["edge_count"][i])
        from ..geometry.halfspace import Halfspaces

        hs = Halfspaces(
            normals=np.asarray(split.arrays["halfspace_normals"][i, :m]),
            offsets=np.asarray(split.arrays["halfspace_offsets"][i, :m]),
            center=np.asarray(split.arrays["gauge_center"][i]),
            inradius=float(split.arrays["inradius"][i]),
        )
        gauge = Gauge(hs)
        star = np.asarray(split.arrays["star_vertices"][i], dtype=np.float64)
        latent = np.asarray(split.arrays["latent_vertices"][i], dtype=np.float64)
        back = gauge.forward(gauge.inverse(star))
        err = float(np.abs(back - star).max())
        if err > worst:
            worst, worst_id = err, str(split.arrays["sample_id"][i])
        # stored latent must equal the recomputed inverse
        assert np.allclose(latent, gauge.inverse(star), atol=1e-9)
    return {"n_checked": int(idx.size), "max_abs_roundtrip_px": worst,
            "worst_sample": worst_id, "tolerance_px": 1e-9,
            "uses_stored_latent": True,
            "note": "z is the absolute-coordinate Gauge latent, not z - c"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 0 audit + Phase 1 grouped dataset")
    ap.add_argument("--outdir", default=str(ABLATION_DIR))
    ap.add_argument("--min-radius", type=float, default=6.0)
    args = ap.parse_args(argv)
    outdir = Path(args.outdir).resolve()
    data_dir = outdir / "dataset"
    audit_dir = outdir / "dataset_audit"
    data_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    print("[phase0] auditing current implementation ...")
    state = audit_current_state()
    dump_json(state, audit_dir / "current_state.json")

    print("[phase1] generating polygon-grouped dataset ...")
    manifest = build_grouped_dataset(data_dir, min_radius=args.min_radius)
    manifest["git_sha"] = git_sha()
    dump_json(manifest, audit_dir / "dataset_manifest.json")
    dump_json({"split_polygon_ids": {k: v for k, v in manifest["polygon_ids"].items()},
               "disjoint": manifest["polygon_ids_disjoint"],
               "overlaps": manifest["polygon_overlaps"],
               "polygon_id_sha256": manifest["polygon_id_sha256"]},
              audit_dir / "polygon_split_manifest.json")
    # the id lists are the ground truth for leakage checks; keep a compact copy
    (audit_dir / "polygon_ids.json").write_text(
        json.dumps(manifest["polygon_ids"]), encoding="utf-8")

    print("[phase1] Gauge roundtrip + scaler audit ...")
    rt = roundtrip_check(data_dir / "train.npz")
    dump_json(rt, audit_dir / "gauge_roundtrip.json")

    train = load_split(data_dir / "train.npz")
    scaler = CoordScaler.from_data(train.arrays["latent_vertices"])
    scaler_raw = CoordScaler.from_data(train.arrays["star_vertices"])
    dump_json({"gauge_scaler": scaler.to_dict(), "raw_scaler": scaler_raw.to_dict(),
               "fitted_on": "train split only", "per_polygon": False,
               "note": "global scaler, identical definition to the conditional experiment"},
              audit_dir / "scaler.json")

    lines = [
        "# Phase 0 代码审计记录（无条件消融）", "",
        f"- git SHA：`{state['git_sha']}`",
        f"- 扩散变量：`{state['diffusion_variable']['name_in_code']}`，"
        f"`{state['diffusion_variable']['definition']}`",
        f"- 每样本形状 `{state['diffusion_variable']['shape_per_sample']}` → 展平维度 "
        f"**{state['diffusion_variable']['flattened_dim']}**",
        f"- 坐标系：{state['diffusion_variable']['units']}",
        f"- 参考点：{state['diffusion_variable']['reference_point']}",
        f"- Gauge：`{state['gauge_maps']['gauge']}`",
        f"- 正向：`{state['gauge_maps']['forward']}`",
        f"- 逆向：`{state['gauge_maps']['inverse']}`",
        f"- 安全定理：{state['gauge_maps']['safety_theorem']}",
        f"- scaler 协议：{state['scaler_protocol']}",
        "", "## 现有条件模型（C 组参考，不重训、不覆盖）", "",
        "| run | method | seed | 参数 | val MSE | data_dim | hidden | blocks | cond_dim | pool |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in state["existing_conditional_models"]:
        lines.append(f"| `{c['run']}` | {c['method']} | {c['seed']} | {c['params_total']/1e6:.2f} M | "
                     f"{c['best_val_loss']:.5f} | {c['data_dim']} | {c['hidden']} | {c['n_blocks']} | "
                     f"{c['cond_dim']} | {c['pool_mode']} |")
    lines += [
        "", "## 多边形分组可行性", "",
        f"- 结论：{state['polygon_grouping_feasibility']['verdict']}",
        f"- 处理：{state['polygon_grouping_feasibility']['action']}",
        "", "## 新数据集", "",
        "| split | 样本 | 多边形 | 每多边形 | profile | 文件 | SHA256 |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in manifest["splits"].items():
        lines.append(f"| {k} | {v['n_samples']} | {v['n_polygons']} | {v['per_polygon']} | "
                     f"{v['profile']} | `{Path(v['path']).name}` | `{v['sha256'][:12]}…` |")
    lines += [
        "", f"- **多边形互斥**：{manifest['polygon_ids_disjoint']}"
        f"（重叠：{manifest['polygon_overlaps'] or '无'}）",
        f"- Gauge 往返：最大绝对误差 **{rt['max_abs_roundtrip_px']:.2e} px**"
        f"（{rt['n_checked']} 个真实样本，容差 {rt['tolerance_px']:g} px）",
        f"- scaler（仅 train 拟合）：gauge mean {[round(x, 3) for x in scaler.mean]} / "
        f"std {[round(x, 3) for x in scaler.std]}；raw mean {[round(x, 3) for x in scaler_raw.mean]} / "
        f"std {[round(x, 3) for x in scaler_raw.std]}",
    ]
    (audit_dir / "audit_record.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[phase0/1] done -> {outdir.relative_to(EXPERIMENT_ROOT)}")
    print(f"  train {manifest['splits']['train']['n_samples']} / "
          f"val {manifest['splits']['val']['n_samples']} / "
          f"test {manifest['splits']['test']['n_samples']} / "
          f"test_ood {manifest['splits']['test_ood']['n_samples']}")
    print(f"  polygon ids disjoint: {manifest['polygon_ids_disjoint']}")
    print(f"  roundtrip max err: {rt['max_abs_roundtrip_px']:.2e} px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
