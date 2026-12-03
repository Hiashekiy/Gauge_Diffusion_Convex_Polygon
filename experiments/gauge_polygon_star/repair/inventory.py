"""Phase 0: inventory of the checkpoints this repair round may reuse.

Writes ``checkpoint_inventory.csv`` and ``run_manifest.json``.  Loadability is
checked by actually loading each checkpoint and running one forward pass, and the
noise schedule that each checkpoint was *trained* with is fingerprinted (the
clamped ᾱ array, its hash, the clamp boundary and the size of the ᾱ_{t−1} vs ᾱ_t
difference that the old DDIM conflated).

    python -m experiments.gauge_polygon_star.repair.inventory --dataset <dir>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import load_split
from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..diffusion.sample import load_bundle
from ..utils import dump_json, EXPERIMENT_ROOT, OUTPUT_DIR, python_environment, sha256_file

REPAIR_DIR = OUTPUT_DIR.with_name("repair_no_retrain")


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=str(EXPERIMENT_ROOT), capture_output=True,
                             text=True, check=False)
        return out.stdout.strip()
    except FileNotFoundError:  # pragma: no cover
        return "<no-git>"


def abar_fingerprint(cfg: dict) -> dict:
    """Exact ᾱ array the checkpoint trained with, plus the off-by-one magnitude."""
    dcfg = cfg["diffusion"]
    diff = GaussianDiffusion(
        num_timesteps=dcfg["num_timesteps"],
        schedule=dcfg["schedule"],
        cosine_s=dcfg.get("cosine_s", 0.008),
        abar_min=dcfg.get("abar_min", 0.0),
    )
    abar = diff.alphas_cumprod.to(torch.float64).numpy()
    prev = diff.alphas_cumprod_prev.to(torch.float64).numpy()
    # ``prev[0] = 1`` is the "clean sample" convention, not a ᾱ_{t-1}; exclude it
    # from the index-gap statistic so the terminal convention is not conflated
    # with the off-by-one that the old sampler had between interior steps.
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.sqrt(1.0 - prev[1:]) / np.sqrt(1.0 - abar[1:]) - 1.0
    rel = rel[np.isfinite(rel)]
    abar_min = float(dcfg.get("abar_min", 0.0))
    # float32 storage puts the clamped value a few 1e-11 above abar_min
    clamped_mask = abar <= abar_min * (1.0 + 1e-6) + 1e-12
    clamped = int(np.argmax(clamped_mask)) if (abar_min > 0 and clamped_mask.any()) else -1

    # how much the old (ᾱ_{t'-1}) and repaired (ᾱ_{t'}) conventions differ at the
    # transitions each DDIM step count actually visits
    from ..diffusion.ddim import ddim_timesteps

    transition_gaps = {}
    for steps in (10, 20, 50, 100, 200):
        ts = ddim_timesteps(int(dcfg["num_timesteps"]), steps).numpy()
        gaps = []
        for t_next in ts[1:-1]:  # interior transitions only (terminal uses ᾱ = 1)
            a_next = abar[int(t_next)]
            a_prev_idx = prev[int(t_next)]
            gaps.append(abs(np.sqrt(1.0 - a_prev_idx) / np.sqrt(1.0 - a_next) - 1.0))
        transition_gaps[str(steps)] = {
            "max_abs_rel_noise_gap": float(max(gaps)) if gaps else 0.0,
            "mean_abs_rel_noise_gap": float(np.mean(gaps)) if gaps else 0.0,
        }

    return {
        "num_timesteps": int(dcfg["num_timesteps"]),
        "schedule": dcfg["schedule"],
        "cosine_s": float(dcfg.get("cosine_s", 0.008)),
        "abar_min": abar_min,
        "abar_sha256": hashlib.sha256(np.ascontiguousarray(abar).tobytes()).hexdigest(),
        "abar_0": float(abar[0]),
        "abar_last": float(abar[-1]),
        "clamp_starts_at_t": clamped,
        "n_clamped_steps": int(clamped_mask.sum()),
        "max_rel_index_gap": float(np.abs(rel).max()) if rel.size else 0.0,
        "max_rel_index_gap_t": int(np.argmax(np.abs(rel)) + 1) if rel.size else -1,
        "terminal_prev_is_one": bool(abs(float(prev[0]) - 1.0) < 1e-12),
        "ddim_transition_gaps": transition_gaps,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 0 checkpoint inventory")
    ap.add_argument("--dataset", default=str(OUTPUT_DIR / "data" / "dataset_20261203_181659"))
    ap.add_argument("--runs", default=str(OUTPUT_DIR / "runs"))
    ap.add_argument("--outdir", default=str(REPAIR_DIR))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.dataset)
    train_npz = dataset_dir / "train.npz"
    dataset_hash = sha256_file(train_npz) if train_npz.exists() else "<missing>"

    rows, load_failures, schedules = [], [], {}
    for run_dir in sorted(Path(args.runs).iterdir()):
        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.is_file():
            continue
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        fp = abar_fingerprint(cfg)
        schedules[fp["abar_sha256"]] = fp

        loadable, load_error = True, ""
        forward_ok, forward_error = True, ""
        try:
            bundle = load_bundle(ckpt_path, device=args.device)
        except Exception as exc:  # pragma: no cover
            loadable, load_error, bundle = False, f"{type(exc).__name__}: {exc}", None
        if bundle is not None:
            try:
                split = load_split(dataset_dir / "test.npz").subset(np.arange(8))
                ef = split.edge_feats.to(bundle.device)
                em = split.edge_mask.to(bundle.device)
                gl = split.globals.to(bundle.device)
                with torch.no_grad():
                    cond = bundle.encoder(ef, em, gl)
                    out = bundle.model(torch.zeros(8, 20, device=bundle.device),
                                       torch.zeros(8, dtype=torch.long, device=bundle.device), cond)
                forward_ok = bool(torch.isfinite(out).all())
                if not forward_ok:
                    forward_error = "non-finite network output"
            except Exception as exc:  # pragma: no cover
                forward_ok, forward_error = False, f"{type(exc).__name__}: {exc}"

        rows.append({
            "run": run_dir.name,
            "method": ckpt.get("method", cfg.get("method")),
            "seed": int(ckpt.get("seed", summary.get("seed", -1))),
            "checkpoint": str(ckpt_path.relative_to(EXPERIMENT_ROOT)),
            "sha256": sha256_file(ckpt_path),
            "bytes": ckpt_path.stat().st_size,
            "best_epoch": int(ckpt.get("epoch", summary.get("best_epoch", -1))),
            "val_loss": float(ckpt.get("val_loss", summary.get("best_val_loss", float("nan")))),
            "params_total": int(summary.get("params_total", -1)),
            "dataset_dir": str(dataset_dir.relative_to(EXPERIMENT_ROOT)),
            "dataset_train_sha256": dataset_hash,
            "trained_abar_sha256": fp["abar_sha256"],
            "abar_min": fp["abar_min"],
            "loadable": loadable,
            "forward_finite": forward_ok,
            "load_error": load_error or forward_error,
            "hidden": cfg["model"]["hidden"],
            "n_blocks": cfg["model"]["n_blocks"],
            "pool_mode": cfg["model"].get("pool_mode", "global"),
        })
        print(f"[inventory] {run_dir.name:28s} {rows[-1]['method']:5s} seed={rows[-1]['seed']} "
              f"ep={rows[-1]['best_epoch']:4d} loadable={loadable} finite={forward_ok}")

    csv_path = outdir / "checkpoint_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["run"])
        writer.writeheader()
        writer.writerows(rows)

    n_gauge = sum(r["method"] == "gauge" for r in rows)
    n_raw = sum(r["method"] == "raw" for r in rows)
    manifest = {
        "phase": 0,
        "purpose": "checkpoint inventory for the no-retrain repair round",
        "git": {
            "branch": _git("branch", "--show-current"),
            "head": _git("rev-parse", "HEAD"),
            "short": _git("rev-parse", "--short", "HEAD"),
            "status_short": _git("status", "--short"),
            "log": _git("log", "-5", "--oneline").splitlines(),
        },
        "environment": python_environment(),
        "commands": {
            "inventory": "python -m experiments.gauge_polygon_star.repair.inventory --dataset <ds>",
        },
        "dataset": {
            "dir": str(dataset_dir.relative_to(EXPERIMENT_ROOT)),
            "train_npz_sha256": dataset_hash,
            "splits": {p.stem: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                       for p in sorted(dataset_dir.glob("*.npz"))},
        },
        "checkpoint_counts": {"gauge": n_gauge, "raw": n_raw, "total": len(rows)},
        "missing": [m for m in ("gauge_seed0", "gauge_seed1", "gauge_seed2",
                                "raw_seed0", "raw_seed1", "raw_seed2")
                    if not any(r["method"] == m.split("_")[0] and r["seed"] == int(m[-1])
                               for r in rows)],
        "noise_schedules": schedules,
        "reuse_policy": ("All listed checkpoints are reused as-is. This round never retrains a "
                         "diffusion model and never overwrites existing outputs."),
        "checkpoints": rows,
    }
    dump_json(manifest, outdir / "run_manifest.json")
    print(f"\n[inventory] {len(rows)} checkpoints (gauge={n_gauge}, raw={n_raw}) "
          f"-> {csv_path.relative_to(EXPERIMENT_ROOT)}")
    print(f"[inventory] distinct noise schedules: {len(schedules)}")
    for sha, fp in schedules.items():
        print(f"   {sha[:12]}... abar[0]={fp['abar_0']:.6f} abar[-1]={fp['abar_last']:.3e} "
              f"clamp@{fp['clamp_starts_at_t']} max|abar index gap|={fp['max_rel_index_gap']:.3e} "
              f"@t={fp['max_rel_index_gap_t']}")
    if manifest["missing"]:
        print(f"[inventory] MISSING: {manifest['missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
