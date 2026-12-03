"""Sampling: load a checkpoint and draw star predictions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import SplitData, build_condition_single
from ..models.condition_encoder import ConditionEncoder
from ..models.denoiser import MLPDenoiser
from ..models.factory import build_denoiser, build_encoder
from ..models.normalization import CoordScaler
from ..utils import dump_json, set_seed
from .ddim import ddim_sample
from .gaussian_diffusion import GaussianDiffusion
from .methods import (
    DecodeContext,
    METHODS,
    decode,
    trained_method,
)


@dataclass
class Bundle:
    model: MLPDenoiser
    encoder: ConditionEncoder
    diffusion: GaussianDiffusion
    scaler: CoordScaler
    method: str
    config: dict
    seed: int
    epoch: int
    val_loss: float
    device: torch.device
    path: str

    def denoise_fn(self, cond_emb):
        def fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self.model(x, t, cond_emb)

        return fn


def load_bundle(path: str | Path, device: str = "auto") -> Bundle:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    ckpt = torch.load(Path(path), map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    mcfg = cfg["model"]
    encoder = build_encoder(mcfg, n_global=mcfg.get("n_global", 8))
    model = build_denoiser(mcfg)
    encoder.load_state_dict(ckpt["encoder"])
    model.load_state_dict(ckpt["model"])
    encoder.to(dev).eval()
    model.to(dev).eval()
    for p in list(model.parameters()) + list(encoder.parameters()):
        p.requires_grad_(False)
    dcfg = cfg["diffusion"]
    diffusion = GaussianDiffusion(
        num_timesteps=dcfg["num_timesteps"],
        schedule=dcfg["schedule"],
        cosine_s=dcfg.get("cosine_s", 0.008),
        abar_min=dcfg.get("abar_min", 1e-3),
    ).to(dev)
    return Bundle(
        model=model,
        encoder=encoder,
        diffusion=diffusion,
        scaler=CoordScaler.from_dict(ckpt["scaler"]),
        method=ckpt.get("method", cfg.get("method", "gauge")),
        config=cfg,
        seed=int(ckpt.get("seed", -1)),
        epoch=int(ckpt.get("epoch", -1)),
        val_loss=float(ckpt.get("val_loss", float("nan"))),
        device=dev,
        path=str(path),
    )


@torch.no_grad()
def sample_conditions(
    bundle: Bundle,
    edge_feats: torch.Tensor,
    edge_mask: torch.Tensor,
    globals_: torch.Tensor,
    steps: int = 50,
    batch_size: int = 512,
    seed: int = 0,
    eta: float = 0.0,
) -> np.ndarray:
    """Sample the standardised diffusion variable for every row of the conditions."""
    n = edge_feats.shape[0]
    out = np.empty((n, 10, 2), dtype=np.float64)
    gen = torch.Generator(device=bundle.device).manual_seed(int(seed))
    for start in range(0, n, batch_size):
        sl = slice(start, min(start + batch_size, n))
        ef = edge_feats[sl].to(bundle.device)
        em = edge_mask[sl].to(bundle.device)
        gl = globals_[sl].to(bundle.device)
        cond_emb = bundle.encoder(ef, em, gl)
        z = ddim_sample(
            bundle.denoise_fn(cond_emb),
            (ef.shape[0], 20),
            bundle.diffusion,
            steps=steps,
            eta=eta,
            generator=gen,
            device=bundle.device,
        )
        out[sl] = z.reshape(-1, 10, 2).cpu().numpy()
    return out


@torch.no_grad()
def predict_split(
    bundle: Bundle,
    split: SplitData,
    steps: int = 50,
    batch_size: int = 512,
    seed: int = 0,
    eta: float = 0.0,
    method: str | None = None,
) -> tuple[np.ndarray, dict]:
    """Predict physical star vertices for every sample of ``split``."""
    set_seed(seed)
    method = method or trained_method(bundle.method)
    z_norm = sample_conditions(bundle, split.edge_feats, split.edge_mask, split.globals,
                               steps=steps, batch_size=batch_size, seed=seed, eta=eta)
    ctx = DecodeContext.from_split(split)
    return decode(method, z_norm, bundle.scaler, ctx)


@torch.no_grad()
def predict_polygon(
    bundle: Bundle,
    poly,
    theta: float,
    alpha: float,
    steps: int = 50,
    seed: int = 0,
    canvas_size: float = 128.0,
    eta: float = 0.0,
    method: str | None = None,
) -> tuple[np.ndarray, dict]:
    """Predict the star for one user-specified polygon and (theta, alpha)."""
    method = method or trained_method(bundle.method)
    cond = build_condition_single(poly, theta, alpha, canvas_size=canvas_size)
    ef = torch.from_numpy(cond["edge_feats"])
    em = torch.from_numpy(cond["edge_mask"])
    gl = torch.from_numpy(cond["globals"])
    z_norm = sample_conditions(bundle, ef, em, gl, steps=steps, batch_size=1, seed=seed, eta=eta)
    ctx = DecodeContext.from_polygon(poly)
    stars, report = decode(method, z_norm, bundle.scaler, ctx)
    return stars, report


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sample star vertices from a checkpoint")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True, help="dataset directory")
    ap.add_argument("--split", default="test")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", default=None, choices=list(METHODS))
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    from ..utils import make_run_dir, OUTPUT_DIR

    bundle = load_bundle(args.checkpoint)
    split = load_split(Path(args.dataset) / f"{args.split}.npz")
    if args.limit:
        split = split.subset(np.arange(min(args.limit, split.n)))
    stars, report = predict_split(bundle, split, steps=args.steps, seed=args.seed, method=args.method)
    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_DIR / "samples", Path(args.checkpoint).parent.name)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / "predictions.npz", stars=stars)
    dump_json({"report": {k: v for k, v in report.items() if not isinstance(v, list)},
               "checkpoint": args.checkpoint, "split": args.split, "steps": args.steps,
               "seed": args.seed}, outdir / "sample_report.json")
    print(f"[sample] {stars.shape[0]} predictions -> {outdir/'predictions.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
