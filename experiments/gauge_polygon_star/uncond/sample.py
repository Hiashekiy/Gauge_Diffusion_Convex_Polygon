"""Unconditional sampling (DDIM) for both spaces."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..diffusion.ddim import ddim_sample
from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..models.normalization import CoordScaler
from .model import build_unconditional


@dataclass
class UncondBundle:
    model: torch.nn.Module
    diffusion: GaussianDiffusion
    scaler: CoordScaler
    method: str
    seed: int
    epoch: int
    val_loss: float
    config: dict
    device: torch.device
    path: str


def load_uncond(path: str | Path, device: str = "auto") -> UncondBundle:
    dev = torch.device(device if device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(Path(path), map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    model = build_unconditional(cfg).to(dev)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    d = cfg["diffusion"]
    diffusion = GaussianDiffusion(num_timesteps=d["num_timesteps"], schedule=d["schedule"],
                                 cosine_s=d.get("cosine_s", 0.008),
                                 abar_min=d.get("abar_min", 1e-3)).to(dev)
    return UncondBundle(model=model, diffusion=diffusion,
                        scaler=CoordScaler.from_dict(ckpt["scaler"]),
                        method=ckpt["method"], seed=int(ckpt["seed"]),
                        epoch=int(ckpt["epoch"]), val_loss=float(ckpt["val_loss"]),
                        config=cfg, device=dev, path=str(path))


@torch.no_grad()
def sample_unconditional(bundle: UncondBundle, n: int, steps: int = 50, seed: int = 0,
                        batch_size: int = 500) -> np.ndarray:
    """Returns ``n`` samples in the **original** model space (not standardised).

    Gauge space for ``method == "gauge"`` (absolute canvas coordinates), physical
    space for ``method == "raw"``.
    """
    out = []
    gen = torch.Generator(device=bundle.device).manual_seed(int(seed))
    remaining = n
    while remaining > 0:
        b = min(batch_size, remaining)
        z = ddim_sample(lambda x, t: bundle.model(x, t), (b, 20), bundle.diffusion,
                        steps=steps, eta=0.0, generator=gen, device=bundle.device)
        out.append(z.reshape(-1, 10, 2).cpu().numpy())
        remaining -= b
    raw = np.concatenate(out, axis=0)[:n]
    return bundle.scaler.denorm(raw)
