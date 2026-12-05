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
from ..geometry.polygon import CANVAS_SIZE
from .gauge_schedule import GaugeSchedule
from .methods import (
    DecodeContext,
    METHODS,
    check_decode_method,
    decode,
    trained_method,
)
from .time_varying import METHOD as TIME_VARYING_METHOD, make_prepare_fn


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
    gauge_schedule: GaugeSchedule | None = None
    gauge_input_scaler: CoordScaler | None = None
    canvas_size: float = CANVAS_SIZE

    @property
    def is_time_varying(self) -> bool:
        return self.method == TIME_VARYING_METHOD

    def prepare_fn(self, canvas_size: float | None = None):
        """``q_t -> (u_t, r_t, lambda_t)``; only meaningful for the time-varying method."""
        if not self.is_time_varying:
            raise ValueError(f"method {self.method!r} has no time-varying gauge preprocessing")
        if self.gauge_schedule is None or self.gauge_input_scaler is None:
            raise ValueError(
                "time-varying bundle is missing gauge_schedule / gauge_input_scaler; "
                "the checkpoint was not written by the time-varying trainer"
            )
        return make_prepare_fn(
            self.scaler,
            self.gauge_input_scaler,
            self.gauge_schedule,
            self.canvas_size if canvas_size is None else canvas_size,
        )

    def denoise_fn(self, cond_emb, edge_feats=None, edge_mask=None, globals_=None, canvas_size=None):
        """``(x, t) -> eps``; the time-varying method also needs the polygon conditions."""
        if not self.is_time_varying:
            def fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
                return self.model(x, t, cond_emb)

            return fn
        if edge_feats is None or edge_mask is None or globals_ is None:
            raise ValueError(
                "the time-varying method needs edge_feats / edge_mask / globals_ to rebuild "
                "F_{P,lambda_t} on every denoiser call"
            )
        prepare = self.prepare_fn(canvas_size)

        def fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            b = x.shape[0]
            u_t, progress, _ = prepare(
                x.reshape(b, -1, 2), t.reshape(-1).to(torch.int64), edge_feats, edge_mask, globals_
            )
            return self.model(u_t.reshape(b, -1), t, cond_emb, progress)

        return fn


def load_bundle(path: str | Path, device: str = "auto") -> Bundle:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    ckpt = torch.load(Path(path), map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    mcfg = cfg["model"]
    encoder = build_encoder(mcfg, n_global=int(ckpt.get("n_global", mcfg.get("n_global", 8))))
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
    method = ckpt.get("method", cfg.get("method", "gauge"))
    scaler = CoordScaler.from_dict(ckpt["scaler"])
    if method == TIME_VARYING_METHOD:
        for key in ("latent_scaler", "gauge_schedule", "gauge_input_scaler"):
            if key not in ckpt:
                raise ValueError(f"time-varying checkpoint {path} is missing {key!r}")
    if "latent_scaler" in ckpt:
        alias = CoordScaler.from_dict(ckpt["latent_scaler"])
        if not (
            np.array_equal(alias.mean, scaler.mean)
            and np.array_equal(alias.std, scaler.std)
            and float(alias.eps) == float(scaler.eps)
        ):
            raise ValueError(
                f"checkpoint {path} has inconsistent 'scaler' and 'latent_scaler' records"
            )
    gauge_schedule = None
    gauge_input_scaler = None
    if method == TIME_VARYING_METHOD:
        if not mcfg.get("use_gauge_time_condition", False):
            raise ValueError(
                f"time-varying checkpoint {path} was saved with "
                "model.use_gauge_time_condition=False; refusing to load a model that cannot "
                "consume the gauge progress input"
            )
        record = ckpt["gauge_schedule"]
        if not isinstance(record, dict):
            raise ValueError(
                f"time-varying checkpoint {path} stores gauge_schedule as "
                f"{type(record).__name__}; expected the serialised schedule dict"
            )
        gauge_schedule = GaugeSchedule.from_dict(record)
        if gauge_schedule.num_timesteps is None:
            raise ValueError(
                f"time-varying checkpoint {path} has a gauge_schedule without num_timesteps; "
                "refusing to infer the schedule horizon from the diffusion config"
            )
        if gauge_schedule.num_timesteps != int(dcfg["num_timesteps"]):
            raise ValueError(
                f"schedule was calibrated for {gauge_schedule.num_timesteps} timesteps but the "
                f"checkpoint diffusion has {dcfg['num_timesteps']}"
            )
        if not gauge_schedule.calibration_dataset_sha256:
            raise ValueError(
                f"time-varying checkpoint {path} has no calibration_dataset_sha256; refusing "
                "to load a schedule whose calibration cannot be traced to its training dataset"
            )
        gauge_input_scaler = CoordScaler.from_dict(ckpt["gauge_input_scaler"])
    return Bundle(
        model=model,
        encoder=encoder,
        diffusion=diffusion,
        scaler=scaler,
        method=method,
        config=cfg,
        seed=int(ckpt.get("seed", -1)),
        epoch=int(ckpt.get("epoch", -1)),
        val_loss=float(ckpt.get("val_loss", float("nan"))),
        device=dev,
        path=str(path),
        gauge_schedule=gauge_schedule,
        gauge_input_scaler=gauge_input_scaler,
        canvas_size=float(cfg.get("canvas_size", CANVAS_SIZE)),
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
    canvas_size: float | None = None,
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
            bundle.denoise_fn(cond_emb, ef, em, gl, canvas_size),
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
    method = check_decode_method(bundle.method, method)
    z_norm = sample_conditions(bundle, split.edge_feats, split.edge_mask, split.globals,
                               steps=steps, batch_size=batch_size, seed=seed, eta=eta,
                               canvas_size=split.canvas_size)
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
    method = check_decode_method(bundle.method, method)
    cond = build_condition_single(poly, theta, alpha, canvas_size=canvas_size)
    ef = torch.from_numpy(cond["edge_feats"])
    em = torch.from_numpy(cond["edge_mask"])
    gl = torch.from_numpy(cond["globals"])
    z_norm = sample_conditions(bundle, ef, em, gl, steps=steps, batch_size=1, seed=seed, eta=eta,
                               canvas_size=canvas_size)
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
