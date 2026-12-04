"""Training of the delayed Gauge diffusion (plan v3 §8).

One shared backbone, two heads (§7):

* ``pre``  — physical DDPM noise head on ``t > t_m`` with ``S_t = G_t = Null``;
  ``L_pre = E || eps - eps_theta(x_t, t, Null, Null) ||^2`` (§3.2).
* ``bridge`` — Gauge conditional stochastic bridge on ``tau in [0, 1]``:
  ``z_tau = (1 - tau) z_m + tau z_0^G + sigma_b h(tau) eps_b`` (§6.3),
  ``v* = z_0^G - z_m + sigma_b pi sin(2 pi tau) eps_b``,
  ``L_bridge = E || v_theta(z_tau, tau, log lam(tau), S_m, G_m) - v* ||^2``.
* ``joint`` — ``L = L_pre + omega * L_bridge`` (§8.4).

Every training sample carries, frozen at the trigger (§8.3):

* ``(S_m, G_m)`` from the EMA teacher's clean prediction ``X0_hat_m`` at ``t_m``;
* the exact hand-off ``z_m = F^{-1}_{P_m, lam_m}(x_tm)`` with ``lam_m`` from §5.2;
* the label ``z_0^G = F^{-1}_{P_m, 1}(X_0^gt)`` — **never** ``X_0^gt`` itself (§1.2).

The teacher prediction, the polygon and the resulting conditions are all
stop-grad: only the heads learn from them.
"""

from __future__ import annotations

import argparse
import copy
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data.dataset import load_split
from ..diffusion.gaussian_diffusion import GaussianDiffusion
from ..models.normalization import CoordScaler
from ..utils import (
    EXPERIMENT_ROOT,
    dump_json,
    git_sha,
    make_run_dir,
    python_environment,
    set_seed,
    sha256_file,
)
from .bridge import bridge_state, bridge_velocity
from .calibration import Calibration, load_calibration
from .config import ExperimentConfig, make_diffusion
from .gauge_map import inverse_map
from .halfspace_ops import HalfspaceSet, halfspace_gauge
from .handoff import handoff
from .lambda_schedule import log_lambda_of_tau
from .model import (
    DelayedDenoiser,
    load_backbone_from_checkpoint,
    load_model_state,
    polygon_condition_tensors,
)
from .polygon_generator import generate_polygons
from .star_features import extract_star_features

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"
STAGES = ("pre", "bridge", "joint")


# ---------------------------------------------------------------- condition bank
@dataclass
class ConditionBank:
    """Per-sample bridge conditions, frozen at the trigger (§8.3)."""

    star_feats: np.ndarray  # (N, 5)   S_m in canvas units
    normals: np.ndarray  # (N, M, 2)
    d: np.ndarray  # (N, M)      d_j = h_j + rho_cal r_m + mu_j
    center: np.ndarray  # (N, 2)
    mask: np.ndarray  # (N, M) bool
    valid: np.ndarray  # (N,) bool  usable for the bridge loss
    trigger_valid: np.ndarray  # (N,) bool
    failure: np.ndarray  # (N,) int  polygon failure code
    residual: np.ndarray  # (N,) relative pentagram fit residual
    lambda_m: np.ndarray  # (N,)
    gauge_max: np.ndarray  # (N,) G_m = max_i g_{P_m}(x_tm,i - c)
    roundtrip: np.ndarray  # (N,) |F(z_m) - x_tm|_inf  (px)
    rel_displacement: np.ndarray  # (N,)
    z_m: np.ndarray  # (N, D)
    z0g: np.ndarray  # (N, D)  label F^{-1}_{P_m,1}(X_0^gt)
    gt_gauge: np.ndarray  # (N,) max_i g_{P_m}(X_0^gt,i - c)
    polygon_summary: dict = field(default_factory=dict)
    epoch: int = 0
    ema_step: int = 0

    @property
    def valid_fraction(self) -> float:
        return float(np.mean(self.valid)) if len(self.valid) else 0.0

    def summary(self) -> dict:
        out = dict(self.polygon_summary)
        ok = self.valid
        out.update(
            {
                "condition_valid": int(ok.sum()),
                "condition_valid_rate": self.valid_fraction,
                "lambda_m": _stats(self.lambda_m[ok]),
                "gauge_max_at_trigger": _stats(self.gauge_max[ok]),
                "handoff_roundtrip_px": _stats(self.roundtrip[ok]),
                "handoff_rel_displacement": _stats(self.rel_displacement[ok]),
                "gt_gauge": _stats(self.gt_gauge[ok]),
                "epoch": int(self.epoch),
                "ema_step": int(self.ema_step),
            }
        )
        return out


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {
        "count": int(x.size),
        "min": float(np.min(x)),
        "mean": float(np.mean(x)),
        "p50": float(np.percentile(x, 50)),
        "p99": float(np.percentile(x, 99)),
        "max": float(np.max(x)),
    }


@dataclass
class BankTensors:
    """Torch view of the bank rows used by a batch."""

    star_feats: torch.Tensor
    normals: torch.Tensor
    d: torch.Tensor
    center: torch.Tensor
    mask: torch.Tensor
    z_m: torch.Tensor
    z0g: torch.Tensor
    lambda_m: torch.Tensor

    @classmethod
    def from_bank(
        cls, bank: ConditionBank, device, idx: np.ndarray | None = None
    ) -> "BankTensors":
        def take(a):
            return a if idx is None else a[idx]

        t = lambda a, dtype=torch.float32: torch.as_tensor(np.ascontiguousarray(take(a)), dtype=dtype, device=device)
        return cls(
            star_feats=t(bank.star_feats),
            normals=t(bank.normals),
            d=t(bank.d),
            center=t(bank.center),
            mask=t(bank.mask, torch.bool),
            z_m=t(bank.z_m),
            z0g=t(bank.z0g),
            lambda_m=t(bank.lambda_m),
        )

    @classmethod
    def empty(cls, m_max: int, dim: int, device) -> "BankTensors":
        z = lambda *shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype, device=device)
        return cls(
            star_feats=z(0, 5),
            normals=z(0, m_max, 2),
            d=z(0, m_max),
            center=z(0, 2),
            mask=z(0, m_max, dtype=torch.bool),
            z_m=z(0, dim),
            z0g=z(0, dim),
            lambda_m=z(0),
        )

    def gather(self, idx: torch.Tensor) -> "BankTensors":
        return BankTensors(
            star_feats=self.star_feats[idx],
            normals=self.normals[idx],
            d=self.d[idx],
            center=self.center[idx],
            mask=self.mask[idx],
            z_m=self.z_m[idx],
            z0g=self.z0g[idx],
            lambda_m=self.lambda_m[idx],
        )


# ---------------------------------------------------------------- bank building
def _max_gauge(points_px: np.ndarray, hs: HalfspaceSet) -> np.ndarray:
    return halfspace_gauge(points_px, hs).max(axis=1)


def build_condition_bank(
    teacher: DelayedDenoiser,
    star_vertices_px: np.ndarray,
    diffusion: GaussianDiffusion,
    scaler: CoordScaler,
    cfg: ExperimentConfig,
    *,
    rho_cal: float,
    sigma_b: float,
    seed: int = 0,
    device="cpu",
    chunk: int = 1024,
    epoch: int = 0,
    ema_step: int = 0,
) -> ConditionBank:
    """Freeze ``(S_m, G_m, z_m, z_0^G)`` for every sample (§8.3)."""
    dcfg = cfg.delayed
    t_m = int(dcfg.trigger_timestep)
    canvas = float(cfg.canvas_size)
    gen_cfg = dcfg.polygon_generator
    stars = np.asarray(star_vertices_px, dtype=np.float64)
    n_all = stars.shape[0]
    dim = int(cfg.data_dim)
    m_max = int(gen_cfg.max_edges)

    star_feats = np.zeros((n_all, 5))
    normals = np.zeros((n_all, m_max, 2))
    d_out = np.zeros((n_all, m_max))
    center_out = np.zeros((n_all, 2))
    mask_out = np.zeros((n_all, m_max), dtype=bool)
    lambda_out = np.zeros(n_all)
    gauge_out = np.full(n_all, np.nan)
    round_out = np.full(n_all, np.nan)
    rel_out = np.full(n_all, np.nan)
    zm_out = np.zeros((n_all, dim))
    z0g_out = np.zeros((n_all, dim))
    gt_gauge_out = np.full(n_all, np.nan)
    residual_out = np.zeros(n_all)
    valid = np.zeros(n_all, dtype=bool)
    trigger_valid = np.zeros(n_all, dtype=bool)
    failure = np.full(n_all, 1, dtype=np.int64)  # invalid_trigger_star by default
    summaries: list[dict] = []

    teacher.eval()
    rng = np.random.default_rng([int(seed), int(t_m)])
    for start in range(0, n_all, chunk):
        stop = min(start + chunk, n_all)
        stars_c = stars[start:stop]
        b = stars_c.shape[0]
        x0 = torch.as_tensor(
            scaler.norm(stars_c).reshape(b, -1), dtype=torch.float32, device=device
        )
        t = torch.full((b,), t_m, dtype=torch.long, device=device)
        noise = torch.as_tensor(rng.standard_normal(x0.shape), dtype=torch.float32, device=device)
        with torch.no_grad():
            xt = diffusion.q_sample(x0, t, noise)
            eps_hat = teacher(xt, t, teacher.condition(b))
            x0_hat = diffusion.predict_x0_from_eps(xt, t, eps_hat)
        shape = (b, -1, 2)
        x0_hat_px = scaler.denorm(x0_hat.cpu().numpy().reshape(shape))

        feats = extract_star_features(x0_hat_px, cfg.delayed.star_features)
        polys = generate_polygons(x0_hat_px, feats, rng, gen_cfg, rho_cal=rho_cal)
        summaries.append(polys.summary())

        # The polygon is kept in canvas units for the condition encoder (which
        # divides by ``canvas_size``); the state/bridge geometry lives in the
        # scaler space, exactly like the sampler, so handoff and the label
        # inversion must use the rescaled halfspaces.
        hs_px = polys.hs
        hs_norm = hs_px.to_normalized(scaler.std, scaler.mean)
        ho = handoff(
            xt.cpu().numpy().reshape(b, -1, 2),
            hs_norm,
            lam_floor=float(dcfg.lambda_schedule.lambda_floor),
            delta_lambda=float(dcfg.lambda_schedule.delta_lambda),
            eps=float(dcfg.lambda_schedule.relative_displacement_eps),
        )
        stars_norm = scaler.norm(stars_c)
        z0g, ok0 = inverse_map(stars_norm, hs_norm, 1.0)
        g_gt = _max_gauge(stars_norm, hs_norm)

        ok = polys.valid & feats.valid & ho.valid & ok0
        ok &= g_gt <= float(dcfg.calibration.gamma_target)

        rows = np.arange(start, stop)
        star_feats[rows] = feats.feature_matrix(canvas)
        residual_out[rows] = feats.residual
        normals[rows] = hs_px.normals
        d_out[rows] = hs_px.d
        center_out[rows] = hs_px.center
        mask_out[rows] = hs_px.mask
        trigger_valid[rows] = polys.trigger_valid
        failure[rows] = polys.failure
        valid[rows] = ok
        lambda_out[rows] = ho.lam_m
        gauge_out[rows] = ho.gauge_max
        round_out[rows] = ho.roundtrip_error
        rel_out[rows] = ho.rel_displacement
        zm_out[rows] = ho.z_m.reshape(b, -1)
        z0g_out[rows] = np.where(ok[:, None, None], z0g, 0.0).reshape(b, -1)
        gt_gauge_out[rows] = g_gt

    summary = _merge_summaries(summaries)
    summary["x_tm_px_mean"] = float(np.mean(np.linalg.norm(stars - stars.mean(axis=1, keepdims=True), axis=2)))
    summary["gamma_target"] = float(dcfg.calibration.gamma_target)
    summary["sigma_b"] = float(sigma_b)
    return ConditionBank(
        star_feats=star_feats,
        normals=normals,
        d=d_out,
        center=center_out,
        mask=mask_out,
        valid=valid,
        trigger_valid=trigger_valid,
        failure=failure,
        residual=residual_out,
        lambda_m=lambda_out,
        gauge_max=gauge_out,
        roundtrip=round_out,
        rel_displacement=rel_out,
        z_m=zm_out,
        z0g=z0g_out,
        gt_gauge=gt_gauge_out,
        polygon_summary=summary,
        epoch=epoch,
        ema_step=ema_step,
    )


def _merge_summaries(items: list[dict]) -> dict:
    """Combine chunk summaries without double counting rates."""
    if not items:
        return {}
    keys_rate = {
        "trigger_star_valid_rate",
        "polygon_valid_rate",
        "pred_containment_rate",
    }
    total = {}
    n = sum(int(it.get("n", 0)) for it in items)
    acc: dict[str, float] = {}
    hists: dict[str, dict[str, int]] = {}
    for it in items:
        for key, value in it.items():
            if key in ("n", "rho_cal", "failure_histogram", "n_faces_histogram", "edge_count_histogram"):
                continue
            if key in keys_rate:
                acc[key] = acc.get(key, 0.0) + float(value) * int(it.get("n", 0))
                continue
            if isinstance(value, dict):
                bucket = hists.setdefault(key, {})
                for k2, v2 in value.items():
                    bucket[k2] = bucket.get(k2, 0) + int(v2)
                continue
            if isinstance(value, (int, float)):
                acc[key] = acc.get(key, 0.0) + float(value) * int(it.get("n", 0))
        for key in ("failure_histogram", "n_faces_histogram", "edge_count_histogram"):
            bucket = hists.setdefault(key, {})
            for k2, v2 in it.get(key, {}).items():
                bucket[k2] = bucket.get(k2, 0) + int(v2)
    total["n"] = n
    total["rho_cal"] = float(items[0].get("rho_cal", 0.0))
    for key, value in acc.items():
        total[key] = value / n if key in keys_rate else value
    total.update(hists)
    return total


# ----------------------------------------------------------------------- losses
def loss_pre(
    model: DelayedDenoiser,
    x0n: torch.Tensor,
    diffusion: GaussianDiffusion,
    t_low: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """``L_pre`` on ``t > t_m`` with Null conditions (§3.2)."""
    n = x0n.shape[0]
    t = torch.randint(int(t_low) + 1, diffusion.num_timesteps, (n,), device=x0n.device, generator=generator)
    noise = torch.randn(x0n.shape, device=x0n.device, generator=generator)
    xt = diffusion.q_sample(x0n, t, noise)
    cond = model.condition(n)
    eps_hat = model(xt, t, cond)
    return F.mse_loss(eps_hat, noise)


def loss_bridge(
    model: DelayedDenoiser,
    bank: BankTensors,
    cond_emb: torch.Tensor,
    sigma_b: float,
    canvas: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """``L_bridge`` on the Gauge bridge (§6.3)."""
    n = bank.z_m.shape[0]
    tau = torch.rand(n, device=bank.z_m.device, generator=generator)
    eps_b = torch.randn(bank.z_m.shape, device=bank.z_m.device, generator=generator)
    z_tau = bridge_state(bank.z_m, bank.z0g, tau, sigma_b, eps_b)
    v_star = bridge_velocity(bank.z_m, bank.z0g, tau, sigma_b, eps_b)
    log_lam = log_lambda_of_tau(tau, torch.log(bank.lambda_m))
    v_hat = model.forward_post(z_tau, tau, cond_emb, log_lam)
    return F.mse_loss(v_hat, v_star)


def condition_embedding(
    model: DelayedDenoiser,
    bank: BankTensors,
    canvas: float,
) -> torch.Tensor:
    """Fused ``(S_m, G_m)`` embedding; the polygon path uses the v3 tensors."""
    edge, mask, ref = polygon_condition_tensors(
        bank.normals, bank.d, bank.center, bank.mask, canvas
    )
    return model.condition(
        bank.star_feats.shape[0],
        star_feats=bank.star_feats,
        edge_feats=edge,
        edge_mask=mask,
        ref=ref,
    )


def evaluate_batch(
    model: DelayedDenoiser,
    fixed_x0n: torch.Tensor,
    fixed_bank: BankTensors,
    diffusion: GaussianDiffusion,
    sigma_b: float,
    canvas: float,
    t_m: int,
    stage: str,
    generator: torch.Generator | None = None,
) -> dict:
    """Validation losses for the stages enabled by ``stage``."""
    model.eval()
    out: dict[str, float] = {}
    with torch.no_grad():
        if stage in ("pre", "joint"):
            out["val_pre"] = float(loss_pre(model, fixed_x0n, diffusion, t_m, generator))
        if stage in ("bridge", "joint") and fixed_bank.z_m.shape[0]:
            cond = condition_embedding(model, fixed_bank, canvas)
            out["val_bridge"] = float(
                loss_bridge(model, fixed_bank, cond, sigma_b, canvas, generator)
            )
    model.train()
    vals = [v for v in out.values() if np.isfinite(v)]
    out["val_total"] = float(np.mean(vals)) if vals else float("nan")
    out["val_bridge_count"] = float(fixed_bank.z_m.shape[0])
    return out


# -------------------------------------------------------------------------- ema
def ema_decay(step: int, decay: float, warmup: int) -> float:
    if warmup <= 0:
        return decay
    return min(decay, (1.0 + step) / (warmup + step))


@torch.no_grad()
def update_ema(student: DelayedDenoiser, teacher: DelayedDenoiser, decay: float) -> None:
    for ps, pt in zip(student.parameters(), teacher.parameters()):
        pt.mul_(decay).add_(ps.detach(), alpha=1.0 - decay)
    for bs, bt in zip(student.buffers(), teacher.buffers()):
        bt.copy_(bs)


# ------------------------------------------------------------------------- main
def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Delayed Gauge diffusion (plan v3)")
    p.add_argument("--stage", choices=STAGES, default="joint")
    p.add_argument("--config", default="delayed_polygon_gauge")
    p.add_argument("--dataset", default=None, help="dataset directory or train.npz")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="cap the training samples")
    p.add_argument("--val-limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--refresh-every", type=int, default=None)
    p.add_argument("--calibration", default=None, help="calibration.json (required for bridge/joint)")
    p.add_argument("--init", default=None, help="checkpoint to warm start from")
    p.add_argument("--outdir", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--log-level", default="epoch")
    return p.parse_args()


def _resolve_dataset(arg: str | None, cfg: ExperimentConfig) -> Path:
    if arg:
        p = Path(arg)
        return p if p.suffix == ".npz" else (p / "train.npz")
    return Path(cfg.data.train_path)


def main() -> None:
    args = _parse()
    cfg = ExperimentConfig.load(args.config)
    dcfg = cfg.delayed
    stage = args.stage
    tcfg = cfg.train
    epochs = args.epochs or int(tcfg["epochs"])
    batch_size = args.batch_size or int(tcfg["batch_size"])
    lr = args.lr or float(tcfg["lr"])
    refresh_every = args.refresh_every or int(tcfg["condition_refresh_epochs"])
    seed = args.seed if args.seed is not None else int(tcfg.get("seeds", [0])[0])
    device = torch.device(args.device)
    set_seed(seed)
    torch.manual_seed(seed)

    train_npz = _resolve_dataset(args.dataset, cfg)
    val_npz = train_npz.with_name("val.npz")
    train = load_split(train_npz, canvas_size=float(cfg.canvas_size), name="train")
    val = load_split(val_npz, canvas_size=float(cfg.canvas_size), name="val")
    stars_train = np.asarray(train.arrays["star_vertices"], dtype=np.float64)
    stars_val = np.asarray(val.arrays["star_vertices"], dtype=np.float64)
    if args.limit:
        stars_train = stars_train[: args.limit]
    rng_idx = np.random.default_rng(seed)
    val_limit = args.val_limit or int(tcfg.get("val_samples", 1024))
    val_idx = rng_idx.choice(stars_val.shape[0], size=min(val_limit, stars_val.shape[0]), replace=False)
    val_idx.sort()
    stars_val = stars_val[val_idx]

    scaler = CoordScaler.from_data(stars_train)
    calibration: Calibration | None = None
    if stage in ("bridge", "joint"):
        if not args.calibration:
            raise SystemExit("--calibration is required for stage bridge/joint (plan v3 §8.2)")
        calibration = load_calibration(args.calibration)
        sigma_b = float(calibration.sigma_b)
        rho_cal = float(calibration.rho_cal)
    else:
        sigma_b = 0.0
        rho_cal = 0.0

    diffusion = make_diffusion(cfg).to(device)
    model = DelayedDenoiser(
        model_cfg={
            "data_dim": int(cfg.data_dim),
            "cond_dim": int(cfg.model.cond_dim),
            "hidden": int(cfg.model.hidden),
            "n_blocks": int(cfg.model.n_blocks),
            "time_dim": int(cfg.model.time_dim),
            "dropout": float(cfg.model.dropout),
        },
        star_cfg=dcfg.star_condition,
        poly_cfg=dcfg.polygon_condition,
    ).to(device)
    teacher = copy.deepcopy(model).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    init_info: dict = {}
    if args.init:
        init = Path(args.init)
        try:
            info = load_model_state(model, str(init))
            init_info = {"checkpoint": init.name, "strict": False, **info}
            print(f"[train] warm start <- {init.name}: {info}")
        except Exception as exc:  # pragma: no cover - diagnostics only
            info = load_backbone_from_checkpoint(model, str(init))
            init_info = {"checkpoint": init.name, "backbone_only": True, **info}
            print(f"[train] backbone-only warm start <- {init.name}: {info} ({exc})")
        ckpt = torch.load(init, map_location="cpu", weights_only=False)
        if "scaler" in ckpt:
            scaler = CoordScaler.from_dict(ckpt["scaler"])
            init_info["scaler_reused"] = True
    teacher.load_state_dict(model.state_dict())

    run_dir = make_run_dir(OUTPUT_ROOT / "training", args.tag or f"v3_{stage}")
    dump_json(cfg.to_dict(), run_dir / "config.json")

    x0_train = torch.as_tensor(
        scaler.norm(stars_train).reshape(stars_train.shape[0], -1),
        dtype=torch.float32,
        device=device,
    )
    x0_val = torch.as_tensor(
        scaler.norm(stars_val).reshape(stars_val.shape[0], -1),
        dtype=torch.float32,
        device=device,
    )

    bank: ConditionBank | None = None
    val_bank: ConditionBank | None = None
    val_tensors = BankTensors.empty(int(dcfg.polygon_generator.max_edges), int(cfg.data_dim), device)
    ema_step = 0

    def refresh_banks(epoch: int) -> None:
        nonlocal bank, val_bank, val_tensors
        nonlocal ema_step
        t0 = time.time()
        bank = build_condition_bank(
            teacher,
            stars_train,
            diffusion,
            scaler,
            cfg,
            rho_cal=rho_cal,
            sigma_b=sigma_b,
            seed=seed,
            device=device,
            epoch=epoch,
            ema_step=ema_step,
        )
        val_bank = build_condition_bank(
            teacher,
            stars_val,
            diffusion,
            scaler,
            cfg,
            rho_cal=rho_cal,
            sigma_b=sigma_b,
            seed=seed + 1,
            device=device,
            epoch=epoch,
            ema_step=ema_step,
        )
        tensors = BankTensors.from_bank(val_bank, device)
        keep = np.nonzero(val_bank.valid)[0]
        val_tensors = BankTensors.from_bank(val_bank, device, keep) if keep.size else BankTensors.empty(
            tensors.normals.shape[1], tensors.z_m.shape[1], device
        )
        ps = bank.polygon_summary
        gmax = bank.summary().get("gt_gauge", {}).get("max", float("nan"))
        print(
            f"[bank] epoch {epoch} ({time.time() - t0:.1f}s): "
            f"trigger {ps.get('trigger_star_valid_rate', 0.0):.1%} "
            f"polygon {ps.get('polygon_valid_rate', 0.0):.1%} "
            f"valid {bank.valid_fraction:.1%} "
            f"gt_gauge {gmax:.3f}"
        )

    if stage in ("bridge", "joint"):
        refresh_banks(0)

    n_train = x0_train.shape[0]
    n_steps = max(1, n_train // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(tcfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=max(1, epochs * n_steps),
        eta_min=float(tcfg.get("lr_floor_fraction", 0.05)) * lr,
    )

    log_path = run_dir / "train_log.csv"
    fields = [
        "epoch",
        "loss_pre",
        "loss_bridge",
        "val_pre",
        "val_bridge",
        "val_total",
        "lr",
        "grad_norm",
        "n_pre",
        "n_bridge",
        "bank_valid_fraction",
        "lambda_m_p50",
        "refreshed",
        "epoch_s",
        "elapsed_s",
    ]
    with log_path.open("w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=fields).writeheader()

    history: list[dict] = []
    best = float("inf")
    best_epoch = -1
    bad_epochs = 0
    t_start = time.time()
    batch_rng = np.random.default_rng(seed + 11)
    gen = torch.Generator(device="cpu")

    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        refreshed = False
        if stage in ("bridge", "joint") and epoch > 1 and (epoch - 1) % refresh_every == 0:
            refresh_banks(epoch)
            refreshed = True
        model.train()
        sums = {"pre": 0.0, "bridge": 0.0, "n_pre": 0, "n_bridge": 0, "grad": 0.0, "updates": 0}
        for _ in range(n_steps):
            idx = batch_rng.choice(n_train, size=min(batch_size, n_train), replace=False)
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
            x0n = x0_train[idx_t]
            gen.manual_seed(int(batch_rng.integers(1 << 30)))
            total = torch.zeros((), device=device)
            if stage in ("pre", "joint"):
                lp = loss_pre(model, x0n, diffusion, int(dcfg.trigger_timestep), gen)
                sums["pre"] += float(lp.detach())
                sums["n_pre"] += 1
                total = total + lp
            if stage in ("bridge", "joint"):
                ok = bank.valid[idx]
                if ok.any():
                    sub = BankTensors.from_bank(bank, device, idx[ok])
                    cond = condition_embedding(model, sub, float(cfg.canvas_size))
                    lb = loss_bridge(
                        model,
                        sub,
                        cond,
                        sigma_b,
                        float(cfg.canvas_size),
                        gen,
                    )
                    sums["bridge"] += float(lb.detach())
                    sums["n_bridge"] += 1
                    total = total + float(dcfg.bridge.loss_weight) * lb
            if not torch.isfinite(total):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            total.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            opt.step()
            scheduler.step()
            sums["grad"] += float(gn)
            sums["updates"] += 1
            ema_step += 1
            update_ema(
                model,
                teacher,
                ema_decay(ema_step, float(tcfg["ema_decay"]), int(tcfg["ema_warmup"])),
            )

        loss_pre_mean = sums["pre"] / sums["n_pre"] if sums["n_pre"] else float("nan")
        loss_bridge_mean = sums["bridge"] / sums["n_bridge"] if sums["n_bridge"] else float("nan")

        metrics: dict = {}
        if epoch % int(tcfg["val_every"]) == 0 or epoch == epochs:
            metrics = evaluate_batch(
                model,
                x0_val,
                val_tensors,
                diffusion,
                sigma_b,
                float(cfg.canvas_size),
                int(dcfg.trigger_timestep),
                stage,
                gen,
            )

        row = {
            "epoch": epoch,
            "loss_pre": loss_pre_mean,
            "loss_bridge": loss_bridge_mean,
            "val_pre": metrics.get("val_pre", float("nan")),
            "val_bridge": metrics.get("val_bridge", float("nan")),
            "val_total": metrics.get("val_total", float("nan")),
            "lr": scheduler.get_last_lr()[0],
            "grad_norm": sums["grad"] / max(1, sums["updates"]),
            "n_pre": sums["n_pre"],
            "n_bridge": sums["n_bridge"],
            "bank_valid_fraction": bank.valid_fraction if bank is not None else float("nan"),
            "lambda_m_p50": float(np.nanmedian(bank.lambda_m[bank.valid])) if bank is not None and bank.valid.any() else float("nan"),
            "refreshed": int(refreshed),
            "epoch_s": time.time() - t_epoch,
            "elapsed_s": time.time() - t_start,
        }
        with log_path.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=fields).writerow(row)
        history.append(row)
        msg = (
            f"[epoch {epoch}/{epochs}] {row['epoch_s']:.1f}s "
            f"pre {loss_pre_mean:.5f} bridge {loss_bridge_mean:.5f} "
            f"val {row['val_total']:.5f}"
        )
        print(msg, flush=True)

        score = row["val_total"]
        if np.isfinite(score) and score < best - float(tcfg["early_stop_min_delta"]):
            best = score
            best_epoch = epoch
            bad_epochs = 0
            _save(run_dir / "best.pt", model, teacher, scaler, cfg, epoch, best, calibration, init_info)
        elif np.isfinite(score):
            bad_epochs += 1
            if bad_epochs >= int(tcfg["early_stop_patience"]):
                print(f"[train] early stop at epoch {epoch} (best {best:.5f} @ {best_epoch})")
                break

    _save(run_dir / "last.pt", model, teacher, scaler, cfg, epoch, best, calibration, init_info)
    summary = {
        "stage": stage,
        "target": "z_0^G = F^{-1}_{P_m,1}(X_0^gt)  (Gauge coordinates, plan v3 §1.2)",
        "best_val": best,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "elapsed_s": time.time() - t_start,
        "n_train": int(n_train),
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "device": str(device),
        "sigma_b": sigma_b,
        "rho_cal": rho_cal,
        "calibration": calibration.as_dict() if calibration is not None else None,
        "init": init_info,
        "polygon_generator": {
            "version": "v3 §4 (support + calibrated margin, no cut edges)",
            "config": _plain(dcfg.polygon_generator),
        },
        "lambda_schedule": _plain(dcfg.lambda_schedule),
        "bridge": _plain(dcfg.bridge),
        "bank": bank.summary() if bank is not None else None,
        "val_bank": val_bank.summary() if val_bank is not None else None,
        "git_sha": git_sha(),
        "environment": python_environment(),
        "config": cfg.to_dict(),
        "checkpoint_sha256": _sha(run_dir / "best.pt"),
    }
    dump_json(summary, run_dir / "summary.json")
    dump_json(history, run_dir / "history.json")
    print(f"[train] done: best {best:.5f} @ epoch {best_epoch} -> {run_dir}")


def _plain(obj):
    from dataclasses import asdict, is_dataclass

    return asdict(obj) if is_dataclass(obj) else obj


def _sha(path: Path) -> str | None:
    return sha256_file(str(path)) if Path(path).exists() else None


def _save(path, model, teacher, scaler, cfg, epoch, val_loss, calibration, init_info) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "ema": teacher.state_dict(),
            "scaler": scaler.to_dict(),
            "config": cfg.to_dict(),
            "method": "delayed_polygon_gauge",
            "version": "v3",
            "epoch": int(epoch),
            "val_loss": float(val_loss) if np.isfinite(val_loss) else None,
            "calibration": calibration.as_dict() if calibration is not None else None,
            "init": init_info,
            "git_sha": git_sha(),
        },
        path,
    )


if __name__ == "__main__":
    main()
