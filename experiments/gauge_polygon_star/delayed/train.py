"""Training of the delayed polygon-conditioned diffusion (plan v3 §3).

Two stages share one network and one condition builder:

* ``pre``  — ``t > t_m``: plain DDPM on the raw star, null conditions (``--stage pre``);
* ``post`` — ``t <= t_m``: the same DDPM objective, but the polygon condition
  ``(S_m, G_m)`` is present (``--stage post``);
* ``joint`` — both, mixed by ``t <= t_m`` inside one batch.

The regression target is **always the raw vertices** ``X_0`` (normalised by the
scaler): plan §3.1 forbids replacing it with a Gauge image, and §4.2 forbids any
Gauge projection inside the diffusion loop.  Consequently the condition bank never
touches the Ground Truth — ``P_m`` comes from the EMA teacher's trigger-step
prediction and is frozen for the epoch, and a sample whose polygon cannot be built
is simply *invalid* (never repaired with GT data).
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import time
from dataclasses import dataclass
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
from .config import ExperimentConfig
from .halfspace_ops import HalfspaceSet
from .model import (
    DelayedDenoiser,
    audit_backbone_state,
    load_model_state,
    polygon_condition_tensors,
)
from .polygon_generator import PolygonBatch, generate_polygons
from .star_features import extract_star_features

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"
STAGES = ("pre", "post", "joint")


@dataclass
class ConditionBank:
    """Frozen polygon conditions for one split (built once per refresh)."""

    star_feats: np.ndarray  # (n, 5) network features of the predicted star
    normals: np.ndarray  # (n, M, 2)
    d: np.ndarray  # (n, M)
    center: np.ndarray  # (n, 2) reference point
    mask: np.ndarray  # (n, M)
    valid: np.ndarray  # (n,) polygon usable as a condition
    failure: np.ndarray  # (n,) FAIL_LABELS index
    residual: np.ndarray  # (n,) star fit residual (px)
    polygon_summary: dict
    epoch: int = 0
    ema_step: int = 0

    @property
    def valid_fraction(self) -> float:
        return float(self.valid.mean()) if len(self.valid) else 0.0

    def summary(self) -> dict:
        out = dict(self.polygon_summary)
        out["condition_valid"] = int(self.valid.sum())
        out["condition_valid_rate"] = self.valid_fraction
        out["epoch"] = int(self.epoch)
        out["ema_step"] = int(self.ema_step)
        return out


@dataclass
class BankTensors:
    """``ConditionBank`` as device tensors."""

    star_feats: torch.Tensor
    normals: torch.Tensor
    d: torch.Tensor
    center: torch.Tensor
    mask: torch.Tensor
    valid: torch.Tensor

    @classmethod
    def from_bank(cls, bank: ConditionBank, device: torch.device) -> "BankTensors":
        def t(x, dtype=torch.float32):
            return torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=dtype)

        return cls(
            star_feats=t(bank.star_feats),
            normals=t(bank.normals),
            d=t(bank.d),
            center=t(bank.center),
            mask=t(bank.mask, torch.bool),
            valid=t(bank.valid, torch.bool),
        )

    def gather(self, idx: torch.Tensor) -> dict:
        return {
            "star_feats": self.star_feats[idx],
            "normals": self.normals[idx],
            "d": self.d[idx],
            "center": self.center[idx],
            "mask": self.mask[idx],
            "valid": self.valid[idx],
        }


@torch.no_grad()
def build_condition_bank(
    teacher: DelayedDenoiser,
    star_vertices: np.ndarray,
    diffusion: GaussianDiffusion,
    scaler: CoordScaler,
    cfg: ExperimentConfig,
    seed: int,
    device: torch.device,
    chunk: int = 1024,
    epoch: int = 0,
    ema_step: int = 0,
) -> ConditionBank:
    """Trigger the teacher once at ``t_m`` and build ``P_m`` from its prediction.

    The Ground Truth is never read here (plan §3.1/§5.3): a sample is valid iff the
    predicted star is a usable star *and* the polygon construction succeeded.
    """
    n = star_vertices.shape[0]
    m_max = cfg.delayed.polygon_condition.max_edges
    t_m = int(cfg.delayed.trigger_timestep)
    canvas = cfg.canvas_size
    teacher.eval()

    x0n = torch.from_numpy(
        scaler.norm(star_vertices).reshape(n, cfg.data_dim).astype(np.float32)
    ).to(device)
    g = torch.Generator(device=device).manual_seed(int(seed) + 17)
    rng = np.random.default_rng(int(seed) + 5)

    star_feats = np.zeros((n, cfg.delayed.star_condition.n_inputs))
    normals = np.zeros((n, m_max, 2))
    d = np.zeros((n, m_max))
    center = np.zeros((n, 2))
    mask = np.zeros((n, m_max), dtype=bool)
    valid = np.zeros(n, dtype=bool)
    trigger_valid = np.zeros(n, dtype=bool)
    failure = np.zeros(n, dtype=np.int64)
    residual = np.full(n, np.nan)
    x_tm_px = np.zeros((n, 10, 2))
    # diagnostics kept so the batch can be summarised with plan §5.2.9 keys
    mu = np.zeros((n, m_max))
    h_pred = np.zeros((n, m_max))
    radius = np.full(n, np.nan)
    area = np.full(n, np.nan)
    inradius = np.full(n, np.nan)
    edge_count = np.zeros(n, dtype=np.int64)
    n_faces = np.zeros(n, dtype=np.int64)
    center_offset = np.full(n, np.nan)
    area_ratio = np.full(n, np.nan)
    pred_gauge = np.full(n, np.nan)
    collision = np.full(n, np.nan)
    n_cut = np.zeros(n, dtype=np.int64)
    tau_cut = np.full(n, np.nan)

    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        b = sl.stop - sl.start
        noise = torch.randn((b, cfg.data_dim), generator=g, device=device)
        t = torch.full((b,), t_m, device=device, dtype=torch.long)
        xt = diffusion.q_sample(x0n[sl], t, noise)
        eps = teacher(xt, t, teacher.condition(b))
        x0_hat = diffusion.predict_x0_from_eps(xt, t, eps).detach().cpu().numpy()
        x0_hat_phys = scaler.denorm(x0_hat.reshape(b, 10, 2))
        x_tm_px[sl] = scaler.denorm(xt.detach().cpu().numpy().reshape(b, 10, 2))

        feats = extract_star_features(x0_hat_phys, cfg.delayed.star_features)
        # no fitted-star fallback (plan §5.3): an unusable prediction stays invalid
        polys = generate_polygons(x0_hat_phys, feats, rng, cfg.delayed.polygon_generator)
        star_feats[sl] = feats.feature_matrix(canvas)
        normals[sl] = polys.hs.normals
        d[sl] = polys.hs.d
        center[sl] = polys.hs.center
        mask[sl] = polys.hs.mask
        residual[sl] = feats.residual
        failure[sl] = np.where(feats.valid, polys.failure, np.array([1] * b, dtype=np.int64))
        valid[sl] = feats.valid & polys.valid
        trigger_valid[sl] = feats.valid & polys.trigger_valid
        mu[sl] = polys.mu
        h_pred[sl] = polys.h_pred
        radius[sl] = polys.radius
        area[sl] = polys.area
        inradius[sl] = polys.inradius
        edge_count[sl] = polys.edge_count
        n_faces[sl] = polys.n_faces
        center_offset[sl] = polys.center_offset_ratio
        area_ratio[sl] = polys.area_ratio
        pred_gauge[sl] = polys.pred_gauge_max
        collision[sl] = np.where(polys.valid, polys.collision_ratio, np.nan)
        n_cut[sl] = polys.num_cut_edges
        tau_cut[sl] = np.where(polys.valid, polys.cut_depth_tau, np.nan)

    polygon_summary = PolygonBatch(
        hs=HalfspaceSet(normals=normals, d=d, center=center, mask=mask),
        valid=valid,
        failure=failure,
        trigger_valid=trigger_valid,
        collision_target=float(cfg.delayed.polygon_generator.collision_target),
        collision_ratio_min=float(cfg.delayed.polygon_generator.collision_ratio_min),
        collision_ratio_max=float(cfg.delayed.polygon_generator.collision_ratio_max),
        mu=mu,
        h_pred=h_pred,
        radius=radius,
        area=area,
        inradius=inradius,
        n_vertices=mask.sum(axis=1),
        edge_count=edge_count,
        n_faces=n_faces,
        center_offset_ratio=center_offset,
        area_ratio=area_ratio,
        collision_ratio=collision,
        num_cut_edges=n_cut,
        cut_depth_tau=tau_cut,
        pred_gauge_max=pred_gauge,
    ).summary()
    polygon_summary["x_tm_px_mean"] = float(np.nanmean(x_tm_px))

    return ConditionBank(
        star_feats=star_feats,
        normals=normals,
        d=d,
        center=center,
        mask=mask,
        valid=valid,
        failure=failure,
        residual=residual,
        polygon_summary=polygon_summary,
        epoch=epoch,
        ema_step=ema_step,
    )


def _ema_decay(base: float, step: int, warmup: int) -> float:
    if warmup <= 0:
        return base
    return min(base, (1.0 + step) / (warmup + step))


@torch.no_grad()
def update_ema(ema: DelayedDenoiser, model: DelayedDenoiser, decay: float) -> None:
    for pe, pm in zip(ema.state_dict().values(), model.state_dict().values()):
        if pe.dtype.is_floating_point:
            pe.mul_(decay).add_(pm.detach(), alpha=1.0 - decay)
        else:
            pe.copy_(pm)


def loss_pre(
    model: DelayedDenoiser,
    x0n: torch.Tensor,
    diffusion: GaussianDiffusion,
    t: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """DDPM objective with null conditions (plan §3.2, ``t > t_m``)."""
    eps = model(diffusion.q_sample(x0n, t, noise), t, model.condition(x0n.shape[0]))
    return F.mse_loss(eps, noise)


def loss_post(
    model: DelayedDenoiser,
    cond: dict,
    x0n: torch.Tensor,
    diffusion: GaussianDiffusion,
    t: torch.Tensor,
    noise: torch.Tensor,
    canvas: float,
) -> torch.Tensor:
    """DDPM objective on the **raw** target with the frozen polygon condition.

    ``x0n`` and ``cond`` are aligned rows of one batch; the target is ``X_0`` itself,
    so the only difference from ``loss_pre`` is the conditioning (plan §3.1/§4.2).
    """
    edge, edge_mask, ref = polygon_condition_tensors(
        cond["normals"], cond["d"], cond["center"], cond["mask"], canvas
    )
    emb = model.condition(
        x0n.shape[0],
        star_feats=cond["star_feats"],
        edge_feats=edge,
        edge_mask=edge_mask,
        ref=ref,
    )
    eps = model(diffusion.q_sample(x0n, t, noise), t, emb)
    return F.mse_loss(eps, noise)


@torch.no_grad()
def evaluate_batch(
    model: DelayedDenoiser,
    fixed: dict,
    bank: BankTensors | None,
    diffusion: GaussianDiffusion,
    device: torch.device,
    t_trigger: int,
    stage: str,
    canvas: float,
) -> dict:
    """Fixed-sample validation loss on the pre and post halves."""
    model.eval()
    t = fixed["t"].to(device)
    noise = fixed["noise"].to(device)
    x0n = fixed["x0"].to(device)
    post = t <= t_trigger
    out = {"val_pre": float("nan"), "val_post": float("nan"), "val_post_count": 0}

    if stage in ("pre", "joint") and torch.any(~post):
        sel = ~post
        out["val_pre"] = float(loss_pre(model, x0n[sel], diffusion, t[sel], noise[sel]).item())
    if stage in ("post", "joint") and torch.any(post) and bank is not None:
        usable = fixed["usable"].to(device) & post
        if bool(torch.any(usable)):
            sel = torch.nonzero(usable, as_tuple=False).squeeze(-1)
            out["val_post"] = float(
                loss_post(model, bank.gather(sel), x0n[sel], diffusion, t[sel], noise[sel],
                          canvas).item()
            )
            out["val_post_count"] = int(sel.numel())
    model.train()
    vals = [v for v in (out["val_pre"], out["val_post"]) if np.isfinite(v)]
    out["val_total"] = float(np.mean(vals)) if vals else float("nan")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train the delayed polygon-conditioned diffusion (v3)")
    ap.add_argument("--config", default="delayed_polygon_gauge")
    ap.add_argument("--dataset", required=True, help="dataset directory holding train.npz/val.npz")
    ap.add_argument("--stage", default="joint", choices=STAGES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--refresh-every", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug: cap the train split")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--no-warm-start", action="store_true")
    ap.add_argument("--init", default=None, help="override the warm-start checkpoint")
    args = ap.parse_args(argv)

    cfg = ExperimentConfig.load(args.config)
    train_cfg = dict(cfg.train)
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    set_seed(args.seed)
    dataset_dir = Path(args.dataset)
    tag = args.tag or f"v3_{args.stage}_s{args.seed}"
    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_ROOT / "training", tag)
    outdir.mkdir(parents=True, exist_ok=True)
    epochs = int(args.epochs or train_cfg["epochs"])
    t_trigger = int(cfg.delayed.trigger_timestep)
    refresh_every = int(args.refresh_every or train_cfg.get("condition_refresh_epochs", 5))
    canvas = float(cfg.canvas_size)
    dim = int(cfg.data_dim)
    needs_bank = args.stage in ("post", "joint")

    print(f"[train] stage={args.stage} seed={args.seed} device={device} out={outdir}")
    print(f"[train] trigger_timestep={t_trigger} refresh_every={refresh_every} target=X_0")

    train_split = load_split(dataset_dir / "train.npz", canvas)
    val_split = load_split(dataset_dir / "val.npz", canvas)
    star_train = np.asarray(train_split.arrays["star_vertices"], dtype=np.float64)
    star_val = np.asarray(val_split.arrays["star_vertices"], dtype=np.float64)
    if args.limit:
        star_train = star_train[: args.limit]
    n_train = star_train.shape[0]
    print(f"[train] train n={n_train} val n={star_val.shape[0]}")

    scaler = CoordScaler.from_data(star_train)
    x0n_train = torch.from_numpy(
        scaler.norm(star_train).reshape(n_train, dim).astype(np.float32)
    ).to(device)
    print(f"[train] scaler mean={scaler.mean.round(3)} std={scaler.std.round(3)}")

    dcfg = cfg.diffusion
    diffusion = GaussianDiffusion(
        num_timesteps=dcfg["num_timesteps"],
        schedule=dcfg["schedule"],
        cosine_s=dcfg.get("cosine_s", 0.008),
        abar_min=dcfg.get("abar_min", 1e-3),
    ).to(device)

    model = DelayedDenoiser(cfg.model, cfg.delayed.star_condition, cfg.delayed.polygon_condition).to(device)
    init_path = args.init or train_cfg.get("init_from_checkpoint")
    init_info: dict = {"warm_started": False}
    if not args.no_warm_start and init_path:
        path = Path(init_path)
        if not path.is_absolute():
            path = EXPERIMENT_ROOT / path
        if path.exists():
            # 宽松加载：形状一致的张量全部装入（骨干 + 星形/多边形编码器 + 输出头）。
            # 只装骨干会把 null_star/null_poly 留在随机初始化上，触发步的预测就完全失真。
            init_info = load_model_state(model, str(path))
            try:
                audit = audit_backbone_state(model, torch.load(str(path), map_location="cpu",
                                                               weights_only=False)["model"])
                init_info["backbone_compatible"] = audit.ok
            except Exception:  # noqa: BLE001 - 审计只是诊断信息
                init_info["backbone_compatible"] = None
            init_info["warm_started"] = True
            init_info["checkpoint"] = str(path)
            print(f"[train] warm start <- {path.name}: {init_info.get('n_loaded')} tensors, "
                  f"{len(init_info.get('skipped', []))} skipped")
        else:
            print(f"[train] warm-start checkpoint missing: {path}")
            init_info = {"warm_started": False, "missing": str(path)}
    model.train()
    teacher = copy.deepcopy(model).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    n_params = model.num_parameters()
    print(f"[train] params={n_params/1e6:.3f}M  warm_start={init_info['warm_started']}")

    opt = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]),
                            weight_decay=float(train_cfg["weight_decay"]))
    batch_size = int(train_cfg["batch_size"])
    steps_per_epoch = int(np.ceil(n_train / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=epochs * steps_per_epoch,
        eta_min=float(train_cfg.get("lr_floor_fraction", 0.05)) * float(train_cfg["lr"]),
    )
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    ema_base = float(train_cfg.get("ema_decay", 0.999))
    ema_warmup = int(train_cfg.get("ema_warmup", 200))
    val_every = int(train_cfg.get("val_every", 2))

    gval = torch.Generator(device="cpu").manual_seed(12345)
    n_val = min(int(train_cfg.get("val_samples", 1024)), star_val.shape[0])
    val_idx = torch.randperm(star_val.shape[0], generator=gval)[:n_val]
    fixed = {
        "idx": val_idx,
        "t": torch.randint(0, diffusion.num_timesteps, (n_val,), generator=gval),
        "noise": torch.randn((n_val, dim), generator=gval),
        "x0": torch.from_numpy(scaler.norm(star_val[val_idx.numpy()]).reshape(n_val, dim).astype(np.float32)),
        "usable": torch.ones(n_val, dtype=torch.bool),
    }

    history: list[dict] = []
    bank: ConditionBank | None = None
    bank_t: BankTensors | None = None
    val_bank: ConditionBank | None = None
    val_bank_t: BankTensors | None = None
    val_bank_frozen = False
    best_val = float("inf")
    best_epoch = -1
    patience = int(train_cfg.get("early_stop_patience", 80))
    min_delta = float(train_cfg.get("early_stop_min_delta", 1e-5))
    ema_step = 0
    t0 = time.perf_counter()
    _PROFILE_STEPS = bool(os.environ.get("DSH_PROFILE_STEPS"))

    log_path = outdir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "loss_pre", "loss_post", "val_pre", "val_post", "val_total",
                         "lr", "grad_norm", "n_pre", "n_post", "bank_valid_fraction",
                         "collision_target_rate", "refreshed", "epoch_s", "elapsed_s"])
        for epoch in range(1, epochs + 1):
            refreshed = needs_bank and (bank is None or (epoch - 1) % refresh_every == 0)
            if refreshed:
                t_ref = time.perf_counter()
                bank = build_condition_bank(teacher, star_train, diffusion, scaler, cfg,
                                            seed=args.seed * 1000 + epoch, device=device,
                                            epoch=epoch, ema_step=ema_step)
                bank_t = BankTensors.from_bank(bank, device)
                if not val_bank_frozen:
                    val_stars = star_val[val_idx.numpy()]
                    val_bank = build_condition_bank(teacher, val_stars, diffusion, scaler, cfg,
                                                    seed=args.seed * 1000 + epoch + 500,
                                                    device=device, epoch=epoch, ema_step=ema_step)
                    val_bank_t = BankTensors.from_bank(val_bank, device)
                    if val_bank.valid_fraction >= float(train_cfg.get("val_bank_min_valid", 0.5)):
                        val_bank_frozen = True
                        print(f"  [epoch {epoch}] validation bank frozen "
                              f"(valid {val_bank.valid_fraction*100:.1f}%)")
                summ = bank.polygon_summary
                print(f"  [epoch {epoch}] bank refreshed in {time.perf_counter()-t_ref:.1f}s  "
                      f"trigger {summ['trigger_star_valid_rate']*100:.1f}%  "
                      f"polygon {summ['polygon_valid_rate']*100:.1f}%  "
                      f"target {summ['collision_target_rate']*100:.1f}%  "
                      f"valid {bank.valid_fraction*100:.1f}%")

            model.train()
            perm = torch.randperm(n_train, device=device)
            sum_pre, n_pre, sum_post, n_post = 0.0, 0, 0.0, 0
            gnorm = 0.0
            t_epoch = time.perf_counter()
            for step_i, start in enumerate(range(0, n_train, batch_size)):
                t_step = time.perf_counter()
                idx = perm[start:start + batch_size]
                t = torch.randint(0, diffusion.num_timesteps, (idx.numel(),), device=device)
                noise = torch.randn((idx.numel(), dim), device=device)
                post = t <= t_trigger

                loss = torch.zeros((), device=device)
                stats = {"pre": 0.0, "post": 0.0}

                if args.stage in ("pre", "joint") and torch.any(~post):
                    sel = ~post
                    loss_pre_b = loss_pre(model, x0n_train[idx[sel]], diffusion, t[sel], noise[sel])
                    loss = loss + loss_pre_b
                    stats["pre"] = float(loss_pre_b.item())
                    sum_pre += stats["pre"] * int(sel.sum())
                    n_pre += int(sel.sum())

                if args.stage in ("post", "joint") and torch.any(post):
                    sel = post
                    ok = bank_t.valid[idx[sel]]
                    if torch.any(ok):
                        rows = idx[sel][ok]
                        loss_post_b = loss_post(model, bank_t.gather(rows), x0n_train[rows],
                                                diffusion, t[sel][ok], noise[sel][ok], canvas)
                        loss = loss + loss_post_b
                        stats["post"] = float(loss_post_b.item())
                        n_b = int(rows.numel())
                        sum_post += stats["post"] * n_b
                        n_post += n_b

                t_fwd = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                if loss.requires_grad:
                    loss.backward()
                    t_bwd = time.perf_counter()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
                    opt.step()
                scheduler.step()
                ema_step += 1
                update_ema(teacher, model, _ema_decay(ema_base, ema_step, ema_warmup))
                if _PROFILE_STEPS:
                    print(f"    [step {step_i}] {time.perf_counter() - t_step:.3f}s "
                          f"(fwd {t_fwd - t_step:.3f}s bwd {t_bwd - t_fwd:.3f}s "
                          f"pre {stats['pre']:.4f} post {stats['post']:.4f} n {idx.numel()})")

            loss_pre_ep = sum_pre / n_pre if n_pre else float("nan")
            loss_post_ep = sum_post / n_post if n_post else float("nan")
            summary_ep = bank.polygon_summary if bank is not None else {}
            row = {
                "epoch": epoch,
                "loss_pre": loss_pre_ep,
                "loss_post": loss_post_ep,
                "lr": opt.param_groups[0]["lr"],
                "grad_norm": gnorm,
                "n_pre": n_pre,
                "n_post": n_post,
                "bank_valid_fraction": bank.valid_fraction if bank is not None else float("nan"),
                "collision_target_rate": float(summary_ep.get("collision_target_rate", np.nan)),
                "refreshed": bool(refreshed),
            }
            if (epoch % val_every == 0 or epoch == 1) and (val_bank_t is not None or not needs_bank):
                fixed["usable"] = val_bank_t.valid if val_bank_t is not None else fixed["usable"]
                row.update(evaluate_batch(model, fixed, val_bank_t, diffusion, device, t_trigger,
                                          args.stage, canvas))
            else:
                row.update({"val_pre": float("nan"), "val_post": float("nan"),
                            "val_total": float("nan")})
            row["epoch_s"] = time.perf_counter() - t_epoch
            row["elapsed_s"] = time.perf_counter() - t0
            history.append(row)
            writer.writerow([epoch, f"{loss_pre_ep:.8f}", f"{loss_post_ep:.8f}",
                             f"{row['val_pre']:.8f}", f"{row['val_post']:.8f}",
                             f"{row['val_total']:.8f}", f"{row['lr']:.3e}", f"{gnorm:.4f}",
                             n_pre, n_post, f"{row['bank_valid_fraction']:.4f}",
                             f"{row['collision_target_rate']:.4f}", int(refreshed),
                             f"{row['epoch_s']:.2f}", f"{row['elapsed_s']:.2f}"])
            fh.flush()

            val_total = row.get("val_total", float("nan"))
            selectable = (not needs_bank or val_bank_frozen) and np.isfinite(val_total)
            if selectable and val_total < best_val - min_delta:
                best_val, best_epoch = val_total, epoch
                _save(outdir / "best.pt", model, teacher, cfg, scaler, args.seed, epoch, row,
                      init_info, args.stage)
            if epoch % 5 == 0 or epoch == 1:
                print(f"  epoch {epoch:4d}/{epochs}  pre {loss_pre_ep:.5f}  post {loss_post_ep:.5f}  "
                      f"val {val_total:.5f}  best {best_val:.5f}@{best_epoch}  "
                      f"{row['epoch_s']:.2f}s/ep  polys {row['bank_valid_fraction']*100:.0f}%")
            if not args.no_early_stop and best_epoch > 0 and epoch - best_epoch >= patience:
                print(f"  early stop at epoch {epoch} (best {best_val:.6f} @ {best_epoch})")
                break

    _save(outdir / "last.pt", model, teacher, cfg, scaler, args.seed, history[-1]["epoch"],
          history[-1], init_info, args.stage)
    if not (outdir / "best.pt").exists():
        import shutil

        print("[train] no epoch had a usable validation loss; keeping last.pt as best.pt")
        shutil.copyfile(outdir / "last.pt", outdir / "best.pt")
        best_epoch = history[-1]["epoch"]
    total_s = time.perf_counter() - t0
    summary = {
        "method": "delayed_polygon_gauge",
        "version": "v3",
        "stage": args.stage,
        "target": "X_0 (raw vertices, scaler-normalised)",
        "seed": args.seed,
        "device": str(device),
        "dataset": str(dataset_dir),
        "dataset_train_sha256": sha256_file(dataset_dir / "train.npz"),
        "n_train": n_train,
        "n_val": int(star_val.shape[0]),
        "epochs_run": len(history),
        "epochs_max": epochs,
        "best_epoch": best_epoch,
        "best_val_total": best_val,
        "train_time_s": total_s,
        "seconds_per_epoch": total_s / max(len(history), 1),
        "params_total": n_params,
        "steps_per_epoch": steps_per_epoch,
        "trigger_timestep": t_trigger,
        "refresh_every": refresh_every,
        "config": cfg.to_dict(),
        "scaler": scaler.to_dict(),
        "backbone_init": init_info,
        "environment": python_environment(),
        "git_sha": git_sha(),
        "checkpoint_best_sha256": sha256_file(outdir / "best.pt") if (outdir / "best.pt").exists() else None,
        "checkpoint_last_sha256": sha256_file(outdir / "last.pt"),
        "outdir": str(outdir),
        "all_finite": bool(all(np.isfinite(h["val_total"]) or h["epoch"] != 1 for h in history)),
    }
    dump_json(summary, outdir / "summary.json")
    dump_json(history, outdir / "history.json")
    dump_json(cfg.to_dict(), outdir / "config_resolved.json")
    if bank is not None:
        dump_json(bank.summary(), outdir / "polygon_generation_report.json")
    print(f"[train] done in {total_s:.1f}s  best val {best_val:.6f} @ epoch {best_epoch}")
    print(f"[train] checkpoints in {outdir}")
    return 0


def _save(path: Path, model: DelayedDenoiser, teacher: DelayedDenoiser, cfg: ExperimentConfig,
          scaler: CoordScaler, seed: int, epoch: int, row: dict, init_info: dict,
          stage: str) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "teacher": teacher.state_dict(),
            "method": "delayed_polygon_gauge",
            "version": "v3",
            "stage": stage,
            "epoch": int(epoch),
            "val_loss": float(row.get("val_total", float("nan"))),
            "train_log_row": row,
            "config": cfg.to_dict(),
            "scaler": scaler.to_dict(),
            "seed": int(seed),
            "trigger_timestep": int(cfg.delayed.trigger_timestep),
            "backbone_init": init_info,
        },
        path,
    )


if __name__ == "__main__":
    raise SystemExit(main())
