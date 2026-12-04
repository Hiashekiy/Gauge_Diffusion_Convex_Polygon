"""Joint training with the delayed conditioning mechanism (plan section 8).

Both phases are trained with the *same* network and the same condition logic that
inference uses (section 8: "训练和推理必须使用同一套条件生成逻辑"):

* prefix ``t > t_m``: ``S_t = Null_S``, ``G_t = Null_G``, target ``X0``;
* suffix ``t <= t_m``: conditions ``(S_m, G_m)`` come from an EMA teacher's
  prediction at ``t_m`` (never from the Ground-Truth star), frozen with
  stop-gradient, and the clean target is the *time-varying* Gauge image
  ``X0^{(t)} = F_{P_m, lambda(t)}(X0)`` with ``lambda`` from the same schedule the
  sampler uses.

``L = L_pre + L_post``, each normalised by its own valid sample count (section
8.4).  Polygon-generation failures are *counted*, never replaced by Ground Truth.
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
from .config import ExperimentConfig
from .gauge_schedule import progress_u, switch_mismatch
from .model import DelayedDenoiser, load_backbone_from_checkpoint, polygon_condition_tensors
from .polygon_generator import FAIL_LABELS, generate_polygons
from .star_features import extract_star_features
from .torch_ops import map_torch, progress_u_torch, schedule_lambda_torch

OUTPUT_ROOT = EXPERIMENT_ROOT / "outputs" / "delayed_polygon_gauge_diffusion"


@dataclass
class ConditionBank:
    """Per-sample trigger conditions built from the EMA teacher's prediction."""

    star_feats: np.ndarray  # (N, 5)
    normals: np.ndarray  # (N, M, 2)
    d: np.ndarray  # (N, M)
    center: np.ndarray  # (N, 2)
    mask: np.ndarray  # (N, M)
    valid: np.ndarray  # (N,)
    lambda_m: np.ndarray  # (N,)
    max_gauge: np.ndarray  # (N,)
    collision: np.ndarray  # (N,)
    failure: np.ndarray  # (N,)
    residual: np.ndarray  # (N,)
    polygon_summary: dict = field(default_factory=dict)
    switch_stats: dict = field(default_factory=dict)
    epoch: int = 0
    ema_step: int = 0

    @property
    def valid_fraction(self) -> float:
        return float(np.mean(self.valid))

    def summary(self) -> dict:
        return {
            "n_samples": int(self.valid.size),
            "n_valid": int(self.valid.sum()),
            "valid_fraction": self.valid_fraction,
            "failure_histogram": {
                FAIL_LABELS[int(k)]: int(v)
                for k, v in zip(*np.unique(self.failure, return_counts=True))
            },
            "selection": {
                "source": "ema_teacher_prediction_at_trigger",
                "ground_truth_used_for_conditions": False,
                "stop_gradient": True,
                "epoch": self.epoch,
                "ema_step": self.ema_step,
            },
            "polygon": self.polygon_summary,
            "star_feature_residual": _stats(self.residual),
            "switch_mismatch_ground_truth": self.switch_stats,
        }


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {
        "count": int(x.size),
        "min": float(x.min()),
        "mean": float(x.mean()),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
        "p99": float(np.percentile(x, 99)),
        "max": float(x.max()),
    }


@dataclass
class BankTensors:
    """The condition bank moved to the training device."""

    star_feats: torch.Tensor
    edge: torch.Tensor
    ref: torch.Tensor
    normals: torch.Tensor
    d: torch.Tensor
    center: torch.Tensor
    mask: torch.Tensor
    valid: torch.Tensor
    lambda_m: torch.Tensor

    @classmethod
    def from_bank(cls, bank: ConditionBank, canvas_size: float, device) -> "BankTensors":
        normals = torch.from_numpy(bank.normals).float().to(device)
        d = torch.from_numpy(bank.d).float().to(device)
        center = torch.from_numpy(bank.center).float().to(device)
        mask = torch.from_numpy(bank.mask).to(device)
        edge, mask_t, ref = polygon_condition_tensors(normals, d, center, mask, canvas_size)
        return cls(
            star_feats=torch.from_numpy(bank.star_feats).float().to(device),
            edge=edge,
            ref=ref,
            normals=normals,
            d=d,
            center=center,
            mask=mask_t,
            valid=torch.from_numpy(bank.valid).to(device),
            lambda_m=torch.from_numpy(np.nan_to_num(bank.lambda_m, nan=1.0)).float().to(device),
        )

    def gather(self, idx: torch.Tensor) -> dict:
        return {
            "star_feats": self.star_feats[idx],
            "edge": self.edge[idx],
            "ref": self.ref[idx],
            "normals": self.normals[idx],
            "d": self.d[idx],
            "center": self.center[idx],
            "mask": self.mask[idx],
            "lambda_m": self.lambda_m[idx],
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
    """Predict at ``t_m`` with Null conditions, then build one polygon per sample."""
    n = star_vertices.shape[0]
    m_max = cfg.delayed.polygon_condition.max_edges
    t_m = int(cfg.delayed.trigger_timestep)
    teacher.eval()

    x0n = torch.from_numpy(
        scaler.norm(star_vertices).reshape(n, 20).astype(np.float32)
    ).to(device)
    g = torch.Generator(device=device).manual_seed(int(seed) + 17)
    rng = np.random.default_rng(int(seed) + 5)

    star_feats = np.zeros((n, 5))
    normals = np.zeros((n, m_max, 2))
    d = np.zeros((n, m_max))
    center = np.zeros((n, 2))
    mask = np.zeros((n, m_max), dtype=bool)
    cut_mask = np.zeros((n, m_max), dtype=bool)
    area = np.full(n, np.nan)
    inradius = np.full(n, np.nan)
    n_faces = np.zeros(n, dtype=np.int64)
    edge_count = np.zeros(n, dtype=np.int64)
    attempts = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    lambda_m = np.full(n, np.nan)
    max_gauge = np.full(n, np.nan)
    collision = np.full(n, np.nan)
    failure = np.zeros(n, dtype=np.int64)
    residual = np.full(n, np.nan)

    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        b = sl.stop - sl.start
        x0 = x0n[sl]
        noise = torch.randn((b, 20), generator=g, device=device)
        t = torch.full((b,), t_m, device=device, dtype=torch.long)
        xt = diffusion.q_sample(x0, t, noise)
        eps = teacher(xt, t, teacher.condition(b))
        x0_hat = diffusion.predict_x0_from_eps(xt, t, eps).detach().cpu().numpy().reshape(b, 10, 2)
        x0_hat_phys = scaler.denorm(x0_hat)
        feats = extract_star_features(x0_hat_phys, cfg.delayed.star_features)
        seed_vertices = np.where(feats.valid[:, None, None], x0_hat_phys, feats.fitted_vertices())
        polys = generate_polygons(
            seed_vertices, feats, rng,
            cfg.delayed.polygon_generator, cfg.delayed.gauge_schedule,
        )
        star_feats[sl] = feats.feature_matrix(cfg.canvas_size)
        normals[sl] = polys.hs.normals
        d[sl] = polys.hs.d
        center[sl] = polys.hs.center
        mask[sl] = polys.hs.mask
        cut_mask[sl] = polys.cut_mask
        area[sl] = polys.area
        n_faces[sl] = polys.n_faces if polys.n_faces is not None else 0
        inradius[sl] = polys.inradius
        edge_count[sl] = polys.edge_count
        attempts[sl] = polys.attempts
        valid[sl] = polys.valid & feats.valid
        lambda_m[sl] = polys.lambda_initial
        max_gauge[sl] = polys.max_gauge
        collision[sl] = polys.collision_ratio
        failure[sl] = np.where(feats.valid, polys.failure, np.array(
            [1] * b, dtype=np.int64))  # 1 = "degenerate_star"
        residual[sl] = feats.residual

    # polygon-generation statistics of this refresh
    from .halfspace_ops import HalfspaceSet
    from .polygon_generator import PolygonBatch

    hs = HalfspaceSet(normals=normals, d=d, center=center, mask=mask)
    pb = PolygonBatch(
        hs=hs, collision_ratio=collision, max_gauge=max_gauge, lambda_initial=lambda_m,
        area=area, inradius=inradius, n_vertices=mask.sum(axis=1), edge_count=edge_count,
        cut_mask=cut_mask, attempts=attempts, valid=valid, failure=failure,
        n_faces=n_faces,
    )
    polygon_summary = pb.summary()

    # section 8.3: Delta_switch on the *Ground-Truth* star, for reporting only
    ok = valid
    switch_stats: dict = {}
    if np.any(ok):
        from .halfspace_ops import HalfspaceSet as _HS, gauge_map_lambda

        hs_ok = _HS(normals=normals[ok], d=d[ok], center=center[ok], mask=mask[ok])
        lam = np.where(np.isfinite(lambda_m[ok]), lambda_m[ok], 1.0)
        mapped = gauge_map_lambda(star_vertices[ok], hs_ok, lam)
        num = np.linalg.norm(mapped - star_vertices[ok], axis=2)
        den = np.linalg.norm(star_vertices[ok] - hs_ok.center[:, None, :], axis=2) + 1e-12
        switch_stats = _stats((num / den).max(axis=1))

    return ConditionBank(
        star_feats=star_feats, normals=normals, d=d, center=center, mask=mask,
        valid=valid, lambda_m=lambda_m, max_gauge=max_gauge, collision=collision,
        failure=failure, residual=residual, polygon_summary=polygon_summary,
        switch_stats=switch_stats, epoch=epoch, ema_step=ema_step,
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


def _post_targets(
    x0n_sub: torch.Tensor,
    idx: torch.Tensor,
    t: torch.Tensor,
    bank: BankTensors,
    scaler: CoordScaler,
    diffusion: GaussianDiffusion,
    t_trigger: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauge-mapped clean target for the suffix phase (torch, on device)."""
    cond = bank.gather(idx)
    x0_phys = scaler.torch_denorm(x0n_sub.reshape(-1, 10, 2))
    u = progress_u_torch(t, t_trigger, diffusion.alphas_cumprod)
    lam = schedule_lambda_torch(u, cond["lambda_m"])
    mapped = map_torch(x0_phys, cond["normals"], cond["d"], cond["center"], cond["mask"], lam)
    return scaler.torch_norm(mapped).reshape(mapped.shape[0], 20), lam


def evaluate_batch(
    model: DelayedDenoiser,
    fixed: dict,
    bank: BankTensors,
    scaler: CoordScaler,
    diffusion: GaussianDiffusion,
    device: torch.device,
    t_trigger: int,
) -> dict:
    """Fixed-sample validation loss, split into the two phases."""
    model.eval()
    idx = fixed["idx"].to(device)
    t = fixed["t"].to(device)
    noise = fixed["noise"].to(device)
    x0n = fixed["x0"].to(device)
    post = t <= t_trigger

    out = {"val_pre": float("nan"), "val_post": float("nan"), "val_post_count": 0}
    if torch.any(~post):
        sel = ~post
        xt = diffusion.q_sample(x0n[sel], t[sel], noise[sel])
        eps = model(xt, t[sel], model.condition(int(sel.sum())))
        out["val_pre"] = float(F.mse_loss(eps, noise[sel]).item())
    if torch.any(post):
        sel = post & bank.valid[idx]
        if not bool(torch.any(sel)):
            model.train()
            out["val_post_count"] = 0
            parts = [out[k] for k in ("val_pre", "val_post") if np.isfinite(out[k])]
            out["val_total"] = float(np.sum(parts)) if parts else float("nan")
            return out
        tgt, _ = _post_targets(x0n[sel], idx[sel], t[sel], bank, scaler, diffusion, t_trigger)
        xt = diffusion.q_sample(tgt, t[sel], noise[sel])
        cond = bank.gather(idx[sel])
        eps = model(
            xt, t[sel],
            model.condition(
                int(sel.sum()),
                star_feats=cond["star_feats"], edge_feats=cond["edge"],
                edge_mask=cond["mask"], ref=cond["ref"],
            ),
        )
        out["val_post"] = float(F.mse_loss(eps, noise[sel]).item())
        out["val_post_count"] = int(sel.sum())
    model.train()
    parts = [out[k] for k in ("val_pre", "val_post") if np.isfinite(out[k])]
    out["val_total"] = float(np.sum(parts)) if parts else float("nan")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train the delayed polygon-conditioned denoiser")
    ap.add_argument("--config", default="delayed_polygon_gauge")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--refresh-every", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug: cap the train split")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--no-warm-start", action="store_true")
    args = ap.parse_args(argv)

    cfg = ExperimentConfig.load(args.config)
    train_cfg = dict(cfg.train)
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    set_seed(args.seed)
    dataset_dir = Path(args.dataset)
    tag = args.tag or f"delayed_s{args.seed}"
    outdir = Path(args.outdir) if args.outdir else make_run_dir(OUTPUT_ROOT / "training", tag)
    outdir.mkdir(parents=True, exist_ok=True)
    epochs = int(args.epochs or train_cfg["epochs"])
    t_trigger = int(cfg.delayed.trigger_timestep)
    refresh_every = int(args.refresh_every or train_cfg.get("condition_refresh_epochs", 5))
    canvas = cfg.canvas_size

    print(f"[train] delayed_polygon_gauge seed={args.seed} device={device} out={outdir}")
    print(f"[train] trigger_timestep={t_trigger} refresh_every={refresh_every}")

    train_split = load_split(dataset_dir / "train.npz", canvas)
    val_split = load_split(dataset_dir / "val.npz", canvas)
    star_train = np.asarray(train_split.arrays["star_vertices"], dtype=np.float64)
    star_val = np.asarray(val_split.arrays["star_vertices"], dtype=np.float64)
    if args.limit:
        star_train = star_train[: args.limit]
    n_train = star_train.shape[0]
    print(f"[train] train n={n_train} val n={star_val.shape[0]}")

    # the diffusion variable is the *physical* star vertex set (plan 1.1), scaled by
    # the same global affine map the existing runs use (numerical conditioning only)
    scaler = CoordScaler.from_data(star_train)
    x0n_train = torch.from_numpy(
        scaler.norm(star_train).reshape(n_train, 20).astype(np.float32)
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
    init_info: dict = {"warm_started": False}
    if not args.no_warm_start and train_cfg.get("init_from_checkpoint"):
        path = Path(train_cfg["init_from_checkpoint"])
        if not path.is_absolute():
            path = EXPERIMENT_ROOT / path
        if path.exists():
            init_info = load_backbone_from_checkpoint(model, str(path))
            init_info["warm_started"] = True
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

    # fixed validation sample (same idx / t / noise every epoch)
    gval = torch.Generator(device="cpu").manual_seed(12345)
    n_val = min(int(train_cfg.get("val_samples", 1024)), star_val.shape[0])
    val_idx = torch.randperm(star_val.shape[0], generator=gval)[:n_val]
    fixed = {
        "idx": val_idx,
        "t": torch.randint(0, diffusion.num_timesteps, (n_val,), generator=gval),
        "noise": torch.randn((n_val, 20), generator=gval),
        "x0": torch.from_numpy(scaler.norm(star_val[val_idx.numpy()]).reshape(n_val, 20).astype(np.float32)),
    }

    history: list[dict] = []
    bank: ConditionBank | None = None
    bank_t: BankTensors | None = None
    val_bank: ConditionBank | None = None
    val_bank_t: BankTensors | None = None
    val_bank_frozen = False
    switch_history: list[dict] = []
    best_val = float("inf")
    best_epoch = -1
    patience = int(train_cfg.get("early_stop_patience", 80))
    min_delta = float(train_cfg.get("early_stop_min_delta", 1e-5))
    ema_step = 0
    t0 = time.perf_counter()

    log_path = outdir / "train_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "loss_pre", "loss_post", "val_pre", "val_post", "lr",
                         "grad_norm", "n_post", "bank_valid_fraction", "refreshed", "epoch_s", "elapsed_s"])
        for epoch in range(1, epochs + 1):
            refreshed = bank is None or (epoch - 1) % refresh_every == 0
            if refreshed:
                t_ref = time.perf_counter()
                bank = build_condition_bank(teacher, star_train, diffusion, scaler, cfg,
                                            seed=args.seed * 1000 + epoch, device=device,
                                            epoch=epoch, ema_step=ema_step)
                bank_t = BankTensors.from_bank(bank, canvas, device)
                if not val_bank_frozen:
                    # The validation conditions are frozen as soon as enough of them
                    # are valid: while the valid subset is still growing it only holds
                    # the "easy" samples, so a continuously rebuilt val bank would make
                    # val_post incomparable across epochs (and would favour the first
                    # epochs, whose valid set is tiny).
                    val_bank = build_condition_bank(teacher, star_val, diffusion, scaler, cfg,
                                                    seed=args.seed * 1000 + epoch + 500, device=device,
                                                    epoch=epoch, ema_step=ema_step)
                    val_bank_t = BankTensors.from_bank(val_bank, canvas, device)
                    if val_bank.valid_fraction >= float(train_cfg.get("val_bank_min_valid", 0.5)):
                        val_bank_frozen = True
                        print(f"  [epoch {epoch}] validation condition bank frozen "
                              f"(valid {val_bank.valid_fraction*100:.1f}%)")
                switch_history.append({"epoch": epoch, **bank.switch_stats})
                print(f"  [epoch {epoch}] conditions refreshed in {time.perf_counter()-t_ref:.1f}s  "
                      f"valid polygons {bank.valid_fraction*100:.1f}%  "
                      f"switch mismatch p99 {bank.switch_stats.get('p99', float('nan')):.4f}")

            model.train()
            perm = torch.randperm(n_train, device=device)
            sum_pre, n_pre, sum_post, n_post = 0.0, 0, 0.0, 0
            gnorm = 0.0
            t_epoch = time.perf_counter()
            for start in range(0, n_train, batch_size):
                idx = perm[start:start + batch_size]
                t = torch.randint(0, diffusion.num_timesteps, (idx.numel(),), device=device)
                noise = torch.randn((idx.numel(), 20), device=device)
                post = t <= t_trigger

                loss = torch.zeros((), device=device)
                stats = {"pre": 0.0, "post": 0.0}

                if torch.any(~post):
                    sel = ~post
                    x0 = x0n_train[idx[sel]]
                    xt = diffusion.q_sample(x0, t[sel], noise[sel])
                    eps = model(xt, t[sel], model.condition(int(sel.sum())))
                    loss_pre = F.mse_loss(eps, noise[sel])
                    loss = loss + loss_pre
                    stats["pre"] = float(loss_pre.item())
                    sum_pre += stats["pre"] * int(sel.sum())
                    n_pre += int(sel.sum())

                if torch.any(post):
                    sel = post
                    ok = bank_t.valid[idx[sel]]
                    if torch.any(ok):
                        sel_idx = idx[sel][ok]
                        t_sel = t[sel][ok]
                        noise_sel = noise[sel][ok]
                        tgt, _ = _post_targets(
                            x0n_train[sel_idx], sel_idx, t_sel, bank_t, scaler, diffusion, t_trigger
                        )
                        xt = diffusion.q_sample(tgt, t_sel, noise_sel)
                        cond = bank_t.gather(sel_idx)
                        eps = model(
                            xt, t_sel,
                            model.condition(int(sel_idx.numel()),
                                            star_feats=cond["star_feats"], edge_feats=cond["edge"],
                                            edge_mask=cond["mask"], ref=cond["ref"]),
                        )
                        loss_post = F.mse_loss(eps, noise_sel)
                        loss = loss + loss_post
                        stats["post"] = float(loss_post.item())
                        sum_post += stats["post"] * int(sel_idx.numel())
                        n_post += int(sel_idx.numel())

                opt.zero_grad(set_to_none=True)
                if loss.requires_grad:
                    loss.backward()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
                    opt.step()
                scheduler.step()
                ema_step += 1
                update_ema(teacher, model, _ema_decay(ema_base, ema_step, ema_warmup))

            loss_pre_ep = sum_pre / n_pre if n_pre else float("nan")
            loss_post_ep = sum_post / n_post if n_post else float("nan")
            row = {
                "epoch": epoch,
                "loss_pre": loss_pre_ep,
                "loss_post": loss_post_ep,
                "lr": opt.param_groups[0]["lr"],
                "grad_norm": gnorm,
                "n_pre": n_pre,
                "n_post": n_post,
                "bank_valid_fraction": bank.valid_fraction,
                "refreshed": bool(refreshed),
            }
            if epoch % val_every == 0 or epoch == 1:
                row.update(evaluate_batch(model, fixed, val_bank_t, scaler, diffusion, device, t_trigger))
            else:
                row.update({"val_pre": float("nan"), "val_post": float("nan"), "val_total": float("nan")})
            row["epoch_s"] = time.perf_counter() - t_epoch
            row["elapsed_s"] = time.perf_counter() - t0
            history.append(row)
            writer.writerow([epoch, f"{loss_pre_ep:.8f}", f"{loss_post_ep:.8f}",
                             f"{row['val_pre']:.8f}", f"{row['val_post']:.8f}",
                             f"{row['lr']:.3e}", f"{gnorm:.4f}", n_post,
                             f"{bank.valid_fraction:.4f}", int(refreshed),
                             f"{row['epoch_s']:.2f}", f"{row['elapsed_s']:.2f}"])
            fh.flush()

            # Model selection needs *both* phase losses: while the condition bank
            # still has no valid polygon, val_post is unavailable and a partial sum
            # would systematically favour the very first epochs.
            val_total = row.get("val_total", float("nan"))
            selectable = (
                val_bank_frozen
                and np.isfinite(row.get("val_pre", np.nan))
                and np.isfinite(row.get("val_post", np.nan))
            )
            if selectable and np.isfinite(val_total) and val_total < best_val - min_delta:
                best_val, best_epoch = val_total, epoch
                _save(outdir / "best.pt", model, teacher, cfg, scaler, args.seed, epoch, row, init_info)
            if epoch % 5 == 0 or epoch == 1:
                print(f"  epoch {epoch:4d}/{epochs}  pre {loss_pre_ep:.5f}  post {loss_post_ep:.5f}  "
                      f"val {val_total:.5f}  best {best_val:.5f}@{best_epoch}  "
                      f"{row['epoch_s']:.2f}s/ep  polys {bank.valid_fraction*100:.0f}%")
            if not args.no_early_stop and best_epoch > 0 and epoch - best_epoch >= patience:
                print(f"  early stop at epoch {epoch} (best {best_val:.6f} @ {best_epoch})")
                break

    _save(outdir / "last.pt", model, teacher, cfg, scaler, args.seed, history[-1]["epoch"], history[-1], init_info)
    if not (outdir / "best.pt").exists():
        import shutil

        print("[train] no epoch had both phase losses available; keeping last.pt as best.pt")
        shutil.copyfile(outdir / "last.pt", outdir / "best.pt")
        best_epoch = history[-1]["epoch"]
    total_s = time.perf_counter() - t0
    summary = {
        "method": "delayed_polygon_gauge",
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
        "all_finite": bool(all(np.isfinite(h["loss_pre"]) or np.isfinite(h["loss_post"]) for h in history)),
    }
    dump_json(summary, outdir / "summary.json")
    dump_json(history, outdir / "history.json")
    dump_json(cfg.to_dict(), outdir / "config_resolved.json")
    if bank is not None:
        dump_json(bank.summary(), outdir / "polygon_generation_report.json")
    dump_json({"switch_mismatch_history": switch_history,
               "final": bank.switch_stats if bank else {},
               "note": ("Delta_switch is measured on the Ground-Truth star with the "
                        "predicted-star lambda_m; section 8.3 warns it need not be <= 5%")},
              outdir / "switch_mismatch.json")
    print(f"[train] done in {total_s:.1f}s  best val {best_val:.6f} @ epoch {best_epoch}")
    print(f"[train] checkpoints in {outdir}")
    return 0


def _save(path: Path, model: DelayedDenoiser, teacher: DelayedDenoiser, cfg: ExperimentConfig,
          scaler: CoordScaler, seed: int, epoch: int, row: dict, init_info: dict) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "teacher": teacher.state_dict(),
            "method": "delayed_polygon_gauge",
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
