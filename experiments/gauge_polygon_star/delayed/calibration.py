"""Offline calibration of the Gauge margin ``rho_cal`` and the bridge noise (v3 §4.5, §8.2).

Stage B of the plan: the polygon offsets

    d_j = h_j^pred + rho_cal * r_m + mu_j

must contain the *Ground-Truth* star with a Gauge margin, so that the label
``z_0^G = F^{-1}_{P_m,1}(X_0^gt)`` stays invertible by construction (plan §6.2).
``rho_cal`` is therefore measured, not tuned:

    rho = max_{i, phi} [ h_i^gt(phi) / gamma_target - h_i^pred(phi) ]_+ / r_i,

with the maximisation over the dense direction grid ``phi`` (720 by default) and
over the polygon centres of the very same generator, plus ``delta_rho`` as the
distribution tail guard.  The predicted star and the polygons come from the EMA
teacher exactly as they will at inference time; no label ever enters the
generator itself.

The calibration also measures ``sigma_b``: the bridge noise is a *fraction of the
RMS Gauge displacement* of the hand-off state ``z_m - c`` in the standardised
coordinates the bridge is trained in.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import ExperimentConfig
from .handoff import handoff
from .polygon_generator import generate_polygons
from .star_features import extract_star_features

__all__ = [
    "Calibration",
    "load_calibration",
    "teacher_prediction_at_trigger",
    "dense_directions",
    "required_rho",
    "verify_calibration",
    "calibrate",
    "main",
]


@dataclass
class Calibration:
    """Result of stage B, serialisable and re-loadable by train/sampling."""

    rho_cal: float
    sigma_b: float
    gamma_target: float = 0.85
    n_directions: int = 720
    delta_rho: float = 0.02
    diagnostics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "rho_cal": float(self.rho_cal),
            "sigma_b": float(self.sigma_b),
            "gamma_target": float(self.gamma_target),
            "n_directions": int(self.n_directions),
            "delta_rho": float(self.delta_rho),
            "diagnostics": self.diagnostics,
        }

    @property
    def lambda_hint(self) -> float:
        """Sanity number: ``21`` for the plan's ``eps_h = 0.05`` (§5.2)."""
        from .lambda_schedule import lambda_multiplier

        return lambda_multiplier()


def load_calibration(path: str | Path) -> Calibration:
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Calibration(
        rho_cal=float(data["rho_cal"]),
        sigma_b=float(data["sigma_b"]),
        gamma_target=float(data.get("gamma_target", 0.85)),
        n_directions=int(data.get("n_directions", 720)),
        delta_rho=float(data.get("delta_rho", 0.02)),
        diagnostics=dict(data.get("diagnostics", data)),
    )


# ------------------------------------------------------------------ teacher
def teacher_prediction_at_trigger(
    teacher,
    diffusion,
    scaler,
    star_px: np.ndarray,
    t_trigger: int,
    seed: int = 0,
    chunk: int = 500,
    device: str = "cpu",
) -> dict:
    """Add noise at ``t_m`` and read the teacher's clean prediction (§8.3 step 2)."""
    import torch

    x = np.asarray(star_px, dtype=np.float64)
    n = x.shape[0]
    x_norm = scaler.norm(x)
    rng = np.random.default_rng(seed)
    x_tm = np.zeros_like(x_norm)
    x_hat_norm = np.zeros_like(x_norm)
    eps_hat = np.zeros_like(x_norm)

    was_training = teacher.training
    teacher.eval()
    with torch.no_grad():
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            xb = torch.as_tensor(x_norm[start:stop], dtype=torch.float32, device=device)
            noise = torch.as_tensor(
                rng.standard_normal(xb.shape), dtype=torch.float32, device=device
            )
            t = torch.full((xb.shape[0],), int(t_trigger), dtype=torch.long, device=device)
            xt = diffusion.q_sample(xb, t, noise)
            eps = teacher(xt, t, teacher.condition(xb.shape[0]))
            x0 = diffusion.predict_x0_from_eps(xt, t, eps)
            x_tm[start:stop] = xt.detach().cpu().numpy()
            eps_hat[start:stop] = eps.detach().cpu().numpy()
            x_hat_norm[start:stop] = x0.detach().cpu().numpy()
    if was_training:
        teacher.train()

    return {
        "x_tm_norm": x_tm,
        "x0_hat_norm": x_hat_norm,
        "eps_hat": eps_hat,
        "x0_hat_px": scaler.denorm(x_hat_norm),
    }


# ------------------------------------------------------------------ geometry
def dense_directions(n_directions: int = 720) -> np.ndarray:
    """Uniform unit directions ``(n, 2)`` -- the ``phi`` grid of §4.5."""
    if n_directions < 16:
        raise ValueError("n_directions must be >= 16 for a meaningful maximum")
    phi = 2.0 * np.pi * np.arange(n_directions) / n_directions
    return np.stack([np.cos(phi), np.sin(phi)], axis=-1)


def _support_max(points: np.ndarray, center: np.ndarray, dirs: np.ndarray, chunk: int = 512) -> np.ndarray:
    """``h(phi) = max_j a(phi) . (x_j - c)`` for every sample and direction."""
    out = np.empty((points.shape[0], dirs.shape[0]), dtype=np.float64)
    rel = points - center[:, None, :]
    for start in range(0, points.shape[0], chunk):
        stop = min(start + chunk, points.shape[0])
        out[start:stop] = np.einsum("bkd,nd->bkn", rel[start:stop], dirs).max(axis=1)
    return out


def required_rho(
    pred_px: np.ndarray,
    gt_px: np.ndarray,
    center_px: np.ndarray,
    radius_px: np.ndarray,
    gamma_target: float,
    n_directions: int = 720,
    chunk: int = 512,
) -> np.ndarray:
    """Per-sample minimal margin ``[h^gt/gamma - h^pred]_+ / r`` over the grid (§4.5)."""
    if not (0.0 < gamma_target < 1.0):
        raise ValueError(f"gamma_target must be in (0,1), got {gamma_target}")
    dirs = dense_directions(n_directions)
    h_pred = _support_max(np.asarray(pred_px, dtype=np.float64), center_px, dirs, chunk)
    h_gt = _support_max(np.asarray(gt_px, dtype=np.float64), center_px, dirs, chunk)
    need = np.maximum(h_gt / float(gamma_target) - h_pred, 0.0) / np.maximum(radius_px, 1e-12)[:, None]
    return need.max(axis=1)


# ------------------------------------------------------------------ verify
def verify_calibration(
    teacher,
    diffusion,
    scaler,
    cfg,
    star_px: np.ndarray,
    rho_cal: float,
    *,
    seeds: tuple[int, ...] = (0, 1, 2),
    limit: int | None = None,
    device: str = "cpu",
    n_directions: int = 720,
) -> dict:
    """Re-check ``max_i g_{P_m}(X_0^gt - c) <= gamma_target`` with the *real* generator."""
    gamma = float(cfg.delayed.calibration.gamma_target)
    star = np.asarray(star_px, dtype=np.float64)
    if limit is not None:
        star = star[:limit]
    pred = teacher_prediction_at_trigger(
        teacher,
        diffusion,
        scaler,
        star,
        cfg.delayed.trigger_timestep,
        seed=int(cfg.delayed.calibration.seed),
        chunk=int(cfg.delayed.calibration.chunk),
        device=device,
    )
    feats = extract_star_features(pred["x0_hat_px"])
    usable = np.asarray(feats.valid, dtype=bool)
    hs_gauge = []
    for seed in seeds:
        rng = np.random.default_rng([int(cfg.delayed.calibration.seed), int(seed)])
        polys = generate_polygons(
            pred["x0_hat_px"], feats, rng, cfg.delayed.polygon_generator, rho_cal=rho_cal
        )
        rows = usable & polys.valid
        if not np.any(rows):
            continue
        normals = polys.hs.normals[rows]
        d = polys.hs.d[rows]
        mask = polys.hs.mask[rows]
        center = polys.hs.center[rows]
        gt_rel = star[rows] - center[:, None, :]
        g = np.einsum("bkd,bmd->bkm", gt_rel, normals)
        g = np.where(mask[:, None, :], g / np.where(mask, d, 1.0)[:, None, :], -np.inf)
        hs_gauge.append(g.max(axis=(1, 2)))

    if not hs_gauge:
        return {"all_ok": False, "reason": "no usable sample", "seeds": list(seeds)}
    gauge = np.concatenate(hs_gauge)
    return {
        "all_ok": bool(gauge.max() <= gamma),
        "gamma_target": gamma,
        "n_checked": int(gauge.size),
        "gt_gauge_max": float(gauge.max()),
        "gt_gauge_p50": float(np.percentile(gauge, 50)),
        "gt_invertible_rate": float(np.mean(gauge < 1.0)),
        "margin_to_gamma": float(gamma - gauge.max()),
        "seeds": list(seeds),
    }


def _bridge_noise(
    teacher,
    diffusion,
    scaler,
    cfg,
    star_px: np.ndarray,
    rho_cal: float,
    device: str = "cpu",
) -> dict:
    """Measure ``sigma_b`` from the RMS Gauge displacement of ``z_m - c`` (§6.3)."""
    star = np.asarray(star_px, dtype=np.float64)
    pred = teacher_prediction_at_trigger(
        teacher,
        diffusion,
        scaler,
        star,
        cfg.delayed.trigger_timestep,
        seed=int(cfg.delayed.calibration.seed) + 1,
        chunk=int(cfg.delayed.calibration.chunk),
        device=device,
    )
    feats = extract_star_features(pred["x0_hat_px"])
    rng = np.random.default_rng([int(cfg.delayed.calibration.seed), 99])
    polys = generate_polygons(
        pred["x0_hat_px"], feats, rng, cfg.delayed.polygon_generator, rho_cal=rho_cal
    )
    rows = np.asarray(feats.valid, dtype=bool) & polys.valid
    if not np.any(rows):
        raise RuntimeError("no usable sample for the bridge-noise calibration")

    hs_n = polys.hs.subset(np.nonzero(rows)[0]).to_normalized(scaler.std, scaler.mean)
    x_tm_n = pred["x_tm_norm"][rows]
    ho = handoff(
        x_tm_n,
        hs_n,
        lam_floor=cfg.delayed.lambda_schedule.lambda_floor,
        delta_lambda=cfg.delayed.lambda_schedule.delta_lambda,
        eps=cfg.delayed.lambda_schedule.relative_displacement_eps,
    )
    ok = ho.valid
    disp = ho.z_m[ok] - hs_n.center[ok][:, None, :]
    rms_norm = float(np.sqrt(np.mean(np.sum(disp**2, axis=2))))
    disp_px = disp * scaler.std.reshape(1, 1, 2)
    rms_px = float(np.sqrt(np.mean(np.sum(disp_px**2, axis=2))))
    fraction = float(cfg.delayed.calibration.bridge_noise_fraction)
    return {
        "sigma_b": fraction * rms_norm,
        "bridge_noise_fraction": fraction,
        "z_displacement_rms_norm": rms_norm,
        "z_displacement_rms_px": rms_px,
        "handoff_valid_rate": ho.valid_rate,
        "lam_m_p50": float(np.percentile(ho.lam_m[ok], 50)),
    }


# ------------------------------------------------------------------ driver
def calibrate(
    teacher,
    diffusion,
    scaler,
    cfg: ExperimentConfig,
    star_px: np.ndarray,
    *,
    out_path: str | Path,
    device: str = "cpu",
    limit: int | None = None,
    log=print,
) -> dict:
    """Run stage B end to end and write the calibration JSON (§4.5, §8.2)."""
    from ..utils import dump_json, git_sha

    cal_cfg = cfg.delayed.calibration
    star = np.asarray(star_px, dtype=np.float64)
    if limit is not None:
        star = star[:limit]
    log(f"[calib] {star.shape[0]} training stars, t_m = {cfg.delayed.trigger_timestep}")

    pred = teacher_prediction_at_trigger(
        teacher,
        diffusion,
        scaler,
        star,
        cfg.delayed.trigger_timestep,
        seed=int(cal_cfg.seed),
        chunk=int(cal_cfg.chunk),
        device=device,
    )
    feats = extract_star_features(pred["x0_hat_px"])
    usable = np.asarray(feats.valid, dtype=bool)
    log(f"[calib] trigger star usable {usable.mean():.1%} ({int(usable.sum())}/{usable.size})")

    # centres and radii do not depend on rho_cal: build with rho = 0 first
    base = generate_polygons(
        pred["x0_hat_px"], feats, np.random.default_rng([int(cal_cfg.seed), 7]),
        cfg.delayed.polygon_generator, rho_cal=0.0,
    )
    rows = usable & base.valid
    if not np.any(rows):
        raise RuntimeError("calibration found no constructible polygon")
    need = required_rho(
        pred["x0_hat_px"][rows],
        star[rows],
        base.hs.center[rows],
        base.radius[rows],
        float(cal_cfg.gamma_target),
        int(cal_cfg.n_directions),
    )
    rho_cal = float(need.max() + float(cal_cfg.delta_rho))
    log(f"[calib] rho_cal = {rho_cal:.6f} (required max {need.max():.6f})")

    verify = verify_calibration(
        teacher, diffusion, scaler, cfg, star, rho_cal, device=device,
        n_directions=int(cal_cfg.n_directions),
    )
    log(f"[calib] verification gt_gauge_max {verify['gt_gauge_max']:.4f} "
        f"(gamma {verify['gamma_target']:.2f}) all_ok={verify['all_ok']}")

    bridge = _bridge_noise(teacher, diffusion, scaler, cfg, star, rho_cal, device=device)
    log(f"[calib] sigma_b = {bridge['sigma_b']:.6f}")

    report = {
        "rho_cal": rho_cal,
        "sigma_b": float(bridge["sigma_b"]),
        "gamma_target": float(cal_cfg.gamma_target),
        "n_directions": int(cal_cfg.n_directions),
        "delta_rho": float(cal_cfg.delta_rho),
        "n_usable": int(rows.sum()),
        "n_total": int(star.shape[0]),
        "trigger_valid_rate": float(usable.mean()),
        "rho_required": {
            "max": float(need.max()),
            "p99": float(np.percentile(need, 99)),
            "p50": float(np.percentile(need, 50)),
        },
        "verification": verify,
        "bridge": bridge,
        "git_sha": git_sha(),
        "config": {
            "trigger_timestep": int(cfg.delayed.trigger_timestep),
            "gamma_target": float(cal_cfg.gamma_target),
            "n_directions": int(cal_cfg.n_directions),
            "delta_rho": float(cal_cfg.delta_rho),
            "bridge_noise_fraction": float(cal_cfg.bridge_noise_fraction),
            "relative_displacement_eps": float(cfg.delayed.lambda_schedule.relative_displacement_eps),
            "lambda_floor": float(cfg.delayed.lambda_schedule.lambda_floor),
            "delta_lambda": float(cfg.delayed.lambda_schedule.delta_lambda),
            "polygon_generator": {
                "slack_fraction": list(cfg.delayed.polygon_generator.slack_fraction),
                "min_edges": int(cfg.delayed.polygon_generator.min_edges),
                "max_edges": int(cfg.delayed.polygon_generator.max_edges),
            },
        },
        "seed": int(cal_cfg.seed),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(out_path, report)
    log(f"[calib] wrote {out_path}")
    return report


def main(argv: list[str] | None = None) -> int:
    from ..data.dataset import load_split
    from ..models.normalization import CoordScaler
    from .config import make_diffusion
    from .model import DelayedDenoiser, load_model_state

    parser = argparse.ArgumentParser(description="calibrate rho_cal / sigma_b (plan v3 §4.5)")
    parser.add_argument("--config", default="delayed_polygon_gauge")
    parser.add_argument("--dataset", required=True, help="train.npz of the dataset split")
    parser.add_argument("--checkpoint", required=True, help="stage-A EMA checkpoint")
    parser.add_argument("--out", required=True, help="calibration.json destination")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    cfg = ExperimentConfig.load(args.config)
    data = load_split(Path(args.dataset))
    star = np.asarray(data.arrays["star_vertices"], dtype=np.float64)

    import torch

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    scaler = CoordScaler.from_dict(ckpt["scaler"]) if "scaler" in ckpt else CoordScaler.from_data(star)

    diffusion = make_diffusion(cfg)
    teacher = DelayedDenoiser(cfg)
    info = load_model_state(teacher, args.checkpoint)
    print(f"[calib] checkpoint {Path(args.checkpoint).name}: {info}")
    teacher.to(args.device)

    calibrate(
        teacher, diffusion, scaler, cfg, star,
        out_path=args.out, device=args.device, limit=args.limit,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
