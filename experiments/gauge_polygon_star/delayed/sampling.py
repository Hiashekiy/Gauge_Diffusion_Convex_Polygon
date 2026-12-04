"""Sampling of the delayed Gauge diffusion (plan v3 §9).

Five phases, exactly as §9 prescribes:

1. **physical** — unconditional DDIM from ``t = T-1`` down to ``t_m`` with
   ``S_t = G_t = Null``; the state ``x_tm`` and the clean prediction
   ``X0_hat_m`` are both kept (§3.3: no Gauge mapping here);
2. **polygon** — ``S_m`` from ``X0_hat_m``, then one polygon ``P_m`` from the
   single generator of the training run (§4), frozen afterwards;
3. **hand-off** — ``G_m = max_i g_{P_m}(x_tm,i)``,
   ``lam_m = max(floor, 21 G_m + delta)``, ``z_m = F^{-1}_{P_m,lam_m}(x_tm)``
   with a round-trip check (§5.2/§5.3); nothing is clipped or projected;
4. **bridge** — Heun integration of ``v_theta(z, tau, log lam(tau), S_m, G_m)``
   over ``tau in [0, 1]``, the ``G_m, S_m`` conditioning frozen at the trigger;
5. **decode** — a *single* application of ``F_{P_m,1}``, which is the only step
   that guarantees ``g_{P_m}(X_out - c) < 1`` (§2, §9 Phase 5).

There is no per-step mapping, no feedback of the decoded state into the ODE and
no clipping: the safety of the output comes from the decoder identity alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..models.normalization import CoordScaler
from .bridge import heun_integrate
from .config import ExperimentConfig
from .gauge_map import forward_map, gauge, max_violation
from .halfspace_ops import halfspace_gauge
from .handoff import handoff
from .lambda_schedule import log_lambda_of_tau
from .model import polygon_condition_tensors
from .polygon_generator import FAIL_LABELS, PolygonBatch, generate_polygons
from .star_features import extract_star_features

#: ``lam`` handed to the final decoder; §9 Phase 5 fixes it to exactly 1.
DECODER_LAMBDA = 1.0

#: Conditioning layout of the physical stage (v3 ��3.3): Null until the trigger.
PHASE_LABELS = {0: "null", 1: "trigger", 2: "conditioned"}


@dataclass
class DelayedBatch:
    """One sampling run; every array is aligned on the sample axis."""

    x_final: np.ndarray  # (B, 10, 2)  decoded output, NaN for invalid rows
    z_final: np.ndarray  # (B, 20)     bridge end point (Gauge coordinates)
    z_m: np.ndarray  # (B, 20)         hand-off state
    x_tm: np.ndarray  # (B, 20)        physical state at the trigger
    x0_hat_m: np.ndarray  # (B, 10, 2) clean prediction used to build P_m
    trigger_center: np.ndarray  # (B, 2)
    theta: np.ndarray  # (B,)
    scale: np.ndarray  # (B,)          outer radius of the prediction (px)
    residual: np.ndarray  # (B,)
    polygons: PolygonBatch
    lambda_m: np.ndarray  # (B,)
    gauge_max_m: np.ndarray  # (B,)     G_m at the hand-off
    handoff_roundtrip: np.ndarray  # (B,)  |F(z_m) - x_tm|_inf (px)
    rel_displacement: np.ndarray  # (B,)
    timesteps: np.ndarray  # (steps,)   physical DDIM grid
    taus: np.ndarray  # (n_fe+1,)       bridge grid
    phases: np.ndarray  # (B, steps+1)  0 null / 1 trigger / 2 conditioned
    raw_gauge: np.ndarray  # (B, steps) gauge of the undecoded state per step
    raw_violation: np.ndarray  # (B, steps)
    decoded_gauge: np.ndarray  # (B,)    g_{P_m}(X_out - c)
    decoded_violation: np.ndarray  # (B,)
    valid: np.ndarray  # (B,)
    reasons: list[str] = field(default_factory=list)
    x0_history: np.ndarray | None = None  # (B, steps, 10, 2) phase-1 predictions
    z_history: np.ndarray | None = None  # (B, n_fe+1, 20) bridge states

    @property
    def batch_size(self) -> int:
        return int(self.x_final.shape[0])

    @property
    def x0_raw_final(self) -> np.ndarray:
        """The network's own output **before** the decoder, as points."""
        return self.z_final.reshape(self.batch_size, -1, 2)

    @property
    def raw_final_gauge(self) -> np.ndarray:
        return self.raw_gauge[:, -1] if self.raw_gauge.size else np.full(self.batch_size, np.nan)

    @property
    def raw_final_violation(self) -> np.ndarray:
        return self.raw_violation[:, -1] if self.raw_violation.size else np.full(self.batch_size, np.nan)

    def summary(self) -> dict:
        n = self.batch_size
        ok = self.valid
        reasons = {r: int(sum(1 for x in self.reasons if x == r)) for r in sorted(set(self.reasons))}
        poly = self.polygons.summary()
        return {
            "n_samples": n,
            "n_valid": int(ok.sum()),
            "valid_rate": float(ok.mean()) if n else 0.0,
            "invalid_reasons": reasons,
            "trigger_timestep": int(self.timesteps[-1]),
            "n_physics_steps": int(self.timesteps.size),
            "n_bridge_steps": int(self.taus.size - 1),
            "phases": _hist(self.phases),
            "polygon": poly,
            "trigger_star_valid_rate": poly.get("trigger_star_valid_rate", 0.0),
            "polygon_valid_rate": poly.get("polygon_valid_rate", 0.0),
            "lambda_m": _stats(self.lambda_m[ok]),
            "gauge_max_at_trigger": _stats(self.gauge_max_m[ok]),
            "handoff_roundtrip_px": _stats(self.handoff_roundtrip[ok]),
            "handoff_rel_displacement": _stats(self.rel_displacement[ok]),
            "decoded_max_gauge": _stats(self.decoded_gauge[ok]),
            "decoded_max_violation": _stats(self.decoded_violation[ok]),
            "undecoded_max_gauge": _stats(self.raw_final_gauge[ok]),
            "decoder_lambda": float(DECODER_LAMBDA),
        }

    def subset(self, idx: np.ndarray) -> "DelayedBatch":
        idx = np.asarray(idx)
        pick = lambda a: None if a is None else a[idx]
        cols = lambda a: None if a is None else a[:, idx] if a.ndim == 3 else a[idx]
        return DelayedBatch(
            x_final=pick(self.x_final),
            z_final=pick(self.z_final),
            z_m=pick(self.z_m),
            x_tm=pick(self.x_tm),
            x0_hat_m=pick(self.x0_hat_m),
            trigger_center=pick(self.trigger_center),
            theta=pick(self.theta),
            scale=pick(self.scale),
            residual=pick(self.residual),
            polygons=self.polygons.subset(idx),
            lambda_m=pick(self.lambda_m),
            gauge_max_m=pick(self.gauge_max_m),
            handoff_roundtrip=pick(self.handoff_roundtrip),
            rel_displacement=pick(self.rel_displacement),
            timesteps=self.timesteps,
            taus=self.taus,
            phases=pick(self.phases),
            raw_gauge=pick(self.raw_gauge),
            raw_violation=pick(self.raw_violation),
            decoded_gauge=pick(self.decoded_gauge),
            decoded_violation=pick(self.decoded_violation),
            valid=pick(self.valid),
            reasons=[self.reasons[i] for i in idx],
            x0_history=pick(self.x0_history),
            z_history=pick(self.z_history),
        )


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


def _hist(x: np.ndarray) -> dict[str, int]:
    if np.asarray(x).size == 0:
        return {}
    k, c = np.unique(np.asarray(x), return_counts=True)
    return {str(int(a)): int(b) for a, b in zip(k, c)}


def _physical_timesteps(num_timesteps: int, t_m: int, steps: int) -> np.ndarray:
    """DDIM grid from ``T-1`` down to ``t_m`` (both endpoints included)."""
    grid = np.linspace(num_timesteps - 1, int(t_m), int(steps) + 1)
    grid = np.unique(np.round(grid).astype(np.int64))[::-1]
    if grid[-1] != int(t_m):
        grid = np.append(grid, int(t_m))
    return grid


def sample_delayed_batch(
    denoiser,
    diffusion,
    scaler: CoordScaler,
    cfg: ExperimentConfig,
    calibration=None,
    n_samples: int = 1,
    steps: int = 50,
    seed: int = 0,
    eta: float = 0.0,
    canvas_size: float = 128.0,
    device="cpu",
    generator: torch.Generator | None = None,
    keep_predictions: bool = True,
    keep_trajectory: bool = False,
    reference: np.ndarray | None = None,
    n_vertices: int = 10,
    rho_cal: float | None = None,
    sigma_b: float | None = None,
    n_bridge_steps: int | None = None,
) -> DelayedBatch:
    """Run §9 for ``n_samples`` latents and return every intermediate array."""
    dcfg = getattr(cfg, "delayed", cfg)
    t_m = int(dcfg.trigger_timestep)
    gen_cfg = dcfg.polygon_generator
    bridge_cfg = dcfg.bridge
    if rho_cal is None:
        rho_cal = float(calibration.rho_cal) if calibration is not None else float(gen_cfg.rho_cal_default)
    if sigma_b is None:
        sigma_b = float(calibration.sigma_b) if calibration is not None else float(bridge_cfg.sigma_b_default)
    n_bridge = int(n_bridge_steps or bridge_cfg.n_steps)

    if generator is None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
    device = torch.device(device)
    denoiser.eval()

    ts = _physical_timesteps(int(diffusion.num_timesteps), t_m, steps)
    abar = diffusion.alphas_cumprod.to(device)
    sqrt_abar = diffusion.sqrt_alphas_cumprod.to(device)
    sqrt_1m = diffusion.sqrt_one_minus_alphas_cumprod.to(device)

    x = torch.randn(n_samples, 2 * n_vertices, device=device, generator=generator)
    phases = np.zeros((n_samples, ts.size), dtype=np.int64)
    raw_gauge = np.full((n_samples, ts.size), np.nan)
    raw_violation = np.full((n_samples, ts.size), np.nan)
    history = np.zeros((n_samples, ts.size, n_vertices, 2)) if keep_predictions else None

    x_tm_norm = None
    x0_hat_m_px = None
    with torch.no_grad():
        for i, t_cur in enumerate(ts):
            t_vec = torch.full((n_samples,), int(t_cur), dtype=torch.long, device=device)
            cond = denoiser.condition(n_samples)  # S_t = G_t = Null (§3.1)
            eps = denoiser(x, t_vec, cond)
            x0 = diffusion.predict_x0_from_eps(x, t_vec, eps)
            if keep_predictions:
                history[:, i] = scaler.denorm(x0.cpu().numpy().reshape(n_samples, n_vertices, 2))
            if i == ts.size - 1:
                x_tm_norm = x.clone()
                x0_hat_m_px = scaler.denorm(x0.cpu().numpy().reshape(n_samples, n_vertices, 2))
                break
            t_next = int(ts[i + 1])
            a_next = float(abar[t_next])
            if eta > 0.0:
                sigma = eta * np.sqrt(
                    max(0.0, (1.0 - a_next) / (1.0 - float(abar[t_cur])))
                    * (1.0 - float(abar[t_cur]) / a_next)
                )
                noise = torch.randn(x.shape, device=device, generator=generator)
            else:
                sigma = 0.0
                noise = None
            x = (a_next**0.5) * x0 + ((1.0 - a_next) ** 0.5) * eps
            if sigma > 0.0:
                x = x + float(sigma) * noise

    assert x_tm_norm is not None and x0_hat_m_px is not None

    # ---- phase 2: polygon from the prediction only (§4)
    rng = np.random.default_rng([int(seed), 7919])
    feats = extract_star_features(x0_hat_m_px, dcfg.star_features)
    polygons = generate_polygons(x0_hat_m_px, feats, rng, gen_cfg, rho_cal=rho_cal)

    # ---- phase 3: exact hand-off (§5); the bridge lives in the normalised space
    # (the halfspaces are re-expressed there exactly, so g_P is unchanged)
    hs_norm = polygons.hs.to_normalized(scaler.std, scaler.mean)
    ho = handoff(
        x_tm_norm.cpu().numpy().reshape(n_samples, n_vertices, 2),
        hs_norm,
        lam_floor=float(dcfg.lambda_schedule.lambda_floor),
        delta_lambda=float(dcfg.lambda_schedule.delta_lambda),
        eps=float(dcfg.lambda_schedule.relative_displacement_eps),
    )

    valid = polygons.valid & feats.valid & ho.valid
    reasons: list[str] = []
    for j in range(n_samples):
        if not feats.valid[j]:
            reasons.append(f"star_feature:{feats.reasons[j]}")
        elif not polygons.valid[j]:
            reasons.append(f"polygon:{FAIL_LABELS[int(polygons.failure[j])]}")
        elif not ho.valid[j]:
            reasons.append(f"handoff:{ho.reasons[j]}")
        else:
            reasons.append("ok")

    # ---- phase 4: Heun integration of the Gauge bridge (§6.3)
    z_m = torch.as_tensor(ho.z_m.reshape(n_samples, 2 * n_vertices), dtype=torch.float32, device=device)
    lam_m = torch.as_tensor(ho.lam_m, dtype=torch.float32, device=device)
    log_lam_m = torch.log(lam_m.clamp_min(1.0 + 1e-6))
    z_history = None
    z_final = z_m.clone()
    if valid.any():
        keep = torch.as_tensor(np.nonzero(valid)[0], dtype=torch.long, device=device)
        edge, mask, ref = polygon_condition_tensors(
            torch.as_tensor(polygons.hs.normals, dtype=torch.float32, device=device)[keep],
            torch.as_tensor(polygons.hs.d, dtype=torch.float32, device=device)[keep],
            torch.as_tensor(polygons.hs.center, dtype=torch.float32, device=device)[keep],
            torch.as_tensor(polygons.hs.mask, dtype=torch.bool, device=device)[keep],
            canvas_size,
        )
        cond = denoiser.condition(
            int(keep.numel()),
            star_feats=torch.as_tensor(feats.feature_matrix(canvas_size), dtype=torch.float32, device=device)[keep],
            edge_feats=edge,
            edge_mask=mask,
            ref=ref,
        )
        with torch.no_grad():
            def velocity_fn(z, tau, ll):
                return denoiser.forward_post(
                    z,
                    torch.as_tensor(tau, dtype=z.dtype, device=z.device).reshape(-1),
                    cond,
                    ll,
                )

            res = heun_integrate(velocity_fn, z_m[keep], log_lam_m[keep], n_steps=n_bridge)
        z_final[keep] = res.z
        if keep_trajectory:
            states = np.stack([s.detach().cpu().numpy() for s in res.z_states], axis=1)
            z_history = np.zeros((n_samples, n_bridge + 1, 2 * n_vertices))
            z_history[valid] = states.reshape(int(valid.sum()), n_bridge + 1, -1)

    # ---- phase 5: the single decode (§9 Phase 5)
    z_np = z_final.detach().cpu().numpy()
    x_final = np.full((n_samples, n_vertices, 2), np.nan)
    decoded_gauge = np.full(n_samples, np.nan)
    decoded_violation = np.full(n_samples, np.nan)
    z_points = z_np.reshape(n_samples, n_vertices, 2)
    if valid.any():
        keep_idx = np.nonzero(valid)[0]
        hs = hs_norm.subset(keep_idx)
        out = forward_map(z_points[keep_idx], hs, np.full(keep_idx.size, DECODER_LAMBDA))
        decoded_gauge[keep_idx] = halfspace_gauge(out, hs).max(axis=1)
        decoded_violation[keep_idx] = max_violation(out, hs)
        x_final[keep_idx] = scaler.denorm(out.reshape(keep_idx.size, n_vertices, 2))

    # diagnostics (��11): the raw network output measured against the *same* P_m,
    # recorded for every physical step so the report can compare raw vs decoded.
    if history is not None:
        hist_norm = scaler.norm(history)
        for i in range(ts.size):
            g_i = halfspace_gauge(hist_norm[:, i], hs_norm)
            raw_gauge[:, i] = np.where(valid, g_i.max(axis=1), np.nan)
            raw_violation[:, i] = np.where(valid, max_violation(hist_norm[:, i], hs_norm), np.nan)
    # 0 = Null conditioning, 1 = trigger step (the last physical step); the
    # bridge steps that follow are not part of this grid.
    phases[:, -1] = 1

    taus = np.linspace(0.0, 1.0, n_bridge + 1)
    if reference is not None:
        reference = np.asarray(reference, dtype=np.float64)

    return DelayedBatch(
        x_final=x_final,
        z_final=z_np,
        z_m=ho.z_m,
        x_tm=x_tm_norm.cpu().numpy().reshape(n_samples, -1),
        x0_hat_m=x0_hat_m_px,
        trigger_center=feats.center,
        theta=feats.theta,
        scale=feats.scale,
        residual=feats.residual,
        polygons=polygons,
        lambda_m=ho.lam_m,
        gauge_max_m=ho.gauge_max,
        handoff_roundtrip=ho.roundtrip_error,
        rel_displacement=ho.rel_displacement,
        timesteps=ts,
        taus=taus,
        phases=phases,
        raw_gauge=raw_gauge,
        raw_violation=raw_violation,
        decoded_gauge=decoded_gauge,
        decoded_violation=decoded_violation,
        valid=valid,
        reasons=reasons,
        x0_history=history,
        z_history=z_history,
    )
