"""Sampling of the delayed polygon-conditioned diffusion (plan v3 §4).

The loop is a plain DDIM in the **latent** variable, with one condition switch:

1. ``t > t_m`` — the ordinary DDIM loop with a null condition (``phase 0``);
2. ``t_m`` — the network's prediction ``X0_hat_m`` is turned into a polygon ``P_m``
   (support distances + cut edges, §5.2) and the *conditioned* network is re-run at
   the same timestep (``phase 1``);
3. ``t < t_m`` — the same DDIM continues with the frozen condition (``phase 2``);
4. after the last step the final prediction ``X0_hat`` is decoded **exactly once**
   with ``D_{P_m}`` at ``lambda = 1``.

Nothing is projected, clipped, Gauge-mapped or re-conditioned inside the loop
(§4.2), and the decoder is evaluated once per valid sample (§4.3).  Invalid
samples stay invalid: they never enter the decoder and never produce a fake
all-zero output.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..diffusion.ddim import ddim_timesteps
from ..diffusion.gaussian_diffusion import GaussianDiffusion, _extract
from ..models.normalization import CoordScaler
from .config import DelayedConfig
from .gauge_map import forward_map
from .halfspace_ops import halfspace_gauge, halfspace_violation
from .polygon_generator import FAIL_LABELS, PolygonBatch, generate_polygons
from .star_features import extract_star_features

PHASE_LABELS = {0: "null", 1: "trigger", 2: "conditioned"}

#: the only multiplier the decoder is ever evaluated with (plan v3 §4.3)
DECODER_LAMBDA: float = 1.0


@dataclass
class DelayedBatch:
    """Result of one batched delayed-conditioning sampling run."""

    x_final: np.ndarray  # (B, 10, 2) decoded output D_{P_m}(X0_hat); NaN when invalid
    z_final: np.ndarray  # (B, 20) final latent state, scaler-normalised
    x0_raw_final: np.ndarray  # (B, 10, 2) final raw prediction (outside P is allowed)
    x0_hat_m: np.ndarray  # (B, 10, 2) raw prediction at the trigger timestep
    x_tm: np.ndarray  # (B, 10, 2) noisy physical state at the trigger timestep
    trigger_center: np.ndarray  # (B, 2)
    trigger_theta: np.ndarray  # (B,)
    trigger_scale: np.ndarray  # (B,)
    trigger_residual: np.ndarray  # (B,)
    polygons: PolygonBatch
    timesteps: np.ndarray  # (S,)
    phases: np.ndarray  # (S,) per transition
    raw_gauge: np.ndarray  # (B, S) max Gauge of the raw prediction (NaN before trigger)
    raw_violation: np.ndarray  # (B, S) max half-space violation of the raw prediction
    raw_final_gauge: np.ndarray  # (B,) max Gauge of the final raw prediction
    raw_final_violation: np.ndarray  # (B,) max violation of the final raw prediction
    decoded_gauge: np.ndarray  # (B,) max Gauge of the decoded output
    decoded_violation: np.ndarray  # (B,) max violation of the decoded output
    rel_displacement: np.ndarray  # (B,) ||X_out - X0_hat|| / ||X0_hat - c||
    valid: np.ndarray  # (B,)
    reasons: list[str] = field(default_factory=list)
    x0_history: np.ndarray | None = None  # (B, S, 10, 2) raw predictions per transition

    @property
    def n_conditioned_steps(self) -> int:
        return int(np.sum(self.phases >= 2))

    def __len__(self) -> int:
        return int(self.valid.shape[0])

    @property
    def n_null_steps(self) -> int:
        return int(np.sum(self.phases == 0))

    @property
    def trigger_index(self) -> int:
        hit = np.nonzero(self.phases >= 1)[0]
        return int(hit[0]) if hit.size else -1

    def summary(self) -> dict:
        ok = self.valid
        trig = self.trigger_index
        poly = self.polygons.summary()
        return {
            "n_samples": int(len(self)),
            "n_valid": int(ok.sum()),
            "valid_rate": float(ok.mean()) if len(self) else 0.0,
            "invalid_reasons": {r: int(sum(1 for x in self.reasons if x == r))
                                for r in sorted(set(self.reasons)) if r},
            "n_transitions": int(len(self.phases)),
            "n_null_steps": self.n_null_steps,
            "n_conditioned_steps": self.n_conditioned_steps,
            "trigger_step_index": trig,
            "trigger_timestep": int(self.timesteps[trig]) if trig >= 0 else None,
            "polygon": poly,
            "trigger_star_valid_rate": poly.get("trigger_star_valid_rate"),
            "polygon_valid_rate": poly.get("polygon_valid_rate"),
            "collision_target_rate": poly.get("collision_target_rate"),
            "raw_final_max_gauge": _stats(self.raw_final_gauge[ok]),
            "raw_final_max_violation": _stats(self.raw_final_violation[ok]),
            "decoded_max_gauge": _stats(self.decoded_gauge[ok]),
            "decoded_max_violation": _stats(self.decoded_violation[ok]),
            "decoder_lambda": DECODER_LAMBDA,
        }


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {
        "count": int(x.size),
        "min": float(np.min(x)),
        "mean": float(np.mean(x)),
        "p50": float(np.percentile(x, 50)),
        "max": float(np.max(x)),
    }


@torch.no_grad()
def sample_delayed_batch(
    denoiser,
    diffusion: GaussianDiffusion,
    scaler: CoordScaler,
    cfg: DelayedConfig,
    calibration=None,
    n_samples: int = 1,
    steps: int = 50,
    seed: int = 0,
    eta: float = 0.0,
    canvas_size: float = 128.0,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    keep_predictions: bool = True,
    keep_trajectory: bool = False,
    reference: np.ndarray | None = None,
    n_vertices: int = 10,
) -> DelayedBatch:
    """Run the v3 pipeline for ``n_samples`` independent draws.

    ``calibration`` is accepted for backward compatibility only: the v3 sampler uses
    no calibration quantity (plan §4.4 removed the Gauge bridge).
    """
    device = torch.device(device)
    ts = ddim_timesteps(diffusion.num_timesteps, int(steps)).to(device)
    t_trigger = int(cfg.trigger_timestep)
    if not (0 <= t_trigger < diffusion.num_timesteps):
        raise ValueError(f"trigger timestep {t_trigger} outside [0, {diffusion.num_timesteps})")
    n_vertices = int(n_vertices)
    dim = 2 * n_vertices
    n_trans = len(ts) - 1

    gen = generator if generator is not None else torch.Generator(device=device)
    if generator is None:
        gen.manual_seed(int(seed))
    x = torch.randn((n_samples, dim), generator=gen, device=device, dtype=torch.float32)

    cond_null = denoiser.condition(n_samples)
    cond = None
    triggered = False
    polygon: PolygonBatch | None = None
    trig_center = np.zeros((n_samples, 2))
    trig_theta = np.zeros(n_samples)
    trig_scale = np.zeros(n_samples)
    trig_resid = np.zeros(n_samples)
    valid = np.ones(n_samples, dtype=bool)
    reasons = ["ok"] * n_samples

    g_raw = np.full((n_samples, n_trans), np.nan)
    v_raw = np.full((n_samples, n_trans), np.nan)
    phases = np.zeros(n_trans, dtype=np.int64)
    x0_hist = np.zeros((n_samples, n_trans, n_vertices, 2)) if keep_predictions else None
    x0_hat_m = np.full((n_samples, n_vertices, 2), np.nan)
    x_tm_px = np.full((n_samples, n_vertices, 2), np.nan)
    trigger_step = -1

    def _predict(cur: torch.Tensor, t: torch.Tensor, emb: torch.Tensor):
        abar = _extract(diffusion.alphas_cumprod, t, cur.dim())
        eps = denoiser(cur, t, emb)
        x0 = (cur - torch.sqrt(1.0 - abar) * eps) / torch.sqrt(abar)
        return eps, x0

    # ------------------------------------------------------------ latent loop
    for i in range(n_trans):
        t = ts[i].expand(n_samples)
        t_next = ts[i + 1].expand(n_samples)
        abar_t = _extract(diffusion.alphas_cumprod, t, x.dim())
        t_int = int(ts[i])

        eps, x0 = _predict(x, t, cond if triggered else cond_null)
        x0_phys = scaler.torch_denorm(x0.reshape(n_samples, n_vertices, 2)).detach().cpu().numpy()
        if x0_hist is not None:
            x0_hist[:, i] = x0_phys

        if not triggered and t_int <= t_trigger:
            # --------------------------------------------------- trigger + polygon
            x0_hat_m[:] = x0_phys
            x_tm_px[:] = scaler.torch_denorm(
                x.reshape(n_samples, n_vertices, 2)).detach().cpu().numpy()
            trigger_step = i
            feats = extract_star_features(x0_phys, cfg.star_features)
            rng = np.random.default_rng([int(seed), 7919])
            polygon = generate_polygons(x0_phys, feats, rng, cfg.polygon_generator)
            trig_center, trig_theta = feats.center, feats.theta
            trig_scale, trig_resid = feats.scale, feats.residual
            for j in range(n_samples):
                if not feats.valid[j]:
                    valid[j] = False
                    reasons[j] = f"star_feature:{feats.reasons[j]}"
                elif not polygon.valid[j]:
                    valid[j] = False
                    reasons[j] = f"polygon:{FAIL_LABELS[int(polygon.failure[j])]}"
            edge, edge_mask, ref = _polygon_tensors(polygon, canvas_size, device)
            cond = denoiser.condition(
                n_samples,
                star_feats=torch.from_numpy(feats.feature_matrix(canvas_size)).to(device).float(),
                edge_feats=edge,
                edge_mask=edge_mask,
                ref=ref,
            )
            triggered = True
            # re-run the same timestep under the polygon condition (§3.2/§4.2)
            eps, x0 = _predict(x, t, cond)
            x0_phys = scaler.torch_denorm(x0.reshape(n_samples, n_vertices, 2)).detach().cpu().numpy()
            if x0_hist is not None:
                x0_hist[:, i] = x0_phys
            phases[i] = 1
        elif triggered:
            phases[i] = 2
        else:
            phases[i] = 0

        if triggered and polygon is not None:
            g_raw[:, i] = np.max(halfspace_gauge(x0_phys, polygon.hs), axis=1)
            v_raw[:, i] = np.max(halfspace_violation(x0_phys, polygon.hs), axis=1)

        x = _advance(x, t, t_next, x0, eps, diffusion, eta, gen, abar_t)

    if polygon is None:  # pragma: no cover - only if t_m is outside the grid
        raise RuntimeError(
            f"the trigger timestep {t_trigger} was never reached by the DDIM grid "
            f"(sampling times {int(ts[0])}..{int(ts[-1])})"
        )
    if phases[trigger_step] != 1:  # pragma: no cover - defensive
        raise RuntimeError("trigger step bookkeeping out of sync")

    # ------------------------------------------------------- final prediction
    t_last = ts[-1].expand(n_samples)
    _, x0_last = _predict(x, t_last, cond)
    x0_raw_final = scaler.torch_denorm(
        x0_last.reshape(n_samples, n_vertices, 2)).detach().cpu().numpy()
    raw_final_gauge = np.max(halfspace_gauge(x0_raw_final, polygon.hs), axis=1)
    raw_final_violation = np.max(halfspace_violation(x0_raw_final, polygon.hs), axis=1)

    # ------------------------------------------------------ single decode (§4.3)
    x_final = np.full((n_samples, n_vertices, 2), np.nan)
    decoded_gauge = np.full(n_samples, np.nan)
    decoded_violation = np.full(n_samples, np.nan)
    rel_disp = np.full(n_samples, np.nan)
    if valid.any():
        idx = np.flatnonzero(valid)
        hs_valid = polygon.hs.subset(idx)
        out = forward_map(x0_raw_final[idx], hs_valid, DECODER_LAMBDA)
        x_final[idx] = out
        decoded_gauge[idx] = np.max(halfspace_gauge(out, hs_valid), axis=1)
        decoded_violation[idx] = np.max(halfspace_violation(out, hs_valid), axis=1)
        num = np.linalg.norm(out - x0_raw_final[idx], axis=2)
        den = np.linalg.norm(x0_raw_final[idx] - hs_valid.center[:, None, :], axis=2)
        rel_disp[idx] = (num / np.maximum(den, 1e-12)).max(axis=1)

    return DelayedBatch(
        x_final=x_final,
        z_final=x.detach().cpu().numpy(),
        x0_raw_final=x0_raw_final,
        x0_hat_m=x0_hat_m,
        x_tm=x_tm_px,
        trigger_center=trig_center,
        trigger_theta=trig_theta,
        trigger_scale=trig_scale,
        trigger_residual=trig_resid,
        polygons=polygon,
        timesteps=ts.detach().cpu().numpy(),
        phases=phases,
        raw_gauge=g_raw,
        raw_violation=v_raw,
        raw_final_gauge=raw_final_gauge,
        raw_final_violation=raw_final_violation,
        decoded_gauge=decoded_gauge,
        decoded_violation=decoded_violation,
        rel_displacement=rel_disp,
        valid=valid,
        reasons=reasons,
        x0_history=x0_hist,
    )


def _advance(x, t, t_next, x0, eps, diffusion, eta, gen, abar_t):
    """The project's DDIM transition, applied to the raw ``(x0, eps)`` pair."""
    abar_next = _extract(diffusion.alphas_cumprod, t_next, x.dim())
    if eta <= 0.0:
        return torch.sqrt(abar_next) * x0 + torch.sqrt(
            torch.clamp(1.0 - abar_next, min=0.0)
        ) * eps
    sigma = (
        eta
        * torch.sqrt((1.0 - abar_next) / (1.0 - abar_t))
        * torch.sqrt(torch.clamp(1.0 - abar_t / abar_next, min=0.0))
    )
    dir_xt = torch.sqrt(torch.clamp(1.0 - abar_next - sigma**2, min=0.0)) * eps
    out = torch.sqrt(abar_next) * x0 + dir_xt
    return out + sigma * torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)


def _polygon_tensors(polygon: PolygonBatch, canvas_size: float, device):
    from .model import polygon_condition_tensors

    normals = torch.from_numpy(polygon.hs.normals).to(device).float()
    d = torch.from_numpy(polygon.hs.d).to(device).float()
    center = torch.from_numpy(polygon.hs.center).to(device).float()
    mask = torch.from_numpy(polygon.hs.mask).to(device)
    return polygon_condition_tensors(normals, d, center, mask, canvas_size)


# --------------------------------------------------------------------------
def sample_delayed(
    denoiser,
    diffusion: GaussianDiffusion,
    scaler: CoordScaler,
    cfg: DelayedConfig,
    calibration=None,
    steps: int = 50,
    seed: int = 0,
    eta: float = 0.0,
    canvas_size: float = 128.0,
    device: torch.device | str = "cpu",
) -> DelayedBatch:
    """Single-sample wrapper."""
    return sample_delayed_batch(
        denoiser, diffusion, scaler, cfg, calibration,
        n_samples=1, steps=steps, seed=seed, eta=eta,
        canvas_size=canvas_size, device=device,
    )
