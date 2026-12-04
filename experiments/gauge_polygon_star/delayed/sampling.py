"""Sampling: Null -> trigger -> frozen conditions -> plain DDIM -> one Gauge decode.

The reverse process runs entirely in the *unconstrained* latent space (plan §1):
the network predicts the raw clean star ``Z0_hat``, which is allowed to lie outside
the polygon, and the project's DDIM transition consumes that raw prediction:

    eps_t   = eps_theta(Z_t, t, S_m, G_m)                     (§4.2)
    Z0_hat  = (Z_t - sqrt(1-abar_t) eps_t) / sqrt(abar_t)
    Z_t'    = sqrt(abar_t') Z0_hat + sqrt(1-abar_t'-sigma^2) eps_t

No Gauge map, no re-derived ``eps_til``, no feedback into the DDIM state.

After the last network prediction the decoder is applied exactly once (§4.3):

    X_out = D_{P_m}(Z0_hat) = F_{P_m, 1}(Z0_hat)

Only samples with a valid frozen polygon are decoded; invalid samples keep ``NaN``
coordinates and are reported as invalid -- they never receive a fabricated output.

Trigger (§4.1): at the first sampling time ``t <= t_m`` both conditions are Null
tokens; that prediction provides ``S_m`` and the polygon ``P_m``, which are then
frozen for the rest of the run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..diffusion.ddim import ddim_timesteps
from ..diffusion.gaussian_diffusion import GaussianDiffusion, _extract
from ..models.normalization import CoordScaler
from .config import DelayedConfig
from .halfspace_ops import HalfspaceSet, gauge_map_lambda, halfspace_gauge, halfspace_violation
from .polygon_generator import FAIL_LABELS, PolygonBatch, generate_polygons
from .star_features import extract_star_features

PHASE_LABELS = {0: "null", 1: "trigger", 2: "conditioned", 3: "final"}

#: the only multiplier the decoder is ever evaluated with (plan §4.4)
DECODER_LAMBDA: float = 1.0


@dataclass
class DelayedBatch:
    """Result of one batched delayed-conditioning sampling run."""

    x_final: np.ndarray  # (B, 10, 2) physical, decoded once with lambda = 1
    x0_raw_final: np.ndarray  # (B, 10, 2) raw network prediction of the last step
    trigger_center: np.ndarray  # (B, 2)
    trigger_theta: np.ndarray  # (B,)
    trigger_scale: np.ndarray  # (B,)
    trigger_residual: np.ndarray  # (B,)
    polygons: PolygonBatch
    timesteps: np.ndarray  # (S,)
    phases: np.ndarray  # (S,) per transition
    raw_gauge: np.ndarray  # (B, S) max Gauge of the raw prediction (NaN before trigger)
    raw_violation: np.ndarray  # (B, S) max half-space violation of the raw prediction
    decoded_gauge: np.ndarray  # (B,) max Gauge of the final decoded output
    decoded_violation: np.ndarray  # (B,) max half-space violation of the output
    rel_displacement: np.ndarray  # (B,) ||X_out - Z0_hat|| / ||Z0_hat - c||
    valid: np.ndarray  # (B,)
    reasons: list[str] = field(default_factory=list)
    x0_history: np.ndarray | None = None  # (B, S, 10, 2) raw clean predictions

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
        return {
            "n_samples": int(len(self)),
            "n_valid": int(ok.sum()),
            "invalid_reasons": {r: int(sum(1 for x in self.reasons if x == r))
                                for r in sorted(set(self.reasons)) if r},
            "n_transitions": int(len(self.phases)),
            "n_null_steps": self.n_null_steps,
            "n_conditioned_steps": self.n_conditioned_steps,
            "trigger_step_index": self.trigger_index,
            "trigger_timestep": int(self.timesteps[self.trigger_index]) if self.trigger_index >= 0 else None,
            "collision_ratio": _stats(self.polygons.collision_ratio[ok]),
            "max_gauge_initial": _stats(self.polygons.max_gauge[ok]),
            "raw_max_gauge_final": _stats(self.raw_gauge[ok, -1]),
            "raw_max_violation_final": _stats(self.raw_violation[ok, -1]),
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
    n_samples: int = 1,
    steps: int = 50,
    seed: int = 0,
    eta: float = 0.0,
    canvas_size: float = 128.0,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    keep_predictions: bool = True,
) -> DelayedBatch:
    """Run the full delayed pipeline for ``n_samples`` independent draws."""
    device = torch.device(device)
    ts = ddim_timesteps(diffusion.num_timesteps, int(steps)).to(device)
    t_trigger = int(cfg.trigger_timestep)
    if not (0 <= t_trigger < diffusion.num_timesteps):
        raise ValueError(f"trigger timestep {t_trigger} outside [0, {diffusion.num_timesteps})")
    n_trans = len(ts) - 1

    if generator is None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
    else:
        gen = generator
    x = torch.randn((n_samples, 20), generator=gen, device=device, dtype=torch.float32)

    cond_null = denoiser.condition(n_samples)
    cond = None
    triggered = False
    polygon: PolygonBatch | None = None
    trig_center = np.zeros((n_samples, 2))
    trig_theta = np.zeros(n_samples)
    trig_scale = np.zeros(n_samples)
    trig_resid = np.zeros(n_samples)
    valid = np.ones(n_samples, dtype=bool)
    reasons = [""] * n_samples

    g_raw = np.full((n_samples, n_trans), np.nan)
    v_raw = np.full((n_samples, n_trans), np.nan)
    phases = np.zeros(n_trans, dtype=np.int64)
    x0_hist = np.zeros((n_samples, n_trans, 10, 2)) if keep_predictions else None
    x_final = np.full((n_samples, 10, 2), np.nan)
    x0_raw_final = np.full((n_samples, 10, 2), np.nan)

    for i in range(n_trans):
        t = ts[i].expand(n_samples)
        t_next = ts[i + 1].expand(n_samples)
        t_int = int(ts[i])
        terminal = i == n_trans - 1
        abar_t = _extract(diffusion.alphas_cumprod, t, x.dim())

        eps = denoiser(x, t, cond if triggered else cond_null)
        x0_hat = (x - torch.sqrt(1.0 - abar_t) * eps) / torch.sqrt(abar_t)
        x0_phys = scaler.torch_denorm(x0_hat.reshape(n_samples, 10, 2)).detach().cpu().numpy()
        if x0_hist is not None:
            x0_hist[:, i] = x0_phys

        if not triggered and t_int <= t_trigger:
            feats = extract_star_features(x0_phys, cfg.star_features)
            rng = np.random.default_rng([int(seed), 7919])
            # no Ground-Truth / fitted-star fallback: an unusable prediction is
            # reported as invalid_trigger_star by the generator itself (§5.2.1)
            polygon = generate_polygons(
                x0_phys, feats, rng, cfg.polygon_generator, cfg.gauge_schedule
            )
            trig_center, trig_theta = feats.center, feats.theta
            trig_scale, trig_resid = feats.scale, feats.residual
            for j in range(n_samples):
                if not feats.valid[j]:
                    valid[j] = False
                    reasons[j] = f"star_feature:{feats.reasons[j]}"
                elif not polygon.valid[j]:
                    valid[j] = False
                    reasons[j] = f"polygon:{FAIL_LABELS[int(polygon.failure[j])]}"
            cond = denoiser.condition(
                n_samples,
                star_feats=torch.from_numpy(feats.feature_matrix(canvas_size)).to(device).float(),
                edge_feats=_polygon_tensors(polygon, canvas_size, device)[0],
                edge_mask=_polygon_tensors(polygon, canvas_size, device)[1],
                ref=_polygon_tensors(polygon, canvas_size, device)[2],
            )
            triggered = True
            phases[i] = 1
        elif triggered:
            phases[i] = 3 if terminal else 2
        else:
            phases[i] = 0

        if triggered and polygon is not None:
            g_raw[:, i] = np.max(halfspace_gauge(x0_phys, polygon.hs), axis=1)
            v_raw[:, i] = np.max(halfspace_violation(x0_phys, polygon.hs), axis=1)

        # ---- the DDIM state always uses the raw prediction (§4.2)
        x0_norm = scaler.torch_norm(
            torch.from_numpy(x0_phys).to(device).float().reshape(n_samples, 10, 2)
        ).reshape(n_samples, 20)
        if terminal:
            x = x0_norm
            x0_raw_final = x0_phys
        else:
            x = _advance(x, t, t_next, x0_norm, eps, diffusion, eta, gen, abar_t)

    if polygon is None:  # pragma: no cover - only if t_m is above the whole grid
        raise RuntimeError(
            f"the trigger timestep {t_trigger} was never reached by the DDIM grid "
            f"(sampling times {int(ts[0])}..{int(ts[-1])})"
        )

    # ---- §4.3: exactly one decode, lambda = 1, valid polygons only
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size:
        hs_valid = polygon.hs.subset(valid_idx)
        x_final[valid_idx] = gauge_map_lambda(
            x0_raw_final[valid_idx], hs_valid, np.full(valid_idx.size, DECODER_LAMBDA)
        )
    decoded_gauge = np.full(n_samples, np.nan)
    decoded_violation = np.full(n_samples, np.nan)
    rel_disp = np.full(n_samples, np.nan)
    if valid_idx.size:
        hs_valid = polygon.hs.subset(valid_idx)
        out = x_final[valid_idx]
        decoded_gauge[valid_idx] = np.max(halfspace_gauge(out, hs_valid), axis=1)
        decoded_violation[valid_idx] = np.max(halfspace_violation(out, hs_valid), axis=1)
        num = np.linalg.norm(out - x0_raw_final[valid_idx], axis=2)
        den = np.linalg.norm(x0_raw_final[valid_idx] - hs_valid.center[:, None, :], axis=2)
        rel_disp[valid_idx] = (num / np.maximum(den, 1e-12)).max(axis=1)

    return DelayedBatch(
        x_final=x_final,
        x0_raw_final=x0_raw_final,
        trigger_center=trig_center,
        trigger_theta=trig_theta,
        trigger_scale=trig_scale,
        trigger_residual=trig_resid,
        polygons=polygon,
        timesteps=ts.detach().cpu().numpy(),
        phases=phases,
        raw_gauge=g_raw,
        raw_violation=v_raw,
        decoded_gauge=decoded_gauge,
        decoded_violation=decoded_violation,
        rel_displacement=rel_disp,
        valid=valid,
        reasons=reasons,
        x0_history=x0_hist,
    )


def _advance(x, t, t_next, x0, eps, diffusion, eta, gen, abar_t):
    """The project's DDIM transition, fed with the *raw* ``(x0, eps)`` pair."""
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
    steps: int = 50,
    seed: int = 0,
    eta: float = 0.0,
    canvas_size: float = 128.0,
    device: torch.device | str = "cpu",
) -> DelayedBatch:
    """Single-sample wrapper."""
    return sample_delayed_batch(
        denoiser, diffusion, scaler, cfg,
        n_samples=1, steps=steps, seed=seed, eta=eta,
        canvas_size=canvas_size, device=device,
    )
