"""Sampling: Null -> trigger -> fixed polygon -> contracting Gauge -> DDIM.

The reverse process is the project's DDIM transition (``diffusion.ddim``) with the
predicted clean sample replaced by its Gauge image (plan section 7):

    eps_t   = eps_theta(X_t, t, S_m, G_m)                      (7.1)
    X0_hat  = (X_t - sqrt(1-abar_t) eps_t) / sqrt(abar_t)       (7.2)
    X0_til  = F_{P_m, lam_t}(X0_hat)                            (7.3)
    eps_til = (X_t - sqrt(abar_t) X0_til) / sqrt(1-abar_t)      (7.4)
    X_t'    = sqrt(abar_t') X0_til + sqrt(1-abar_t'-sigma^2) eps_til   (7.5)

``eta = 0`` (the project's sampling setting) gives ``sigma = 0``; a non-zero
``eta`` keeps the project sampler's own variance term and only substitutes the
consistent ``(X0_til, eps_til)`` pair.  The timestep grid, the ``abar`` convention
(``alpha_prev_mode="next_timestep"``) and the terminal ``abar = 1`` convention are
reused unchanged from ``diffusion.ddim``.

Trigger: at the first sampling time ``t <= t_m`` the prediction uses both Null
tokens; that prediction is what the polygon is built from (section 9.3).  From
that same step on, ``lambda(t_m) = lambda_m`` -- a near-identity map (<= 5 %
relative displacement, section 5.2) -- is applied, and every later step feeds the
frozen ``(S_m, G_m)`` pair into the same network with ``lambda`` contracting to
exactly 1 at the final clean step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..diffusion.ddim import ddim_timesteps
from ..diffusion.gaussian_diffusion import GaussianDiffusion, _extract
from ..models.normalization import CoordScaler
from .config import DelayedConfig
from .gauge_schedule import lambda_from_progress, progress_u
from .halfspace_ops import HalfspaceSet, gauge_map_lambda, halfspace_gauge, halfspace_violation
from .polygon_generator import FAIL_LABELS, PolygonBatch, generate_polygons
from .star_features import extract_star_features

PHASE_LABELS = {0: "null", 1: "trigger", 2: "conditioned", 3: "final"}


@dataclass
class DelayedBatch:
    """Result of one batched delayed-conditioning sampling run."""

    x_final: np.ndarray  # (B, 10, 2) physical, Gauge-mapped with lambda = 1
    x0_raw_final: np.ndarray  # (B, 10, 2) network prediction before the last map
    trigger_center: np.ndarray  # (B, 2)
    trigger_theta: np.ndarray  # (B,)
    trigger_scale: np.ndarray  # (B,)
    trigger_residual: np.ndarray  # (B,)
    polygons: PolygonBatch
    timesteps: np.ndarray  # (S,)
    phases: np.ndarray  # (S,) per transition
    lambdas: np.ndarray  # (B, S)
    gauge_before: np.ndarray  # (B, S)
    gauge_after: np.ndarray  # (B, S)
    violation_before: np.ndarray  # (B, S)
    violation_after: np.ndarray  # (B, S)
    rel_displacement: np.ndarray  # (B, S)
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
            "lambda_initial": _stats(self.polygons.lambda_initial[ok]),
            "max_gauge_initial": _stats(self.polygons.max_gauge[ok]),
            "collision_ratio": _stats(self.polygons.collision_ratio[ok]),
            "gauge_after_final": _stats(self.gauge_after[ok, -1]),
            "violation_after_final": _stats(self.violation_after[ok, -1]),
        }


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return {}
    return {
        "count": int(x.size),
        "min": float(np.nanmin(x)),
        "mean": float(np.nanmean(x)),
        "p50": float(np.nanpercentile(x, 50)),
        "max": float(np.nanmax(x)),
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
    gauge_feedback: bool = True,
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
    abar_np = diffusion.alphas_cumprod.detach().cpu().numpy().astype(np.float64)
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

    lambdas = np.ones((n_samples, n_trans))
    g_before = np.full((n_samples, n_trans), np.nan)
    g_after = np.full((n_samples, n_trans), np.nan)
    v_before = np.full((n_samples, n_trans), np.nan)
    v_after = np.full((n_samples, n_trans), np.nan)
    rel_disp = np.full((n_samples, n_trans), np.nan)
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

        lam_vec = np.ones(n_samples)
        if not triggered and t_int <= t_trigger:
            feats = extract_star_features(x0_phys, cfg.star_features)
            rng = np.random.default_rng([int(seed), 7919])
            seed_vertices = np.where(feats.valid[:, None, None], x0_phys, feats.fitted_vertices())
            polygon = generate_polygons(
                seed_vertices, feats, rng, cfg.polygon_generator, cfg.gauge_schedule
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
            lam_vec = np.where(np.isfinite(polygon.lambda_initial), polygon.lambda_initial, 1.0)
            phases[i] = 1
        elif triggered:
            phases[i] = 3 if terminal else 2
            if terminal:
                lam_vec = np.ones(n_samples)
            else:
                lam_vec = lambda_from_progress(
                    progress_u(t_int, t_trigger, abar_np),
                    np.where(np.isfinite(polygon.lambda_initial), polygon.lambda_initial, 1.0),
                )
        else:
            phases[i] = 0

        lambdas[:, i] = lam_vec
        x0_mapped = x0_phys
        if triggered and polygon is not None:
            hs = polygon.hs
            g_before[:, i] = np.max(halfspace_gauge(x0_phys, hs), axis=1)
            v_before[:, i] = np.max(halfspace_violation(x0_phys, hs), axis=1)
            if gauge_feedback:
                x0_mapped = gauge_map_lambda(x0_phys, hs, lam_vec)
            g_after[:, i] = np.max(halfspace_gauge(x0_mapped, hs), axis=1)
            v_after[:, i] = np.max(halfspace_violation(x0_mapped, hs), axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                rel_disp[:, i] = np.max(
                    np.linalg.norm(x0_mapped - x0_phys, axis=2)
                    / np.maximum(np.linalg.norm(x0_phys - hs.center[:, None, :], axis=2), 1e-12),
                    axis=1,
                )
        if x0_hist is not None:
            x0_hist[:, i] = x0_phys

        x0_mapped_norm = scaler.torch_norm(
            torch.from_numpy(x0_mapped).to(device).float().reshape(n_samples, 10, 2)
        ).reshape(n_samples, 20)
        if terminal:
            x = x0_mapped_norm
            x_final = x0_mapped
            x0_raw_final = x0_phys
        else:
            eps_used = (
                diffusion.eps_from_x0(x, t, x0_mapped_norm)
                if triggered and gauge_feedback
                else eps
            )
            x = _advance(x, t, t_next, x0_mapped_norm, eps_used, diffusion, eta, gen, abar_t)

    if polygon is None:  # pragma: no cover - only if t_m is above the whole grid
        raise RuntimeError(
            f"the trigger timestep {t_trigger} was never reached by the DDIM grid "
            f"(sampling times {int(ts[0])}..{int(ts[-1])})"
        )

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
        lambdas=lambdas,
        gauge_before=g_before,
        gauge_after=g_after,
        violation_before=v_before,
        violation_after=v_after,
        rel_displacement=rel_disp,
        valid=valid,
        reasons=reasons,
        x0_history=x0_hist,
    )


def _advance(x, t, t_next, x0_til, eps_til, diffusion, eta, gen, abar_t):
    """The project's DDIM transition, fed with the Gauge-consistent x0/eps pair."""
    abar_next = _extract(diffusion.alphas_cumprod, t_next, x.dim())
    if eta <= 0.0:
        return torch.sqrt(abar_next) * x0_til + torch.sqrt(
            torch.clamp(1.0 - abar_next, min=0.0)
        ) * eps_til
    sigma = (
        eta
        * torch.sqrt((1.0 - abar_next) / (1.0 - abar_t))
        * torch.sqrt(torch.clamp(1.0 - abar_t / abar_next, min=0.0))
    )
    dir_xt = torch.sqrt(torch.clamp(1.0 - abar_next - sigma**2, min=0.0)) * eps_til
    out = torch.sqrt(abar_next) * x0_til + dir_xt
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
    gauge_feedback: bool = True,
    canvas_size: float = 128.0,
    device: torch.device | str = "cpu",
) -> DelayedBatch:
    """Single-sample wrapper."""
    return sample_delayed_batch(
        denoiser, diffusion, scaler, cfg,
        n_samples=1, steps=steps, seed=seed, eta=eta,
        gauge_feedback=gauge_feedback, canvas_size=canvas_size, device=device,
    )
