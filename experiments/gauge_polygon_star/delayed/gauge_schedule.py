"""Time-varying Gauge multiplier (implementation plan sections 4.2 - 6.3).

    F_{P,lam}(z) = c + (z - c) / (1 + g_P(z - c) / lam)          (section 4.2)
    lambda_m     = 19 * G_m,   G_m = max_i g_{P_m}(p_i - c)      (section 5)
    u(t)         = clip((L(t) - L(t_m)) / (L(t_final) - L(t_m)))  (section 6.1)
    s(u)         = 3u^2 - 2u^3                                  (section 6.2)
    lambda(u)    = exp((1 - s(u)) * ln lambda_m)                (section 6.3)

``L(t) = log(abar_t / (1 - abar_t))`` is taken from the project's *actual*
schedule tensor (cosine, ``abar_min`` clamp included), never re-derived, so the
progress variable stays consistent with training/sampling even though DDIM uses
a sparse, uniform-in-index grid of timesteps.
"""

from __future__ import annotations

import math

import numpy as np

from .config import GaugeScheduleConfig

#: the last clean prediction of the sampler corresponds to abar = 1, i.e. t = 0
T_FINAL: int = 0


def log_snr(abar: np.ndarray | float) -> np.ndarray | float:
    """``L = log(abar / (1 - abar))`` with the schedule's own numeric clamp."""
    a = np.asarray(abar, dtype=np.float64)
    a = np.clip(a, 1e-12, 1.0 - 1e-12)
    out = np.log(a) - np.log1p(-a)
    return float(out) if np.ndim(out) == 0 else out


def progress_u(t: np.ndarray | float, t_trigger: int, abar: np.ndarray) -> np.ndarray | float:
    """Normalised reverse-diffusion progress: ``u(t_m) = 0``, ``u(t_final) = 1``."""
    abar = np.asarray(abar, dtype=np.float64)
    l_now = log_snr(np.take(abar, np.asarray(t, dtype=np.int64)))
    l_hi = log_snr(abar[int(t_trigger)])
    l_lo = log_snr(abar[T_FINAL])
    span = l_lo - l_hi
    if not np.isfinite(span) or abs(span) < 1e-12:  # pragma: no cover - config error
        raise ValueError("degenerate log-SNR span between trigger and final timestep")
    u = np.clip((l_now - l_hi) / span, 0.0, 1.0)
    return float(u) if np.ndim(u) == 0 else u


def smoothstep(u: np.ndarray | float) -> np.ndarray | float:
    """``s(u) = 3u^2 - 2u^3`` with ``s(0)=0, s(1)=1, s'(0)=s'(1)=0``."""
    u = np.asarray(u, dtype=np.float64)
    out = 3.0 * u**2 - 2.0 * u**3
    return float(out) if np.ndim(out) == 0 else out


def lambda_from_progress(u: np.ndarray | float, lambda_m: np.ndarray | float) -> np.ndarray | float:
    """Log-space contraction ``lambda = exp((1 - s) ln lambda_m)``."""
    lm = np.asarray(lambda_m, dtype=np.float64)
    if np.any(~np.isfinite(lm)) or np.any(lm < 1.0):
        raise ValueError(f"lambda_m must be finite and >= 1, got {lambda_m}")
    out = np.exp((1.0 - smoothstep(u)) * np.log(lm))
    return float(out) if np.ndim(out) == 0 else out


def lambda_initial(max_gauge: np.ndarray | float, cfg: GaugeScheduleConfig) -> np.ndarray | float:
    """``lambda_m = 19 G_m`` with ``19 = (1 - eps)/eps``, ``eps = 0.05``."""
    g = np.asarray(max_gauge, dtype=np.float64)
    if np.any(~np.isfinite(g)):
        raise ValueError("max_gauge must be finite")
    if np.any(g <= 1.0):
        raise ValueError(
            "max_gauge must exceed 1: the polygon has to cut into the predicted star "
            f"(got min {float(np.min(g)):.6f})"
        )
    out = cfg.lambda_multiplier * g
    return float(out) if np.ndim(out) == 0 else out


def relative_displacement(gauge_value: np.ndarray | float, lam: np.ndarray | float) -> np.ndarray | float:
    """``||F_{P,lam}(p) - p|| / ||p - c|| = g / (lam + g)`` (section 5.2)."""
    g = np.asarray(gauge_value, dtype=np.float64)
    l = np.asarray(lam, dtype=np.float64)
    out = g / (l + g)
    return float(out) if np.ndim(out) == 0 else out


def lambda_at(t: np.ndarray | float, t_trigger: int, lambda_m: float, abar: np.ndarray) -> np.ndarray | float:
    """``lambda`` for a diffusion timestep ``t <= t_m`` (``1`` at the final step)."""
    u = progress_u(t, t_trigger, abar)
    return lambda_from_progress(u, lambda_m)


def lambda_schedule(
    timesteps: np.ndarray,
    t_trigger: int,
    lambda_m: float,
    abar: np.ndarray,
    force_final: bool = True,
) -> np.ndarray:
    """``lambda_k`` for every sampling step (the last one is forced to exactly 1)."""
    t = np.asarray(timesteps, dtype=np.int64)
    out = np.asarray(lambda_from_progress(progress_u(t, t_trigger, abar), lambda_m), dtype=np.float64)
    if force_final and out.size:
        out[-1] = 1.0
    return out


def switch_mismatch(x0: np.ndarray, mapped: np.ndarray, center: np.ndarray, eps_num: float = 1e-12) -> float:
    """``Delta_switch = ||F(X0) - X0|| / (||X0 - c|| + eps)`` (plan section 8.3)."""
    x0 = np.asarray(x0, dtype=np.float64)
    mapped = np.asarray(mapped, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    num = np.linalg.norm(mapped - x0)
    den = np.linalg.norm(x0 - center) + eps_num
    return float(num / den)
