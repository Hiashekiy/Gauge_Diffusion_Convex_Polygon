"""Time-varying Gauge multiplier ``lam(tau)`` (plan v3 §5.2, §6.4).

The suffix bridge runs in Gauge coordinates ``z`` with a multiplier that decays
from ``lam_m`` (the exact hand-off value) at ``tau = 0`` down to ``1`` at
``tau = 1``, so the bridge *ends* exactly on the decoder's domain:

    log lam(tau) = (1 - s(tau)) log lam_m,      s(tau) = 3 tau^2 - 2 tau^3.

``s`` is the cubic smoothstep: ``s(0)=0``, ``s(1)=1``, ``s'(0)=s'(1)=0``, hence
``lam(0) = lam_m`` and ``lam(1) = 1`` with zero derivative at both ends -- the
multiplier never jumps and the last Heun step cannot be disturbed by a kink.

``lam`` is a *geometric* rescaling of the Gauge coordinate, never a noise
variance: it must not be confused with ``abar_t`` (plan v3 §6.4).
"""

from __future__ import annotations

import numpy as np

from .config import LambdaScheduleConfig

__all__ = [
    "RELATIVE_DISPLACEMENT_EPS",
    "lambda_multiplier",
    "handoff_lambda",
    "smoothstep",
    "smoothstep_derivative",
    "log_lambda_of_tau",
    "lambda_of_tau",
    "lambda_derivative_of_tau",
    "config_lambda_multiplier",
    "self_check",
]

#: ``eps_h`` of plan v3 §5.2: the admissible relative displacement of the
#: hand-off.  ``||z_m - x_tm|| / ||x_tm - c|| = g / (lam - g) <= eps_h`` holds
#: whenever ``lam >= (1 + eps_h)/eps_h * g``.
RELATIVE_DISPLACEMENT_EPS = 0.05


def lambda_multiplier(eps: float = RELATIVE_DISPLACEMENT_EPS) -> float:
    """``(1 + eps)/eps`` -- 21 for the plan value ``eps = 0.05`` (§5.2)."""
    eps = float(eps)
    if not (0.0 < eps < 1.0):
        raise ValueError(f"relative displacement eps must be in (0,1), got {eps}")
    return (1.0 + eps) / eps


def config_lambda_multiplier(cfg: LambdaScheduleConfig) -> float:
    return lambda_multiplier(cfg.relative_displacement_eps)


def handoff_lambda(
    gauge_max: np.ndarray | float,
    *,
    floor: float = 2.0,
    delta: float = 1.0,
    multiplier: float | None = None,
) -> np.ndarray:
    """``lam_m = max(lambda_floor, (1+eps)/eps * G_m + delta_lambda)`` (§5.2)."""
    g = np.asarray(gauge_max, dtype=np.float64)
    m = lambda_multiplier() if multiplier is None else float(multiplier)
    if not np.isfinite(m) or m <= 1.0:
        raise ValueError(f"lambda multiplier must be > 1, got {m}")
    lam = np.maximum(float(floor), m * g + float(delta))
    if not np.all(np.isfinite(lam)):
        raise ValueError("non-finite gauge maximum produced a non-finite lambda")
    return lam


def smoothstep(tau: np.ndarray | float) -> np.ndarray:
    t = np.clip(np.asarray(tau, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smoothstep_derivative(tau: np.ndarray | float) -> np.ndarray:
    t = np.clip(np.asarray(tau, dtype=np.float64), 0.0, 1.0)
    return 6.0 * t * (1.0 - t)


def log_lambda_of_tau(
    tau: np.ndarray | float,
    log_lambda_m: np.ndarray | float,
) -> np.ndarray:
    """``(1 - s(tau)) log lam_m``, broadcast against a per-sample ``lam_m``."""
    tau_arr, ll = np.broadcast_arrays(
        np.asarray(tau, dtype=np.float64), np.asarray(log_lambda_m, dtype=np.float64)
    )
    return (1.0 - smoothstep(tau_arr)) * ll


def lambda_of_tau(tau: np.ndarray | float, lam_m: np.ndarray | float) -> np.ndarray:
    return np.exp(log_lambda_of_tau(tau, np.log(np.asarray(lam_m, dtype=np.float64))))


def lambda_derivative_of_tau(
    tau: np.ndarray | float,
    lam_m: np.ndarray | float,
) -> np.ndarray:
    """``d lam / d tau <= 0`` -- used by the schedule tests and by diagnostics."""
    lam = lambda_of_tau(tau, lam_m)
    tau_arr, ll = np.broadcast_arrays(
        np.asarray(tau, dtype=np.float64), np.log(np.asarray(lam_m, dtype=np.float64))
    )
    return -smoothstep_derivative(tau_arr) * ll * lam


def self_check(lam_m: float = 21.0, taus: np.ndarray | None = None) -> dict:
    """Numeric audit of §6.4 -- every violation count must be 0."""
    taus = np.linspace(0.0, 1.0, 257) if taus is None else np.asarray(taus, dtype=np.float64)
    lam = lambda_of_tau(taus, lam_m)
    dlam = lambda_derivative_of_tau(taus, lam_m)
    return {
        "lam_at_zero": float(lam[0]),
        "lam_at_one": float(lam[-1]),
        "start_error": float(abs(lam[0] - lam_m)),
        "end_error": float(abs(lam[-1] - 1.0)),
        "monotone_violations": int(np.sum(np.diff(lam) > 1e-12)),
        "endpoint_derivative": float(max(abs(dlam[0]), abs(dlam[-1]))),
        "non_finite": int(np.sum(~np.isfinite(lam)) + np.sum(~np.isfinite(dlam))),
    }
