"""Gauge-progress schedule for a *trajectory*: the same lambda_t law, re-calibrated.

The schedule itself is the pentagram one and is reused verbatim from
``gauge_polygon_star.diffusion.gauge_schedule``:

    r_t      = (t / (T - 1)) ** gamma
    lambda_t = lambda_max ** r_t

What changes here is the calibration statistic.  One sample is a whole trajectory, so
the per-sample gauge value is the maximum over the N points, each taken with its *own*
polygon:

    G_b = max_{i = 1..N} g_{P_i}(z_{T-1,i})

and ``lambda_max = max(floor, (1 - delta_0) / delta_0 * Q_q(G))`` with ``delta_0 = 0.01``.
``lambda_max`` is ``None`` until a real training split is calibrated: this module must
never fall back to the pentagram value (1149.53), which belongs to a different polygon
family and a different coordinate scale.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from gauge_polygon_star.diffusion.gauge_schedule import (  # noqa: F401  (re-exported)
    DEFAULT_GAMMA,
    DEFAULT_LAMBDA_MAX_FLOOR,
    DEFAULT_QUANTILE,
    DEFAULT_SHRINKAGE_TARGET,
    GaugeSchedule,
    deterministic_subset,
    stratified_timesteps,
)

from ..geometry.pointwise_gauge import PointwisePolygons, gauge_values


class ScheduleError(ValueError):
    """Raised when the schedule or its calibration cannot be built honestly."""


def gauge_max_at_terminal(
    diffusion,
    q0_norm: torch.Tensor,
    latent_scaler,
    polygons: PointwisePolygons,
    *,
    seed: int = 20261204,
    max_samples: int = 4096,
) -> tuple[np.ndarray, dict]:
    """Return the per-sample terminal gauge maxima ``g_max (S,)`` and diagnostics.

    This is the part of the calibration that depends on the sample geometry, so a caller
    with several map sizes runs it per size and pools the maxima before taking the
    quantile.  Raises instead of defaulting when the statistic is not finite.
    """
    if isinstance(q0_norm, np.ndarray):
        q0_norm = torch.as_tensor(q0_norm, dtype=torch.float32)

    # Calibration is a statistic over a bounded subset; running it on the CPU keeps the
    # random draw and the gauge evaluation on one device.
    if isinstance(q0_norm, torch.Tensor):
        q0_norm = q0_norm.detach().to("cpu", torch.float32)
    if polygons.centers.device.type != "cpu":
        polygons = PointwisePolygons(
            centers=polygons.centers.cpu(),
            normals=polygons.normals.cpu(),
            distances=polygons.distances.cpu(),
            mask=polygons.mask.cpu(),
        )
    if q0_norm.dim() != 3 or q0_norm.shape[-1] != 2:
        raise ScheduleError(f"q0_norm must be (S, N, 2), got {tuple(q0_norm.shape)}")
    if q0_norm.shape[1] != polygons.points:
        raise ScheduleError(
            f"q0_norm has {q0_norm.shape[1]} points but the polygons have "
            f"{polygons.points}"
        )
    if polygons.batch not in (1, int(q0_norm.shape[0])):
        raise ScheduleError(
            f"polygons have batch {polygons.batch}, expected 1 or {q0_norm.shape[0]}"
        )

    n_total = int(q0_norm.shape[0])
    idx = deterministic_subset(n_total, min(int(max_samples), n_total), seed)
    if polygons.batch == 1:
        polys = polygons.expand(n_total)
    else:
        polys = PointwisePolygons(
            centers=polygons.centers,
            normals=polygons.normals,
            distances=polygons.distances,
            mask=polygons.mask,
        )
    polys = PointwisePolygons(
        centers=polys.centers[idx],
        normals=polys.normals[idx],
        distances=polys.distances[idx],
        mask=polys.mask[idx],
    )
    terminal = int(diffusion.num_timesteps) - 1
    abar = float(diffusion.alphas_cumprod[terminal].item())
    sqrt_abar = math.sqrt(abar)
    sqrt_one_minus = math.sqrt(max(0.0, 1.0 - abar))

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    q0 = q0_norm[idx].to(torch.float32)
    eps = torch.randn(q0.shape, generator=gen, dtype=torch.float32)
    q_terminal = sqrt_abar * q0 + sqrt_one_minus * eps
    z = latent_scaler.torch_denorm(q_terminal)

    with torch.no_grad():
        g = gauge_values(z, polys)
        g_max = g.max(dim=1).values.to(torch.float64).cpu().numpy()

    diagnostics: dict = {
        "num_samples": int(g_max.size),
        "sample_seed": int(seed),
        "terminal_timestep": terminal,
        "abar_terminal": abar,
        "gauge_max_min": float(g_max.min()),
        "gauge_max_mean": float(g_max.mean()),
        "gauge_max_max": float(g_max.max()),
    }
    if not np.all(np.isfinite(g_max)):
        diagnostics["non_finite_values"] = int(np.size(g_max) - np.count_nonzero(np.isfinite(g_max)))
        raise ScheduleError(
            "lambda_max calibration produced non-finite gauge values at t=T-1; refusing to "
            f"fall back to a default scale. diagnostics={diagnostics}"
        )
    return g_max, diagnostics


def lambda_max_from_gauge(
    g_max: np.ndarray,
    *,
    lambda_max_floor: float = DEFAULT_LAMBDA_MAX_FLOOR,
    initial_shrinkage_target: float = DEFAULT_SHRINKAGE_TARGET,
    quantile: float = DEFAULT_QUANTILE,
    diagnostics: dict | None = None,
) -> tuple[float, dict]:
    """Turn pooled terminal gauge maxima into ``lambda_max`` and diagnostics.

    Pooling the maxima of every map size before taking the quantile keeps one scale for
    the whole training set.  Per-resolution scales would give the sampler several
    incompatible meanings of the same ``lambda`` in one model.
    """
    if not 0.0 < initial_shrinkage_target < 1.0:
        raise ScheduleError("initial_shrinkage_target must be in (0, 1)")
    if not 0.0 < quantile < 1.0:
        raise ScheduleError("quantile must be in (0, 1)")
    g_max = np.asarray(g_max, dtype=np.float64).reshape(-1)
    if g_max.size == 0:
        raise ScheduleError("lambda_max calibration received no gauge values")
    if not np.all(np.isfinite(g_max)):
        raise ScheduleError("lambda_max calibration received non-finite gauge values")

    g_q = float(np.quantile(g_max, quantile))
    ratio = (1.0 - initial_shrinkage_target) / initial_shrinkage_target
    raw = ratio * g_q
    lambda_max = max(float(lambda_max_floor), raw)
    shrinkage = g_max / (lambda_max + g_max)
    merged = dict(diagnostics or {})
    merged.update(
        {
            "calibration_quantile": float(quantile),
            "initial_shrinkage_target": float(initial_shrinkage_target),
            "lambda_max_floor": float(lambda_max_floor),
            "num_calibration_samples": int(g_max.size),
            "gauge_quantile": g_q,
            "quantile_ratio": ratio,
            "lambda_max_before_floor": raw,
            "lambda_max": lambda_max,
            "lambda_max_floor_applied": bool(raw <= lambda_max_floor),
            "shrinkage_at_quantile": float(np.quantile(shrinkage, quantile)),
            "shrinkage_max": float(shrinkage.max()),
        }
    )
    if not math.isfinite(lambda_max) or lambda_max < 1.0:
        raise ScheduleError(f"calibrated lambda_max is invalid: {lambda_max!r}")
    return lambda_max, merged


def calibrate_lambda_max(
    diffusion,
    q0_norm: torch.Tensor,
    latent_scaler,
    polygons: PointwisePolygons,
    *,
    lambda_max_floor: float = DEFAULT_LAMBDA_MAX_FLOOR,
    initial_shrinkage_target: float = DEFAULT_SHRINKAGE_TARGET,
    quantile: float = DEFAULT_QUANTILE,
    seed: int = 20261204,
    max_samples: int = 4096,
) -> tuple[float, dict]:
    """Calibrate ``lambda_max`` on one map size; see the two steps it calls.

    Returns ``(lambda_max, diagnostics)``.  Raises instead of defaulting when the
    statistic is not finite: a wrong scale silently disables the whole method.
    """
    g_max, diagnostics = gauge_max_at_terminal(
        diffusion, q0_norm, latent_scaler, polygons, seed=seed, max_samples=max_samples
    )
    return lambda_max_from_gauge(
        g_max,
        lambda_max_floor=lambda_max_floor,
        initial_shrinkage_target=initial_shrinkage_target,
        quantile=quantile,
        diagnostics=diagnostics,
    )


def build_schedule(
    diffusion,
    lambda_max: float,
    *,
    gamma: float = DEFAULT_GAMMA,
    floor: float = DEFAULT_LAMBDA_MAX_FLOOR,
    shrinkage_target: float = DEFAULT_SHRINKAGE_TARGET,
    quantile: float = DEFAULT_QUANTILE,
    diagnostics: dict | None = None,
) -> GaugeSchedule:
    """Wrap a calibrated scale into the shared :class:`GaugeSchedule`."""
    if lambda_max is None:
        raise ScheduleError(
            "lambda_max is None: calibrate it on the training split before building the "
            "schedule (the pentagram value must not be reused)"
        )
    return GaugeSchedule(
        lambda_max=float(lambda_max),
        gamma=float(gamma),
        lambda_max_floor=float(floor),
        initial_shrinkage_target=float(shrinkage_target),
        calibration_quantile=float(quantile),
        num_timesteps=int(diffusion.num_timesteps),
        calibration_diagnostics=dict(diagnostics or {}),
    )


def schedule_from_config(diffusion, block: dict, *, calibrated: float | None = None) -> GaugeSchedule:
    """Read the ``gauge`` config block; ``lambda_max`` must be supplied by calibration."""
    block = dict(block or {})
    lambda_max = block.get("lambda_max")
    if lambda_max is None:
        lambda_max = calibrated
    if lambda_max is None:
        raise ScheduleError(
            "gauge.lambda_max is null in the config and no calibrated value was supplied"
        )
    if block.get("mode", "pointwise_time_varying") != "pointwise_time_varying":
        raise ScheduleError(
            f"unsupported gauge mode {block.get('mode')!r}; only 'pointwise_time_varying' "
            "is implemented"
        )
    return build_schedule(
        diffusion,
        lambda_max,
        gamma=float(block.get("gamma", DEFAULT_GAMMA)),
        floor=float(block.get("lambda_max_floor", DEFAULT_LAMBDA_MAX_FLOOR)),
        shrinkage_target=float(block.get("initial_shrinkage_target", DEFAULT_SHRINKAGE_TARGET)),
        quantile=float(block.get("calibration_quantile", DEFAULT_QUANTILE)),
    )
