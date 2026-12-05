"""The time-varying Gauge schedule: ``lambda_t``, its calibration, and the input scaler.

The idea is the one the method is named after: the Gauge map is not frozen at
``lambda = 1`` for the whole trajectory.  Early in the reverse process the state is
pure latent noise, so the map may be allowed to contract far more gently, and it
tightens monotonically until the last step uses the original ``F_P``:

    r_t     = (t / (T - 1)) ** gamma                    progress in [0, 1]
    lambda_t= lambda_max ** r_t                          >= 1, monotonically decreasing in t
    F_{P,lambda_t}(z) = c + (z - c) / (1 + g_P(z - c) / lambda_t)

``t`` is always the *real* DDPM timestep index, never the DDIM loop counter, so
training and sampling see the same schedule at the same noise level.

``lambda_max`` is not a magic number: it is calibrated on the training split so
that, at the noisiest timestep, the relative contraction
``delta = g / (lambda + g)`` stays below ``initial_shrinkage_target`` for the
``calibration_quantile`` of samples.  Solving that bound gives

    lambda_max = max(floor, ((1 - delta0) / delta0) * Q_q(G)),
    G_i = max_k g_{P_i}(z_{T-1,k} - c_i),
    z_{T-1} = latent_scaler.denorm(sqrt(abar_{T-1}) q_0 + sqrt(1 - abar_{T-1}) eps)

with ``q_0`` the standardised latent target and ``eps`` standard Gaussian noise from a
fixed seed.  Nothing here touches val/test data.

The second scaler in this module, ``gauge_input_scaler``, standardises the *physical*
pre-image ``x_t = F_{P,lambda_t}(z_t)`` that the denoiser actually sees.  It is fitted on
the training split over a stratified set of timesteps with a fixed noise seed, and
it is a separate object from ``latent_scaler`` on purpose: ``q_t`` lives in the latent
state and ``x_t`` lives inside the polygon, and mixing the two normalisations is the
easiest way to silently break the method.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from ..geometry.polygon import CANVAS_SIZE
from ..geometry import gauge_torch
from ..models.normalization import CoordScaler

SCHEDULE_MODES = ("log_power",)
LAMBDA_MAX_MODES = ("train_quantile",)

DEFAULT_GAMMA = 1.0
DEFAULT_LAMBDA_MAX_FLOOR = 10.0
DEFAULT_SHRINKAGE_TARGET = 0.01
DEFAULT_QUANTILE = 0.99
DEFAULT_CALIBRATION_SEED = 20261204
DEFAULT_CALIBRATION_SAMPLES = 4096
DEFAULT_INPUT_SCALER_TIMESTEPS = 32
DEFAULT_INPUT_SCALER_SAMPLES = 4096
DEFAULT_INPUT_SCALER_SEED = 20261205


def _clamp01(value):
    if isinstance(value, torch.Tensor):
        return value.clamp(0.0, 1.0)
    return np.clip(value, 0.0, 1.0)


def _ratio(t, num_timesteps: int):
    """``t / (T - 1)`` as float64, clamped to [0, 1], same container type as ``t``."""
    if num_timesteps < 2:
        raise ValueError(f"num_timesteps must be >= 2, got {num_timesteps}")
    if isinstance(t, torch.Tensor):
        return _clamp01(t.to(torch.float64) / float(num_timesteps - 1))
    return _clamp01(np.asarray(t, dtype=np.float64) / float(num_timesteps - 1))


def _out_dtype(t):
    if isinstance(t, torch.Tensor):
        return t.dtype if t.is_floating_point() else torch.float32
    return np.float64


@dataclass
class GaugeSchedule:
    """``lambda_t = lambda_max ** ((t / (T - 1)) ** gamma)`` plus its calibration record."""

    lambda_max: float
    gamma: float = DEFAULT_GAMMA
    mode: str = "log_power"
    lambda_max_floor: float = DEFAULT_LAMBDA_MAX_FLOOR
    initial_shrinkage_target: float = DEFAULT_SHRINKAGE_TARGET
    calibration_quantile: float = DEFAULT_QUANTILE
    calibration_seed: int = DEFAULT_CALIBRATION_SEED
    calibration_samples: int = DEFAULT_CALIBRATION_SAMPLES
    calibration_dataset_sha256: str | None = None
    num_timesteps: int | None = None
    calibration_diagnostics: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.lambda_max = float(self.lambda_max)
        self.gamma = float(self.gamma)
        self.lambda_max_floor = float(self.lambda_max_floor)
        self.initial_shrinkage_target = float(self.initial_shrinkage_target)
        self.calibration_quantile = float(self.calibration_quantile)
        self.calibration_seed = int(self.calibration_seed)
        self.calibration_samples = int(self.calibration_samples)
        self.validate()

    def validate(self) -> None:
        if self.mode not in SCHEDULE_MODES:
            raise ValueError(f"unknown schedule mode {self.mode!r}, expected one of {SCHEDULE_MODES}")
        if not math.isfinite(self.lambda_max):
            raise ValueError(f"lambda_max must be finite, got {self.lambda_max!r}")
        if self.lambda_max < 1.0:
            raise ValueError(f"lambda_max must be >= 1, got {self.lambda_max!r}")
        if not math.isfinite(self.gamma) or self.gamma <= 0.0:
            raise ValueError(f"gamma must be finite and > 0, got {self.gamma!r}")
        if not math.isfinite(self.lambda_max_floor) or self.lambda_max_floor < 1.0:
            raise ValueError(f"lambda_max_floor must be >= 1, got {self.lambda_max_floor!r}")
        if not 0.0 < self.initial_shrinkage_target < 1.0:
            raise ValueError(
                f"initial_shrinkage_target must be in (0, 1), got {self.initial_shrinkage_target!r}"
            )
        if not 0.0 < self.calibration_quantile < 1.0:
            raise ValueError(
                f"calibration_quantile must be in (0, 1), got {self.calibration_quantile!r}"
            )
        if self.calibration_samples < 1:
            raise ValueError(f"calibration_samples must be >= 1, got {self.calibration_samples}")
        if self.num_timesteps is not None:
            self.num_timesteps = int(self.num_timesteps)
            if self.num_timesteps < 2:
                raise ValueError(f"num_timesteps must be >= 2, got {self.num_timesteps}")

    # ------------------------------------------------------------- evaluation
    @property
    def log_lambda_max(self) -> float:
        return math.log(self.lambda_max)

    def progress(self, t, num_timesteps: int):
        """``r_t in [0, 1]``, the model's gauge-progress conditioning input."""
        ratio = _ratio(t, num_timesteps)
        out = ratio.pow(self.gamma) if isinstance(ratio, torch.Tensor) else ratio**self.gamma
        return out.to(_out_dtype(t)) if isinstance(out, torch.Tensor) else out

    def lambda_at(self, t, num_timesteps: int):
        """``lambda_t`` for real DDPM timesteps ``t``; scalar ``t`` is broadcast by the caller."""
        progress = self.progress(t, num_timesteps)
        if isinstance(progress, torch.Tensor):
            lam = torch.exp(progress.to(torch.float64) * self.log_lambda_max)
            return lam.to(dtype=progress.dtype)
        return np.exp(progress * self.log_lambda_max)

    def gamma_at(self, t, num_timesteps: int):
        """Alias kept for readability at call sites that think in terms of ``gamma_t``."""
        return self.lambda_at(t, num_timesteps)

    # ------------------------------------------------------------- (de)serialise
    def to_dict(self) -> dict:
        return {
            "lambda_max": self.lambda_max,
            "gamma": self.gamma,
            "mode": self.mode,
            "lambda_max_floor": self.lambda_max_floor,
            "initial_shrinkage_target": self.initial_shrinkage_target,
            "calibration_quantile": self.calibration_quantile,
            "calibration_seed": self.calibration_seed,
            "calibration_samples": self.calibration_samples,
            "calibration_dataset_sha256": self.calibration_dataset_sha256,
            "num_timesteps": self.num_timesteps,
            "calibration_diagnostics": dict(self.calibration_diagnostics),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GaugeSchedule":
        if "lambda_max" not in data:
            raise KeyError("gauge schedule record is missing 'lambda_max'")
        return cls(
            lambda_max=data["lambda_max"],
            gamma=data.get("gamma", DEFAULT_GAMMA),
            mode=data.get("mode", "log_power"),
            lambda_max_floor=data.get("lambda_max_floor", DEFAULT_LAMBDA_MAX_FLOOR),
            initial_shrinkage_target=data.get("initial_shrinkage_target", DEFAULT_SHRINKAGE_TARGET),
            calibration_quantile=data.get("calibration_quantile", DEFAULT_QUANTILE),
            calibration_seed=data.get("calibration_seed", DEFAULT_CALIBRATION_SEED),
            calibration_samples=data.get("calibration_samples", DEFAULT_CALIBRATION_SAMPLES),
            calibration_dataset_sha256=data.get("calibration_dataset_sha256"),
            num_timesteps=data.get("num_timesteps"),
            calibration_diagnostics=dict(data.get("calibration_diagnostics") or {}),
        )


def deterministic_subset(n_total: int, n_want: int, seed: int) -> np.ndarray:
    """Sorted, seed-reproducible subset of ``range(n_total)`` (all indices if it fits)."""
    n_total = int(n_total)
    n_want = int(n_want)
    if n_total < 1:
        raise ValueError("cannot subsample an empty split")
    if n_want >= n_total:
        return np.arange(n_total, dtype=np.int64)
    if n_want < 1:
        raise ValueError(f"n_want must be >= 1, got {n_want}")
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.permutation(n_total)[:n_want]).astype(np.int64)


def stratified_timesteps(num_timesteps: int, count: int) -> np.ndarray:
    """``count`` distinct timesteps, one per equal-width stratum of ``[0, T-1]``."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    count = min(int(count), int(num_timesteps))
    edges = np.linspace(0.0, float(num_timesteps), count + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    ts = np.clip(np.floor(centres).astype(np.int64), 0, num_timesteps - 1)
    ts = np.unique(ts)
    if ts.size != count:
        raise RuntimeError(
            f"stratified_timesteps produced {ts.size} distinct timesteps, expected {count}"
        )
    return ts


def _chunks(idx: np.ndarray, batch_size: int):
    for start in range(0, idx.size, batch_size):
        yield idx[start : start + batch_size]


def calibrate_lambda_max(
    diffusion,
    split,
    latent_norm: np.ndarray,
    latent_scaler: CoordScaler,
    *,
    lambda_max_floor: float = DEFAULT_LAMBDA_MAX_FLOOR,
    initial_shrinkage_target: float = DEFAULT_SHRINKAGE_TARGET,
    quantile: float = DEFAULT_QUANTILE,
    seed: int = DEFAULT_CALIBRATION_SEED,
    max_samples: int = DEFAULT_CALIBRATION_SAMPLES,
    canvas_size: float = CANVAS_SIZE,
    device="cpu",
    batch_size: int = 512,
) -> tuple[float, dict]:
    """Calibrate ``lambda_max`` on the training split; returns (lambda_max, diagnostics)."""
    if not 0.0 < initial_shrinkage_target < 1.0:
        raise ValueError("initial_shrinkage_target must be in (0, 1)")
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    if lambda_max_floor < 1.0:
        raise ValueError("lambda_max_floor must be >= 1")

    latent_norm = np.asarray(latent_norm, dtype=np.float32)
    n_total = int(split.n)
    if latent_norm.shape[0] != n_total:
        raise ValueError(
            f"latent_norm has {latent_norm.shape[0]} samples but the split has {n_total}"
        )
    if latent_norm.ndim != 2 or latent_norm.shape[1] != 20:
        raise ValueError(f"latent_norm must be (N, 20), got {latent_norm.shape}")

    idx = deterministic_subset(n_total, min(int(max_samples), n_total), seed)
    t_terminal = int(diffusion.num_timesteps) - 1
    abar = float(diffusion.alphas_cumprod[t_terminal].item())
    sqrt_abar = math.sqrt(abar)
    sqrt_one_minus = math.sqrt(max(0.0, 1.0 - abar))

    edge_feats = torch.as_tensor(split.edge_feats, dtype=torch.float32)
    edge_mask = torch.as_tensor(split.edge_mask, dtype=torch.bool)
    globals_ = torch.as_tensor(split.globals, dtype=torch.float32)
    gauge_torch.validate_geometry(
        edge_feats[idx].to(device), edge_mask[idx].to(device), canvas_size
    )

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    values: list[np.ndarray] = []
    with torch.no_grad():
        for chunk in _chunks(idx, max(1, int(batch_size))):
            q0 = torch.as_tensor(latent_norm[chunk], dtype=torch.float32).to(device)
            q0 = q0.reshape(q0.shape[0], -1, 2)
            eps = torch.randn(q0.shape, generator=gen, dtype=torch.float32).to(device)
            q_t = sqrt_abar * q0 + sqrt_one_minus * eps
            z = latent_scaler.torch_denorm(q_t)
            g = gauge_torch.gauge_values(
                z,
                edge_feats[chunk].to(device),
                edge_mask[chunk].to(device),
                globals_[chunk].to(device),
                canvas_size,
            )
            values.append(g.max(dim=1).values.double().cpu().numpy())

    g_max = np.concatenate(values).astype(np.float64)
    diagnostics: dict = {
        "num_samples": int(g_max.size),
        "sample_seed": int(seed),
        "calibration_quantile": float(quantile),
        "initial_shrinkage_target": float(initial_shrinkage_target),
        "terminal_timestep": t_terminal,
        "abar_terminal": abar,
        "lambda_max_floor": float(lambda_max_floor),
        "gauge_quantile_min": float(g_max.min()),
        "gauge_quantile_mean": float(g_max.mean()),
        "gauge_quantile_max": float(g_max.max()),
    }
    if not np.all(np.isfinite(g_max)):
        bad = int(np.size(g_max) - np.count_nonzero(np.isfinite(g_max)))
        diagnostics["non_finite_values"] = bad
        raise RuntimeError(
            f"lambda_max calibration produced {bad} non-finite gauge value(s) at "
            f"t=T-1={t_terminal}; refusing to fall back to a default scale. diagnostics={diagnostics}"
        )

    g_q = float(np.quantile(g_max, quantile))
    ratio = (1.0 - initial_shrinkage_target) / initial_shrinkage_target
    raw = ratio * g_q
    lambda_max = max(float(lambda_max_floor), raw)

    shrinkage = g_max / (lambda_max + g_max)
    diagnostics.update(
        {
            "gauge_quantile": g_q,
            "quantile_ratio": ratio,
            "lambda_max_before_floor": raw,
            "lambda_max": lambda_max,
            "lambda_max_floor_applied": bool(raw <= lambda_max_floor),
            "shrinkage_at_quantile": float(np.quantile(shrinkage, quantile)),
            "shrinkage_max": float(shrinkage.max()),
            "shrinkage_fraction_above_target": float(np.mean(shrinkage > initial_shrinkage_target)),
            "gauge_quantile_nonpositive": bool(g_q <= 0.0),
        }
    )
    if not math.isfinite(lambda_max) or lambda_max < 1.0:
        raise RuntimeError(f"calibrated lambda_max is invalid: {lambda_max!r}; diagnostics={diagnostics}")
    return lambda_max, diagnostics


def calibrate_gauge_schedule(
    diffusion,
    split,
    latent_norm: np.ndarray,
    latent_scaler: CoordScaler,
    block: dict,
    *,
    dataset_sha256: str | None = None,
    canvas_size: float = CANVAS_SIZE,
    device="cpu",
    batch_size: int = 512,
) -> GaugeSchedule:
    """Read the ``gauge_time_varying`` config block and calibrate ``lambda_max`` from train data."""
    if not dataset_sha256:
        raise ValueError(
            "dataset_sha256 is required: the calibrated scale must be traceable to the exact "
            "training dataset (refusing to record an unidentifiable calibration)"
        )
    block = dict(block or {})
    mode = block.get("lambda_max_mode", "train_quantile")
    if mode not in LAMBDA_MAX_MODES:
        raise ValueError(f"unknown lambda_max_mode {mode!r}, expected one of {LAMBDA_MAX_MODES}")
    schedule_mode = block.get("schedule", "log_power")
    if schedule_mode not in SCHEDULE_MODES:
        raise ValueError(f"unknown schedule {schedule_mode!r}, expected one of {SCHEDULE_MODES}")

    lambda_max, diagnostics = calibrate_lambda_max(
        diffusion,
        split,
        latent_norm,
        latent_scaler,
        lambda_max_floor=float(block.get("lambda_max_floor", DEFAULT_LAMBDA_MAX_FLOOR)),
        initial_shrinkage_target=float(
            block.get("initial_shrinkage_target", DEFAULT_SHRINKAGE_TARGET)
        ),
        quantile=float(block.get("calibration_quantile", DEFAULT_QUANTILE)),
        seed=int(block.get("calibration_seed", DEFAULT_CALIBRATION_SEED)),
        max_samples=int(block.get("calibration_samples", DEFAULT_CALIBRATION_SAMPLES)),
        canvas_size=canvas_size,
        device=device,
        batch_size=batch_size,
    )
    diagnostics["lambda_max_mode"] = mode
    diagnostics["calibration_dataset_sha256"] = dataset_sha256
    return GaugeSchedule(
        lambda_max=lambda_max,
        gamma=float(block.get("gamma", DEFAULT_GAMMA)),
        mode=schedule_mode,
        lambda_max_floor=float(block.get("lambda_max_floor", DEFAULT_LAMBDA_MAX_FLOOR)),
        initial_shrinkage_target=float(
            block.get("initial_shrinkage_target", DEFAULT_SHRINKAGE_TARGET)
        ),
        calibration_quantile=float(block.get("calibration_quantile", DEFAULT_QUANTILE)),
        calibration_seed=int(block.get("calibration_seed", DEFAULT_CALIBRATION_SEED)),
        calibration_samples=int(block.get("calibration_samples", DEFAULT_CALIBRATION_SAMPLES)),
        calibration_dataset_sha256=dataset_sha256,
        num_timesteps=int(diffusion.num_timesteps),
        calibration_diagnostics=diagnostics,
    )


def fit_gauge_input_scaler(
    diffusion,
    split,
    latent_norm: np.ndarray,
    latent_scaler: CoordScaler,
    schedule: GaugeSchedule,
    *,
    samples: int = DEFAULT_INPUT_SCALER_SAMPLES,
    timesteps: int = DEFAULT_INPUT_SCALER_TIMESTEPS,
    seed: int = DEFAULT_INPUT_SCALER_SEED,
    canvas_size: float = CANVAS_SIZE,
    device="cpu",
    batch_size: int = 256,
) -> tuple[CoordScaler, dict]:
    """Fit the scaler of the physical pre-image ``x_t = F_{P,lambda_t}(z_t)`` on train data."""
    latent_norm = np.asarray(latent_norm, dtype=np.float32)
    n_total = int(split.n)
    if latent_norm.shape[0] != n_total:
        raise ValueError(
            f"latent_norm has {latent_norm.shape[0]} samples but the split has {n_total}"
        )
    num_timesteps = int(diffusion.num_timesteps)
    idx = deterministic_subset(n_total, min(int(samples), n_total), seed)
    ts = stratified_timesteps(num_timesteps, int(timesteps))

    edge_feats = torch.as_tensor(split.edge_feats, dtype=torch.float32)
    edge_mask = torch.as_tensor(split.edge_mask, dtype=torch.bool)
    globals_ = torch.as_tensor(split.globals, dtype=torch.float32)
    gauge_torch.validate_geometry(
        edge_feats[idx].to(device), edge_mask[idx].to(device), canvas_size
    )

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    total = torch.zeros(2, dtype=torch.float64, device=device)
    total_sq = torch.zeros(2, dtype=torch.float64, device=device)
    max_abs = 0.0
    count = 0
    with torch.no_grad():
        for chunk in _chunks(idx, max(1, int(batch_size))):
            q0 = torch.as_tensor(latent_norm[chunk], dtype=torch.float32).to(device)
            q0 = q0.reshape(q0.shape[0], -1, 2)
            feats = edge_feats[chunk].to(device)
            mask = edge_mask[chunk].to(device)
            glob = globals_[chunk].to(device)
            for t in ts:
                t_int = int(t)
                abar = float(diffusion.alphas_cumprod[t_int].item())
                eps = torch.randn(q0.shape, generator=gen, dtype=torch.float32).to(device)
                q_t = math.sqrt(abar) * q0 + math.sqrt(max(0.0, 1.0 - abar)) * eps
                z = latent_scaler.torch_denorm(q_t)
                lam = torch.full(
                    (q0.shape[0],), float(schedule.lambda_at(t_int, num_timesteps)),
                    dtype=z.dtype, device=device,
                )
                x = gauge_torch.expanded_forward(z, feats, mask, glob, lam, canvas_size)
                flat = x.to(torch.float64).reshape(-1, 2)
                total += flat.sum(dim=0)
                total_sq += (flat * flat).sum(dim=0)
                max_abs = max(max_abs, float(flat.abs().max()))
                count += int(flat.shape[0])

    if count == 0:
        raise RuntimeError("gauge input scaler fit saw no samples")
    mean = (total / count).cpu().numpy()
    var = (total_sq / count).cpu().numpy() - mean * mean
    if np.any(var <= 0.0) or not np.all(np.isfinite(var)):
        raise RuntimeError(
            f"degenerate gauge input statistics: mean={mean.tolist()} var={var.tolist()}"
        )
    std = np.sqrt(var)
    diagnostics = {
        "num_samples": int(idx.size),
        "num_timesteps": int(ts.size),
        "timesteps": [int(t) for t in ts],
        "sample_seed": int(seed),
        "num_points": int(count),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "max_abs": max_abs,
    }
    return CoordScaler(mean=mean, std=std), diagnostics


def calibrate_time_varying_gauge(
    diffusion,
    split,
    latent_norm: np.ndarray,
    latent_scaler: CoordScaler,
    block: dict,
    *,
    dataset_sha256: str,
    canvas_size: float = CANVAS_SIZE,
    device="cpu",
    batch_size: int = 512,
) -> dict:
    """Full calibration pipeline: ``lambda_max`` and the gauge-input scaler, as checkpoint records."""
    schedule = calibrate_gauge_schedule(
        diffusion,
        split,
        latent_norm,
        latent_scaler,
        block,
        dataset_sha256=dataset_sha256,
        canvas_size=canvas_size,
        device=device,
        batch_size=batch_size,
    )
    input_scaler, input_diagnostics = fit_gauge_input_scaler(
        diffusion,
        split,
        latent_norm,
        latent_scaler,
        schedule,
        samples=int(block.get("input_scaler_samples", DEFAULT_INPUT_SCALER_SAMPLES)),
        timesteps=int(block.get("input_scaler_timesteps", DEFAULT_INPUT_SCALER_TIMESTEPS)),
        seed=int(block.get("input_scaler_seed", DEFAULT_INPUT_SCALER_SEED)),
        canvas_size=canvas_size,
        device=device,
        batch_size=batch_size,
    )
    return {
        "gauge_schedule": schedule,
        "gauge_input_scaler": input_scaler,
        "diagnostics": {
            "schedule": dict(schedule.calibration_diagnostics),
            "input_scaler": input_diagnostics,
        },
    }
