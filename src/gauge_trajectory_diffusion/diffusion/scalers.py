"""The two independent standardisers.

``latent_scaler`` normalises ``Z_0``, the state DDPM / DDIM actually propagate.
``gauge_input_scaler`` normalises ``x_t = F_{P_i, lambda_t}(z_t)``, the physical
pre-image the denoiser sees.  They are fitted on disjoint quantities, saved separately
and never substituted for one another: mixing them still produces a finite loss and a
model that trains, so the mistake is invisible without this separation.

Both are global per-axis affine maps (a numerical conditioning aid, not a geometric
device) and both are fitted on the training split only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from gauge_polygon_star.diffusion.gauge_schedule import deterministic_subset, stratified_timesteps
from gauge_polygon_star.models.normalization import CoordScaler

from ..geometry.pointwise_gauge import PointwisePolygons, forward, inverse

DEFAULT_INPUT_SCALER_TIMESTEPS = 32
DEFAULT_INPUT_SCALER_SAMPLES = 4096
DEFAULT_INPUT_SCALER_SEED = 20261205


class ScalerError(ValueError):
    """Raised when a scaler cannot be fitted or is used on the wrong variable."""


def fit_latent_scaler(z0: np.ndarray | torch.Tensor) -> CoordScaler:
    """Fit the latent standardiser on physical latent targets ``Z_0 (S, N, 2)``."""
    if isinstance(z0, torch.Tensor):
        z0 = z0.detach().cpu().numpy()
    z0 = np.asarray(z0, dtype=np.float64)
    if z0.ndim != 3 or z0.shape[-1] != 2:
        raise ScalerError(f"Z_0 must be (S, N, 2), got {z0.shape}")
    flat = z0.reshape(-1, 2)
    if not np.isfinite(flat).all():
        raise ScalerError("Z_0 contains non-finite values")
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    if np.any(std <= 0.0):
        raise ScalerError(f"degenerate latent spread: std={std.tolist()}")
    return CoordScaler(mean=mean, std=std)


def combine_coord_scalers(parts: "Sequence[tuple[CoordScaler, int]]") -> CoordScaler:
    """Merge per-group standardisers into one, weighting each group by its point count.

    Fitting on the concatenation of the groups needs every group resident at once;
    the exact pooled mean/variance gives the same numbers from per-group statistics,
    which is what lets one map size be pre-processed, dropped and summed into the
    running totals.
    """
    if not parts:
        raise ScalerError("no scaler parts to combine")
    total = 0
    first = np.zeros(2, dtype=np.float64)
    second = np.zeros(2, dtype=np.float64)
    for scaler, count in parts:
        n = int(count)
        if n < 1:
            raise ScalerError(f"scaler part has non-positive weight {count!r}")
        mean = np.asarray(scaler.mean, dtype=np.float64).reshape(2)
        std = np.asarray(scaler.std, dtype=np.float64).reshape(2)
        total += n
        first += n * mean
        second += n * (std * std + mean * mean)
    mean = first / total
    var = second / total - mean * mean
    if np.any(var <= 0.0) or not np.all(np.isfinite(var)):
        raise ScalerError(
            f"pooled gauge input statistics are degenerate: mean={mean.tolist()} var={var.tolist()}"
        )
    return CoordScaler(mean=mean, std=np.sqrt(var))


def fit_gauge_input_scaler(
    diffusion,
    schedule,
    latent_scaler: CoordScaler,
    z0: np.ndarray | torch.Tensor,
    polygons: PointwisePolygons,
    *,
    timesteps: int = DEFAULT_INPUT_SCALER_TIMESTEPS,
    max_samples: int = DEFAULT_INPUT_SCALER_SAMPLES,
    seed: int = DEFAULT_INPUT_SCALER_SEED,
    time_varying: bool = False,
    trajectory_gt: np.ndarray | torch.Tensor | None = None,
) -> tuple[CoordScaler, dict]:
    """Fit the pre-image standardiser on a stratified set of real DDPM timesteps.

    ``z0`` is the static physical latent target; the diffusion state is rebuilt for each
    sampled timestep exactly as training does, then mapped with ``lambda_t``.

    With ``time_varying=True`` the clean target itself depends on ``t``:
    ``z0_t = F_{P,lambda_t}^{-1}(X_GT)``.  The scaler must then be fitted on that
    distribution, otherwise the high-noise inputs are normalised with statistics from a
    different target.  ``trajectory_gt`` supplies the physical training trajectories.
    """
    if isinstance(z0, torch.Tensor):
        z0 = z0.detach().cpu().numpy()
    z0 = np.asarray(z0, dtype=np.float64)
    if z0.ndim != 3 or z0.shape[-1] != 2:
        raise ScalerError(f"Z_0 must be (S, N, 2), got {z0.shape}")
    if polygons.batch not in (1, int(z0.shape[0])):
        raise ScalerError(
            f"polygons have batch {polygons.batch}, expected 1 or {z0.shape[0]}"
        )

    if polygons.centers.device.type != "cpu":
        polygons = PointwisePolygons(
            centers=polygons.centers.cpu(),
            normals=polygons.normals.cpu(),
            distances=polygons.distances.cpu(),
            mask=polygons.mask.cpu(),
        )
    if z0.shape[1] != polygons.points:
        raise ScalerError(
            f"Z_0 has {z0.shape[1]} points but the polygons have {polygons.points}"
        )
    num_timesteps = int(diffusion.num_timesteps)
    ts = stratified_timesteps(num_timesteps, int(timesteps))
    total = np.zeros(2, dtype=np.float64)
    total_sq = np.zeros(2, dtype=np.float64)
    count = 0
    max_abs = 0.0
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    q0_static = latent_scaler.torch_norm(torch.as_tensor(z0, dtype=torch.float32))
    total_samples = int(q0_static.shape[0])
    take = min(int(max_samples), total_samples)
    # Seed-reproducible selection over the *whole* split, not ``q0_static[:take]``: a
    # split ordered by map / scene would otherwise fit the statistics on its first maps.
    index = torch.from_numpy(deterministic_subset(total_samples, take, int(seed)))
    polys = polygons.expand(total_samples) if polygons.batch == 1 else polygons
    polys = PointwisePolygons(
        centers=polys.centers[index],
        normals=polys.normals[index],
        distances=polys.distances[index],
        mask=polys.mask[index],
    )
    targets = None
    if time_varying:
        if trajectory_gt is None:
            raise ScalerError("time_varying=True requires trajectory_gt")
        if isinstance(trajectory_gt, torch.Tensor):
            trajectory_gt = trajectory_gt.detach().cpu().numpy()
        targets = np.asarray(trajectory_gt, dtype=np.float64)
        if targets.shape != (total_samples, z0.shape[1], 2):
            raise ScalerError(
                f"trajectory_gt must be {(total_samples, z0.shape[1], 2)}, got {targets.shape}"
            )
        targets = torch.as_tensor(targets[index], dtype=torch.float32)
    elif trajectory_gt is not None:
        raise ScalerError("trajectory_gt was provided but time_varying is False")
    with torch.no_grad():
        for t in ts:
            abar = float(diffusion.alphas_cumprod[int(t)].item())
            lam_value = float(schedule.lambda_at(int(t), num_timesteps))
            if targets is None:
                q0 = q0_static[index]
            else:
                lam_z = torch.full((take,), lam_value, dtype=torch.float32)
                z0_t = inverse(targets, polys, lam=lam_z)
                q0 = latent_scaler.torch_norm(z0_t)
            q_t = (
                np.sqrt(abar) * q0
                + np.sqrt(max(0.0, 1.0 - abar)) * torch.randn(q0.shape, generator=gen)
            )
            z_t = latent_scaler.torch_denorm(q_t)
            lam = torch.full((take,), lam_value)
            x = forward(z_t, polys, lam)
            flat = x.to(torch.float64).reshape(-1, 2)
            total += flat.sum(dim=0).numpy()
            total_sq += (flat * flat).sum(dim=0).numpy()
            max_abs = max(max_abs, float(flat.abs().max()))
            count += int(flat.shape[0])
    if count == 0:
        raise ScalerError("the gauge input scaler saw no samples")
    mean = total / count
    var = total_sq / count - mean * mean
    if np.any(var <= 0.0) or not np.all(np.isfinite(var)):
        raise ScalerError(f"degenerate gauge input statistics: mean={mean.tolist()} var={var.tolist()}")
    std = np.sqrt(var)
    diagnostics = {
        "num_samples": int(take),
        "split_size": total_samples,
        "sample_selection": "deterministic_subset(split, max_samples, seed)",
        "selected_index": [int(i) for i in index[:16].tolist()],
        "num_timesteps": int(ts.size),
        "timesteps": [int(t) for t in ts],
        "sample_seed": int(seed),
        "lambda_max": float(schedule.lambda_max),
        "time_varying": bool(time_varying),
        "target_source": "inverse(X_GT, lambda_t)" if time_varying else "static Z_0",
        "num_points": int(count),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "max_abs": max_abs,
    }
    return CoordScaler(mean=mean, std=std), diagnostics


@dataclass
class TrajectoryScalers:
    """The pair that must never be swapped."""

    latent: CoordScaler
    gauge_input: CoordScaler

    def to_dict(self) -> dict:
        return {"latent": self.latent.to_dict(), "gauge_input": self.gauge_input.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "TrajectoryScalers":
        for key in ("latent", "gauge_input"):
            if key not in data:
                raise ScalerError(f"scaler record is missing {key!r}")
        return cls(
            latent=CoordScaler.from_dict(data["latent"]),
            gauge_input=CoordScaler.from_dict(data["gauge_input"]),
        )
