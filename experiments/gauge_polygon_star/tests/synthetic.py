"""Synthetic split and tiny-model fixtures shared by the time-varying Gauge tests.

Not a test module: pytest only collects test_*.py, so the helpers below stay
importable without being mistaken for test cases.
"""

from __future__ import annotations

import numpy as np
import torch

from experiments.gauge_polygon_star.data.dataset import SplitData, build_conditions
from experiments.gauge_polygon_star.diffusion.gauge_schedule import GaugeSchedule
from experiments.gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion
from experiments.gauge_polygon_star.geometry.polygon import CANVAS_SIZE, canonicalize_polygon
from experiments.gauge_polygon_star.geometry.random_polygon import PROFILES, sample_polygon
from experiments.gauge_polygon_star.models.condition_encoder import ConditionEncoder
from experiments.gauge_polygon_star.models.denoiser import MLPDenoiser
from experiments.gauge_polygon_star.models.factory import build_denoiser, build_encoder
from experiments.gauge_polygon_star.models.normalization import CoordScaler

SQUARE = [[20, 20], [100, 20], [100, 100], [20, 100]]
N_STAR = 10
M_MAX = 32

TINY_MODEL = {
    "data_dim": 20,
    "cond_dim": 32,
    "hidden": 32,
    "n_blocks": 2,
    "time_dim": 16,
    "dropout": 0.0,
    "edge_hidden": 16,
    "global_hidden": 16,
    "n_edge_layers": 1,
    "n_global_layers": 1,
    "n_global": 10,
    "pool_mode": "per_direction",
    "n_directions": 10,
    "direction_hidden": 8,
    "use_context": True,
    "use_gauge_time_condition": True,
}


def make_polygons(count: int = 4, seed: int = 7):
    """A square plus sampled train/test polygons."""
    rng = np.random.default_rng(seed)
    out = [canonicalize_polygon(SQUARE)]
    profiles = ("train", "test")
    for i in range(500):
        if len(out) >= count:
            break
        poly = sample_polygon(rng, PROFILES[profiles[i % len(profiles)]])
        if poly is not None:
            out.append(poly)
    if len(out) < count:
        raise RuntimeError("could not sample enough polygons")
    return out[:count]


def star_points(poly, rng):
    """Halfspaces of poly plus 10 strictly interior star vertices."""
    hs = poly.to_halfspaces()
    angles = np.linspace(0.0, 2.0 * np.pi, N_STAR, endpoint=False) + float(rng.uniform(0.0, 0.3))
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    limit = np.asarray(hs.ray_distances(dirs), dtype=np.float64)
    radius = limit * rng.uniform(0.4, 0.75, size=N_STAR)
    return hs, np.asarray(hs.center, dtype=np.float64) + radius[:, None] * dirs


def build_arrays(polys, seed: int = 3, canvas_size: float = CANVAS_SIZE) -> dict:
    rng = np.random.default_rng(seed)
    n = len(polys)
    arrays = {
        "polygon_vertices": np.zeros((n, M_MAX, 2), np.float32),
        "halfspace_normals": np.zeros((n, M_MAX, 2), np.float32),
        "halfspace_offsets": np.zeros((n, M_MAX), np.float32),
        "halfspace_d": np.zeros((n, M_MAX), np.float32),
        "gauge_center": np.zeros((n, 2), np.float32),
        "inradius": np.zeros(n, np.float32),
        "edge_count": np.zeros(n, np.int64),
        "star_controls": np.zeros((n, 2), np.float32),
        "star_vertices": np.zeros((n, N_STAR, 2), np.float32),
        "latent_vertices": np.zeros((n, N_STAR, 2), np.float32),
        "min_boundary_margin": np.zeros(n, np.float32),
        "max_latent_norm": np.zeros(n, np.float32),
        "outer_radius": np.zeros(n, np.float32),
        "star_area": np.zeros(n, np.float32),
        "polygon_area": np.zeros(n, np.float32),
        "aspect_ratio": np.zeros(n, np.float32),
        "irregularity": np.zeros(n, np.float32),
        "tau": np.zeros(n, np.float32),
        "edge_bias": np.zeros(n, np.float32),
        "seed": np.zeros(n, np.int64),
        "min_gauge_complement": np.zeros(n, np.float32),
        "star_center": np.zeros((n, 2), np.float32),
    }
    for i, poly in enumerate(polys):
        hs, star = star_points(poly, rng)
        m = int(hs.normals.shape[0])
        if m > M_MAX:
            raise RuntimeError(f"synthetic polygon has {m} edges, more than {M_MAX}")
        arrays["polygon_vertices"][i, :m] = np.asarray(poly.vertices, dtype=np.float64)
        arrays["halfspace_normals"][i, :m] = hs.normals
        arrays["halfspace_offsets"][i, :m] = hs.offsets
        arrays["halfspace_d"][i, :m] = hs.d
        arrays["gauge_center"][i] = np.asarray(hs.center, dtype=np.float64)
        arrays["inradius"][i] = float(hs.inradius)
        arrays["edge_count"][i] = m
        arrays["star_controls"][i] = (0.0, 1.0)
        arrays["star_vertices"][i] = star.astype(np.float32)
        arrays["star_center"][i] = star.mean(axis=0)
        arrays["latent_vertices"][i] = poly.to_gauge().inverse(star).astype(np.float32)
        arrays["polygon_area"][i] = float(poly.area())
        arrays["seed"][i] = int(seed + i)
    return arrays


def make_split(count: int = 4, seed: int = 7, name: str = "synthetic",
               canvas_size: float = CANVAS_SIZE) -> SplitData:
    arrays = build_arrays(make_polygons(count, seed), seed=seed + 1, canvas_size=canvas_size)
    edge_feats, mask, glob = build_conditions(arrays, canvas_size)
    return SplitData(
        name=name,
        arrays=arrays,
        edge_feats=torch.from_numpy(edge_feats),
        edge_mask=torch.from_numpy(mask),
        globals=torch.from_numpy(glob),
        canvas_size=canvas_size,
    )


def make_diffusion(num_timesteps: int = 20) -> GaussianDiffusion:
    return GaussianDiffusion(num_timesteps=num_timesteps, schedule="cosine",
                             cosine_s=0.008, abar_min=1e-3, device="cpu")


def make_schedule(lambda_max: float = 40.0, gamma: float = 1.0,
                  num_timesteps: int | None = 20) -> GaugeSchedule:
    return GaugeSchedule(lambda_max=lambda_max, gamma=gamma, num_timesteps=num_timesteps,
                         calibration_dataset_sha256="synthetic")


def make_scalers(split: SplitData) -> tuple[CoordScaler, CoordScaler]:
    """Latent scaler from the latent target, input scaler from the physical pre-image."""
    latent = CoordScaler.from_data(split.latent().numpy().astype(np.float64))
    physical = CoordScaler.from_data(np.asarray(split.arrays["star_vertices"], dtype=np.float64))
    return latent, physical


def tiny_config(use_gauge_time_condition: bool = True, num_timesteps: int = 20) -> dict:
    mcfg = dict(TINY_MODEL)
    mcfg["use_gauge_time_condition"] = bool(use_gauge_time_condition)
    return {
        "method": "gauge_time_varying" if use_gauge_time_condition else "gauge",
        "canvas_size": float(CANVAS_SIZE),
        "model": mcfg,
        "diffusion": {"num_timesteps": int(num_timesteps), "schedule": "cosine",
                      "cosine_s": 0.008, "abar_min": 1e-3},
    }


def tiny_models(use_gauge_time_condition: bool = True) -> tuple[ConditionEncoder, MLPDenoiser]:
    mcfg = tiny_config(use_gauge_time_condition)["model"]
    return build_encoder(mcfg, n_global=mcfg["n_global"]), build_denoiser(mcfg)
