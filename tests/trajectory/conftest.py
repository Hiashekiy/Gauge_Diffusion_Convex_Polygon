"""Shared fixtures for the trajectory-diffusion tests.

Nothing here trains: fixtures build a synthetic batch, a calibrated process and a tiny
model, exactly the objects the tests need to check shapes, geometry and loss wiring.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion

from gauge_trajectory_diffusion.data.synthetic import make_synthetic_batch
from gauge_trajectory_diffusion.diffusion.gauge_schedule import build_schedule, calibrate_lambda_max
from gauge_trajectory_diffusion.diffusion.process import LossConfig, TrajectoryDiffusionProcess
from gauge_trajectory_diffusion.diffusion.scalers import fit_gauge_input_scaler, fit_latent_scaler
from gauge_trajectory_diffusion.geometry.corridor_constraints import HalfspaceSet, broadcast_polygon
from gauge_trajectory_diffusion.geometry.pointwise_gauge import PointwisePolygons, inverse
from gauge_trajectory_diffusion.models.model import MapConditionedTrajectoryModel
from gauge_trajectory_diffusion.utils.coordinate_transform import MapGeometry

TINY_MODEL = dict(hidden=64, layers=2, heads=4, ff_mult=4, map_base=16)


def stack_pointwise(polys: list[PointwisePolygons]) -> PointwisePolygons:
    """Concatenate single-point, single-sample polygon sets along the point axis."""
    jmax = max(p.num_faces for p in polys)
    centers = torch.cat([p.centers for p in polys], dim=1)
    normals = torch.zeros(1, len(polys), jmax, 2)
    distances = torch.ones(1, len(polys), jmax)
    mask = torch.zeros(1, len(polys), jmax, dtype=torch.bool)
    for index, p in enumerate(polys):
        j = p.num_faces
        normals[0, index, :j] = p.normals[0, 0]
        distances[0, index, :j] = p.distances[0, 0]
        mask[0, index, :j] = p.mask[0, 0]
    return PointwisePolygons(centers=centers, normals=normals, distances=distances, mask=mask)


@pytest.fixture(scope="session")
def geom() -> MapGeometry:
    return MapGeometry(width=64, height=64, resolution=0.05)


@pytest.fixture(scope="session")
def diffusion() -> GaussianDiffusion:
    return GaussianDiffusion(num_timesteps=1000, abar_min=1e-3)


@pytest.fixture(scope="session")
def batch():
    return make_synthetic_batch(num_samples=4, num_points=128, height=64, width=64, seed=11)


@pytest.fixture(scope="session")
def shared_polygons() -> PointwisePolygons:
    spec = HalfspaceSet.rectangle(0.2, 0.2, 3.0, 3.0)
    return broadcast_polygon(spec, 128, batch=1)


@pytest.fixture(scope="session")
def process(batch, diffusion):
    polys = batch.polys()
    with torch.no_grad():
        z0 = inverse(batch.trajectory_gt, polys, lam=1.0)
    latent = fit_latent_scaler(z0.numpy())
    q0 = latent.torch_norm(z0)
    lam_max, _ = calibrate_lambda_max(diffusion, q0, latent, polys, max_samples=4)
    schedule = build_schedule(diffusion, lam_max)
    gauge_input, _ = fit_gauge_input_scaler(
        diffusion, schedule, latent, z0.numpy(), polys, timesteps=4, max_samples=4
    )
    return TrajectoryDiffusionProcess(
        diffusion=diffusion,
        schedule=schedule,
        latent_scaler=latent,
        gauge_input_scaler=gauge_input,
        losses=LossConfig(),
    )


@pytest.fixture(scope="session")
def static_process(process):
    """The same process pinned to the static chain, for the q-space DDIM invariants."""
    return dataclasses.replace(process, losses=LossConfig(target_mode="static"))


@pytest.fixture(scope="session")
def tiny_model() -> MapConditionedTrajectoryModel:
    torch.manual_seed(3)
    return MapConditionedTrajectoryModel(**TINY_MODEL)
