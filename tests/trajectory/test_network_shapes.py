"""16.2 — tensors that reach the network have the documented shapes for N=128 and 256."""

from __future__ import annotations

import pytest
import torch

from gauge_trajectory_diffusion.data.synthetic import make_synthetic_batch
from gauge_trajectory_diffusion.models import MapConditionedTrajectoryModel
from gauge_trajectory_diffusion.utils import MapGeometry

NUM_TIMESTEPS = 1000


def _batch(num_points: int, num_samples: int = 2):
    geom = MapGeometry(width=256, height=256, resolution=0.05)
    batch = make_synthetic_batch(
        num_samples=num_samples,
        num_points=num_points,
        height=geom.height,
        width=geom.width,
        resolution=geom.resolution,
        seed=0,
    )
    return geom, batch


@pytest.mark.parametrize("num_points", [128, 256])
def test_model_forward_shapes(process, num_points):
    geom, batch = _batch(num_points)
    model = MapConditionedTrajectoryModel(hidden=256, layers=2, heads=8, map_base=32).eval()
    polys = batch.polys()
    q_t = torch.randn(2, num_points, 2)
    t = torch.randint(0, NUM_TIMESTEPS, (2,))
    u_t, x_t, lam, progress = process.denoise_input(q_t, t, polys)

    assert u_t.shape == (2, num_points, 2)
    assert x_t.shape == (2, num_points, 2)
    assert lam.shape == (2,) and progress.shape == (2,)

    encoded = model.map_encoder(batch.map_occ, batch.map_sdf, geom)
    assert encoded["tokens"].shape == (2, 1344, 256)
    assert encoded["features"][8].shape[-2:] == (32, 32)
    assert encoded["features"][16].shape[-2:] == (16, 16)
    assert encoded["features"][32].shape[-2:] == (8, 8)

    local, inside = model.local_sampler(encoded["features"], x_t, geom)
    assert local.shape == (2, num_points, 256)
    assert inside.shape == (2, num_points)

    tokens = model.token_encoder(u_t, local, inside)
    assert tokens.shape == (2, num_points, 256)

    start = model.start_encoder(batch.start_goal[:, 0])
    goal = model.goal_encoder(batch.start_goal[:, 1])
    assert start.shape == goal.shape == (2, 256)

    context = torch.cat([encoded["tokens"], start[:, None], goal[:, None]], dim=1)
    assert context.shape == (2, 1346, 256)
    eps = model.dit(tokens, t, progress, context)
    assert eps.shape == (2, num_points, 2)

    with torch.no_grad():
        full = model(
            u_t,
            x_t,
            t,
            progress,
            batch.map_occ,
            batch.map_sdf,
            batch.start_goal,
            batch.map_meta,
        )
    assert full.shape == (2, num_points, 2)


def test_parameter_count_is_reported_not_hard_coded():
    model = MapConditionedTrajectoryModel(hidden=256, layers=8, heads=8, map_base=32)
    assert model.num_parameters() == model.config()["num_parameters"]
    assert model.num_parameters() < 25_000_000


def test_256_tokens_exceed_the_128_default(process):
    geom, batch = _batch(256)
    model = MapConditionedTrajectoryModel(hidden=64, layers=1, heads=4, map_base=16).eval()
    q_t = torch.randn(2, 256, 2)
    t = torch.full((2,), 500, dtype=torch.long)
    u_t, x_t, _, progress = process.denoise_input(q_t, t, batch.polys())
    with torch.no_grad():
        eps = model(u_t, x_t, t, progress, batch.map_occ, batch.map_sdf,
                    batch.start_goal, batch.map_meta)
    assert eps.shape == (2, 256, 2)
