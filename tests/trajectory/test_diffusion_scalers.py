"""16.5 — the diffusion still lives in q-space, and the scalers are not interchangeable."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from gauge_trajectory_diffusion.diffusion.sample import sample
from gauge_trajectory_diffusion.geometry.pointwise_gauge import gauge_values


class _ZeroModel(nn.Module):
    """Predicts zero noise; used only to exercise the DDIM scaffolding."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        u_t = args[0]
        return torch.zeros_like(u_t)


def test_lambda_endpoints(process):
    t = torch.tensor([0, process.num_timesteps - 1])
    lam, progress = process.lambda_and_progress(t)
    assert float(lam[0]) == pytest.approx(1.0)
    assert float(lam[1]) == pytest.approx(process.lambda_max)
    assert float(progress[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(progress[1]) == pytest.approx(1.0, abs=1e-6)


def test_lambda_is_monotone_in_t(process):
    t = torch.arange(process.num_timesteps)
    lam, _ = process.lambda_and_progress(t)
    assert bool(torch.all(lam[1:] >= lam[:-1]))
    assert float(lam[-1]) <= 1e5


def test_ddpm_noising_keeps_the_latent_shape(process, batch):
    z0 = process.encode_target(batch)
    q0 = process.standardise(z0)
    t = torch.full((batch.batch,), 700, dtype=torch.long)
    gen = torch.Generator().manual_seed(0)
    eps = torch.randn(q0.shape, generator=gen)
    q_t = process.diffusion.q_sample(q0, t, eps)
    assert q_t.shape == q0.shape == (batch.batch, batch.num_points, 2)
    assert torch.isfinite(q_t).all()


def test_scalers_are_fitted_separately(process):
    assert process.latent_scaler is not process.gauge_input_scaler
    assert not np.allclose(process.latent_scaler.mean, process.gauge_input_scaler.mean)


def test_network_input_is_the_gauge_image_not_the_latent(process, batch):
    q_t = torch.randn(batch.batch, batch.num_points, 2)
    t = torch.full((batch.batch,), 600, dtype=torch.long)
    u_t, x_t, lam, _ = process.denoise_input(q_t, t, batch.polys())
    z_t = process.latent_scaler.torch_denorm(q_t)
    assert not torch.allclose(u_t, z_t)
    # u_t is the standardised Gauge image of z_t, not z_t itself
    expected = process.gauge_input_scaler.torch_norm(x_t)
    assert torch.allclose(u_t, expected)
    # x_t lies inside the expanded polygon P_lambda, not necessarily inside P
    g = gauge_values(x_t, batch.polys())
    assert bool((g <= lam.reshape(-1, 1) + 1e-3).all())
    assert float(gauge_values(process.decode(process.standardise(z_t), batch.polys()), batch.polys()).max()) < 1.0


def test_ddim_updates_only_q_and_stays_in_q_space(static_process, batch):
    process = static_process
    model = _ZeroModel()
    result = sample(model, process, batch, batch.polys(), steps=4)
    assert model.calls == 4
    assert result.trajectory.shape == (batch.batch, batch.num_points, 2)
    assert result.q0.shape == result.trajectory.shape
    assert torch.isfinite(result.trajectory).all()

    polys = batch.polys()
    g = gauge_values(torch.as_tensor(result.trajectory), polys)
    assert float(g.max()) <= 1.0 + 1e-5
    start_goal = batch.start_goal
    assert torch.allclose(result.trajectory[:, 0], start_goal[:, 0], atol=1e-4)
    assert torch.allclose(result.trajectory[:, -1], start_goal[:, 1], atol=1e-4)


def test_sampling_uses_one_polygon_set_for_the_whole_loop(static_process, batch):
    process = static_process
    model = _ZeroModel()
    small = batch.polys()
    result = sample(model, process, batch, small, steps=3)
    assert result.polygons is small
    assert model.calls == 3


def test_schedule_lambda_is_built_from_the_data(process, batch):
    assert process.lambda_max > 1.0
    assert math.log(process.lambda_max) > 0.0
