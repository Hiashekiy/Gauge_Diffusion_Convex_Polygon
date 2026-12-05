"""16.6 — the three loss terms follow their formulas and reach the denoiser."""

from __future__ import annotations

import pytest
import torch

from gauge_trajectory_diffusion.diffusion.process import TrajectoryDiffusionProcess
from gauge_trajectory_diffusion.geometry.corridor_constraints import broadcast_polygon, HalfspaceSet
from gauge_trajectory_diffusion.geometry.pointwise_gauge import forward, gauge_values
from gauge_trajectory_diffusion.losses import (
    epsilon_mse,
    map_collision_loss,
    masked_mean,
    trajectory_huber,
)
from gauge_trajectory_diffusion.models import MapConditionedTrajectoryModel


def test_masked_mean_ignores_padding():
    values = torch.tensor([[1.0, 3.0, 99.0]])
    mask = torch.tensor([[True, True, False]])
    assert float(masked_mean(values, mask)) == pytest.approx(2.0)


def test_epsilon_mse_is_masked_mse():
    eps_hat = torch.zeros(1, 2, 2)
    eps = torch.ones(1, 2, 2)
    mask = torch.tensor([[True, False]])
    # two coordinate dimensions per point, one valid point: ||1||^2 = 2
    assert float(epsilon_mse(eps_hat, eps, mask)) == pytest.approx(2.0)


def test_huber_is_quadratic_then_linear():
    x_hat = torch.tensor([[[0.0, 0.0], [3.0, 0.0]]])
    x_gt = torch.zeros_like(x_hat)
    mask = torch.ones(1, 2, dtype=torch.bool)
    loss = trajectory_huber(x_hat, x_gt, mask, delta=1.0)
    # 0.5*0 + (3 - 0.5) = 2.5, averaged over two points
    assert float(loss) == pytest.approx(1.25)


def test_map_loss_penalises_collision_and_out_of_map():
    from gauge_trajectory_diffusion.data.synthetic import make_synthetic_map
    from gauge_trajectory_diffusion.utils import MapGeometry

    geom = MapGeometry(width=64, height=64, resolution=0.05)
    occ, sdf = make_synthetic_map(
        height=geom.height,
        width=geom.width,
        resolution=geom.resolution,
        obstacles=[(1.6, 1.6, 0.4)],
    )
    deep = torch.tensor([[[1.6, 1.6]]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    sdf4 = sdf.unsqueeze(0)
    collided = map_collision_loss(deep, sdf4, geom, 0.2, mask, samples_per_segment=0)
    assert float(collided) > 0.0

    outside = torch.tensor([[[50.0, 50.0]]])
    escaped = map_collision_loss(outside, sdf4, geom, 0.2, mask, samples_per_segment=0)
    assert float(escaped) > 0.0


def test_map_loss_gradient_reaches_the_trajectory():
    from gauge_trajectory_diffusion.data.synthetic import make_synthetic_map
    from gauge_trajectory_diffusion.utils import MapGeometry

    geom = MapGeometry(width=64, height=64, resolution=0.05)
    _occ, sdf = make_synthetic_map(
        height=geom.height, width=geom.width, resolution=geom.resolution, obstacles=[(1.6, 1.6, 0.3)]
    )
    x = torch.tensor([[[1.4, 1.4]]], requires_grad=True)
    mask = torch.ones(1, 1, dtype=torch.bool)
    loss = map_collision_loss(x, sdf.unsqueeze(0), geom, 0.2, mask, samples_per_segment=0)
    loss.backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0.0


def test_map_loss_uses_the_current_lambda_not_the_static_one(geom, process, batch):
    """At large t the map loss is evaluated through F_{P,lambda_t}, not F_{P,1}."""
    z = batch.trajectory_gt.detach().clone()
    polys = batch.polys()
    static = forward(z, polys, lam=1.0)
    t = torch.full((batch.batch,), process.num_timesteps - 1, dtype=torch.long)
    lam, _ = process.lambda_and_progress(t)
    dynamic = forward(z, polys, lam)
    assert not torch.allclose(static, dynamic)
    # a very large lambda is close to the identity on the latent
    assert torch.allclose(dynamic, z, atol=1e-2)
    assert float(gauge_values(static, polys).max()) <= 1.0


def test_training_losses_returns_all_terms(geom, process, batch):
    model = MapConditionedTrajectoryModel(hidden=64, layers=1, heads=4, map_base=16)
    gen = torch.Generator().manual_seed(0)
    out = process.training_losses(model, batch, generator=gen)
    for key in ("loss", "loss_epsilon", "loss_gt", "loss_map", "snr_weight", "lambda_t"):
        assert key in out, key
    for key in ("loss", "loss_epsilon", "loss_gt", "loss_map"):
        assert torch.isfinite(out[key]).all()
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0.0 for g in grads)


def test_snr_weight_follows_the_formula(process):
    t = torch.tensor([0, 200, 999])
    w = process.snr_weight(t)
    snr = process.snr(t)
    expected = torch.clamp(snr / process.losses.snr_reference, max=1.0).to(torch.float32)
    assert torch.allclose(w, expected, atol=1e-6)
    assert float(w[0]) == pytest.approx(1.0)


def test_snr_weight_can_be_disabled(geom, process, batch):
    from dataclasses import replace

    from gauge_trajectory_diffusion.diffusion.process import LossConfig

    plain = TrajectoryDiffusionProcess(
        diffusion=process.diffusion,
        schedule=process.schedule,
        latent_scaler=process.latent_scaler,
        gauge_input_scaler=process.gauge_input_scaler,
        losses=LossConfig(snr_weighting=False),
    )
    t = torch.tensor([999])
    assert torch.allclose(plain.snr_weight(t), torch.ones(1))
