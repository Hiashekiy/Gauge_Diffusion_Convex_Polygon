"""q_t -> u_t preprocessing chain of the time-varying method (plan section 5)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.diffusion.time_varying import (
    gauge_progress_from_lambda,
    make_prepare_fn,
    prepare_time_varying_gauge_input,
)
from experiments.gauge_polygon_star.geometry import gauge_torch
from experiments.gauge_polygon_star.tests.synthetic import (
    make_schedule,
    make_scalers,
    make_split,
)

NUM_TIMESTEPS = 20


@pytest.fixture(scope="module")
def env():
    split = make_split(4, seed=7)
    latent_scaler, input_scaler = make_scalers(split)
    schedule = make_schedule(lambda_max=40.0, num_timesteps=NUM_TIMESTEPS)
    q0 = latent_scaler.norm(split.latent().numpy().astype(np.float64))
    return split, latent_scaler, input_scaler, schedule, torch.from_numpy(q0).float()


def test_shapes_and_dtypes(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    t = torch.arange(split.n)
    u_t, progress, lam = prepare_time_varying_gauge_input(
        q0, t, split.edge_feats, split.edge_mask, split.globals,
        latent_scaler, input_scaler, schedule,
    )
    assert u_t.shape == q0.shape
    assert u_t.dtype == q0.dtype
    assert progress.shape == (split.n,)
    assert lam.shape == (split.n,)
    assert bool(torch.isfinite(u_t).all())


def test_chain_matches_manual_computation(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    t = torch.tensor([0, 3, 11, NUM_TIMESTEPS - 1])
    u_t, progress, lam = prepare_time_varying_gauge_input(
        q0, t, split.edge_feats, split.edge_mask, split.globals,
        latent_scaler, input_scaler, schedule,
    )
    z = latent_scaler.torch_denorm(q0.double())
    expected_lam = torch.as_tensor(schedule.lambda_at(t, NUM_TIMESTEPS)).double()
    expected_x = gauge_torch.expanded_forward(
        z, split.edge_feats, split.edge_mask, split.globals, expected_lam
    )
    expected_u = input_scaler.torch_norm(expected_x)
    assert torch.allclose(u_t.double(), expected_u, atol=1e-5)
    assert torch.allclose(lam.double(), expected_lam, atol=0.0)
    expected_progress = torch.log(expected_lam) / np.log(schedule.lambda_max)
    assert torch.allclose(progress.double(), expected_progress, atol=1e-6)


def test_progress_is_monotone_in_t(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    progress = []
    for t in range(NUM_TIMESTEPS):
        _, r, _ = prepare_time_varying_gauge_input(
            q0, torch.full((split.n,), t), split.edge_feats, split.edge_mask, split.globals,
            latent_scaler, input_scaler, schedule,
        )
        progress.append(float(r[0]))
    assert progress[0] == pytest.approx(0.0)
    assert progress[-1] == pytest.approx(1.0)
    assert np.all(np.diff(np.asarray(progress)) > 0.0)
    assert all(0.0 <= v <= 1.0 for v in progress)


def test_first_timestep_uses_the_static_map(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    u_t, progress, lam = prepare_time_varying_gauge_input(
        q0, torch.zeros(split.n, dtype=torch.int64),
        split.edge_feats, split.edge_mask, split.globals,
        latent_scaler, input_scaler, schedule,
    )
    assert torch.allclose(lam, torch.ones_like(lam))
    z = latent_scaler.torch_denorm(q0.double())
    static_x = gauge_torch.expanded_forward(
        z, split.edge_feats, split.edge_mask, split.globals, torch.ones(split.n, dtype=torch.float64)
    )
    assert torch.allclose(u_t.double(), input_scaler.torch_norm(static_x), atol=1e-5)


def test_later_timesteps_contract_less(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    early, _, _ = prepare_time_varying_gauge_input(
        q0, torch.zeros(split.n, dtype=torch.int64),
        split.edge_feats, split.edge_mask, split.globals, latent_scaler, input_scaler, schedule,
    )
    late, _, _ = prepare_time_varying_gauge_input(
        q0, torch.full((split.n,), NUM_TIMESTEPS - 1),
        split.edge_feats, split.edge_mask, split.globals, latent_scaler, input_scaler, schedule,
    )
    z = latent_scaler.torch_denorm(q0.double())
    d_early = (early.double() - input_scaler.torch_norm(z)).abs().mean()
    d_late = (late.double() - input_scaler.torch_norm(z)).abs().mean()
    assert float(d_late) < float(d_early)


def test_prepare_is_differentiable(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    q = q0.double().requires_grad_(True)
    u_t, progress, _ = prepare_time_varying_gauge_input(
        q, torch.arange(split.n), split.edge_feats, split.edge_mask, split.globals,
        latent_scaler, input_scaler, schedule,
    )
    u_t.sum().backward()
    assert q.grad is not None and bool(torch.isfinite(q.grad).all())
    assert progress.requires_grad is False


def test_make_prepare_fn_matches_direct_call(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    prepare = make_prepare_fn(latent_scaler, input_scaler, schedule)
    t = torch.arange(split.n)
    a = prepare(q0, t, split.edge_feats, split.edge_mask, split.globals)
    b = prepare_time_varying_gauge_input(
        q0, t, split.edge_feats, split.edge_mask, split.globals,
        latent_scaler, input_scaler, schedule,
    )
    for left, right in zip(a, b):
        assert torch.equal(left, right)


def test_progress_from_lambda_edge_cases():
    assert float(gauge_progress_from_lambda(torch.tensor([1.0]), 1.0)[0]) == 0.0
    with pytest.raises(ValueError):
        gauge_progress_from_lambda(torch.tensor([2.0]), 1.0)
    with pytest.raises(ValueError):
        gauge_progress_from_lambda(torch.tensor([1.0]), 0.5)


def test_missing_num_timesteps_is_rejected(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    blind = make_schedule(lambda_max=40.0, num_timesteps=None)
    with pytest.raises(ValueError, match="num_timesteps is unset"):
        prepare_time_varying_gauge_input(
            q0, torch.arange(split.n), split.edge_feats, split.edge_mask, split.globals,
            latent_scaler, input_scaler, blind,
        )


def test_out_of_range_timesteps_are_rejected(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    for t in (torch.full((split.n,), NUM_TIMESTEPS), torch.full((split.n,), -1)):
        with pytest.raises(ValueError, match="timesteps must be in"):
            prepare_time_varying_gauge_input(
                q0, t, split.edge_feats, split.edge_mask, split.globals,
                latent_scaler, input_scaler, schedule,
            )


def test_bad_shapes_are_rejected(env):
    split, latent_scaler, input_scaler, schedule, q0 = env
    with pytest.raises(ValueError, match="q_t must be"):
        prepare_time_varying_gauge_input(
            q0.reshape(split.n, 20), torch.arange(split.n), split.edge_feats, split.edge_mask,
            split.globals, latent_scaler, input_scaler, schedule,
        )
    with pytest.raises(ValueError, match="t must be"):
        prepare_time_varying_gauge_input(
            q0, torch.arange(split.n).reshape(1, -1), split.edge_feats, split.edge_mask,
            split.globals, latent_scaler, input_scaler, schedule,
        )
