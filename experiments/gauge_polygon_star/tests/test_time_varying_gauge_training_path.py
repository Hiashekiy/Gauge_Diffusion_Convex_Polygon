"""Training-path wiring of the time-varying method (plan sections 8-9)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.diffusion.methods import (
    METHODS,
    TRAINED_METHODS,
    target_from_split,
    trained_method,
    uses_latent_target,
)
from experiments.gauge_polygon_star.diffusion.time_varying import (
    make_prepare_fn,
    prepare_time_varying_gauge_input,
)
from experiments.gauge_polygon_star.diffusion.train import (
    fixed_validation_batch,
    validation_loss,
)
from experiments.gauge_polygon_star.tests.synthetic import (
    make_diffusion,
    make_schedule,
    make_scalers,
    make_split,
    tiny_models,
)

NUM_TIMESTEPS = 20


@pytest.fixture(scope="module")
def env():
    split = make_split(4, seed=7)
    latent_scaler, input_scaler = make_scalers(split)
    schedule = make_schedule(lambda_max=40.0, num_timesteps=NUM_TIMESTEPS)
    prepare = make_prepare_fn(latent_scaler, input_scaler, schedule)
    encoder, model = tiny_models(use_gauge_time_condition=True)
    # the shipped model zero-initialises every residual gate and its output projection
    # (a training-time trick); with zero gates the output is identically zero and no
    # gradient reaches the conditioning path, which would silently void these checks
    torch.nn.init.normal_(model.out.weight, std=0.05)
    torch.nn.init.normal_(model.out.bias, std=0.05)
    for block in model.blocks:
        torch.nn.init.normal_(block.lin2.weight, std=0.05)
        torch.nn.init.normal_(block.lin2.bias, std=0.05)
    diffusion = make_diffusion(NUM_TIMESTEPS)
    target = torch.from_numpy(latent_scaler.norm(split.latent().numpy())).float()
    return (
        split, latent_scaler, input_scaler, schedule, prepare, encoder, model, diffusion,
        target.reshape(split.n, -1),
    )


def test_method_is_registered():
    assert "gauge_time_varying" in METHODS
    assert "gauge_time_varying" in TRAINED_METHODS
    assert trained_method("gauge_time_varying") == "gauge_time_varying"
    assert uses_latent_target("gauge_time_varying") is True
    assert uses_latent_target("gauge") is True
    assert uses_latent_target("raw") is False
    with pytest.raises(ValueError, match="unknown method"):
        trained_method("not_a_method")


def test_target_is_the_latent_variable(env):
    split = env[0]
    np.testing.assert_allclose(
        target_from_split("gauge_time_varying", split), split.latent()
    )
    np.testing.assert_allclose(target_from_split("gauge", split), split.latent())
    np.testing.assert_allclose(target_from_split("raw", split), split.star())


def test_time_conditioned_model_requires_progress(env):
    _, _, _, _, _, encoder, model, _, target = env
    x = target[:2]
    t = torch.tensor([0, 1])
    cond = encoder(*_cond(env, slice(0, 2)))
    with pytest.raises(ValueError, match="needs gauge_progress"):
        model(x, t, cond)


def test_static_model_rejects_progress(env):
    split = env[0]
    encoder, model = tiny_models(use_gauge_time_condition=False)
    cond = encoder(split.edge_feats[:2], split.edge_mask[:2], split.globals[:2])
    with pytest.raises(ValueError, match="built without use_gauge_time_condition"):
        model(torch.zeros(2, 20), torch.tensor([0, 1]), cond, torch.zeros(2))


def test_static_forward_path_is_unchanged(env):
    split, _, _, _, _, encoder, _, _, target = env
    encoder_s, model_s = tiny_models(use_gauge_time_condition=False)
    cond = encoder_s(split.edge_feats, split.edge_mask, split.globals)
    out = model_s(target, torch.arange(split.n), cond)
    assert out.shape == target.shape
    assert hasattr(model_s, "use_gauge_time_condition")
    assert model_s.use_gauge_time_condition is False


def test_one_training_step_is_finite_and_differentiable(env):
    split, _, _, _, prepare, encoder, model, diffusion, target = env
    t = torch.tensor([0, 5, 12, NUM_TIMESTEPS - 1])
    noise = torch.randn_like(target)
    q_t = diffusion.q_sample(target, t, noise)
    cond = encoder(split.edge_feats, split.edge_mask, split.globals)
    u_t, progress, _ = prepare(q_t.reshape(split.n, -1, 2), t, *_cond(env, slice(None)))
    eps = model(u_t.reshape(split.n, -1), t, cond, progress)
    loss = torch.nn.functional.mse_loss(eps, noise)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
    assert float(model.gemb[0].weight.grad.abs().sum()) > 0.0
    model.zero_grad(set_to_none=True)


def test_progress_changes_the_prediction(env):
    split, _, _, _, prepare, encoder, model, diffusion, target = env
    noise = torch.zeros_like(target)
    cond = encoder(split.edge_feats, split.edge_mask, split.globals)
    outs = []
    for value in (0, NUM_TIMESTEPS - 1):
        t = torch.full((split.n,), value, dtype=torch.int64)
        q_t = diffusion.q_sample(target, t, noise)
        u_t, progress, _ = prepare(q_t.reshape(split.n, -1, 2), t, *_cond(env, slice(None)))
        outs.append((model(u_t.reshape(split.n, -1), t, cond, progress), progress))
    assert not torch.allclose(outs[0][0], outs[1][0])
    assert float(outs[0][1].max()) == pytest.approx(0.0)
    assert float(outs[1][1].min()) == pytest.approx(1.0)


def test_validation_loss_matches_manual_recomputation(env):
    split, _, _, _, prepare, encoder, model, diffusion, target = env
    device = torch.device("cpu")
    batch = fixed_validation_batch(
        split, target, n=split.n, seed=12345, num_timesteps=NUM_TIMESTEPS
    )
    assert int(batch["t"].max()) < NUM_TIMESTEPS
    got = validation_loss(
        model, encoder, split, batch, diffusion, device, prepare=prepare
    )
    manual = _manual_validation_loss(
        model, encoder, split, batch, diffusion, prepare, device
    )
    assert got == pytest.approx(manual, rel=1e-5, abs=1e-6)
    assert model.training is True


def test_validation_loss_without_prepare_stays_on_the_static_path(env):
    split, _, _, _, _, _, _, diffusion, target = env
    encoder, model = tiny_models(use_gauge_time_condition=False)
    device = torch.device("cpu")
    batch = fixed_validation_batch(
        split, target, n=split.n, seed=12345, num_timesteps=NUM_TIMESTEPS
    )
    value = validation_loss(model, encoder, split, batch, diffusion, device)
    assert np.isfinite(value)


def _cond(env, sl):
    split = env[0]
    return split.edge_feats[sl], split.edge_mask[sl], split.globals[sl]


def _manual_validation_loss(model, encoder, split, batch, diffusion, prepare, device):
    model.eval()
    encoder.eval()
    total = 0.0
    with torch.no_grad():
        idx = batch["idx"]
        t = batch["t"]
        noise = batch["noise"]
        x0 = batch["x0"]
        cond = encoder(split.edge_feats[idx], split.edge_mask[idx], split.globals[idx])
        q_t = diffusion.q_sample(x0, t, noise)
        u_t, progress, _ = prepare(
            q_t.reshape(x0.shape[0], -1, 2),
            t,
            split.edge_feats[idx],
            split.edge_mask[idx],
            split.globals[idx],
        )
        eps = model(u_t.reshape(x0.shape[0], -1), t, cond, progress)
        total = torch.nn.functional.mse_loss(eps, noise, reduction="sum").item()
    model.train()
    encoder.train()
    return total / (x0.shape[0] * noise.shape[1])
