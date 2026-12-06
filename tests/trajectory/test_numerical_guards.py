"""Numerical guards: a non-finite gradient or activation stops the run by name.

Training once died at epoch 230 of a 1200-epoch run: the loss was still finite, the
next step reported NaN everywhere, and nothing said where it came from.  These tests
pin the two guards that make such a stop self-describing: ``check_gradients`` refuses
to step on a NaN gradient, and ``training_losses`` reports whether a non-finite value
appeared in the inputs (geometry) or in the network output (weights).
"""

from __future__ import annotations

import torch
import pytest

from gauge_trajectory_diffusion.diffusion.process import LossNotFinite
from gauge_trajectory_diffusion.diffusion.train import (
    GradientNotFinite,
    TrainingConfig,
    TrajectoryTrainer,
)


def _trainer(model, process) -> TrajectoryTrainer:
    return TrajectoryTrainer(
        model, process, TrainingConfig(lr=1e-4, epochs=1, batch_size=4), device="cpu"
    )


def test_check_gradients_names_the_bad_parameter(tiny_model, process):
    trainer = _trainer(tiny_model, process)
    name, param = next(iter(trainer.model.named_parameters()))
    param.grad = torch.full_like(param, float("nan"))
    try:
        with pytest.raises(GradientNotFinite) as info:
            trainer.check_gradients()
    finally:
        trainer.model.zero_grad(set_to_none=True)
    assert name in str(info.value)
    assert "discarded" in str(info.value)


def test_real_backward_pass_passes_the_gradient_guard(tiny_model, process, batch):
    trainer = _trainer(tiny_model, process)
    trainer.model.zero_grad(set_to_none=True)
    out = trainer.loss(batch)
    out["loss"].backward()
    trainer.check_gradients()
    assert any(p.grad is not None for p in trainer.model.parameters())


def _nan_grad_loss(param: torch.Tensor) -> dict:
    """A finite loss whose gradient is NaN, the shape of the real failure."""

    zero = (param * 0.0).sum()
    return {"loss": torch.sqrt(zero + 0.0) + 1.0}


def test_train_step_discards_the_update_when_a_gradient_is_nan(tiny_model, process, batch):
    trainer = _trainer(tiny_model, process)
    param = next(iter(trainer.model.parameters()))
    before = param.detach().clone()

    def poison(self, model, batch_arg, generator=None):
        loss = _nan_grad_loss(param)
        loss["loss_gt"] = loss["loss"]
        return loss

    process.training_losses = poison.__get__(process, type(process))
    try:
        with pytest.raises(GradientNotFinite) as info:
            trainer.train_step(batch)
        assert "per-term gradient state" in str(info.value)
        assert "loss_gt" in str(info.value)
    finally:
        del process.training_losses
    assert torch.equal(param.detach(), before)
    assert all(p.grad is None for p in trainer.model.parameters())


def test_network_input_guard_names_the_stage(process, tiny_model, batch, monkeypatch):
    def poisoned(q0, t, eps):
        return torch.full_like(q0, float("inf"))

    monkeypatch.setattr(process.diffusion, "q_sample", poisoned)
    with pytest.raises(LossNotFinite) as info:
        process.training_losses(tiny_model, batch)
    assert "network input" in str(info.value)


class _NaNModel:
    """Produces a non-finite noise prediction from finite inputs."""

    def __call__(self, u_t, *args, **kwargs):
        return torch.full_like(u_t, float("nan"))


def test_network_output_guard_says_the_inputs_were_finite(process, batch):
    with pytest.raises(LossNotFinite) as info:
        process.training_losses(_NaNModel(), batch)
    message = str(info.value)
    assert "network output" in message
    assert "inputs were finite" in message
    assert "max |q_t|=" in message