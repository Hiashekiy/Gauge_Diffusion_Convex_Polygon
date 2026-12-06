"""Round-5 regression tests: the time-varying objective, its losses and its sampler.

Every case pins one clause of the review plan: the smoothness term must match the GT
second difference instead of penalising curvature, all real-space terms must share the
prediction decoded at lambda_t, and the sampler must re-encode between frames without
any projection or silent recovery.
"""

from __future__ import annotations

import dataclasses
import importlib

import pytest
import torch

from gauge_polygon_star.geometry import gauge_torch

process_module = importlib.import_module("gauge_trajectory_diffusion.diffusion.process")
sample_module = importlib.import_module("gauge_trajectory_diffusion.diffusion.sample")
from gauge_trajectory_diffusion.diffusion.process import LossConfig, _gt_second_difference_loss
from gauge_trajectory_diffusion.diffusion.sample import RewrapError, SampleResult, SamplingError
from gauge_trajectory_diffusion.geometry.pointwise_gauge import forward, inverse


def _arc(num_points: int = 32, radius: float = 4.0) -> torch.Tensor:
    angle = torch.linspace(0.0, 0.9 * torch.pi, num_points)
    return torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], dim=-1)[None]


def _straighten(gt: torch.Tensor) -> torch.Tensor:
    steps = torch.linspace(0.0, 1.0, gt.shape[1]).reshape(1, -1, 1)
    return gt[:, :1] + (gt[:, -1:] - gt[:, :1]) * steps


def _full_mask(num_points: int, batch: int = 1) -> torch.Tensor:
    return torch.ones(batch, num_points, dtype=torch.bool)


def test_second_difference_loss_is_zero_when_the_prediction_matches_the_gt():
    gt = _arc()
    mask = _full_mask(gt.shape[1])
    assert float(_gt_second_difference_loss(gt.clone(), gt, mask, beta=1.0)) == pytest.approx(0.0)


def test_gt_curvature_is_free_and_only_the_mismatch_is_charged():
    gt = _arc()
    mask = _full_mask(gt.shape[1])
    curvature = (gt[:, 2:] - 2.0 * gt[:, 1:-1] + gt[:, :-2]).abs().max()
    assert float(curvature) > 0.01
    matched = _gt_second_difference_loss(gt.clone(), gt, mask, beta=1.0)
    straightened = _gt_second_difference_loss(_straighten(gt), gt, mask, beta=1.0)
    assert float(matched) == pytest.approx(0.0)
    assert float(straightened) > 1e-5


def test_zigzag_prediction_costs_more_than_leaving_the_bend_alone():
    gt = _arc()
    mask = _full_mask(gt.shape[1])
    zigzag = gt.clone()
    zigzag[:, 1:-1:2, 0] += 0.2
    assert float(_gt_second_difference_loss(zigzag, gt, mask)) > 0.01


def test_endpoints_are_pinned_to_the_gt_before_differencing():
    gt = _arc()
    mask = _full_mask(gt.shape[1])
    wrong_endpoints = gt.clone()
    wrong_endpoints[:, 0] += 3.0
    wrong_endpoints[:, -1] -= 3.0
    assert torch.allclose(
        _gt_second_difference_loss(gt.clone(), gt, mask),
        _gt_second_difference_loss(wrong_endpoints, gt, mask),
        atol=1e-7,
    )
    interior = gt.clone()
    interior[:, gt.shape[1] // 2, 1] += 0.3
    assert float(_gt_second_difference_loss(interior, gt, mask)) > 0.0


def test_padding_mask_removes_padded_triples():
    gt = _arc(num_points=40)
    mask = _full_mask(gt.shape[1])
    mask[:, 32:] = False
    padded_noise = gt.clone()
    padded_noise[:, 32:] += 5.0
    assert torch.allclose(
        _gt_second_difference_loss(padded_noise, gt, mask),
        _gt_second_difference_loss(gt.clone(), gt, mask),
        atol=1e-7,
    )
    empty = torch.zeros_like(mask)
    assert float(_gt_second_difference_loss(padded_noise, gt, empty)) == pytest.approx(0.0)


def test_gradient_through_the_smoothness_term_is_finite_and_nonzero():
    gt = _arc()
    mask = _full_mask(gt.shape[1])
    x = (gt + 0.05 * torch.randn_like(gt)).requires_grad_(True)
    loss = _gt_second_difference_loss(x, gt, mask, beta=1.0)
    assert torch.isfinite(loss)
    loss.backward()
    grad = x.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert float(grad.abs().sum()) > 0.0


def test_second_difference_loss_accepts_the_256_point_budget():
    points = 256
    steps = torch.linspace(0.0, 1.0, points).reshape(1, points, 1)
    gt = torch.cat([steps, torch.sin(4.0 * torch.pi * steps)], dim=-1).repeat(2, 1, 1)
    x = gt + 0.02 * torch.randn_like(gt)
    mask = torch.ones(2, points, dtype=torch.bool)
    loss = _gt_second_difference_loss(x, gt, mask, beta=1.0)
    assert torch.isfinite(loss) and float(loss) > 0.0


def test_real_space_terms_share_one_prediction_decoded_at_lambda_t(process, tiny_model, batch):
    calls: list[float] = []
    original = process_module.forward

    def counting_forward(z, polys, lam):
        calls.append(float(torch.as_tensor(lam, dtype=z.dtype).reshape(-1)[0]))
        return original(z, polys, lam)

    process_module.forward = counting_forward
    try:
        out = process.training_losses(tiny_model, batch)
    finally:
        process_module.forward = original
    # One call decodes the network input x_t, one decodes the physical prediction that
    # all three real-space terms share. Both must sit in the same frame.
    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert out["target_mode"] == "time_varying"
    weighted = sum(out[key] for key in out if key.endswith("_weighted"))
    assert torch.allclose(weighted, out["loss"])
    for key in ("loss_epsilon", "loss_gt", "loss_map", "loss_smooth",
                "loss_epsilon_weighted", "loss_gt_weighted", "loss_map_weighted",
                "loss_smooth_weighted"):
        assert torch.isfinite(out[key]), key
    assert out["required_clearance"] == pytest.approx(0.35)


def test_training_losses_hold_the_static_target_when_configured(process, tiny_model, batch):
    static = dataclasses.replace(process, losses=LossConfig(target_mode="static"))
    out = static.training_losses(tiny_model, batch)
    assert out["target_mode"] == "static"
    assert "lambda_t" in out


def test_adjacent_frames_round_trip_to_the_same_physical_curve(process, batch):
    polys = batch.polys()
    gt = batch.trajectory_gt
    seq = torch.linspace(0, process.num_timesteps - 1, 4).round().long().flip(0)
    for index in range(len(seq) - 1):
        t = seq[index].expand(batch.batch)
        t_next = seq[index + 1].expand(batch.batch)
        lam, _ = process.lambda_and_progress(t)
        lam_next, _ = process.lambda_and_progress(t_next)
        z = inverse(gt, polys, lam=lam)
        x = forward(z, polys, lam)
        assert torch.allclose(x, gt, atol=1e-4)
        z_next = inverse(x, polys, lam=lam_next.to(torch.float32))
        x_next = forward(z_next, polys, lam_next)
        assert torch.allclose(x_next, x, atol=1e-4)


def test_terminal_lambda_one_decode_is_a_frame_change_only(process, batch):
    polys = batch.polys()
    gt = batch.trajectory_gt
    lam, _ = process.lambda_and_progress(torch.full((batch.batch,), 40))
    x_at_t = forward(inverse(gt, polys, lam=lam), polys, lam)
    final = sample_module._terminal_decode(
        x_at_t, polys, torch.tensor([40]), torch.tensor([0]), lam
    )
    assert torch.allclose(final, x_at_t, atol=1e-5)


def test_a_failed_rewrap_raises_instead_of_projecting(monkeypatch, process, tiny_model, batch):
    def rejecting_inverse(*args, **kwargs):
        raise gauge_torch.InverseMapDomainError("outside the expanded inverse-map domain")

    monkeypatch.setattr(sample_module, "inverse", rejecting_inverse)
    polys = batch.polys()
    with pytest.raises(RewrapError) as info:
        sample_module.sample(tiny_model, process, batch, polys, steps=3)
    message = str(info.value)
    assert "failing samples" in message
    assert "minimum inverse denominator" in message


def test_no_projection_or_silent_recovery_survives_in_the_sampler():
    assert not hasattr(sample_module, "REWRAP_SAFETY")
    assert not hasattr(sample_module, "REWRAP_MIN_SCALE")
    assert "rewrap_failures" not in SampleResult.__dataclass_fields__
    assert "rewrap_recoveries" not in SampleResult.__dataclass_fields__


def test_sample_dispatches_on_the_process_mode(monkeypatch, process, tiny_model, batch):
    seen: list[str] = []

    def fake_time_varying(*args, **kwargs):
        seen.append("time_varying")
        return object()

    def fake_static(*args, **kwargs):
        seen.append("static")
        return object()

    monkeypatch.setattr(sample_module, "sample_time_varying", fake_time_varying)
    monkeypatch.setattr(sample_module, "sample_static", fake_static)
    polys = batch.polys()
    sample_module.sample(tiny_model, process, batch, polys, steps=3)
    sample_module.sample_guided(tiny_model, process, batch, steps=3)
    static_process = dataclasses.replace(process, losses=LossConfig(target_mode="static"))
    sample_module.sample(tiny_model, static_process, batch, polys, steps=3)
    assert seen == ["time_varying", "time_varying", "static"]


def test_the_time_varying_chain_refuses_stochastic_eta(process, tiny_model, batch):
    with pytest.raises(SamplingError):
        sample_module.sample(tiny_model, process, batch, batch.polys(), steps=3, eta=0.5)
