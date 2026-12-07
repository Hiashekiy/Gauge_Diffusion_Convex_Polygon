"""Round-5 regression tests: the time-varying objective, its losses and its sampler.

Every case pins one clause of the review plan: the smoothness term must match the GT
second difference instead of penalising curvature, the label is the next sampling
frame's clean state, and the sampler consumes that prediction without any inverse-map
step, projection, clipping or silent recovery.
"""

from __future__ import annotations

import dataclasses
import importlib

import pytest
import torch

process_module = importlib.import_module("gauge_trajectory_diffusion.diffusion.process")
sample_module = importlib.import_module("gauge_trajectory_diffusion.diffusion.sample")
from gauge_trajectory_diffusion.diffusion.process import LossConfig, _gt_second_difference_loss
from gauge_trajectory_diffusion.diffusion.sample import SampleResult, SamplingError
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


def test_real_space_terms_decode_the_prediction_in_the_labels_frame(
    monkeypatch, process, tiny_model, batch
):
    calls: list[float] = []
    original = process_module.forward

    def counting_forward(z, polys, lam):
        calls.append(float(torch.as_tensor(lam, dtype=z.dtype).reshape(-1)[0]))
        return original(z, polys, lam)

    monkeypatch.setattr(
        process, "draw_step_pair",
        lambda like, **_: (torch.full((like.shape[0],), 300), torch.full((like.shape[0],), 280)),
    )
    monkeypatch.setattr(process_module, "forward", counting_forward)
    out = process.training_losses(tiny_model, batch)
    lam_t = float(process.lambda_and_progress(torch.tensor([300]))[0][0])
    lam_next = float(process.lambda_and_progress(torch.tensor([280]))[0][0])
    # One call builds the network input x_t, one decodes the prediction the three
    # real-space terms share. The second sits in the label's frame, which is the next
    # sampling time and therefore a tighter gauge.
    assert len(calls) == 2
    assert calls[0] == pytest.approx(lam_t, rel=1e-6)
    assert calls[1] == pytest.approx(lam_next, rel=1e-6)
    assert calls[1] < calls[0]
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


def test_terminal_decode_is_the_lambda_one_forward_map(process, batch):
    polys = batch.polys()
    q0 = process.standardise(inverse(batch.trajectory_gt, polys, lam=1.0))
    final = process.decode(q0, polys)
    assert torch.allclose(final, batch.trajectory_gt, atol=1e-4)


def test_sampling_never_calls_the_inverse_map(monkeypatch, process, tiny_model, batch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("the sampler must not call the inverse map")

    monkeypatch.setattr(process_module, "inverse", forbidden)
    result = sample_module.sample(tiny_model, process, batch, batch.polys(), steps=3)
    assert torch.isfinite(result.trajectory).all()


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

def _label_model(process, batch):
    """A network that returns the exact next-frame label."""

    def call(u_t, x_t, t, progress, occupancy, sdf, start_goal, geom, mask,
             *, t_next=None, progress_next=None):
        if t_next is None:
            raise AssertionError("training must say which frame it is labelling")
        lam_next = process.lambda_and_progress(t_next)[0].to(u_t.dtype).reshape(-1)
        return process.standardise(inverse(batch.trajectory_gt, batch.polys(), lam=lam_next))

    return call


def test_an_exact_next_frame_prediction_drives_every_term_to_zero(monkeypatch, process, batch):
    monkeypatch.setattr(
        process, "draw_step_pair",
        lambda like, **_: (torch.full((like.shape[0],), 400), torch.full((like.shape[0],), 320)),
    )
    out = process.training_losses(_label_model(process, batch), batch)
    assert float(out["loss_epsilon"]) < 1e-5
    assert float(out["loss_gt"]) < 1e-4
    assert float(out["loss_smooth"]) < 1e-4
    assert float(out["loss_map"]) >= 0.0


def test_the_sampler_reads_the_network_output_as_the_next_frames_state(process, batch):
    target = process.standardise(inverse(batch.trajectory_gt, batch.polys(), lam=1.0))

    def constant(u_t, x_t, t, progress, occupancy, sdf, start_goal, geom, mask,
                 *, t_next=None, progress_next=None):
        return torch.ones_like(u_t) * target

    result = sample_module.sample(
        constant, process, batch, batch.polys(), steps=3, restore_endpoints=False,
    )
    assert torch.allclose(result.q0, target.expand_as(result.q0), atol=1e-5)
    assert torch.allclose(result.trajectory, batch.trajectory_gt, atol=1e-4)


def test_the_sampler_conditions_on_the_next_sampling_time(process, batch):
    seen: list[tuple[int, int]] = []

    def record(u_t, x_t, t, progress, occupancy, sdf, start_goal, geom, mask,
               *, t_next=None, progress_next=None):
        seen.append((int(t[0]), int(t_next[0])))
        return torch.zeros_like(u_t)

    sample_module.sample(record, process, batch, batch.polys(), steps=4)
    schedule = process_module.ddim_schedule(process.num_timesteps, 4)
    assert seen == list(zip(schedule[:-1].tolist(), schedule[1:].tolist()))


def test_the_condition_embedding_rejects_half_a_pair():
    embedding = importlib.import_module(
        "gauge_trajectory_diffusion.models.trajectory_dit"
    ).ConditionEmbedding(16, 8)
    t = torch.tensor([5, 6])
    progress = torch.tensor([0.1, 0.2])
    with pytest.raises(ValueError):
        embedding(t, progress, t_next=t)
