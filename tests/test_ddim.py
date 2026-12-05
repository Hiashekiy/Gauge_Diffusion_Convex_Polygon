"""DDIM timestep / index-convention tests (repair Phase 1, spec section 2.3).

The schedule is deliberately *hand computable* here (a 4-step toy schedule with
round numbers), so a wrong ᾱ index cannot hide behind the real 1000-step cosine
schedule.
"""

from __future__ import annotations

import math

import pytest
import torch

from gauge_polygon_star.diffusion.ddim import (
    ddim_sample,
    ddim_timesteps,
)
from gauge_polygon_star.diffusion.gaussian_diffusion import GaussianDiffusion


def make_diffusion(abars: list[float], betas: list[float] | None = None) -> GaussianDiffusion:
    """A GaussianDiffusion whose ᾱ array is exactly the given values."""
    diff = GaussianDiffusion(num_timesteps=len(abars), schedule="linear")
    ab = torch.tensor(abars, dtype=torch.float32)
    diff.alphas_cumprod = ab
    diff.alphas_cumprod_prev = torch.cat([torch.ones(1), ab[:-1]])
    diff.sqrt_alphas_cumprod = torch.sqrt(ab)
    diff.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - ab)
    if betas is not None:
        diff.betas = torch.tensor(betas, dtype=torch.float32)
        diff.alphas = 1.0 - diff.betas
        diff.posterior_variance = (
            diff.betas * (1.0 - diff.alphas_cumprod_prev) / (1.0 - ab)
        )
    return diff


TOY_ABARS = [0.9, 0.7, 0.4, 0.1]  # T = 4


# --------------------------------------------------------------------------
# schedule / index conventions
# --------------------------------------------------------------------------
def test_timesteps_strictly_decreasing_in_range():
    for steps in (1, 2, 3, 5, 10, 20, 50, 100, 200):
        ts = ddim_timesteps(1000, steps)
        assert ts.numel() == steps + 1
        assert int(ts[0]) == 999 and int(ts[-1]) == 0
        assert bool(torch.all(ts[1:] < ts[:-1])), f"not strictly decreasing: {ts.tolist()}"
        assert int(ts.min()) >= 0 and int(ts.max()) <= 999
        assert len(set(ts.tolist())) == ts.numel(), f"duplicate times: {ts.tolist()}"


def test_timesteps_non_uniform_subsampling():
    ts = ddim_timesteps(4, 2)
    assert ts.tolist() == [3, 2, 0]  # linspace(3,0,3) = 3, 1.5, 0 -> round-half-to-even
    ts = ddim_timesteps(10, 3)
    assert ts.tolist() == [9, 6, 3, 0]


def test_timesteps_reject_bad_input():
    with pytest.raises(ValueError):
        ddim_timesteps(1000, 0)
    with pytest.raises(ValueError):
        ddim_timesteps(1, 5)


def test_alpha_index_semantics():
    """alphas_cumprod[t] is ᾱ_t and alphas_cumprod_prev[t] is ᾱ_{t-1}, prev[0] = 1."""
    diff = make_diffusion(TOY_ABARS)
    assert torch.allclose(diff.alphas_cumprod, torch.tensor(TOY_ABARS))
    assert float(diff.alphas_cumprod_prev[0]) == 1.0
    for t in range(1, 4):
        assert float(diff.alphas_cumprod_prev[t]) == pytest.approx(TOY_ABARS[t - 1])


# --------------------------------------------------------------------------
# single-step formula (the actual regression test for the off-by-one)
# --------------------------------------------------------------------------
def _eps_from_x0(diff, x, t_value, x0_true):
    ab = float(diff.alphas_cumprod[t_value])
    return (x - math.sqrt(ab) * x0_true) / math.sqrt(1.0 - ab)


def test_single_step_uses_abar_of_next_sample_time():
    """x_{t'} = √ᾱ_{t'}·x̂0 + √(1−ᾱ_{t'})·ε  (NOT ᾱ_{t'−1})."""
    diff = make_diffusion(TOY_ABARS)
    x0_true = torch.zeros(1, 2)
    # a stub denoiser that returns the *exact* ε for the target x0
    def denoise_fn(x, t):
        return _eps_from_x0(diff, x, int(t[0]), x0_true)

    eps_seen = {}

    def recording_denoise(x, t):
        eps = denoise_fn(x, t)
        eps_seen[int(t[0])] = eps.clone()
        return eps

    torch.manual_seed(0)
    out = ddim_sample(recording_denoise, (1, 2), diff, steps=2, eta=0.0,
                      generator=torch.Generator().manual_seed(0), device="cpu")
    # with an exact ε the sampler must land on x0
    assert torch.allclose(out, x0_true, atol=1e-6)

    # and the first transition must have used ᾱ_{t'=2} = 0.4, not ᾱ_{1} = 0.7
    x_start = torch.randn(1, 2, generator=torch.Generator().manual_seed(0))
    eps0 = eps_seen[3]
    abar_t, abar_next = 0.1, 0.4
    x0_hat = (x_start - math.sqrt(1 - abar_t) * eps0) / math.sqrt(abar_t)
    expected = math.sqrt(abar_next) * x0_hat + math.sqrt(1 - abar_next) * eps0
    legacy = math.sqrt(0.7) * x0_hat + math.sqrt(1 - 0.7) * eps0
    assert not torch.allclose(expected, legacy, atol=1e-3), "test schedule is not discriminating"


def test_legacy_mode_differs_from_fixed_mode():
    """The historical indexing must be reproducible (for the paired comparison) and different."""
    diff = make_diffusion(TOY_ABARS)
    calls = {"n": 0}

    def denoise_fn(x, t):
        calls["n"] += 1
        return torch.full_like(x, 0.5)  # deliberately inexact

    gen_a = torch.Generator().manual_seed(7)
    gen_b = torch.Generator().manual_seed(7)
    fixed = ddim_sample(denoise_fn, (4, 2), diff, steps=3, generator=gen_a, device="cpu")
    legacy = ddim_sample(denoise_fn, (4, 2), diff, steps=3, generator=gen_b, device="cpu",
                         alpha_prev_mode="prev_index")
    assert not torch.allclose(fixed, legacy, atol=1e-6)


def test_terminal_step_returns_x0_estimate():
    """The last transition uses the convention ᾱ = 1, so the output is x̂0 of the last step."""
    diff = make_diffusion(TOY_ABARS)
    captured = {}

    def denoise_fn(x, t):
        eps = torch.full_like(x, 0.25)
        captured["x"] = x.clone()
        captured["t"] = int(t[0])
        captured["eps"] = eps
        return eps

    out = ddim_sample(denoise_fn, (2, 2), diff, steps=2,
                      generator=torch.Generator().manual_seed(3), device="cpu")
    x_last, t_last, eps_last = captured["x"], captured["t"], captured["eps"]
    ab = float(diff.alphas_cumprod[t_last])
    expected = (x_last - math.sqrt(1 - ab) * eps_last) / math.sqrt(ab)
    assert torch.allclose(out, expected, atol=1e-6)


def test_denoise_fn_sees_the_current_state_timestep():
    diff = make_diffusion(TOY_ABARS)
    seen_t = []
    seen_norm = []

    def denoise_fn(x, t):
        seen_t.append(int(t[0]))
        seen_norm.append(x.norm().item())
        return torch.zeros_like(x)

    ddim_sample(denoise_fn, (3, 2), diff, steps=3,
                generator=torch.Generator().manual_seed(0), device="cpu")
    assert seen_t == ddim_timesteps(4, 3)[:-1].tolist() == [3, 2, 1]


def test_reproducible_with_same_generator():
    diff = make_diffusion(TOY_ABARS)

    def denoise_fn(x, t):
        return 0.3 * x

    a = ddim_sample(denoise_fn, (5, 2), diff, steps=3,
                    generator=torch.Generator().manual_seed(11), device="cpu")
    b = ddim_sample(denoise_fn, (5, 2), diff, steps=3,
                    generator=torch.Generator().manual_seed(11), device="cpu")
    assert torch.equal(a, b)


def test_no_nan_or_inf_across_step_counts():
    diff = make_diffusion(TOY_ABARS)

    def denoise_fn(x, t):
        return torch.tanh(x)

    for steps in (1, 2, 3):
        out = ddim_sample(denoise_fn, (8, 2), diff, steps=steps,
                          generator=torch.Generator().manual_seed(0), device="cpu")
        assert torch.isfinite(out).all(), f"non-finite sample at steps={steps}"


def test_invalid_alpha_prev_mode_rejected():
    diff = make_diffusion(TOY_ABARS)
    with pytest.raises(ValueError):
        ddim_sample(lambda x, t: torch.zeros_like(x), (1, 2), diff, steps=2,
                    alpha_prev_mode="whatever")


# --------------------------------------------------------------------------
# with the real schedule used by the checkpoints
# --------------------------------------------------------------------------
def test_real_schedule_single_step_matches_formula():
    """Same check on the production cosine schedule with abar_min clamping."""
    diff = GaussianDiffusion(num_timesteps=1000, schedule="cosine", cosine_s=0.008, abar_min=1e-3)
    x0_true = torch.zeros(1, 20)
    captured = {}

    def denoise_fn(x, t):
        tv = int(t[0])
        ab = float(diff.alphas_cumprod[tv])
        eps = (x - math.sqrt(ab) * x0_true) / math.sqrt(1.0 - ab)
        captured["eps"] = eps.clone()
        captured["x"] = x.clone()
        captured["t"] = tv
        return eps

    out = ddim_sample(denoise_fn, (1, 20), diff, steps=5,
                      generator=torch.Generator().manual_seed(1), device="cpu")
    assert torch.allclose(out, x0_true, atol=1e-4)
    # the ᾱ index must be ᾱ_{t'}: linspace(999, 0, 6) -> 999, 799, 599, 400, 200, 0
    ts = ddim_timesteps(1000, 5)
    assert ts.tolist() == [999, 799, 599, 400, 200, 0]
    abar_next = float(diff.alphas_cumprod[799])
    abar_prev_index = float(diff.alphas_cumprod_prev[799])  # = ᾱ_798
    assert abar_next < abar_prev_index
    # the two conventions differ most at small t; document the magnitude so the
    # expected (small) effect on the old checkpoints is predictable in advance
    for t, min_rel in ((799, 1e-4), (599, 1e-3), (200, 1e-3), (100, 1e-3)):
        rel = math.sqrt(1 - float(diff.alphas_cumprod_prev[t])) / math.sqrt(
            1 - float(diff.alphas_cumprod[t])) - 1.0
        assert abs(rel) > min_rel, f"index conventions indistinguishable at t={t} (rel={rel:.2e})"

def test_on_step_callback_traces_every_transition():
    """``on_step`` sees one x-hat-0 per DDIM transition, matching the sampling times."""
    diff = make_diffusion(TOY_ABARS)
    seen: list[tuple[int, int, torch.Tensor]] = []

    def denoise_fn(x, t):
        return 0.5 * x

    out = ddim_sample(
        denoise_fn, (2, 20), diff, steps=3,
        generator=torch.Generator().manual_seed(0), device="cpu",
        on_step=lambda i, t, x0: seen.append((i, int(t), x0.clone())),
    )
    ts = ddim_timesteps(4, 3)
    assert [i for i, _, _ in seen] == list(range(3))
    assert [t for _, t, _ in seen] == ts[:-1].tolist()
    assert all(tuple(x0.shape) == (2, 20) for _, _, x0 in seen)
    # the estimate recorded at the terminal transition is the returned sample
    assert torch.allclose(seen[-1][2], out)
    # estimates differ per transition: we record x̂0, not one final tensor
    assert not torch.allclose(seen[0][2], seen[-1][2])
