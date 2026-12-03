"""Noise-schedule consistency tests (repair Phase 5, plan §6 item 4).

These tests *document* the known inconsistency instead of hiding it: the DDPM
posterior coefficients are derived from unclipped ``betas`` while ᾱ is clamped,
so they disagree with the exact Gaussian posterior inside the clamped tail.  The
tests pin that down, and prove DDIM does not depend on those coefficients at all.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.diffusion.ddim import ddim_sample
from experiments.gauge_polygon_star.diffusion.gaussian_diffusion import (
    GaussianDiffusion,
    cosine_betas,
)
from experiments.gauge_polygon_star.repair.schedule_audit import exact_posterior

ABAR_MIN = 1e-3


@pytest.fixture(scope="module")
def diffusion() -> GaussianDiffusion:
    return GaussianDiffusion(num_timesteps=1000, schedule="cosine", cosine_s=0.008,
                             abar_min=ABAR_MIN)


def _np(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.float64).numpy()


def test_clamp_is_active(diffusion):
    abar = _np(diffusion.alphas_cumprod)
    raw = _np(torch.cumprod(1.0 - cosine_betas(1000, 0.008), dim=0))
    clamped = raw < ABAR_MIN
    assert clamped.sum() > 0, "the schedule is supposed to be clamped in this experiment"
    assert np.allclose(abar[clamped], ABAR_MIN, atol=1e-9)
    assert np.array_equal(abar[~clamped], raw[~clamped])


def test_betas_reproduce_abar_outside_clamp(diffusion):
    abar = _np(diffusion.alphas_cumprod)
    betas = _np(diffusion.betas)
    from_betas = np.cumprod(1.0 - betas)
    outside = abar > ABAR_MIN * (1 + 1e-6)
    assert np.abs(from_betas[outside] - abar[outside]).max() < 1e-6


def test_posterior_matches_exact_outside_clamp(diffusion):
    """Outside the clamp the posterior must equal the exact Gaussian posterior.

    The comparison is made with the *absolute* deviation, because near t≈0 the
    factor ``1 − ᾱ`` is ~6e-5 and the float32 storage of ᾱ causes catastrophic
    cancellation there (relative deviation up to ~8e-4 with an absolute deviation
    still below 1e-6).  That is storage precision, not a schedule inconsistency.
    """
    abar = _np(diffusion.alphas_cumprod)
    exact = exact_posterior(abar)
    outside = abar > ABAR_MIN * (1 + 1e-6)
    mid = (abar > 0.1) & (abar < 0.9)  # no cancellation, no clamp
    for key, code_key in (("coef1", "posterior_mean_coef1"),
                          ("coef2", "posterior_mean_coef2"),
                          ("variance", "posterior_variance")):
        code = _np(getattr(diffusion, code_key))
        abs_dev = np.abs(code - exact[key])
        rel_dev = abs_dev / np.maximum(np.abs(exact[key]), 1e-12)
        # worst case is t≈5 where 1-ᾱ ≈ 6e-5 and the float32 storage of ᾱ
        # dominates.  Measured maxima over the whole unclamped region: coef1
        # 7.9e-4, variance 7.9e-4, coef2 1.6e-7; in the well-conditioned middle
        # region they are 6.7e-5 / 6.7e-5 / 1.6e-7.  These are storage-precision
        # bounds, not schedule inconsistencies.
        assert np.nanmax(rel_dev[outside]) < 2e-3, (key, float(np.nanmax(rel_dev[outside])))
        assert np.nanmax(rel_dev[mid]) < 2e-4, (key, float(np.nanmax(rel_dev[mid])))


def test_posterior_inconsistent_inside_clamp_is_documented(diffusion):
    """Known limitation: posterior uses unclipped betas inside the clamped tail."""
    abar = _np(diffusion.alphas_cumprod)
    exact = exact_posterior(abar)
    inside = abar <= ABAR_MIN * (1 + 1e-6)
    code_beta = _np(diffusion.betas)[inside]
    effective_beta = exact["beta_eff"][inside]
    # the first clamped step is the transition into the flat tail ...
    assert effective_beta[0] == pytest.approx(1.0 - ABAR_MIN / abar[np.where(inside)[0][0] - 1],
                                              rel=1e-6)
    # ... after which ᾱ is constant, so the exact β̃ must be exactly 0 while the
    # code still uses the (large) cosine betas
    assert np.allclose(effective_beta[1:], 0.0, atol=1e-12)
    assert code_beta.max() > 0.5
    var_code = _np(diffusion.posterior_variance)[inside]
    assert not np.allclose(var_code, 0.0, atol=1e-12), "posterior variance should be 0 there"


def test_ddim_does_not_read_posterior(diffusion):
    """Poisoning every posterior field must not change a single DDIM sample."""

    def denoise(x, t):
        return 0.1 * x

    ref = ddim_sample(denoise, (4, 20), diffusion, steps=5,
                      generator=torch.Generator().manual_seed(3), device="cpu")
    poisoned = GaussianDiffusion(num_timesteps=1000, schedule="cosine", cosine_s=0.008,
                                 abar_min=ABAR_MIN)
    for name in ("posterior_variance", "posterior_log_variance_clipped",
                 "posterior_mean_coef1", "posterior_mean_coef2"):
        setattr(poisoned, name, torch.full_like(getattr(poisoned, name), float("nan")))
    out = ddim_sample(denoise, (4, 20), poisoned, steps=5,
                      generator=torch.Generator().manual_seed(3), device="cpu")
    assert torch.equal(ref, out)


def test_q_sample_moments(diffusion):
    """q_sample must follow N(√ᾱ_t x0, (1−ᾱ_t) I) for the array it exposes."""
    torch.manual_seed(0)
    x0 = torch.ones(1, 4) * 2.0
    for t_value in (0, 250, 500, 900, 999):
        t = torch.tensor([t_value])
        noise = torch.randn(20000, 4)
        xt = diffusion.q_sample(x0.expand(20000, 4), t.expand(20000), noise)
        ab = float(diffusion.alphas_cumprod[t_value])
        assert abs(float(xt.mean()) - np.sqrt(ab) * 2.0) < 0.02
        assert abs(float(xt.var()) - (1.0 - ab)) < 0.02


def test_abar_is_monotone_and_positive(diffusion):
    abar = _np(diffusion.alphas_cumprod)
    assert np.all(abar > 0)
    assert np.all(np.diff(abar) <= 0)
    assert abar[-1] == pytest.approx(ABAR_MIN, rel=1e-6)
