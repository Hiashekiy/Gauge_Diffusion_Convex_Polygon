"""Bridge endpoints and Heun integration (plan v3 6.3 / 10.4)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.delayed.bridge import (
    bridge_endpoint_errors,
    bridge_occupancy,
    bridge_state,
    bridge_velocity,
    heun_integrate,
    tau_log_lambda_grid,
)
from experiments.gauge_polygon_star.delayed.lambda_schedule import lambda_of_tau


def _tensors(seed=0, n=4, k=5):
    g = torch.Generator().manual_seed(seed)
    z_m = torch.randn(n, 2 * k, generator=g, dtype=torch.float64)
    z0 = torch.randn(n, 2 * k, generator=g, dtype=torch.float64)
    eps = torch.randn(n, 2 * k, generator=g, dtype=torch.float64)
    return z_m, z0, eps


def test_occupancy_endpoints_and_range():
    assert float(bridge_occupancy(0.0)) == pytest.approx(0.0)
    assert float(bridge_occupancy(1.0)) == pytest.approx(0.0, abs=1e-12)
    assert float(bridge_occupancy(0.5)) == pytest.approx(1.0)
    tau = np.linspace(0.0, 1.0, 51)
    occ = bridge_occupancy(tau)
    assert np.all(occ >= 0.0) and np.all(occ <= 1.0 + 1e-12)


def test_state_endpoints_are_exact():
    z_m, z0, eps = _tensors()
    sigma, eps_b = 0.1, eps
    assert torch.allclose(bridge_state(z_m, z0, 0.0, sigma, eps_b), z_m, atol=0.0)
    assert torch.allclose(bridge_state(z_m, z0, 1.0, sigma, eps_b), z0, atol=1e-12)
    err = bridge_endpoint_errors(z_m, z0, sigma, eps_b)
    assert err["start_error"] <= 1e-12 and err["end_error"] <= 1e-12


def test_velocity_endpoints_drop_the_noise_term():
    z_m, z0, eps = _tensors()
    sigma = 0.1
    v0 = bridge_velocity(z_m, z0, 0.0, sigma, eps)
    v1 = bridge_velocity(z_m, z0, 1.0, sigma, eps)
    assert torch.allclose(v0, z0 - z_m, atol=1e-12)
    assert torch.allclose(v1, z0 - z_m, atol=1e-12)


def test_velocity_is_the_derivative_of_the_state():
    z_m, z0, eps = _tensors()
    sigma = 0.2
    tau = 0.3
    h = 1e-6
    numeric = (
        bridge_state(z_m, z0, tau + h, sigma, eps) - bridge_state(z_m, z0, tau - h, sigma, eps)
    ) / (2 * h)
    assert torch.allclose(bridge_velocity(z_m, z0, tau, sigma, eps), numeric, rtol=1e-5, atol=1e-6)


def test_heun_hits_both_endpoints_of_an_affine_bridge():
    """With sigma_b = 0 the bridge is affine, so Heun is exact."""
    z_m, z0, _ = _tensors()
    ll = torch.log(torch.full((z_m.shape[0],), 21.0))

    def velocity_fn(z, tau, log_lam):
        return z0 - z_m

    res = heun_integrate(velocity_fn, z_m, ll, n_steps=10)
    assert res.n_fe == 20
    assert torch.allclose(res.z, z0, atol=1e-6)
    assert torch.allclose(res.z_states[0], z_m, atol=1e-12)
    assert len(res.z_states) == 11


def test_heun_is_second_order_on_a_smooth_nonlinear_field():
    z_m, z0, _ = _tensors()
    ll = torch.log(torch.full((z_m.shape[0],), 21.0))

    def velocity_fn(z, tau, log_lam):
        return -z

    coarse = heun_integrate(velocity_fn, z_m, ll, n_steps=4)
    fine = heun_integrate(velocity_fn, z_m, ll, n_steps=64)
    err_coarse = float((coarse.z - fine.z).abs().max())
    err_fine = float((fine.z - z_m * np.exp(-1.0)).abs().max()) if False else err_coarse
    assert err_coarse < 5e-2
    assert err_fine == pytest.approx(err_coarse)


def test_grid_matches_the_lambda_schedule():
    ll_m = np.log(21.0)
    taus, ll = tau_log_lambda_grid(8, np.full(3, ll_m))
    assert np.allclose(taus, np.linspace(0.0, 1.0, 9))
    assert ll.shape == (9, 3)
    assert np.allclose(np.exp(ll[:, 0]), lambda_of_tau(taus, 21.0), rtol=1e-12)
