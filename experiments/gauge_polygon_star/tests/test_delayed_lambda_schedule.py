"""Time-varying multiplier (plan v3 6.4 / 10.4): lam(0)=lam_m, lam(1)=1, monotone, flat ends."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.delayed.lambda_schedule import (
    lambda_derivative_of_tau,
    lambda_multiplier,
    lambda_of_tau,
    log_lambda_of_tau,
    self_check,
    smoothstep,
    smoothstep_derivative,
)


def test_the_multiplier_is_the_plan_constant():
    assert lambda_multiplier(0.05) == pytest.approx(21.0)
    assert lambda_multiplier(0.1) == pytest.approx(11.0)
    with pytest.raises(ValueError):
        lambda_multiplier(0.0)
    with pytest.raises(ValueError):
        lambda_multiplier(1.0)


def test_smoothstep_endpoints_and_flat_derivatives():
    assert smoothstep(0.0) == pytest.approx(0.0)
    assert smoothstep(1.0) == pytest.approx(1.0)
    assert smoothstep_derivative(0.0) == pytest.approx(0.0)
    assert smoothstep_derivative(1.0) == pytest.approx(0.0)
    assert smoothstep_derivative(0.5) == pytest.approx(1.5)


@pytest.mark.parametrize("lam_m", [2.0, 21.0, 63.5])
def test_endpoints_and_monotonicity(lam_m):
    tau = np.linspace(0.0, 1.0, 257)
    lam = lambda_of_tau(tau, lam_m)
    assert lam[0] == pytest.approx(lam_m, rel=1e-12)
    assert lam[-1] == pytest.approx(1.0, rel=1e-12)
    assert np.all(np.diff(lam) <= 1e-12)
    assert np.all(np.isfinite(lam))
    assert np.all(lam >= 1.0 - 1e-12)


def test_log_multiplier_matches_the_logarithm_of_the_multiplier():
    tau = np.linspace(0.0, 1.0, 33)
    ll = log_lambda_of_tau(tau, np.log(21.0))
    assert np.allclose(np.exp(ll), lambda_of_tau(tau, 21.0), rtol=1e-12)


def test_the_derivative_matches_a_finite_difference():
    tau = np.linspace(0.05, 0.95, 19)
    lam_m = 21.0
    analytic = lambda_derivative_of_tau(tau, lam_m)
    h = 1e-6
    numeric = (lambda_of_tau(tau + h, lam_m) - lambda_of_tau(tau - h, lam_m)) / (2 * h)
    assert np.allclose(analytic, numeric, rtol=1e-5, atol=1e-8)
    assert np.all(analytic <= 1e-9)


def test_self_check_reports_the_contract():
    report = self_check(lam_m=21.0)
    assert report["start_error"] <= 1e-12
    assert report["end_error"] <= 1e-12
    assert report["monotone_violations"] == 0
    assert report["non_finite"] == 0
    assert report["endpoint_derivative"] <= 1e-9
