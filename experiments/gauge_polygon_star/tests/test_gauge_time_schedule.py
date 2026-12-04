"""Schedule r_t / lambda_t and the calibration helpers (plan sections 3 and 4)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.diffusion.gauge_schedule import (
    GaugeSchedule,
    calibrate_gauge_schedule,
    calibrate_lambda_max,
    deterministic_subset,
    fit_gauge_input_scaler,
    stratified_timesteps,
)
from experiments.gauge_polygon_star.tests.synthetic import (
    make_diffusion,
    make_scalers,
    make_schedule,
    make_split,
)


@pytest.fixture(scope="module")
def split():
    return make_split(4, seed=7)


@pytest.fixture(scope="module")
def diffusion():
    return make_diffusion(20)


def test_progress_endpoints_and_monotonicity():
    schedule = make_schedule(lambda_max=100.0, num_timesteps=101)
    progress = np.array([float(schedule.progress(t, 101)) for t in range(101)])
    assert progress[0] == pytest.approx(0.0)
    assert progress[-1] == pytest.approx(1.0)
    assert np.all(np.diff(progress) > 0.0)


def test_gamma_shapes_the_schedule():
    slow = make_schedule(lambda_max=100.0, gamma=0.5, num_timesteps=101)
    fast = make_schedule(lambda_max=100.0, gamma=2.0, num_timesteps=101)
    assert float(slow.progress(50, 101)) > 0.5
    assert float(fast.progress(50, 101)) < 0.5


def test_lambda_endpoints():
    schedule = make_schedule(lambda_max=250.0, num_timesteps=101)
    assert float(schedule.lambda_at(0, 101)) == pytest.approx(1.0)
    assert float(schedule.lambda_at(100, 101)) == pytest.approx(250.0)
    mids = np.array([float(schedule.lambda_at(t, 101)) for t in (10, 20, 30)])
    assert np.all(np.diff(mids) > 0.0)
    assert np.all(mids >= 1.0)


def test_lambda_is_identity_of_progress():
    schedule = make_schedule(lambda_max=80.0, num_timesteps=51)
    for t in (0, 7, 25, 50):
        expected = np.exp(float(schedule.progress(t, 51)) * np.log(80.0))
        assert float(schedule.lambda_at(t, 51)) == pytest.approx(expected)


def test_lambda_max_one_forces_unit_schedule():
    schedule = make_schedule(lambda_max=1.0, num_timesteps=6)
    assert np.allclose([float(schedule.lambda_at(t, 6)) for t in range(6)], 1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lambda_max": 0.5},
        {"lambda_max": float("nan")},
        {"lambda_max": 10.0, "gamma": 0.0},
        {"lambda_max": 10.0, "gamma": -1.0},
        {"lambda_max": 10.0, "mode": "cosine"},
        {"lambda_max": 10.0, "lambda_max_floor": 0.5},
        {"lambda_max": 10.0, "initial_shrinkage_target": 1.0},
        {"lambda_max": 10.0, "calibration_quantile": 0.0},
        {"lambda_max": 10.0, "calibration_samples": 0},
        {"lambda_max": 10.0, "num_timesteps": 1},
    ],
)
def test_schedule_validation(kwargs):
    with pytest.raises(ValueError):
        GaugeSchedule(**kwargs)


def test_schedule_roundtrip():
    schedule = GaugeSchedule(
        lambda_max=123.5,
        gamma=0.75,
        num_timesteps=1000,
        calibration_dataset_sha256="abc",
        calibration_diagnostics={"gauge_quantile": 1.25},
    )
    back = GaugeSchedule.from_dict(schedule.to_dict())
    assert back.lambda_max == pytest.approx(123.5)
    assert back.gamma == pytest.approx(0.75)
    assert back.num_timesteps == 1000
    assert back.calibration_dataset_sha256 == "abc"
    assert back.calibration_diagnostics["gauge_quantile"] == pytest.approx(1.25)


def test_schedule_from_dict_requires_lambda_max():
    with pytest.raises(KeyError):
        GaugeSchedule.from_dict({"gamma": 1.0})


def test_deterministic_subset_is_reproducible():
    first = deterministic_subset(500, 32, 20261204)
    second = deterministic_subset(500, 32, 20261204)
    other = deterministic_subset(500, 32, 7)
    assert first.size == 32
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    assert np.all(np.diff(first) > 0)
    assert int(first.min()) >= 0 and int(first.max()) < 500


def test_stratified_timesteps_cover_the_trajectory():
    ts = stratified_timesteps(1000, 32)
    assert ts.size == 32
    assert np.unique(ts).size == 32
    assert int(ts.min()) >= 0 and int(ts.max()) <= 999
    assert np.all(np.diff(ts) > 0)


def test_calibrate_lambda_max_uses_train_quantile(split, diffusion):
    latent_scaler, _ = make_scalers(split)
    latent_norm = latent_scaler.norm(split.latent().numpy().astype(np.float64)).reshape(-1, 20)
    lam, diag = calibrate_lambda_max(
        diffusion, split, np.asarray(latent_norm, dtype=np.float32), latent_scaler,
        lambda_max_floor=10.0, initial_shrinkage_target=0.01, quantile=0.99,
        seed=20261204, max_samples=4096,
    )
    assert diag["terminal_timestep"] == diffusion.num_timesteps - 1
    assert diag["lambda_max_floor"] == pytest.approx(10.0)
    assert lam == pytest.approx(max(10.0, 99.0 * diag["gauge_quantile"]))
    assert lam >= 10.0
    assert diag["num_samples"] == split.n
    for key in ("gauge_quantile", "quantile_ratio", "lambda_max_before_floor",
                "shrinkage_at_quantile", "shrinkage_max", "gauge_quantile_nonpositive"):
        assert key in diag


def test_calibrate_lambda_max_respects_floor(split, diffusion):
    latent_scaler, _ = make_scalers(split)
    latent_norm = latent_scaler.norm(split.latent().numpy().astype(np.float64)).reshape(-1, 20)
    lam, diag = calibrate_lambda_max(
        diffusion, split, np.asarray(latent_norm, dtype=np.float32), latent_scaler,
        lambda_max_floor=1.0e9,
    )
    assert lam == pytest.approx(1.0e9)
    assert diag["lambda_max_floor_applied"] is True


def test_calibration_rejects_shape_mismatch(split, diffusion):
    latent_scaler, _ = make_scalers(split)
    with pytest.raises(ValueError):
        calibrate_lambda_max(diffusion, split, np.zeros((3, 20), np.float32), latent_scaler)


def test_gauge_schedule_requires_dataset_sha(split, diffusion):
    latent_scaler, _ = make_scalers(split)
    latent_norm = latent_scaler.norm(split.latent().numpy().astype(np.float64)).reshape(-1, 20)
    with pytest.raises(ValueError, match="dataset_sha256"):
        calibrate_gauge_schedule(
            diffusion, split, np.asarray(latent_norm, dtype=np.float32), latent_scaler, {},
            dataset_sha256="",
        )


def test_gauge_schedule_records_provenance(split, diffusion):
    latent_scaler, _ = make_scalers(split)
    latent_norm = latent_scaler.norm(split.latent().numpy().astype(np.float64)).reshape(-1, 20)
    schedule = calibrate_gauge_schedule(
        diffusion, split, np.asarray(latent_norm, dtype=np.float32), latent_scaler,
        {"gamma": 1.0, "lambda_max_floor": 10.0, "calibration_samples": 4},
        dataset_sha256="deadbeef",
    )
    assert schedule.num_timesteps == diffusion.num_timesteps
    assert schedule.calibration_dataset_sha256 == "deadbeef"
    assert schedule.calibration_diagnostics["lambda_max_mode"] == "train_quantile"


def test_input_scaler_is_finite_and_reproducible(split, diffusion):
    latent_scaler, _ = make_scalers(split)
    latent_norm = latent_scaler.norm(split.latent().numpy().astype(np.float64)).reshape(-1, 20)
    schedule = make_schedule(lambda_max=40.0, num_timesteps=diffusion.num_timesteps)
    first, diag = fit_gauge_input_scaler(
        diffusion, split, np.asarray(latent_norm, dtype=np.float32), latent_scaler, schedule,
        samples=4, timesteps=4, seed=20261205,
    )
    second, _ = fit_gauge_input_scaler(
        diffusion, split, np.asarray(latent_norm, dtype=np.float32), latent_scaler, schedule,
        samples=4, timesteps=4, seed=20261205,
    )
    assert np.all(np.isfinite(first.mean)) and np.all(np.isfinite(first.std))
    assert np.all(first.std > 0.0)
    assert np.array_equal(first.mean, second.mean)
    assert diag["num_timesteps"] == 4
    assert diag["num_points"] == 4 * 4 * 10
