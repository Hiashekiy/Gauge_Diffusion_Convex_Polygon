"""Checkpoint contract of the time-varying method (plan section 12)."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.diffusion.sample import load_bundle, sample_conditions
from experiments.gauge_polygon_star.tests.synthetic import (
    make_schedule,
    make_scalers,
    make_split,
    tiny_config,
    tiny_models,
)

NUM_TIMESTEPS = 20


def _temp_root() -> Path:
    """A writable scratch root inside the workspace (the host's TEMP is read-only)."""
    root = Path(__file__).resolve().parents[3] / "outputs" / "_test_tmp"
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture()
def workdir():
    # plain mkdir (not mkdtemp) so the directory inherits the workspace ACL
    path = _temp_root() / f"tv_gauge_ckpt_{uuid.uuid4().hex[:8]}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _checkpoint(
    workdir,
    *,
    method: str = "gauge_time_varying",
    time_varying: bool = True,
    with_schedule: bool = True,
    with_input_scaler: bool = True,
    with_latent_scaler: bool = True,
    schedule_sha: str | None = "synthetic",
    config_flag: bool = True,
    alias_matches: bool = True,
    schedule_num_timesteps: int | None = NUM_TIMESTEPS,
    diffusion_timesteps: int = NUM_TIMESTEPS,
    name: str = "ckpt.pt",
):
    split = make_split(4, seed=7)
    latent_scaler, input_scaler = make_scalers(split)
    encoder, model = tiny_models(use_gauge_time_condition=config_flag and time_varying)
    schedule = make_schedule(lambda_max=40.0, num_timesteps=schedule_num_timesteps)
    cfg = tiny_config(use_gauge_time_condition=config_flag and time_varying,
                      num_timesteps=diffusion_timesteps)
    cfg["method"] = method
    payload = {
        "model": model.state_dict(),
        "encoder": encoder.state_dict(),
        "method": method,
        "epoch": 3,
        "val_loss": 0.25,
        "config": cfg,
        "scaler": latent_scaler.to_dict(),
        "seed": 0,
    }
    if time_varying:
        if with_latent_scaler:
            payload["latent_scaler"] = latent_scaler.to_dict()
            if not alias_matches:
                payload["latent_scaler"] = {"mean": [0.0, 0.0], "std": [1.0, 1.0], "eps": 1e-8}
        if with_input_scaler:
            payload["gauge_input_scaler"] = input_scaler.to_dict()
        if with_schedule:
            record = schedule.to_dict()
            record["calibration_dataset_sha256"] = schedule_sha
            payload["gauge_schedule"] = record
    path = workdir / name
    torch.save(payload, path)
    return path, latent_scaler, input_scaler, schedule


def test_time_varying_checkpoint_roundtrip(workdir):
    path, latent_scaler, input_scaler, _ = _checkpoint(workdir)
    bundle = load_bundle(path, device="cpu")
    assert bundle.method == "gauge_time_varying"
    assert bundle.is_time_varying is True
    assert bundle.gauge_schedule is not None
    assert bundle.gauge_schedule.lambda_max == pytest.approx(40.0)
    assert bundle.gauge_schedule.num_timesteps == NUM_TIMESTEPS
    assert bundle.gauge_input_scaler is not None
    np.testing.assert_array_equal(bundle.gauge_input_scaler.mean, input_scaler.mean)
    np.testing.assert_array_equal(bundle.scaler.mean, latent_scaler.mean)
    assert bundle.canvas_size == pytest.approx(128.0)
    assert bundle.epoch == 3 and bundle.val_loss == pytest.approx(0.25)


def test_loaded_checkpoint_can_sample(workdir):
    path, _, _, _ = _checkpoint(workdir)
    bundle = load_bundle(path, device="cpu")
    split = make_split(4, seed=7)
    z = sample_conditions(
        bundle, split.edge_feats, split.edge_mask, split.globals, steps=3, seed=0
    )
    assert z.shape == (split.n, 10, 2)
    assert np.isfinite(z).all()


def test_missing_gauge_schedule_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir, with_schedule=False)
    with pytest.raises(ValueError, match="is missing 'gauge_schedule'"):
        load_bundle(path, device="cpu")


def test_missing_input_scaler_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir, with_input_scaler=False)
    with pytest.raises(ValueError, match="is missing 'gauge_input_scaler'"):
        load_bundle(path, device="cpu")


def test_model_without_the_time_condition_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir, config_flag=False)
    with pytest.raises(ValueError, match="use_gauge_time_condition=False"):
        load_bundle(path, device="cpu")


def test_timestep_mismatch_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir, diffusion_timesteps=NUM_TIMESTEPS + 10)
    with pytest.raises(ValueError, match="was calibrated for 20 timesteps"):
        load_bundle(path, device="cpu")


def test_missing_schedule_horizon_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir, schedule_num_timesteps=None)
    with pytest.raises(ValueError, match="without num_timesteps"):
        load_bundle(path, device="cpu")


def test_missing_latent_scaler_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir, with_latent_scaler=False)
    with pytest.raises(ValueError, match="is missing 'latent_scaler'"):
        load_bundle(path, device="cpu")


def test_missing_calibration_fingerprint_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir, schedule_sha=None)
    with pytest.raises(ValueError, match="no calibration_dataset_sha256"):
        load_bundle(path, device="cpu")


def test_empty_calibration_fingerprint_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir, schedule_sha="")
    with pytest.raises(ValueError, match="no calibration_dataset_sha256"):
        load_bundle(path, device="cpu")


def test_non_dict_gauge_schedule_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["gauge_schedule"] = 40.0
    torch.save(payload, path)
    with pytest.raises(ValueError, match="expected the serialised schedule dict"):
        load_bundle(path, device="cpu")


def test_inconsistent_scaler_alias_is_rejected(workdir):
    path, _, _, _ = _checkpoint(workdir, alias_matches=False)
    with pytest.raises(ValueError, match="inconsistent 'scaler' and 'latent_scaler'"):
        load_bundle(path, device="cpu")


def test_static_checkpoint_still_loads(workdir):
    path, _, _, _ = _checkpoint(workdir, method="gauge", time_varying=False, name="static.pt")
    bundle = load_bundle(path, device="cpu")
    assert bundle.method == "gauge"
    assert bundle.is_time_varying is False
    assert bundle.gauge_schedule is None
    assert bundle.gauge_input_scaler is None
    assert "gauge_schedule" not in torch.load(path, map_location="cpu", weights_only=False)
