"""The clearance filter must keep the threshold and flag every unclearable sample."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from gauge_trajectory_diffusion.diffusion.process import LossConfig

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "filter_by_clearance.py"


def _load():
    spec = importlib.util.spec_from_file_location("filter_by_clearance", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_partition_keeps_only_samples_at_or_above_the_threshold():
    module = _load()
    rows = [
        {"sample": "a", "min_clearance_m": 0.35},
        {"sample": "b", "min_clearance_m": 0.349},
        {"sample": "c", "min_clearance_m": float("nan")},
        {"sample": "d", "min_clearance_m": None},
    ]
    kept, offenders = module.partition(rows, 0.35)
    assert [row["sample"] for row in kept] == ["a"]
    assert [row["sample"] for row in offenders] == ["b", "c", "d"]


def test_required_clearance_matches_the_loss_configuration():
    module = _load()
    assert module.DEFAULT_REQUIRED_M == pytest.approx(LossConfig().required_clearance)


def test_count_by_resolution_uses_the_stored_shape():
    module = _load()
    rows = [{"shape": [128, 128]}, {"shape": [128, 128]}, {"shape": [256, 256]},
            {"shape": None}]
    assert module.count_by_resolution(rows) == {
        "128x128": 2, "256x256": 1, "unknown": 1}