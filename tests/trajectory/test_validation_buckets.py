"""One validation batch per map size is what makes the epoch curve comparable."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "train_maze_trajectory.py"


@pytest.fixture(scope="module")
def train_script():
    spec = importlib.util.spec_from_file_location("train_maze_trajectory", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _batch(height: int, width: int, resolution: float):
    return SimpleNamespace(
        map_occ=torch.zeros(2, 1, height, width),
        map_meta=SimpleNamespace(resolution=torch.tensor(resolution, dtype=torch.float32)),
    )


def test_first_batch_per_bucket_matches_the_float32_resolution(train_script):
    loader = [
        _batch(128, 128, 0.4),
        _batch(128, 128, 0.4),
        _batch(256, 256, 0.4),
    ]
    keys = [(128, 128, 0.4), (256, 256, 0.4)]
    picked = train_script._first_batch_per_bucket(loader, keys)
    assert len(picked) == 2
    assert [int(batch.map_occ.shape[-2]) for batch in picked] == [128, 256]


def test_bucket_key_survives_a_resolution_round_trip(train_script):
    assert train_script._bucket_key(512, 512, torch.tensor(0.4)) == (512, 512, 0.4)