"""Regression tests for the coordinate, schedule, scaler and sampling review fixes.

These are deliberately small: each one pins a failure mode that silently produced a
wrong training target or a wrong metric before the fix.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from gauge_polygon_star.geometry.gauge import InverseMapDomainError
from gauge_trajectory_diffusion.data.maze_dataset import ResolutionBucketBatchSampler
from gauge_trajectory_diffusion.data.maze_samples import PHYSICAL_FRAME, load_sample
from gauge_trajectory_diffusion.diffusion.process import _gt_second_difference_loss
from gauge_trajectory_diffusion.diffusion.sample import RewrapError, sample_time_varying
from gauge_trajectory_diffusion.geometry.pointwise_gauge import PointwisePolygons
from gauge_trajectory_diffusion.utils.coordinate_transform import MapGeometry
from maze_pilot.coords import (
    image_halfspaces_to_physical,
    image_to_physical_xy,
    physical_halfspaces_to_image,
    physical_to_image_xy,
)

ROOT = Path(__file__).resolve().parents[2]


def test_image_physical_roundtrip_and_pixel_centres():
    resolution, height = 0.5, 8
    image = np.array([[0.0, 0.0], [1.5, 2.5], [3.25, 1.0]])
    physical = image_to_physical_xy(image, resolution, height)
    assert np.allclose(physical, [[0.25, 3.75], [1.75, 1.25], [3.5, 2.75]])
    assert np.allclose(physical_to_image_xy(physical, resolution, height), image)

    geom = MapGeometry(width=8, height=height, resolution=resolution)
    cell = geom.pixel_to_physical(torch.tensor([[2.0, 5.0]]))[0].numpy()
    assert np.allclose(cell, [1.25, 1.25])


def test_image_halfspaces_convert_to_the_same_physical_region():
    resolution, height = 0.5, 8
    # Image-frame square 1.0 <= x <= 2.0 and 1.0 <= y <= 2.0.
    A = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    b = np.array([-1.0, 2.0, -1.0, 2.0])
    physical_A, physical_b = image_halfspaces_to_physical(A, b, resolution, height)
    assert np.all(physical_A @ np.array([1.5, 2.25]) - physical_b <= 1e-9)
    back_A, back_b = physical_halfspaces_to_image(physical_A, physical_b, resolution, height)
    assert np.allclose(back_A, A)
    assert np.allclose(back_b, b)


def test_checkpoint_gamma_is_used_by_evaluation():
    spec = importlib.util.spec_from_file_location(
        "evaluate_maze_trajectory_script", ROOT / "scripts" / "evaluate_maze_trajectory.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    state = {
        "diffusion": {"num_timesteps": 100, "schedule": "cosine", "abar_min": 1e-3},
        "scalers": {
            "latent": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
            "gauge_input": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
            "schedule": {"lambda_max": 100.0, "gamma": 6.5},
        },
    }
    process = module.build_process(state)
    assert process.schedule.gamma == pytest.approx(6.5)
    assert process.schedule.lambda_max == pytest.approx(100.0)


def test_smoothness_loss_does_not_change_when_all_weights_scale():
    torch.manual_seed(0)
    x = torch.randn(2, 12, 2)
    gt = torch.randn(2, 12, 2)
    mask = torch.ones(2, 12, dtype=torch.bool)
    weight = torch.tensor([1.0, 2.0])
    base = _gt_second_difference_loss(x, gt, mask, weight)
    scaled = _gt_second_difference_loss(x, gt, mask, 3.0 * weight)
    assert torch.allclose(base, scaled, atol=1e-6)


def test_time_varying_rewrap_failure_is_not_silently_accepted(monkeypatch, process, batch, tiny_model):
    sample_module = importlib.import_module("gauge_trajectory_diffusion.diffusion.sample")

    def always_outside(*_args, **_kwargs):
        raise InverseMapDomainError("forced outside the inverse domain")

    monkeypatch.setattr(sample_module, "inverse", always_outside)
    with pytest.raises(RewrapError):
        sample_time_varying(tiny_model, process, batch, batch.polys(), steps=2)


def test_curvature_metric_has_inverse_metre_units():
    spec = importlib.util.spec_from_file_location(
        "evaluate_maze_trajectory_script_curvature",
        ROOT / "scripts" / "evaluate_maze_trajectory.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    radius = 1.5
    theta = np.linspace(0.0, 0.5 * np.pi, 64)
    trajectory = np.stack([2.0 + radius * np.cos(theta), 2.0 + radius * np.sin(theta)], axis=1)
    assert module.mean_curvature_per_m(trajectory) == pytest.approx(1.0 / radius, rel=0.02)


def test_metrics_check_collisions_in_image_frame(process, batch):
    spec = importlib.util.spec_from_file_location(
        "evaluate_maze_trajectory_script_collision",
        ROOT / "scripts" / "evaluate_maze_trajectory.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    resolution = float(batch.map_meta.resolution)
    height, width = int(batch.map_meta.height), int(batch.map_meta.width)
    row, col = height // 4, width // 2
    image = np.array([[col - 1.0, row], [col, row], [col + 1.0, row]]) * resolution
    trajectory = image_to_physical_xy(image, resolution, height)

    occupancy = np.zeros((height, width), dtype=np.uint8)
    occupancy[row, col] = 1
    points = torch.as_tensor(trajectory, dtype=torch.float32)[None]
    polys = PointwisePolygons(
        centers=points,
        normals=torch.zeros(1, 3, 1, 2),
        distances=torch.full((1, 3, 1), 10.0),
        mask=torch.ones(1, 3, 1, dtype=torch.bool),
    )
    result = module.metrics(
        trajectory, trajectory.copy(), occupancy, polys, resolution,
        batch.start_goal[0].numpy(),
    )
    assert result["colliding_segments"] >= 1


def test_resolution_sampler_never_mixes_map_shapes(tmp_path):
    directories = []
    for index, (height, width, resolution) in enumerate(
        [(128, 128, 0.4), (128, 128, 0.4), (256, 256, 0.4), (256, 256, 0.4), (128, 128, 0.4)]
    ):
        directory = tmp_path / f"sample_{index}"
        directory.mkdir()
        (directory / "metadata.json").write_text(
            json.dumps(
                {"map": {"height": height, "width": width, "resolution_m": resolution}}
            ),
            encoding="utf-8",
        )
        directories.append(directory)

    sampler = ResolutionBucketBatchSampler(directories, batch_size=2, shuffle=False)
    seen = []
    for batch_indices in sampler:
        shapes = {
            json.loads((directories[i] / "metadata.json").read_text(encoding="utf-8"))["map"][
                "height"
            ]
            for i in batch_indices
        }
        assert len(shapes) == 1
        seen.extend(batch_indices)
    assert sorted(seen) == list(range(len(directories)))


def test_legacy_sample_is_converted_to_the_physical_frame(tmp_path):
    height = width = 8
    resolution = 0.5
    trajectory = np.array([[1.0, 1.0], [1.5, 1.0], [2.0, 1.0]])
    half_width = 0.4
    A = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], dtype=np.float32)
    b = np.stack(
        [
            np.array([-p[0] + half_width, p[0] + half_width, -p[1] + half_width, p[1] + half_width])
            for p in trajectory
        ]
    ).astype(np.float32)
    directory = tmp_path / "legacy_sample"
    directory.mkdir()
    np.savez_compressed(
        directory / "sample.npz",
        trajectory_xy=trajectory.astype(np.float32),
        region_A=np.repeat(A[None], len(trajectory), axis=0),
        region_b=b,
        region_n_planes=np.full(len(trajectory), 4, dtype=np.int64),
        occupancy=np.zeros((height, width), dtype=np.uint8),
    )
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "sample_id": "legacy_sample",
                "map": {"instance": "m", "height": height, "width": width,
                        "resolution_m": resolution},
                "pair": {"start_xy_m": [1.0, 1.0], "goal_xy_m": [2.0, 1.0]},
            }
        ),
        encoding="utf-8",
    )

    sample = load_sample(directory)
    expected = np.array([[1.25, 2.75], [1.75, 2.75], [2.25, 2.75]])
    assert sample.coordinate_frame == PHYSICAL_FRAME
    assert np.allclose(sample.trajectory, expected)
    assert np.allclose(sample.start_goal, [[1.25, 2.75], [2.25, 2.75]])
    violations = np.einsum("nij,nj->ni", sample.region_A, sample.trajectory) - sample.region_b
    assert float(violations.max()) <= 1e-6
