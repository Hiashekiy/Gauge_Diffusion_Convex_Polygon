"""Regression tests for the round-4 review fixes.

Each test pins one failure mode that previously produced an export crash, a silently
missing map size, a mis-pooled statistic or a collision check in the wrong frame.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gauge_polygon_star.geometry import gauge_torch
from gauge_trajectory_diffusion.data.maze_dataset import (
    ResolutionBucketBatchSampler,
    bucket_batch_count,
    resolution_buckets,
)
from gauge_trajectory_diffusion.data.maze_samples import INTERSECTION_SCHEME
from gauge_trajectory_diffusion.diffusion.gauge_schedule import ScheduleError, lambda_max_from_gauge
from gauge_trajectory_diffusion.diffusion.scalers import ScalerError, combine_coord_scalers, fit_latent_scaler
from gauge_trajectory_diffusion.geometry.pointwise_gauge import INVERSE_ERRORS, inverse
from maze_pilot.coords import image_to_physical_xy, physical_to_image_xy
from maze_pilot.endpoints import EndpointPair

ROOT = Path(__file__).resolve().parents[2]
PHYSICAL_FRAME = "physical_y_up_pixel_centre"


def load_script(module_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def scratch():
    """A writable directory: the host's pytest tmp_path factory is unusable here."""

    path = Path(tempfile.gettempdir()) / ("round4_" + uuid.uuid4().hex[:10])
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def write_map_metadata(directory: Path, height: int, width: int, resolution_m: float) -> None:
    os.makedirs(directory, exist_ok=True)
    (directory / "metadata.json").write_text(
        json.dumps({"map": {"height": height, "width": width, "resolution_m": resolution_m}}),
        encoding="utf-8",
    )


def test_endpoint_pair_exports_physical_coordinates(monkeypatch):
    import maze_pilot.endpoints as endpoints

    monkeypatch.setattr(endpoints, "astar", lambda *a, **k: SimpleNamespace(cells=[(1, 2), (6, 5)]))
    monkeypatch.setattr(endpoints, "path_length_m", lambda cells, resolution: 4.0)
    maze = SimpleNamespace(
        instance="unit",
        blocked=np.zeros((8, 8), dtype=bool),
        start_cell=(1, 2),
        goal_cell=(6, 5),
        resolution_m=0.5,
        height=8,
        width=8,
        free_mask=np.ones((8, 8), dtype=bool),
    )
    cfg = SimpleNamespace(raw={"endpoints": {}}, selection_seed=1, search=None)

    pair = endpoints._describe(maze, cfg, (1, 2), (6, 5), "base")

    assert pair.resolution_m == pytest.approx(0.5)
    record = pair.to_dict()
    assert record["coordinate_frame"] == PHYSICAL_FRAME
    expected_start = image_to_physical_xy(pair.start_xy[None], 0.5, 8)[0]
    expected_goal = image_to_physical_xy(pair.goal_xy[None], 0.5, 8)[0]
    assert np.allclose(record["start_xy_m"], expected_start)
    assert np.allclose(record["goal_xy_m"], expected_goal)


def test_endpoint_pair_without_a_map_height_keeps_the_image_frame():
    pair = EndpointPair(
        pair_id="raw",
        start_cell=(1, 2),
        goal_cell=(6, 5),
        start_xy=np.array([0.5, 1.0]),
        goal_xy=np.array([3.0, 2.5]),
        stratum="direct",
        detour_ratio=1.0,
        straight_distance_m=4.0,
        shortest_length_m=4.0,
    )
    record = pair.to_dict()
    assert record["coordinate_frame"] == "image_y_down"
    assert np.allclose(record["start_xy_m"], [0.5, 1.0])


def test_intersection_region_parts_close_the_last_segment_only():
    module = load_script("prepare_intersection_regions_parts", "prepare_intersection_regions.py")
    n_points = 5
    assert module.region_parts(0, n_points) == [0]
    assert module.region_parts(1, n_points) == [0, 1]
    assert module.region_parts(3, n_points) == [2, 3]
    # P_{N-1} = R_{N-2}: the last point closes segment N-2 and must not be intersected
    # with the final station region, which the QP never constrained it to.
    assert module.region_parts(n_points - 1, n_points) == [n_points - 2]


def test_built_regions_are_intersections_of_neighbouring_stations(scratch):
    module = load_script("prepare_intersection_regions_build", "prepare_intersection_regions.py")

    height = width = 8
    resolution = 0.5
    trajectory = np.array([[1.0, 1.0], [1.5, 1.0], [2.0, 1.0]], dtype=np.float64)
    half_width = 0.6
    A = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], dtype=np.float64)
    b = np.stack(
        [
            np.array([-p[0] + half_width, p[0] + half_width, -p[1] + half_width, p[1] + half_width])
            for p in trajectory
        ]
    )
    directory = scratch / "sample_0"
    os.makedirs(directory, exist_ok=True)
    np.savez_compressed(
        directory / "sample.npz",
        trajectory_xy=trajectory.astype(np.float32),
        region_A=np.repeat(A[None], len(trajectory), axis=0).astype(np.float32),
        region_b=b.astype(np.float32),
        region_n_planes=np.full(len(trajectory), 4, dtype=np.int64),
        occupancy=np.zeros((height, width), dtype=np.uint8),
    )
    (directory / "metadata.json").write_text(
        json.dumps(
            {
                "sample_id": "sample_0",
                "coordinate_frame": PHYSICAL_FRAME,
                "map": {"instance": "m", "height": height, "width": width,
                        "resolution_m": resolution},
                "pair": {"start_xy_m": trajectory[0].tolist(), "goal_xy_m": trajectory[-1].tolist()},
            }
        ),
        encoding="utf-8",
    )

    arrays = module.build(directory)

    n_planes = np.asarray(arrays["region_n_planes"])
    assert n_planes[0] == 4
    assert n_planes[1] == 8
    assert n_planes[-1] == 4
    assert str(arrays["coordinate_frame"]) == PHYSICAL_FRAME
    assert str(arrays["scheme"]) == INTERSECTION_SCHEME
    assert float(arrays["gt_max_violation"]) <= 1e-9


def test_resolution_buckets_group_by_map_geometry(scratch):
    sizes = [(128, 128, 0.4), (256, 256, 0.4), (128, 128, 0.4), (512, 512, 0.2)]
    directories = []
    for index, (height, width, resolution) in enumerate(sizes):
        directory = scratch / ("sample_" + str(index))
        write_map_metadata(directory, height, width, resolution)
        directories.append(directory)

    buckets = resolution_buckets(directories)

    assert set(buckets) == {(128, 128, 0.4), (256, 256, 0.4), (512, 512, 0.2)}
    assert [p.name for p in buckets[(128, 128, 0.4)]] == ["sample_0", "sample_2"]


def test_bucket_batch_count_keeps_a_short_bucket():
    assert bucket_batch_count(5, 2, True) == 2
    assert bucket_batch_count(5, 2, False) == 3
    assert bucket_batch_count(1, 2, True) == 1
    assert bucket_batch_count(0, 2, True) == 0


def test_drop_last_keeps_a_bucket_smaller_than_one_batch(scratch):
    sizes = [(128, 128, 0.4)] * 5 + [(256, 256, 0.4)] + [(512, 512, 0.4)]
    directories = []
    for index, (height, width, resolution) in enumerate(sizes):
        directory = scratch / ("sample_" + str(index))
        write_map_metadata(directory, height, width, resolution)
        directories.append(directory)

    sampler = ResolutionBucketBatchSampler(directories, batch_size=2, shuffle=False, drop_last=True)
    batches = list(sampler)

    assert len(sampler) == len(batches) == 4
    covered = {
        (json.loads((directories[i] / "metadata.json").read_text(encoding="utf-8"))["map"]["height"])
        for batch in batches
        for i in batch
    }
    assert covered == {128, 256, 512}


def test_combine_coord_scalers_matches_a_pooled_fit():
    rng = np.random.default_rng(7)
    first = rng.normal(0.0, 1.0, size=(40, 9, 2))
    second = rng.normal(3.0, 0.25, size=(5, 9, 2))
    pooled = fit_latent_scaler(np.concatenate([first, second], axis=0))
    merged = combine_coord_scalers(
        [
            (fit_latent_scaler(first), first.shape[0] * first.shape[1]),
            (fit_latent_scaler(second), second.shape[0] * second.shape[1]),
        ]
    )
    unweighted = combine_coord_scalers(
        [(fit_latent_scaler(first), 1), (fit_latent_scaler(second), 1)]
    )

    assert np.allclose(merged.mean, pooled.mean, atol=1e-9)
    assert np.allclose(merged.std, pooled.std, atol=1e-9)
    assert not np.allclose(unweighted.mean, pooled.mean, atol=1e-6)


def test_combine_coord_scalers_rejects_empty_or_degenerate_parts():
    with pytest.raises(ScalerError):
        combine_coord_scalers([])
    scaler = fit_latent_scaler(np.random.default_rng(1).normal(size=(4, 5, 2)))
    with pytest.raises(ScalerError):
        combine_coord_scalers([(scaler, 0)])


def test_out_of_domain_is_the_only_recoverable_inverse_failure():
    assert issubclass(gauge_torch.InverseMapDomainError, gauge_torch.GeometryError)
    assert gauge_torch.InverseMapDomainError in INVERSE_ERRORS
    assert gauge_torch.GeometryError not in INVERSE_ERRORS


def test_expanded_inverse_raises_the_narrow_domain_error(shared_polygons):
    outside = torch.full((1, shared_polygons.points, 2), -40.0, dtype=torch.float32)
    with pytest.raises(gauge_torch.InverseMapDomainError):
        inverse(outside, shared_polygons, lam=1.0)


def test_lambda_max_pools_every_map_before_the_quantile():
    small = np.array([0.4, 0.5, 0.6])
    large = np.array([4.0, 5.0, 6.0])
    pooled, diagnostics = lambda_max_from_gauge(
        np.concatenate([small, large]),
        lambda_max_floor=1.0,
        initial_shrinkage_target=0.5,
        quantile=0.5,
    )

    assert diagnostics["gauge_quantile"] == pytest.approx(float(np.quantile(np.concatenate([small, large]), 0.5)))
    assert pooled == pytest.approx(diagnostics["gauge_quantile"])
    single_map, _ = lambda_max_from_gauge(
        small, lambda_max_floor=1.0, initial_shrinkage_target=0.5, quantile=0.5
    )
    assert pooled != pytest.approx(single_map)
    assert diagnostics["num_calibration_samples"] == 6


def test_lambda_max_applies_the_floor_and_rejects_bad_input():
    floored, diagnostics = lambda_max_from_gauge(
        np.array([0.05, 0.1]), lambda_max_floor=1.0, initial_shrinkage_target=0.5
    )
    assert floored == pytest.approx(1.0)
    assert diagnostics["lambda_max_floor_applied"] is True

    with pytest.raises(ScheduleError):
        lambda_max_from_gauge(np.array([]))
    with pytest.raises(ScheduleError):
        lambda_max_from_gauge(np.array([1.0, np.nan]))


def test_decode_metrics_checks_collisions_in_the_image_frame(monkeypatch, batch):
    module = load_script("train_maze_trajectory_decode", "train_maze_trajectory.py")
    trajectory = batch.trajectory_gt.clone()
    monkeypatch.setattr(
        module,
        "ddim_sample_trajectory",
        lambda *args, **kwargs: SimpleNamespace(trajectory=trajectory),
    )

    import maze_pilot.validate as validate_module

    seen = []

    def record(occupancy, path, resolution):
        seen.append(np.asarray(path, dtype=np.float64).copy())
        return 0, 0

    monkeypatch.setattr(validate_module, "segment_collisions", record)

    process = SimpleNamespace(losses=SimpleNamespace(
        target_mode="static", required_clearance=0.35, map_samples_per_segment=4))
    row = module.decode_metrics(None, process, batch, 2, torch.Generator().manual_seed(0))

    resolution = float(batch.map_meta.resolution)
    height = int(batch.map_meta.height)
    physical = trajectory.cpu().numpy().astype(np.float64)
    expected = physical_to_image_xy(physical.reshape(-1, 2), resolution, height).reshape(
        physical.shape
    )

    assert len(seen) == physical.shape[0]
    for got, want in zip(seen, expected):
        assert np.allclose(got, want)
    assert not np.allclose(expected, physical, atol=1e-6)
    assert row["colliding_segments"] == 0
    assert row["segment_total"] == physical.shape[0] * (physical.shape[1] - 1)
