"""Regression tests for the external review: devices, corridors, gauge, geometry.

Each test names the defect it would have caught:

* noise drawn on the wrong device -> CUDA training raises inside ``q_sample``;
* polygons not moved to the batch device -> sampling raises on CUDA;
* ``gauge`` returning one value per face -> containment checks read a matrix;
* normalised ``[0, 1]`` positional codes -> codes flip y and ignore the map origin;
* fixed-count collision sampling -> a thin obstacle sits between two samples.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from gauge_trajectory_diffusion.diffusion.sample import polygons_from_corridors, sample
from gauge_trajectory_diffusion.evaluation.geometry_validation import (
    segment_occupancy_hit,
    validate_trajectory,
)
from gauge_trajectory_diffusion.geometry.corridor_constraints import (
    HalfspaceSet,
    build_pointwise_polygons,
)
from gauge_trajectory_diffusion.geometry.pointwise_gauge import PointwisePolygons
from gauge_trajectory_diffusion.models.map_encoder import (
    MapEncoder,
    feature_physical_coordinates,
)
from gauge_trajectory_diffusion.utils.coordinate_transform import MapGeometry


class _ZeroModel(nn.Module):
    def forward(self, *args, **kwargs):
        return torch.zeros_like(args[0])


# ---------------------------------------------------------------- devices
def test_draw_noise_follows_the_state_device(process):
    q0 = torch.zeros(3, 16, 2)
    t, eps = process.draw_noise(3, 16, q0)
    assert t.shape == (3,) and t.dtype == torch.long
    assert eps.shape == (3, 16, 2) and eps.dtype == q0.dtype
    assert t.device == q0.device and eps.device == q0.device


def test_draw_noise_accepts_a_cpu_generator(process):
    generator = torch.Generator().manual_seed(7)
    t, eps = process.draw_noise(2, 8, torch.zeros(2, 8, 2), generator=generator)
    assert t.device.type == "cpu" and eps.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_draw_noise_moves_a_cpu_generator_draw_to_cuda(process):
    q0 = torch.zeros(2, 8, 2, device="cuda")
    generator = torch.Generator().manual_seed(7)  # CPU generator, CUDA state
    t, eps = process.draw_noise(2, 8, q0, generator=generator)
    assert t.device == q0.device and eps.device == q0.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_training_losses_run_on_cuda(process, batch, tiny_model):
    device = torch.device("cuda")
    model = tiny_model.to(device)
    losses = process.training_losses(model, batch.to(device))
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()


def test_sample_moves_polygons_to_the_state_dtype(static_process, batch):
    process = static_process
    polys = batch.polys()
    wide = PointwisePolygons(
        centers=polys.centers.double(),
        normals=polys.normals.double(),
        distances=polys.distances.double(),
        mask=polys.mask,
    )
    result = sample(_ZeroModel(), process, batch, wide, steps=2)
    assert result.polygons.centers.dtype == batch.trajectory_gt.dtype
    assert result.polygons.normals.dtype == batch.trajectory_gt.dtype


# ------------------------------------------------------ per-sample corridors
def test_per_sample_corridors_keep_separate_constraints():
    first = [HalfspaceSet.rectangle(0.2, 0.2, 1.2, 1.2) for _ in range(3)]
    second = [HalfspaceSet.rectangle(1.8, 1.8, 2.8, 2.8) for _ in range(3)]
    polys = polygons_from_corridors([first, second])
    assert polys.batch == 2 and polys.points == 4
    assert torch.allclose(polys.centers[0, 0], torch.tensor([0.7, 0.7]))
    assert torch.allclose(polys.centers[1, 0], torch.tensor([2.3, 2.3]))


def test_shared_corridors_still_broadcast():
    shared = [HalfspaceSet.rectangle(0.2, 0.2, 1.2, 1.2) for _ in range(3)]
    polys = polygons_from_corridors(shared, batch=3)
    assert polys.batch == 3
    assert torch.allclose(polys.centers[0], polys.centers[2])


# ------------------------------------------------------------- gauge max
def test_halfspace_set_gauge_returns_the_max_face():
    spec = HalfspaceSet.rectangle(0.0, 0.0, 1.0, 1.0)
    value = spec.gauge(np.array([[0.9, 0.5], [0.5, 0.5], [0.0, 0.5]]))
    assert value.shape == (3,)
    assert abs(float(value[0]) - 0.8) < 1e-12
    assert abs(float(value[1])) < 1e-12
    assert abs(float(value[2]) - 1.0) < 1e-12


# ------------------------------------------- physical positional encoding
def test_position_code_uses_physical_coordinates_not_normalised_pixels():
    fine = feature_physical_coordinates(MapGeometry(width=64, height=64, resolution=0.05), 8, 8)
    coarse = feature_physical_coordinates(MapGeometry(width=32, height=32, resolution=0.1), 8, 8)
    # same 3.2 m extent, different resolution and pixel count: the first cell centre and
    # the (row 1, col 1) cell centre land on the same physical point
    assert torch.allclose(fine[0], coarse[0], atol=1e-6)
    assert torch.allclose(fine[9], coarse[9], atol=1e-6)


def test_position_code_y_axis_points_up_and_origin_shifts():
    base = feature_physical_coordinates(MapGeometry(width=64, height=64, resolution=0.05), 8, 8)
    assert base[0, 1] > base[8, 1]  # row 1 sits above row 2 in physical space
    shifted = feature_physical_coordinates(
        MapGeometry(width=64, height=64, resolution=0.05, origin_x=2.0, origin_y=-1.0), 8, 8
    )
    assert torch.allclose(shifted[:, 0], base[:, 0] + 2.0, atol=1e-5)
    assert torch.allclose(shifted[:, 1], base[:, 1] - 1.0, atol=1e-5)


def test_map_tokens_depend_on_the_map_origin():
    torch.manual_seed(0)
    encoder = MapEncoder(hidden=32, base=8)
    occupancy = torch.zeros(1, 1, 64, 64)
    sdf = torch.ones(1, 1, 64, 64)
    here = encoder(occupancy, sdf, MapGeometry(width=64, height=64, resolution=0.05))
    there = encoder(
        occupancy, sdf, MapGeometry(width=64, height=64, resolution=0.05, origin_x=1.0, origin_y=1.0)
    )
    assert not torch.allclose(here["tokens"], there["tokens"])


# ------------------------------------------------------- collision checking
def test_segment_traversal_catches_a_one_cell_obstacle(geom):
    occupancy = np.zeros((geom.height, geom.width), dtype=np.float32)
    occupancy[32, 32] = 1.0
    hit, outside = segment_occupancy_hit(occupancy, np.array([0.2, 1.6]), np.array([3.0, 1.6]), geom)
    assert hit and not outside
    free, _ = segment_occupancy_hit(occupancy, np.array([0.2, 1.0]), np.array([3.0, 1.0]), geom)
    assert not free


def test_fixed_count_sampling_would_have_missed_that_cell(geom):
    a, b = np.array([0.2, 1.6]), np.array([3.0, 1.6])
    taus = np.linspace(0.0, 1.0, 10)[1:-1]  # the old 8 interior samples
    points = a[None, :] + (b - a)[None, :] * taus[:, None]
    cells = np.floor((points[:, 0] - geom.origin_x) / geom.resolution).astype(int)
    assert 32 not in set(cells.tolist())


def test_required_clearance_adds_the_robot_radius(geom):
    points = np.array([[0.6, 0.5], [1.0, 0.5], [1.4, 0.5]])
    start_goal = np.array([[0.6, 0.5], [1.4, 0.5]])
    corridors = [HalfspaceSet.rectangle(0.0, 0.0, 2.0, 1.0) for _ in range(2)]
    polys = build_pointwise_polygons(corridors).as_torch(batch=1)
    sdf = np.full((geom.height, geom.width), 0.3, dtype=np.float32)

    loose = validate_trajectory(points, polys, corridors, start_goal, sdf, geom, safe_clearance=0.1)
    assert loose.collision_free
    assert loose.required_clearance == pytest.approx(0.1)

    tight = validate_trajectory(
        points, polys, corridors, start_goal, sdf, geom, safe_clearance=0.1, robot_radius=0.25
    )
    assert tight.required_clearance == pytest.approx(0.35)
    assert not tight.collision_free


def test_validation_flags_an_occupied_segment(geom):
    points = np.array([[0.5, 0.51], [1.5, 0.51]])
    start_goal = points.copy()
    corridors = [HalfspaceSet.rectangle(0.0, 0.0, 2.0, 1.0)]
    polys = build_pointwise_polygons(corridors).as_torch(batch=1)
    sdf = np.full((geom.height, geom.width), 1.0, dtype=np.float32)
    occupancy = np.zeros((geom.height, geom.width), dtype=np.float32)
    occupancy[53, 20] = 1.0

    report = validate_trajectory(
        points, polys, corridors, start_goal, sdf, geom, occupancy=occupancy, safe_clearance=0.0
    )
    assert report.occupancy_hits >= 1
    assert not report.ok
    assert any("occupied" in issue for issue in report.issues)
