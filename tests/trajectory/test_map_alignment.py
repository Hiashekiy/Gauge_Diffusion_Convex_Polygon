"""16.4 — a physical point must land on the pixel that holds its physical coordinate."""

from __future__ import annotations

import numpy as np
import torch

from gauge_trajectory_diffusion.evaluation.map_alignment import (
    alignment_report,
    check_scale_consistency,
    physical_coordinate_error,
    ramp_map,
)
from gauge_trajectory_diffusion.utils.map_sampling import sample_feature_map


def test_physical_grid_roundtrip(geom):
    xy = torch.tensor(
        [[[0.1, 0.1], [0.5, 1.25], [3.1, 2.2], [2.4, 0.7]]], dtype=torch.float64
    )
    grid = geom.physical_to_grid(xy)
    back = geom.grid_to_physical(grid)
    assert torch.allclose(back, xy, atol=1e-9)


def test_y_axis_points_up(geom):
    """Row 0 is the top of the image, so the largest y is the smallest row."""
    top = geom.grid_to_physical(torch.tensor([[[0.0, -1.0]]], dtype=torch.float64))
    bottom = geom.grid_to_physical(torch.tensor([[[0.0, 1.0]]], dtype=torch.float64))
    assert top[0, 0, 1] > bottom[0, 0, 1]
    assert top[0, 0, 1] == geom.extent[3]
    assert bottom[0, 0, 1] == geom.extent[1]


def test_ramp_reproduces_physical_coordinates(geom):
    report = alignment_report(geom)
    assert report.ok, report.as_dict()
    assert report.valid_fraction == 1.0


def test_every_scale_agrees(geom):
    report = check_scale_consistency(geom)
    for scale, entry in report.items():
        assert entry["max_error"] < 0.5 * geom.resolution, (scale, entry)


def test_outside_queries_are_invalid_and_not_clamped(geom):
    ramp = ramp_map(geom, "x")
    outside = torch.tensor([[[-1.0, -1.0], [99.0, 99.0]]], dtype=torch.float64)
    values, valid = sample_feature_map(ramp, outside, geom)
    assert not bool(valid.any())
    # zero padding, not a border clamp: the value is far from the border coordinate
    border = float(ramp[0, 0, 0, -1])
    assert float(values.max()) < border - 1e-6


def test_ramp_is_not_a_constant():
    from gauge_trajectory_diffusion.utils import MapGeometry

    other = MapGeometry(width=32, height=32, resolution=0.1)
    ramp = ramp_map(other, "y")
    assert float(ramp.max()) - float(ramp.min()) > 3.0
