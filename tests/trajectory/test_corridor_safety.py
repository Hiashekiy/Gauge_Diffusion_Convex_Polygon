"""16.7 — convex corridors: adjacent intersections, containment, and segment safety."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gauge_trajectory_diffusion.data.synthetic import make_synthetic_map
from gauge_trajectory_diffusion.data.trajectory_interface import build_trajectory_sample
from gauge_trajectory_diffusion.evaluation.geometry_validation import (
    _segment_points,
    validate_trajectory,
)
from gauge_trajectory_diffusion.geometry.corridor_constraints import (
    CorridorError,
    HalfspaceSet,
    intersect_halfspaces,
    polygons_from_halfspaces,
)
from gauge_trajectory_diffusion.utils import MapGeometry


def _sample(num_points: int = 24, half_width: float = 0.3):
    geom = MapGeometry(width=64, height=64, resolution=0.05)
    xmin, ymin, xmax, ymax = geom.extent
    y = 0.5 * (ymin + ymax)
    gt = np.array([[xmin + 0.3, y], [xmax - 0.3, y]], dtype=np.float64)
    sample = build_trajectory_sample(
        gt, num_points=num_points, half_width=half_width, overlap=0.5 * half_width
    )
    occ, sdf = make_synthetic_map(height=geom.height, width=geom.width, resolution=geom.resolution)
    return sample, sdf, geom


def test_adjacent_corridors_intersect():
    sample, _sdf, _geom = _sample()
    assert len(sample.corridors) == sample.trajectory.shape[0] - 1
    for i in range(len(sample.corridors) - 1):
        overlap = intersect_halfspaces(sample.corridors[i], sample.corridors[i + 1])
        _center, radius = overlap.center_inradius()
        assert radius > 1e-3, f"corridors {i} and {i + 1} intersect only in a degenerate set"


def test_point_polygons_are_the_adjacent_intersections():
    sample, _sdf, _geom = _sample()
    self_ = sample.polygons
    n = self_.centers.shape[0]
    for i in range(n):
        faces = [
            (self_.normals[i, j], self_.distances[i, j])
            for j in range(self_.mask.shape[1])
            if bool(self_.mask[i, j])
        ]
        expected = None if i == 0 else sample.corridors[i - 1]
        other = sample.corridors[i] if i < len(sample.corridors) else None
        for spec in (expected, other):
            if spec is None:
                continue
            for normal, offset in zip(spec.normals, spec.offsets):
                assert any(
                    np.allclose(normal, face_n, atol=1e-9)
                    and np.allclose(offset - normal @ self_.centers[i], d, atol=1e-7)
                    for face_n, d in faces
                )


def test_safe_sample_passes_every_check():
    sample, sdf, geom = _sample()
    report = validate_trajectory(
        sample.trajectory,
        sample.polygons.as_torch(batch=1),
        sample.corridors,
        sample.start_goal,
        sdf,
        geom,
    )
    assert report.ok, report.as_dict()
    assert report.points_inside and report.segments_inside and report.collision_free


def test_point_outside_its_polygon_is_rejected():
    sample, sdf, geom = _sample()
    trajectory = sample.trajectory.copy()
    trajectory[5] = trajectory[5] + np.array([0.0, 4.0 * (geom.extent[3] - geom.extent[1])])
    report = validate_trajectory(
        trajectory,
        sample.polygons.as_torch(batch=1),
        sample.corridors,
        sample.start_goal,
        sdf,
        geom,
    )
    assert not report.ok
    assert not report.points_inside
    assert any("outside their polygon" in issue for issue in report.issues)


def test_endpoint_perturbation_is_rejected():
    sample, sdf, geom = _sample()
    trajectory = sample.trajectory.copy()
    trajectory[-1] = trajectory[-1] + np.array([0.01, 0.0])
    report = validate_trajectory(
        trajectory,
        sample.polygons.as_torch(batch=1),
        sample.corridors,
        sample.start_goal,
        sdf,
        geom,
    )
    assert not report.endpoints_ok
    assert any("start/goal" in issue for issue in report.issues)


def test_convex_corridor_keeps_any_interior_segment_inside():
    corridor = HalfspaceSet.rectangle(0.0, 0.0, 1.0, 1.0)
    a = np.array([0.05, 0.05])
    b = np.array([0.95, 0.95])
    dense = _segment_points(a, b, 16)
    assert float(np.max(corridor.max_violation(dense))) <= 1e-12


def test_segment_leaving_the_corridor_is_detected():
    corridor = HalfspaceSet.rectangle(0.0, 0.0, 1.0, 1.0)
    a = np.array([0.05, 0.5])
    b = np.array([2.0, 0.5])
    dense = _segment_points(a, b, 8)
    assert float(np.max(corridor.max_violation(dense))) > 0.5


def test_empty_intersection_is_rejected():
    left = HalfspaceSet.rectangle(0.0, 0.0, 1.0, 1.0)
    right = HalfspaceSet.rectangle(2.0, 0.0, 3.0, 1.0)
    overlap = intersect_halfspaces(left, right)
    with pytest.raises(CorridorError):
        overlap.center_inradius()
    with pytest.raises((CorridorError, ValueError)):
        polygons_from_halfspaces([left, overlap, right])
