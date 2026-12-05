"""Point-wise Gauge geometry (spec 16.1)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gauge_polygon_star.geometry.gauge import Gauge, InverseMapDomainError
from gauge_polygon_star.geometry.halfspace import Halfspaces

from gauge_trajectory_diffusion.geometry.corridor_constraints import HalfspaceSet, broadcast_polygon
from gauge_trajectory_diffusion.geometry.pointwise_gauge import (
    INVERSE_ERRORS,
    PointwisePolygons,
    forward,
    gauge_values,
    inverse,
)
from tests.trajectory.conftest import stack_pointwise

TOL = 1e-5


def _rect(xmin, ymin, xmax, ymax, n_points=16) -> PointwisePolygons:
    return broadcast_polygon(HalfspaceSet.rectangle(xmin, ymin, xmax, ymax), n_points)


def _points(n, seed=0, lo=0.8, hi=2.4):
    gen = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand((1, n, 2), generator=gen, dtype=torch.float32)


@pytest.mark.parametrize("num_points", [128, 256])
def test_roundtrip_each_point_uses_its_own_polygon(num_points):
    polys = stack_pointwise(
        [
            _rect(0.2, 0.2, 3.0, 3.0, 1),
            _rect(0.5, 0.1, 3.4, 2.6, 1),
            _rect(0.0, 0.4, 2.8, 3.2, 1),
        ]
        * (num_points // 3 + 1)
    )
    polys = PointwisePolygons(
        centers=polys.centers[:, :num_points],
        normals=polys.normals[:, :num_points],
        distances=polys.distances[:, :num_points],
        mask=polys.mask[:, :num_points],
    )
    z = _points(num_points)
    x = forward(z, polys, lam=1.0)
    back = inverse(x, polys, lam=1.0)
    torch.testing.assert_close(back, z, atol=TOL, rtol=1e-4)
    assert float(gauge_values(x, polys).max()) <= 1.0 + TOL

    for index in (0, 1, 2, num_points - 1):
        single = PointwisePolygons(
            centers=polys.centers[:, index : index + 1],
            normals=polys.normals[:, index : index + 1],
            distances=polys.distances[:, index : index + 1],
            mask=polys.mask[:, index : index + 1],
        )
        x_single = forward(z[:, index : index + 1], single, lam=1.0)
        torch.testing.assert_close(x_single, x[:, index : index + 1], atol=1e-7, rtol=0)


def test_static_map_matches_reference_halfspaces():
    spec = HalfspaceSet.rectangle(0.2, 0.2, 3.0, 3.0)
    polys = broadcast_polygon(spec, 32)
    vertices = np.array([[0.2, 0.2], [3.0, 0.2], [3.0, 3.0], [0.2, 3.0]])
    reference = Gauge(Halfspaces.from_vertices(vertices))
    z = _points(32, seed=4).numpy()
    got = gauge_values(torch.as_tensor(z), polys).numpy()
    expected = np.array([reference.gauge_points(row) for row in z[0]])
    np.testing.assert_allclose(got[0], expected, rtol=1e-6, atol=1e-6)


def test_expansion_relation_and_large_lambda_limit():
    polys = _rect(0.2, 0.2, 3.0, 3.0, 24)
    z = _points(24, seed=2)
    lam = 3.0
    g = gauge_values(z, polys)
    x = forward(z, polys, lam=lam)
    gx = gauge_values(x, polys)
    torch.testing.assert_close(gx, lam * g / (lam + g), atol=1e-6, rtol=1e-5)
    assert float(gx.max()) < 1.0

    near_identity = forward(z, polys, lam=1e8)
    torch.testing.assert_close(near_identity, z, atol=1e-4, rtol=1e-6)


def test_padding_faces_are_ignored():
    base = _rect(0.2, 0.2, 3.0, 3.0, 8)
    j = base.num_faces
    pad = 2
    normals = torch.zeros(1, 8, j + pad, 2)
    distances = torch.ones(1, 8, j + pad)
    mask = torch.zeros(1, 8, j + pad, dtype=torch.bool)
    normals[:, :, :j] = base.normals
    distances[:, :, :j] = base.distances
    mask[:, :, :j] = base.mask
    padded = PointwisePolygons(
        centers=base.centers, normals=normals, distances=distances, mask=mask
    )
    z = _points(8, seed=5)
    torch.testing.assert_close(gauge_values(z, padded), gauge_values(z, base), atol=1e-7, rtol=0)
    torch.testing.assert_close(forward(z, padded, 2.5), forward(z, base, 2.5), atol=1e-7, rtol=0)


def test_inverse_outside_domain_raises():
    polys = _rect(0.2, 0.2, 3.0, 3.0, 4)
    outside = torch.tensor([[[9.0, 9.0], [1.0, 1.0], [1.2, 1.2], [1.3, 1.4]]])
    with pytest.raises(INVERSE_ERRORS):
        inverse(outside, polys, lam=1.0)
    inside = torch.tensor([[[1.0, 1.0], [1.2, 1.2], [1.3, 1.4], [1.1, 1.5]]])
    inverse(inside, polys, lam=1.0)


def test_inverse_error_type_is_shared_with_static_gauge():
    assert InverseMapDomainError in INVERSE_ERRORS


def test_ray_approaches_boundary_as_radius_grows():
    polys = _rect(0.0, 0.0, 2.0, 2.0, 1)
    center = torch.tensor([[[1.0, 1.0]]])
    values = []
    for track in (1.0, 10.0, 1e4):
        ray = center + torch.tensor([[[track, 0.0]]])
        g = float(gauge_values(forward(ray, polys, lam=1.0), polys)[0, 0])
        values.append(g)
        assert g < 1.0
    assert values == sorted(values)
    assert values[-1] == pytest.approx(1.0, abs=1e-3)
