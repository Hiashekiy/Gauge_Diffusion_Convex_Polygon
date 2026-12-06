"""The map term must not inject a non-finite gradient through its masked branch.

The SDF query replaces out-of-map values with an analytic continuation built from
``MapGeometry.outside_distance``.  Interior points sit at distance exactly zero, where
the square root has an infinite derivative; the masked branch still receives a zero
gradient, so zero times infinity used to produce ``nan`` and poison every parameter the
map term touches.  These tests pin the fix with anomaly detection on, which is the only
mode that reports the ``nan`` when it appears instead of when it has already spread.
"""

from __future__ import annotations

import torch

from gauge_trajectory_diffusion.losses.map_collision_loss import map_collision_loss
from gauge_trajectory_diffusion.utils.coordinate_transform import MapGeometry


def _geometry() -> MapGeometry:
    return MapGeometry(width=128, height=128, resolution=0.4)


def test_outside_distance_is_zero_inside_and_exact_outside():
    geom = _geometry()
    inside = torch.tensor([[[10.0, 20.0], [50.0, 50.0]]])
    outside = torch.tensor([[[-5.0, 20.0], [60.0, 20.0]]])
    assert torch.equal(geom.outside_distance(inside), torch.zeros(1, 2))
    assert torch.allclose(geom.outside_distance(outside), torch.tensor([[5.0, 8.8]]), atol=1e-5)


def test_outside_distance_gradient_is_finite_at_zero():
    geom = _geometry()
    xy = torch.tensor([[[10.0, 20.0], [-5.0, 20.0]]], requires_grad=True)
    geom.outside_distance(xy).sum().backward()
    assert torch.isfinite(xy.grad).all()
    assert torch.equal(xy.grad[0, 0], torch.zeros(2))


def test_map_collision_loss_gradient_is_finite_under_anomaly_detection():
    geometry = _geometry()
    mask = torch.ones(1, 128, dtype=torch.bool)
    sdf = torch.full((1, 1, 128, 128), 5.0)
    xy = (torch.rand(1, 128, 2) * 40.0 + 1.0).detach().requires_grad_(True)
    torch.autograd.set_detect_anomaly(True)
    try:
        loss = map_collision_loss(xy, sdf, geometry, 0.35, mask)
        loss.backward()
    finally:
        torch.autograd.set_detect_anomaly(False)
    assert float(loss.detach()) == 0.0
    assert torch.isfinite(xy.grad).all()


def test_map_collision_loss_gradient_is_finite_with_collisions_and_outside_points():
    geometry = _geometry()
    mask = torch.ones(1, 128, dtype=torch.bool)
    sdf = torch.zeros(1, 1, 128, 128)
    points = torch.cat([torch.rand(1, 64, 2) * 40.0 + 1.0, torch.rand(1, 64, 2) * 40.0 + 45.0], dim=1)
    xy = points.detach().requires_grad_(True)
    torch.autograd.set_detect_anomaly(True)
    try:
        loss = map_collision_loss(xy, sdf, geometry, 0.35, mask)
        loss.backward()
    finally:
        torch.autograd.set_detect_anomaly(False)
    assert float(loss.detach()) > 0.0
    assert torch.isfinite(xy.grad).all()
    assert float(xy.grad.abs().max()) > 0.0
