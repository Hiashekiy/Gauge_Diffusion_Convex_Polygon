"""Training label invertibility (plan v3 4.5 / 10.5): every label is Gauge-encodable."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.delayed.config import PolygonGeneratorConfig
from experiments.gauge_polygon_star.delayed.gauge_map import forward_map, gauge, inverse_map
from experiments.gauge_polygon_star.delayed.polygon_generator import generate_polygons
from experiments.gauge_polygon_star.delayed.star_features import extract_star_features


def _star(center=(64.0, 64.0), outer=20.0, inner=9.0, rotation=0.0, n=5):
    ang = rotation + np.arange(n) * (2 * np.pi / n)
    pts = []
    for i in range(n):
        pts.append((outer, ang[i]))
        pts.append((inner, ang[i] + np.pi / n))
    radii = np.array([r for r, _ in pts])
    angles = np.array([a for _, a in pts])
    return np.stack(
        [center[0] + radii * np.cos(angles), center[1] + radii * np.sin(angles)], axis=1
    )


def _pair(n=8, pred_scale=1.0, gt_scale=1.05):
    pred = np.stack([_star(rotation=0.4 * i, outer=20.0 * pred_scale) for i in range(n)])
    gt = np.stack([_star(rotation=0.4 * i, outer=20.0 * gt_scale) for i in range(n)])
    return pred, gt


def _labels(pred, gt, rho, gamma=0.85):
    feats = extract_star_features(pred)
    batch = generate_polygons(
        pred, feats, np.random.default_rng(0), PolygonGeneratorConfig(), rho_cal=rho
    )
    g = gauge(gt, batch.hs).max(axis=1)
    return batch, g


def test_without_a_calibration_margin_the_labels_are_not_encodable():
    pred, gt = _pair(gt_scale=1.2)
    batch, g = _labels(pred, gt, rho=0.0)
    assert batch.valid.all()
    assert np.all(g > 1.0)  # the plan explicitly forbids pretending this is fine


def test_a_calibrated_margin_makes_every_label_encodable():
    pred, gt = _pair(gt_scale=1.2)
    batch, g = _labels(pred, gt, rho=3.0)
    assert batch.valid.all()
    assert np.all(g <= 0.85 + 1e-9)
    z, ok = inverse_map(gt, batch.hs, 1.0)
    assert np.all(ok)
    assert np.allclose(forward_map(z, batch.hs, 1.0), gt, atol=1e-9)


def test_the_required_margin_is_monotone_in_the_label_size():
    pred, _ = _pair(gt_scale=1.0)
    needs = []
    for scale in (1.05, 1.15, 1.3):
        _, gt = _pair(gt_scale=scale)
        rho = 0.0
        while True:
            _, g = _labels(pred, gt, rho=rho)
            if np.all(g <= 0.85):
                needs.append(rho)
                break
            rho += 0.1
            assert rho < 40.0
    assert needs[0] <= needs[1] <= needs[2]


def test_the_inverse_of_an_encodable_label_round_trips():
    pred, gt = _pair(gt_scale=1.1)
    batch, g = _labels(pred, gt, rho=1.5)
    assert np.all(g <= 0.85)
    z, ok = inverse_map(gt, batch.hs, 1.0)
    assert np.all(ok)
    err = np.abs(forward_map(z, batch.hs, 1.0) - gt).reshape(len(gt), -1).max(axis=1)
    assert err.max() <= 1e-9


def test_labels_never_use_degenerate_polygons():
    pred, gt = _pair(gt_scale=1.05)
    batch, g = _labels(pred, gt, rho=1.0)
    assert np.all(batch.n_faces >= 5)
    assert np.all(batch.inradius > 0.0)
