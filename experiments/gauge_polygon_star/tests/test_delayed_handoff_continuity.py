"""Hand-off continuity (plan v3 10.3): F_{P_m,lam_m}(z_m) == x_tm, multiplier and displacement."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.delayed.gauge_map import forward_map, gauge
from experiments.gauge_polygon_star.delayed.halfspace_ops import HalfspaceSet
from experiments.gauge_polygon_star.delayed.handoff import (
    REASON_LAMBDA,
    REASON_OK,
    handoff,
    max_gauge,
)
from experiments.gauge_polygon_star.delayed.lambda_schedule import (
    handoff_lambda,
    lambda_multiplier,
)


def _polygon(center=(0.0, 0.0), radius=4.0, n_faces=7, batch=1):
    angles = np.arange(n_faces) * (2 * np.pi / n_faces) + 0.13
    normals = np.tile(np.stack([np.cos(angles), np.sin(angles)], axis=1)[None], (batch, 1, 1))
    d = np.full((batch, n_faces), radius)
    return HalfspaceSet(
        normals=normals,
        d=d,
        center=np.tile(np.asarray(center, dtype=np.float64)[None], (batch, 1)),
        mask=np.ones((batch, n_faces), dtype=bool),
    )


def _ring(levels, center=(0.0, 0.0), n=5):
    """One ring of points per level, at radius level * min(d)."""
    hs = _polygon(center=center, batch=len(levels))
    ang = np.linspace(0.0, 2 * np.pi, n, endpoint=False) + 0.31
    d_min = float(hs.d[0].min())
    rows = [
        np.stack([level * d_min * np.cos(ang), level * d_min * np.sin(ang)], axis=1)
        + np.asarray(center)
        for level in levels
    ]
    return np.stack(rows), hs


@pytest.mark.parametrize("levels", [(0.0, 0.3, 0.85), (1.0, 1.7, 3.0), (12.0, 25.0, 40.0)])
def test_forward_of_the_handoff_state_returns_the_physical_state(levels):
    x, hs = _ring(levels)
    ho = handoff(x, hs)
    assert ho.valid.all(), ho.reasons
    back = forward_map(ho.z_m, hs, ho.lam_m)
    err = np.abs(back - x).reshape(len(levels), -1).max(axis=1)
    assert err.max() <= 1e-9
    assert ho.roundtrip_error.max() <= 1e-9
    assert np.array_equal(ho.reasons, np.array([REASON_OK] * len(levels), dtype=object))


def test_the_multiplier_satisfies_the_relative_displacement_bound():
    x, hs = _ring((0.5, 2.0, 6.0))
    ho = handoff(x, hs)
    assert ho.valid.all()
    g = ho.gauge_max
    lam = ho.lam_m
    assert np.allclose(lam, np.maximum(2.0, lambda_multiplier(0.05) * g + 1.0))
    assert np.all(lam > g)
    assert np.allclose(ho.rel_displacement, g / (lam - g), atol=1e-12)
    assert np.all(ho.rel_displacement <= 0.05)


def test_the_handoff_state_sits_inside_the_unit_polygon_of_its_multiplier():
    x, hs = _ring((0.4, 2.5, 9.0))
    ho = handoff(x, hs)
    g_z = gauge(ho.z_m, hs).max(axis=1)
    # g(z) = g(x) * lam / (lam - g(x)): the state moves towards the unit polygon
    expect = ho.gauge_max * ho.lam_m / (ho.lam_m - ho.gauge_max)
    assert np.allclose(g_z, expect, rtol=1e-12)
    # the hand-off state sits inside the lam-level polygon (not necessarily the unit one)
    assert np.all(g_z < ho.lam_m)
    assert np.all(g_z / ho.lam_m < 1.0)


def test_a_multiplier_that_does_not_beat_the_gauge_is_rejected():
    x, hs = _ring((3.0,))
    ho_bad = handoff(x, hs, lam_floor=1.0, delta_lambda=-1e9)
    assert not ho_bad.valid[0]
    assert ho_bad.reasons[0] == REASON_LAMBDA
    assert np.isnan(ho_bad.z_m[0]).all()


def test_non_finite_state_is_reported_not_clipped():
    x, hs = _ring((0.2,))
    x = x.astype(np.float64)
    x[0, 2, 1] = np.nan
    ho = handoff(x, hs)
    assert not ho.valid[0]
    assert np.isnan(ho.z_m[0]).all()


def test_max_gauge_matches_the_pointwise_maximum():
    x, hs = _ring((0.3, 1.2))
    assert np.allclose(max_gauge(x, hs), gauge(x, hs).max(axis=1))


def test_handoff_lambda_floor_and_delta_are_honoured():
    assert handoff_lambda(0.0) == pytest.approx(2.0)
    assert handoff_lambda(1.0) == pytest.approx(lambda_multiplier(0.05) + 1.0)
    assert handoff_lambda(0.0, floor=5.0) == pytest.approx(5.0)
    assert handoff_lambda(1.0, delta=4.0) == pytest.approx(lambda_multiplier(0.05) + 4.0)
