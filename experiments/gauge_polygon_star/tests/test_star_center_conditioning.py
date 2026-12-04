"""Star centre as a conditioning input: new 10-dim globals and the 8-dim legacy layout."""

from __future__ import annotations

import numpy as np

from experiments.gauge_polygon_star.data.dataset import build_condition_single, build_conditions
from experiments.gauge_polygon_star.geometry.polygon import canonicalize_polygon
from experiments.gauge_polygon_star.models.condition_encoder import GLOBAL_FEATURES, N_GLOBAL
from experiments.gauge_polygon_star.tests.synthetic import build_arrays, make_polygons

CANVAS = 128.0
SQUARE = [[20, 20], [100, 20], [100, 100], [20, 100]]


def test_global_feature_layout_ends_with_the_star_centre():
    assert N_GLOBAL == 10
    assert GLOBAL_FEATURES[-2:] == ("star_center_x", "star_center_y")
    assert GLOBAL_FEATURES[:8] == ("center_x", "center_y", "inradius", "edge_frac",
                                   "sin_theta", "cos_theta", "alpha", "area_frac")


def test_star_center_is_appended_to_the_globals():
    arrays = build_arrays(make_polygons(4), seed=5)
    _, _, glob = build_conditions(arrays, CANVAS)
    assert glob.shape[1] == N_GLOBAL
    np.testing.assert_allclose(glob[:, 8], arrays["star_center"][:, 0] / CANVAS, rtol=1e-6)
    np.testing.assert_allclose(glob[:, 9], arrays["star_center"][:, 1] / CANVAS, rtol=1e-6)
    assert np.abs(glob[:, 8:10] - glob[:, 0:2]).max() > 1e-4


def test_dataset_without_star_center_keeps_the_legacy_layout():
    arrays = build_arrays(make_polygons(4), seed=5)
    del arrays["star_center"]
    _, _, glob = build_conditions(arrays, CANVAS)
    assert glob.shape[1] == 8
    np.testing.assert_allclose(glob[:, 0], arrays["gauge_center"][:, 0] / CANVAS, rtol=1e-6)


def test_single_condition_defaults_to_the_chebyshev_centre():
    poly = canonicalize_polygon(np.asarray(SQUARE, dtype=np.float64))
    hs = poly.to_halfspaces()
    cond = build_condition_single(poly, 0.4, 0.6, CANVAS)
    assert cond["globals"].shape == (1, N_GLOBAL)
    np.testing.assert_allclose(cond["globals"][0, 8:10], hs.center / CANVAS, rtol=1e-6)


def test_single_condition_accepts_an_explicit_star_centre():
    poly = canonicalize_polygon(np.asarray(SQUARE, dtype=np.float64))
    cond = build_condition_single(poly, 0.4, 0.6, CANVAS, center=(30.0, 40.0))
    np.testing.assert_allclose(cond["globals"][0, 8:10], [30.0 / CANVAS, 40.0 / CANVAS], rtol=1e-6)
