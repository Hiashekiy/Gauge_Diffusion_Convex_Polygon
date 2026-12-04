"""Star feature extraction tests (plan sections 1.2 and 2).

The fit is checked against synthetic pentagrams *and* against the dataset's own
``star_controls`` / ``gauge_center`` / ``outer_radius`` fields, which is the
"优先使用数据集中已有的参数定义" requirement of section 1.2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.gauge_polygon_star.delayed.config import StarFeatureConfig
from experiments.gauge_polygon_star.delayed.star_features import (
    RHO,
    extract_star_features,
    star_vertices_from_features,
)

REPO = Path(__file__).resolve().parents[3]
DATASET = REPO / "outputs/gauge_polygon_star/data/dataset_20261203_181659/train.npz"


def synthetic_stars(n: int = 16, seed: int = 0, jitter: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    center = rng.uniform(40.0, 88.0, size=(n, 2))
    scale = rng.uniform(8.0, 26.0, n)
    v = star_vertices_from_features(center, theta, scale)
    if jitter > 0.0:
        v = v + rng.normal(scale=jitter, size=v.shape) * scale[:, None, None]
    return v


def test_exact_recovery_on_synthetic_stars():
    rng = np.random.default_rng(3)
    n = 32
    theta = rng.uniform(0.0, 2.0 * np.pi, n)
    center = rng.uniform(30.0, 98.0, size=(n, 2))
    scale = rng.uniform(6.0, 30.0, n)
    v = star_vertices_from_features(center, theta, scale)

    feats = extract_star_features(v)
    assert np.all(feats.valid)
    assert np.allclose(feats.center, center, atol=1e-10)
    assert np.allclose(feats.scale, scale, rtol=1e-12)
    assert np.allclose(feats.sin_theta, np.sin(theta), atol=1e-12)
    assert np.allclose(feats.cos_theta, np.cos(theta), atol=1e-12)
    assert feats.residual.max() < 1e-12
    assert np.allclose(feats.inner_ratio, RHO, rtol=1e-12)


def test_feature_matrix_is_canvas_normalised():
    v = synthetic_stars(4)
    feats = extract_star_features(v)
    m = feats.feature_matrix(128.0)
    assert m.shape == (4, 5)
    assert np.allclose(m[:, 0], feats.center[:, 0] / 128.0)
    assert np.allclose(m[:, 2] ** 2 + m[:, 3] ** 2, 1.0, atol=1e-12)
    assert np.all((m[:, 4] > 0) & (m[:, 4] < 1.0))


def test_index_shift_is_rejected():
    v = synthetic_stars(4)[0]
    shifted = np.roll(v, 1, axis=0)
    feats = extract_star_features(shifted[None])
    assert not feats.valid[0]
    assert feats.reasons[0] in (
        "fit_residual_too_large",
        "vertex_order_violated",
        "inner_ratio_out_of_range",
    )


def test_degenerate_predictions_are_rejected_not_repaired():
    cfg = StarFeatureConfig()
    collapsed = np.zeros((1, 10, 2))
    f = extract_star_features(collapsed, cfg)
    assert not f.valid[0] and f.reasons[0] == "scale_too_small"

    tiny = star_vertices_from_features(np.array([[64.0, 64.0]]), np.array([0.3]), np.array([0.5]))
    assert not extract_star_features(tiny, cfg).valid[0]

    nan = synthetic_stars(1)
    nan[0, 3, 1] = np.nan
    assert not extract_star_features(nan, cfg).valid[0]
    assert extract_star_features(nan, cfg).reasons[0] == "non_finite"

    blurred = synthetic_stars(1) * 0.5 + 0.5  # still a similar shape -> accepted
    assert extract_star_features(blurred, cfg).valid[0]


def test_jitter_tolerance_is_monotone():
    cfg = StarFeatureConfig()
    low = extract_star_features(synthetic_stars(24, seed=1, jitter=0.01), cfg)
    high = extract_star_features(synthetic_stars(24, seed=1, jitter=0.35), cfg)
    assert low.residual.mean() < high.residual.mean()
    assert low.valid.mean() >= high.valid.mean()
    assert cfg.max_fit_residual == pytest.approx(0.60)


@pytest.mark.skipif(not DATASET.exists(), reason="dataset artifacts not present")
def test_recovery_matches_dataset_fields():
    with np.load(DATASET) as data:
        star = data["star_vertices"][:1024]
        center = data["gauge_center"][:1024]
        theta = data["star_controls"][:1024, 0]
        radius = data["outer_radius"][:1024]
    feats = extract_star_features(star)
    assert np.all(feats.valid)
    assert np.abs(feats.center - center).max() < 1e-10
    assert np.abs(np.mod(feats.theta - theta + np.pi, 2 * np.pi) - np.pi).max() < 1e-10
    assert np.abs(feats.scale - radius).max() < 1e-10
