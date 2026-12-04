"""Random star placement tests (star decoupled from the polygon centre)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.gauge_polygon_star.data import generate_dataset as gd
from experiments.gauge_polygon_star.geometry.halfspace import Halfspaces
from experiments.gauge_polygon_star.geometry.polygon import (
    PolygonValidationError,
    canonicalize_polygon,
)
from experiments.gauge_polygon_star.geometry.random_polygon import PROFILES, sample_polygon
from experiments.gauge_polygon_star.geometry.star_generator import (
    StarGenerationError,
    generate_star,
    star_directions,
)
from experiments.gauge_polygon_star.geometry.star_placement import (
    StarPlacementSpec,
    sample_interior_point,
    sample_star,
)

SQUARE = [[20.0, 20.0], [100.0, 20.0], [100.0, 100.0], [20.0, 100.0]]


@pytest.fixture(scope="module")
def square():
    poly = canonicalize_polygon(SQUARE)
    return poly, poly.to_halfspaces(), poly.to_gauge()


def test_ray_distances_origin_defaults_to_chebyshev(square):
    _, hs, _ = square
    u = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    assert np.allclose(hs.ray_distances(u), hs.ray_distances(u, origin=hs.center))


def test_ray_distances_from_offset_origin(square):
    _, hs, _ = square
    origin = np.array([40.0, 40.0])
    u = np.array([[1.0, 0.0], [0.0, 1.0], [np.sqrt(0.5), np.sqrt(0.5)]])
    r = hs.ray_distances(u, origin=origin)
    assert r[0] == pytest.approx(60.0)
    assert r[1] == pytest.approx(60.0)
    assert r[2] == pytest.approx(60.0 * np.sqrt(2.0))


def test_ray_distances_origin_outside_rejected(square):
    _, hs, _ = square
    with pytest.raises(PolygonValidationError, match="origin_outside"):
        hs.ray_distances(np.array([[1.0, 0.0]]), origin=np.array([10.0, 10.0]))


def test_generate_star_default_center_is_chebyshev(square):
    _, hs, gauge = square
    star = generate_star(gauge, 0.3, 0.7)
    assert np.array_equal(star.center, gauge.center)
    assert star.meta["center_offset_px"] == 0.0
    assert star.meta["constraining_index"] >= 0
    assert np.all(hs.signed_margins(star.vertices) >= -1e-9)


def test_generate_star_at_offset_center(square):
    _, hs, gauge = square
    center = np.array([40.0, 55.0])
    star = generate_star(gauge, 1.1, 0.5, center=center)
    assert np.allclose(star.center, center)
    assert np.allclose(star.vertices.mean(axis=0), center, atol=1e-12)
    assert np.all(hs.signed_margins(star.vertices) >= -1e-9)
    assert star.meta["center_offset_px"] == pytest.approx(np.linalg.norm(center - gauge.center))
    u, w = star_directions(star.theta)
    expected = star.alpha * float(np.min(hs.ray_distances(u, origin=center) / w))
    assert star.outer_radius == pytest.approx(expected)


def test_generate_star_near_wall_is_rejected(square):
    _, _, gauge = square
    with pytest.raises(StarGenerationError, match="star_too_small"):
        generate_star(gauge, 0.0, 0.9, min_radius=6.0, center=np.array([21.0, 60.0]))


def test_sample_interior_point_respects_clearance(square):
    _, hs, _ = square
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = sample_interior_point(rng, hs, min_clearance=10.0)
        assert p is not None
        assert float(np.min(hs.signed_margins(p))) >= 10.0


def test_sample_star_random_placement_inside(square):
    _, hs, gauge = square
    rng = np.random.default_rng(1)
    spec = StarPlacementSpec(min_radius=4.0)
    radii = []
    offsets = []
    for _ in range(60):
        star = sample_star(rng, gauge, spec)
        assert np.all(hs.signed_margins(star.vertices) >= -1e-9)
        assert star.outer_radius >= spec.min_radius
        assert spec.alpha_range[0] <= star.alpha <= spec.alpha_range[1]
        assert spec.theta_range[0] <= star.theta <= spec.theta_range[1]
        radii.append(star.outer_radius)
        offsets.append(float(np.linalg.norm(star.center - gauge.center)))
    radii = np.asarray(radii)
    offsets = np.asarray(offsets)
    # size varies at a fixed polygon, centre is not pinned to the Chebyshev centre
    assert radii.std() / radii.mean() > 0.15
    assert radii.max() / radii.min() > 1.8
    assert np.median(offsets) > 0.4 * hs.inradius
    assert offsets.max() > 1.0 * hs.inradius
    assert float(np.mean(offsets > 1e-6)) > 0.99


def test_sample_star_fixed_center(square):
    _, _, gauge = square
    rng = np.random.default_rng(2)
    center = np.array([35.0, 70.0])
    star = sample_star(rng, gauge, StarPlacementSpec(), center=center)
    assert np.allclose(star.center, center)
    assert star.meta["placement"]["center_mode"] == "fixed"


def test_sample_star_reports_unplaceable_polygon():
    tiny = canonicalize_polygon([[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [0.0, 8.0]])
    gauge = tiny.to_gauge()
    rng = np.random.default_rng(3)
    spec = StarPlacementSpec(min_radius=20.0, max_center_tries=8, max_attempts=2)
    with pytest.raises(StarGenerationError, match="no_interior_point"):
        sample_star(rng, gauge, spec)


def test_placement_spec_validation():
    with pytest.raises(ValueError, match="alpha_range"):
        StarPlacementSpec(alpha_range=(0.0, 0.5))
    with pytest.raises(ValueError, match="alpha_range"):
        StarPlacementSpec(alpha_range=(0.7, 0.2))
    with pytest.raises(ValueError, match="theta_range"):
        StarPlacementSpec(theta_range=(2.0, 1.0))
    with pytest.raises(ValueError, match="min_radius"):
        StarPlacementSpec(min_radius=-1.0)


def test_build_polygon_stars_shares_one_polygon():
    records, reasons = gd.build_polygon_stars(
        12345, PROFILES["train"], stars_per_polygon=(3, 3)
    )
    assert len(records) == 3, reasons
    assert len({r["polygon_id"] for r in records}) == 1
    assert [int(r["star_index"]) for r in records] == [0, 1, 2]
    for rec in records:
        assert np.array_equal(rec["polygon_vertices"], records[0]["polygon_vertices"])
        assert rec["latent_vertices"].shape == (10, 2)
        assert np.all(np.isfinite(rec["latent_vertices"]))
        assert float(rec["min_gauge_complement"]) >= gd.MIN_GAUGE_COMPLEMENT - 1e-12
        assert float(rec["max_latent_norm"]) <= gd.MAX_LATENT_NORM
    centers = np.stack([r["star_center"] for r in records])
    assert not np.allclose(centers[0], centers[1])


def test_generate_split_groups_rows_by_polygon():
    arrays, meta = gd.generate_split("unit", 24, 777, "train", verbose=False)
    n = meta["n_samples"]
    assert 24 <= n <= 24 + gd.STARS_PER_POLYGON[1] - 1
    assert meta["placement"] == "random_interior_center"
    assert 1 <= meta["n_polygons"] < n
    ids = arrays["polygon_id"]
    assert len(np.unique(ids)) == meta["n_polygons"]
    for pid in np.unique(ids):
        rows = np.flatnonzero(ids == pid)
        assert np.allclose(arrays["polygon_vertices"][rows], arrays["polygon_vertices"][rows[0]])
        assert np.array_equal(arrays["star_index"][rows], np.arange(len(rows)))
    assert arrays["star_center"].shape == (n, 2)
    assert np.all(np.isfinite(arrays["latent_vertices"]))
    assert np.all(arrays["min_gauge_complement"] >= gd.MIN_GAUGE_COMPLEMENT - 1e-12)
    dec = meta["decoupling"]
    assert dec["star_center_offset_px"]["p50"] > 0.0
    assert np.isfinite(dec["corr_center_x"]) and np.isfinite(dec["corr_center_y"])


def test_random_polygon_stars_stay_inside():
    rng = np.random.default_rng(11)
    spec = StarPlacementSpec()
    checked = 0
    while checked < 12:
        poly = sample_polygon(rng, PROFILES["train"])
        if poly is None:
            continue
        hs, gauge = poly.to_halfspaces(), poly.to_gauge()
        bbox = np.stack([poly.vertices.min(axis=0), poly.vertices.max(axis=0)])
        try:
            star = sample_star(rng, gauge, spec, bbox=bbox)
        except StarGenerationError:
            continue
        assert np.all(hs.signed_margins(star.vertices) >= -1e-9)
        assert star.outer_radius >= spec.min_radius
        checked += 1
