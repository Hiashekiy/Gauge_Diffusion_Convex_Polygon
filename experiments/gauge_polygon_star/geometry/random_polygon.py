"""Random convex polygon generator ("random points + ConvexHull", per spec 3.1)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull

from .polygon import (
    CANVAS_SIZE,
    MIN_AREA,
    MIN_INRADIUS,
    Polygon,
    PolygonValidationError,
    canonicalize_polygon,
)

TRAIN_EDGE_RANGE = (4, 12)
TEST_EDGE_RANGE = (3, 16)
#: edge counts that the training distribution does not contain (OOD by construction)
UNSEEN_EDGE_COUNTS = (3, 13, 14, 15, 16)


@dataclass
class SamplerSpec:
    """Parameters of one polygon distribution."""

    name: str = "train"
    edge_range: tuple[int, int] = TRAIN_EDGE_RANGE
    n_points_range: tuple[int, int] = (20, 80)
    aspect_range: tuple[float, float] = (1.0, 2.2)
    shear_range: tuple[float, float] = (-0.25, 0.25)
    size_range: tuple[float, float] = (0.35, 0.92)  # fraction of the canvas bbox
    edge_bias: float = 0.0  # 0 = centred, 1 = push against a canvas edge
    max_attempts: int = 400
    extra: dict = field(default_factory=dict)


PROFILES: dict[str, SamplerSpec] = {
    "train": SamplerSpec(name="train"),
    "val": SamplerSpec(name="val"),
    "test": SamplerSpec(
        name="test",
        edge_range=TEST_EDGE_RANGE,
        aspect_range=(1.0, 2.6),
        size_range=(0.30, 0.95),
        edge_bias=0.25,
    ),
    "ood": SamplerSpec(
        name="ood",
        edge_range=(3, 16),
        aspect_range=(2.4, 4.2),
        shear_range=(-0.45, 0.45),
        size_range=(0.25, 0.97),
        edge_bias=0.85,
    ),
}


def _points_in_anisotropic_disk(
    rng: np.random.Generator, n_points: int, aspect: float, shear: float
) -> np.ndarray:
    r = np.sqrt(rng.random(n_points))
    t = rng.random(n_points) * 2.0 * np.pi
    x = r * np.cos(t) * np.sqrt(aspect)
    y = r * np.sin(t) / np.sqrt(aspect)
    x = x + shear * y
    return np.stack([x, y], axis=1)


def _rotate(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]], axis=1)


def _points_convex_position(
    rng: np.random.Generator, m: int, aspect: float, shear: float, jitter: float = 0.22
) -> np.ndarray:
    """``m`` points in (probable) convex position on a jittered anisotropic ellipse.

    Used for small ``m`` (3-6) where a random cloud almost never produces that
    few hull vertices.  Convexity is *not* assumed: the hull is computed and the
    result must survive the validator, otherwise the draw is rejected.
    """
    gaps = rng.uniform(1.0, 2.5, size=m)
    gaps = gaps / gaps.sum() * 2.0 * np.pi
    ang = np.cumsum(gaps) - gaps[0] * 0.0
    rad = 1.0 + jitter * rng.uniform(-1.0, 1.0, size=m)
    x = rad * np.cos(ang) * np.sqrt(aspect)
    y = rad * np.sin(ang) / np.sqrt(aspect)
    x = x + shear * y
    return np.stack([x, y], axis=1)


def _hull_of(points: np.ndarray) -> np.ndarray | None:
    try:
        hull = ConvexHull(points)
    except Exception:
        return None
    return points[hull.vertices]


def sample_polygon_attempt(
    rng: np.random.Generator,
    spec: SamplerSpec,
    canvas_size: float = CANVAS_SIZE,
    min_area: float = MIN_AREA,
    min_inradius: float = MIN_INRADIUS,
) -> tuple[Polygon | None, str, dict]:
    """One draw from the distribution.  Returns (polygon, reason, info)."""
    aspect = float(rng.uniform(*spec.aspect_range))
    shear = float(rng.uniform(*spec.shear_range))
    m_target = int(rng.integers(spec.edge_range[0], spec.edge_range[1] + 1))
    info = {"m_target": m_target}

    verts = None
    if m_target <= 6:
        for _ in range(12):
            cand = _hull_of(_points_convex_position(rng, m_target, aspect, shear))
            if cand is not None and cand.shape[0] == m_target:
                verts = cand
                info["generator"] = "convex_position"
                break
        if verts is None:
            return None, "small_m_not_convex_position", info
    else:
        hi = min(spec.n_points_range[1], m_target * 7 + 6)
        n_points = int(rng.integers(max(spec.n_points_range[0], m_target), max(hi, m_target + 1)))
        pts = _points_in_anisotropic_disk(rng, n_points, aspect, shear)
        hull = _hull_of(pts)
        if hull is None:
            return None, "hull_failed", info
        verts = hull
        info["generator"] = "point_cloud_hull"
        info["n_cloud_points"] = n_points

    info["n_hull_vertices"] = int(verts.shape[0])
    info["aspect_draw"] = aspect
    info["shear_draw"] = shear
    if not (spec.edge_range[0] <= verts.shape[0] <= spec.edge_range[1]):
        return None, "edge_count_out_of_range", {**info, "edge_range": list(spec.edge_range)}

    verts = _rotate(verts, float(rng.uniform(0.0, 2 * np.pi)))
    verts = verts - verts.mean(axis=0)
    ext = verts.max(axis=0) - verts.min(axis=0)
    tau = float(rng.uniform(*spec.size_range))
    scale = tau * canvas_size / max(ext.max(), 1e-12)
    verts = verts * scale

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    span = hi - lo
    low_t = -lo
    high_t = canvas_size - hi
    bias = float(spec.edge_bias)
    if rng.random() < bias:  # push the polygon against one or two canvas edges
        axis = int(rng.integers(0, 2))
        choose_low = rng.random() < 0.5
        t = rng.uniform(low_t, high_t)
        t[axis] = low_t[axis] if choose_low else high_t[axis]
        t = np.clip(t, low_t, high_t)
    else:
        t = np.array([rng.uniform(low_t[i], high_t[i]) if high_t[i] > low_t[i] else low_t[i] for i in range(2)])
    verts = verts + t[None, :]
    # exact canvas clamp (float safety only; the sampler already stays inside)
    verts = np.clip(verts, 0.0, canvas_size)

    try:
        poly = canonicalize_polygon(
            verts, canvas_size=canvas_size, min_area=min_area, min_inradius=min_inradius
        )
    except PolygonValidationError as exc:
        return None, exc.reason, {**info, "detail": exc.detail}
    poly.meta.update(
        {
            "sampler_profile": spec.name,
            "tau": tau,
            "aspect_draw": aspect,
            "shear_draw": shear,
            "edge_bias": bias,
            "span_frac": [float(span[0] / canvas_size), float(span[1] / canvas_size)],
        }
    )
    return poly, "ok", info


def sample_polygon(
    rng: np.random.Generator,
    spec: SamplerSpec,
    canvas_size: float = CANVAS_SIZE,
    min_area: float = MIN_AREA,
    min_inradius: float = MIN_INRADIUS,
    attempts_log: list | None = None,
) -> Polygon | None:
    """Repeated draws until one polygon passes validation (None if it never does)."""
    reasons: list[str] = []
    for _ in range(spec.max_attempts):
        poly, reason, info = sample_polygon_attempt(rng, spec, canvas_size, min_area, min_inradius)
        reasons.append(reason)
        if poly is not None:
            if attempts_log is not None:
                attempts_log.append({"attempts": len(reasons), "reasons": reasons})
            return poly
    if attempts_log is not None:
        attempts_log.append({"attempts": len(reasons), "reasons": reasons, "failed": True})
    return None


def is_iid_like(poly: Polygon, edge_range: tuple[int, int] = TRAIN_EDGE_RANGE) -> bool:
    """Whether a sample falls inside the training distribution's support."""
    meta = poly.meta
    return bool(
        edge_range[0] <= poly.m <= edge_range[1]
        and meta.get("aspect_ratio", 1.0) <= 2.25
        and meta.get("tau", 1.0) <= 0.93
        and meta.get("shear_draw", 0.0) is not None
        and abs(float(meta.get("shear_draw", 0.0))) <= 0.26
        and meta.get("edge_bias", 0.0) <= 0.3
    )
