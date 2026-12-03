"""Polygon validation and canonicalisation.

All geometry in this package lives in **canvas pixel coordinates** (float64).
The canvas is ``[0, CANVAS_SIZE] x [0, CANVAS_SIZE]`` with ``CANVAS_SIZE = 128``
as required by the experiment specification.  Whenever a *normalised* quantity
is reported (e.g. a half-space violation bound) it is expressed as
``pixel_quantity / CANVAS_SIZE`` and the code says so explicitly, so geometry,
dataset construction and inference all share one convention.

The module never silently repairs a user polygon: every rejection raises
:class:`PolygonValidationError` with a machine-readable ``reason``.  The only
permitted clean-ups are (a) dropping an explicit closing vertex, (b) dropping
repeated (duplicate) vertices and (c) dropping redundant collinear vertices,
all of which leave the point set of the polygon unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

CANVAS_SIZE: float = 128.0

#: relative tolerance for "three consecutive points are collinear"
REL_TOL_COLLINEAR: float = 1e-9
#: relative tolerance for the convexity test at a vertex
REL_TOL_CONVEX: float = 1e-9
#: absolute duplicate-vertex tolerance in canvas pixels
ABS_TOL_DUPLICATE: float = 1e-6
#: absolute tolerance for staying inside the canvas, in canvas pixels
ABS_TOL_CANVAS: float = 1e-6

MIN_AREA: float = 50.0  # canvas px^2
MIN_INRADIUS: float = 4.0  # canvas px
MAX_EDGES: int = 32  # upper end of the supported 3..32 range


class PolygonValidationError(ValueError):
    """Raised when an input polygon is unacceptable for this experiment."""

    def __init__(self, reason: str, message: str, detail: dict | None = None):
        super().__init__(f"[{reason}] {message}")
        self.reason = reason
        self.message = message
        self.detail = detail or {}

    def as_dict(self) -> dict:
        return {"reason": self.reason, "message": self.message, "detail": self.detail}


@dataclass
class Polygon:
    """A validated, canonicalised convex polygon (counter-clockwise)."""

    vertices: np.ndarray  # (M, 2) float64, CCW
    canvas_size: float = CANVAS_SIZE
    was_reversed: bool = False
    n_duplicates_removed: int = 0
    n_collinear_removed: int = 0
    n_input_vertices: int = 0
    meta: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- basics
    @property
    def m(self) -> int:
        return int(self.vertices.shape[0])

    def area(self) -> float:
        return polygon_area(self.vertices)

    def perimeter(self) -> float:
        return float(np.linalg.norm(self.edge_vectors(), axis=1).sum())

    def centroid(self) -> np.ndarray:
        return self.vertices.mean(axis=0)

    def edge_vectors(self) -> np.ndarray:
        nxt = np.roll(self.vertices, -1, axis=0)
        return nxt - self.vertices

    def as_dict(self) -> dict:
        return {
            "vertices": self.vertices.tolist(),
            "canvas_size": self.canvas_size,
            "edge_count": self.m,
            "area": self.area(),
            "perimeter": self.perimeter(),
            "was_reversed": self.was_reversed,
            "n_duplicates_removed": self.n_duplicates_removed,
            "n_collinear_removed": self.n_collinear_removed,
            "n_input_vertices": self.n_input_vertices,
            **self.meta,
        }

    # ------------------------------------------------------------ half-space
    def to_halfspaces(self):
        from .halfspace import Halfspaces

        return Halfspaces.from_vertices(self.vertices, canvas_size=self.canvas_size)

    def to_gauge(self):
        return self.to_halfspaces().to_gauge()


# --------------------------------------------------------------------------
# primitive geometry
# --------------------------------------------------------------------------
def cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def signed_area(vertices: np.ndarray) -> float:
    v = np.asarray(vertices, dtype=np.float64)
    nxt = np.roll(v, -1, axis=0)
    return 0.5 * float(np.sum(cross2(v, nxt)))


def polygon_area(vertices: np.ndarray) -> float:
    return abs(signed_area(vertices))


def is_ccw(vertices: np.ndarray) -> bool:
    return signed_area(vertices) > 0.0


def _as_vertex_array(vertices: Iterable[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(vertices, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise PolygonValidationError(
            "bad_shape", f"vertices must have shape (M, 2), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise PolygonValidationError(
            "non_finite", "vertices contain NaN or Inf", {"bad_rows": int(np.sum(~np.isfinite(arr).all(axis=1)))}
        )
    return arr


def drop_closing_duplicate(v: np.ndarray) -> tuple[np.ndarray, int]:
    if v.shape[0] > 1 and np.allclose(v[0], v[-1], atol=ABS_TOL_DUPLICATE, rtol=0.0):
        return v[:-1], 1
    return v, 0


def dedupe_consecutive(v: np.ndarray, tol: float = ABS_TOL_DUPLICATE) -> tuple[np.ndarray, int]:
    keep = [0]
    removed = 0
    for i in range(1, v.shape[0]):
        if np.linalg.norm(v[i] - v[keep[-1]]) <= tol:
            removed += 1
        else:
            keep.append(i)
    out = v[keep]
    if out.shape[0] > 2 and np.linalg.norm(out[-1] - out[0]) <= tol:
        out = out[:-1]
        removed += 1
    return out, removed


def remove_collinear(v: np.ndarray, rel_tol: float = REL_TOL_COLLINEAR) -> tuple[np.ndarray, int]:
    """Drop redundant (straight-through) vertices.  Spikes are *not* removed."""
    removed = 0
    cur = v
    changed = True
    while changed and cur.shape[0] > 3:
        changed = False
        keep = []
        m = cur.shape[0]
        for i in range(m):
            prev = cur[(i - 1) % m]
            nxt = cur[(i + 1) % m]
            a = cur[i] - prev
            b = nxt - cur[i]
            na = np.linalg.norm(a)
            nb = np.linalg.norm(b)
            if na <= ABS_TOL_DUPLICATE or nb <= ABS_TOL_DUPLICATE:
                removed += 1
                changed = True
                continue
            sin_angle = abs(cross2(a, b)) / (na * nb)
            if sin_angle <= rel_tol and float(np.dot(a, b)) > 0.0:
                removed += 1
                changed = True
                continue
            keep.append(i)
        if changed:
            cur = cur[keep]
    return cur, removed


def _orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
    return float(cross2(q - p, r - p))


def _on_segment(p: np.ndarray, q: np.ndarray, r: np.ndarray, tol: float = 1e-9) -> bool:
    return (
        min(p[0], r[0]) - tol <= q[0] <= max(p[0], r[0]) + tol
        and min(p[1], r[1]) - tol <= q[1] <= max(p[1], r[1]) + tol
    )


def segments_intersect(p1, p2, p3, p4) -> bool:
    d1 = _orient(p3, p4, p1)
    d2 = _orient(p3, p4, p2)
    d3 = _orient(p1, p2, p3)
    d4 = _orient(p1, p2, p4)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    if abs(d1) <= 1e-12 and _on_segment(p3, p1, p4):
        return True
    if abs(d2) <= 1e-12 and _on_segment(p3, p2, p4):
        return True
    if abs(d3) <= 1e-12 and _on_segment(p1, p3, p2):
        return True
    if abs(d4) <= 1e-12 and _on_segment(p1, p4, p2):
        return True
    return False


def self_intersection_count(vertices: np.ndarray) -> int:
    m = vertices.shape[0]
    count = 0
    for i in range(m):
        a1, a2 = vertices[i], vertices[(i + 1) % m]
        for j in range(i + 1, m):
            if j == i or (j + 1) % m == i or j == (i + 1) % m:
                continue
            b1, b2 = vertices[j], vertices[(j + 1) % m]
            if segments_intersect(a1, a2, b1, b2):
                count += 1
    return count


def convexity_deficit(vertices: np.ndarray) -> tuple[float, int]:
    """For an assumed-CCW polygon: most negative turn (relative) and #bad turns."""
    e = np.roll(vertices, -1, axis=0) - vertices
    e_next = np.roll(e, -1, axis=0)
    norms = np.linalg.norm(e, axis=1) * np.linalg.norm(e_next, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel_cross = cross2(e, e_next) / np.where(norms > 0, norms, np.nan)
    worst = float(np.nanmin(rel_cross)) if np.any(np.isfinite(rel_cross)) else 0.0
    bad = int(np.sum(rel_cross < -REL_TOL_CONVEX))
    return worst, bad


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------
def canonicalize_polygon(
    vertices: Iterable[Sequence[float]],
    canvas_size: float = CANVAS_SIZE,
    min_area: float = MIN_AREA,
    min_inradius: float = MIN_INRADIUS,
    check_convex: bool = True,
    max_edges: int = MAX_EDGES,
) -> Polygon:
    """Validate and canonicalise a convex polygon.

    Raises :class:`PolygonValidationError` for non-finite input, out-of-canvas
    vertices, self-intersection, non-convexity, degenerate area, or a too small
    inscribed circle.  Clockwise input is reversed; duplicate and redundant
    collinear vertices are removed.
    """
    raw = _as_vertex_array(vertices)
    n_input = int(raw.shape[0])

    # canvas containment (before anything else: an outside point is invalid)
    lo = raw.min(axis=0)
    hi = raw.max(axis=0)
    if lo.min() < -ABS_TOL_CANVAS or hi.max() > canvas_size + ABS_TOL_CANVAS:
        raise PolygonValidationError(
            "out_of_canvas",
            f"polygon leaves the [{0}, {canvas_size}] canvas",
            {"min": lo.tolist(), "max": hi.tolist()},
        )

    v, n_close = drop_closing_duplicate(raw)
    v, n_dup = dedupe_consecutive(v)
    if v.shape[0] < 3:
        raise PolygonValidationError(
            "too_few_vertices", f"need >= 3 distinct vertices, got {v.shape[0]}"
        )

    # self-intersection is checked before any orientation/area reasoning: a
    # bow-tie has zero net signed area and would otherwise be mis-diagnosed
    n_self = self_intersection_count(v)
    if n_self > 0:
        raise PolygonValidationError(
            "self_intersecting", f"polygon edges cross {n_self} time(s)"
        )

    # orientation + degeneracy
    was_reversed = False
    if signed_area(v) < 0.0:
        v = v[::-1].copy()
        was_reversed = True
    if abs(signed_area(v)) <= 0.0:
        raise PolygonValidationError("degenerate_area", "polygon area is zero")

    v, n_collinear = remove_collinear(v)
    if v.shape[0] < 3:
        raise PolygonValidationError(
            "too_few_vertices", f"after removing collinear points only {v.shape[0]} remain"
        )
    # removing collinear points cannot change convexity, but re-check orientation
    if signed_area(v) < 0.0:  # pragma: no cover - defensive
        v = v[::-1].copy()
        was_reversed = not was_reversed

    if check_convex:
        worst, bad = convexity_deficit(v)
        if bad:
            raise PolygonValidationError(
                "non_convex",
                f"polygon is not convex ({bad} reflex vertex/vertices)",
                {"worst_relative_cross": worst},
            )

    if v.shape[0] > max_edges:
        raise PolygonValidationError(
            "too_many_edges",
            f"polygon has {v.shape[0]} edges, the supported maximum is {max_edges}",
            {"edge_count": int(v.shape[0]), "max_edges": max_edges},
        )

    area = polygon_area(v)
    if area < min_area:
        raise PolygonValidationError(
            "area_too_small", f"area {area:.4f} px^2 < {min_area} px^2", {"area": area}
        )

    poly = Polygon(
        vertices=v,
        canvas_size=canvas_size,
        was_reversed=was_reversed,
        n_duplicates_removed=n_dup + n_close,
        n_collinear_removed=n_collinear,
        n_input_vertices=n_input,
    )
    hs = poly.to_halfspaces()  # also validates d_j > 0
    if hs.inradius < min_inradius:
        raise PolygonValidationError(
            "inradius_too_small",
            f"Chebyshev radius {hs.inradius:.4f} px < {min_inradius} px",
            {"inradius": hs.inradius, "area": area},
        )
    poly.meta.update(
        {
            "aspect_ratio": aspect_ratio(v),
            "irregularity": irregularity(v),
            "inradius": hs.inradius,
            "compactness": 4.0 * np.pi * area / max(poly.perimeter() ** 2, 1e-12),
        }
    )
    return poly


def _bbox_ratio(vertices: np.ndarray, ang: float) -> tuple[float, float]:
    c, s = np.cos(ang), np.sin(ang)
    rot = np.stack(
        [c * vertices[:, 0] - s * vertices[:, 1], s * vertices[:, 0] + c * vertices[:, 1]], axis=1
    )
    ext = rot.max(axis=0) - rot.min(axis=0)
    return float(ext[0] * ext[1]), float(max(ext) / max(min(ext), 1e-12))


def aspect_ratio(vertices: np.ndarray) -> float:
    """Aspect ratio of the minimum-area enclosing rectangle (>= 1).

    (A minimum-*width* box would return 1.0 for any elongated shape, so the
    minimum-*area* box is used instead.)
    """
    v = np.asarray(vertices, dtype=np.float64)
    best_area, best_ratio = np.inf, 1.0
    for ang in np.linspace(0.0, np.pi, 181):
        area, ratio = _bbox_ratio(v, ang)
        if area < best_area:
            best_area, best_ratio = area, ratio
    # refine around the best angle
    return float(best_ratio)


def irregularity(vertices: np.ndarray) -> float:
    """Coefficient of variation of edge lengths (0 -> regular-ish, higher -> ragged)."""
    e = np.roll(vertices, -1, axis=0) - vertices
    lens = np.linalg.norm(e, axis=1)
    mean = float(lens.mean())
    if mean <= 0:
        return 0.0
    return float(lens.std() / mean)


def project_points_to_polygon(
    vertices: np.ndarray, points: np.ndarray, return_inside: bool = False
):
    """Exact Euclidean projection of points onto a convex polygon.

    Points already inside are returned unchanged (their projection is
    themselves); points outside are moved to the closest boundary point, which
    is the unique minimiser of the Euclidean distance for a closed convex set.
    """
    v = np.asarray(vertices, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    m = v.shape[0]
    a = v[None, :, :]  # (1, M, 2)
    b = np.roll(v, -1, axis=0)[None, :, :]
    ab = b - a
    denom = np.maximum(np.einsum("ij,ij->i", ab[0], ab[0]), 1e-300)[None, :]
    ap = p[:, None, :] - a  # (K, M, 2)
    t = np.clip(np.einsum("kmj,mj->km", ap, ab[0]) / denom, 0.0, 1.0)
    closest = a[0][None, :, :] + t[:, :, None] * ab[0][None, :, :]  # (K, M, 2)
    dist = np.linalg.norm(p[:, None, :] - closest, axis=-1)  # (K, M)
    idx = np.argmin(dist, axis=1)
    proj = closest[np.arange(p.shape[0]), idx]

    e = np.roll(v, -1, axis=0) - v
    inside = np.all(
        (e[None, :, 0] * (p[:, None, 1] - v[None, :, 1])
         - e[None, :, 1] * (p[:, None, 0] - v[None, :, 0])) >= -1e-12,
        axis=1,
    )
    out = np.where(inside[:, None], p, proj)
    if return_inside:
        return out, inside
    return out
