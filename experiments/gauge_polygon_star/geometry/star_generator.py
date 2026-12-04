"""Target pentagram ("five-pointed star") generation inside a convex polygon.

Ten vertices in contour order, alternating outer tips (k even) and inner
notches (k odd):

    phi_k = theta + k*pi/5,  u_k = (cos phi_k, sin phi_k)
    w_k   = 1 if k even else rho,   rho = sin(18deg)/sin(54deg)
    r_P(phi_k) = min_{j : n_j^T u_k > 1e-10} d_j / (n_j^T u_k)
    R     = alpha * min_k r_P(phi_k) / w_k
    s_k   = c + R * w_k * u_k
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .gauge import Gauge
from .polygon import CANVAS_SIZE

RHO: float = float(np.sin(np.deg2rad(18.0)) / np.sin(np.deg2rad(54.0)))  # 0.381966...
RAY_EPS: float = 1e-10


class StarGenerationError(ValueError):
    def __init__(self, reason: str, message: str, detail: dict | None = None):
        super().__init__(f"[{reason}] {message}")
        self.reason = reason
        self.message = message
        self.detail = detail or {}


@dataclass
class StarTarget:
    theta: float
    alpha: float
    rho: float
    outer_radius: float  # R
    vertices: np.ndarray  # (10, 2) canvas coordinates
    ray_distances: np.ndarray  # (10,) r_P(phi_k)
    center: np.ndarray  # (2,)
    gauge_center: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def controls(self) -> np.ndarray:
        return np.array([self.theta, self.alpha, self.rho], dtype=np.float64)

    def outer_mask(self) -> np.ndarray:
        return np.arange(10) % 2 == 0

    def radii(self) -> np.ndarray:
        return np.linalg.norm(self.vertices - self.center, axis=1)

    def outer_radius_measured(self) -> float:
        return float(self.radii()[self.outer_mask()].mean())

    def inner_radius_measured(self) -> float:
        return float(self.radii()[~self.outer_mask()].mean())

    def outline_dense(self, samples_per_edge: int = 20, closed: bool = True) -> np.ndarray:
        """Dense samples along the 10 contour segments (for Chamfer/Hausdorff)."""
        v = self.vertices
        nxt = np.roll(v, -1, axis=0)
        ts = np.linspace(0.0, 1.0, samples_per_edge, endpoint=False)
        pts = []
        for a, b in zip(v, nxt):
            pts.append(a[None, :] + ts[:, None] * (b - a)[None, :])
        out = np.concatenate(pts, axis=0)
        if closed:
            out = np.concatenate([out, v[:1]], axis=0)
        return out

    def interior_points(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Uniform-ish samples inside the (non-convex, star-shaped) outline.

        The outline is star-shaped w.r.t. the center, so a fan triangulation
        from ``center`` covers it exactly.
        """
        v = self.vertices
        k = rng.integers(0, 10, size=n)
        u1 = rng.random(n)
        u2 = rng.random(n)
        flip = u1 + u2 > 1.0
        u1[flip] = 1.0 - u1[flip]
        u2[flip] = 1.0 - u2[flip]
        a = v[k]
        b = v[(k + 1) % 10]
        c = self.center[None, :]
        return c + u1[:, None] * (a - c) + u2[:, None] * (b - c)

    def area(self) -> float:
        v = self.vertices
        nxt = np.roll(v, -1, axis=0)
        return 0.5 * float(np.sum(v[:, 0] * nxt[:, 1] - v[:, 1] * nxt[:, 0]))


def star_directions(theta: float) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(10, dtype=np.float64)
    phi = theta + k * np.pi / 5.0
    u = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    w = np.where((k.astype(int) % 2) == 0, 1.0, RHO)
    return u, w


def generate_star(
    gauge: Gauge,
    theta: float,
    alpha: float,
    min_radius: float = 6.0,
    min_wall_fraction: float = 1e-4,
    center: np.ndarray | None = None,
) -> StarTarget:
    """Build the pentagram for one polygon / (theta, alpha) pair.

    'center' overrides the placement.  By default the star is built at the
    Chebyshev center of P and 'alpha' is the fraction of the largest star that
    fits there; at any other interior point 'alpha' is the fraction of the
    largest star that fits *at that point* for that orientation.
    """
    if not (0.0 <= theta < 2.0 * np.pi):
        theta = float(np.mod(theta, 2.0 * np.pi))
    if not (0.0 < alpha < 1.0):
        raise StarGenerationError("alpha_out_of_range", f"alpha must be in (0,1), got {alpha}")

    if center is None:
        placement = gauge.center.copy()
    else:
        placement = np.asarray(center, dtype=np.float64).reshape(2)
    u, w = star_directions(theta)
    r = gauge.hs.ray_distances(u, eps=RAY_EPS, origin=placement)
    ratio = r / w
    k_min = int(np.argmin(ratio))
    R = float(alpha * ratio[k_min])
    if R < min_radius:
        raise StarGenerationError(
            "star_too_small",
            f"star outer radius {R:.4f} px < {min_radius} px",
            {"R": R, "constraining_index": k_min, "ray_distances": r.tolist()},
        )
    verts = placement[None, :] + R * w[:, None] * u
    star = StarTarget(
        theta=float(theta),
        alpha=float(alpha),
        rho=RHO,
        outer_radius=R,
        vertices=verts,
        ray_distances=r,
        center=placement.copy(),
        gauge_center=gauge.center.copy(),
    )
    star.meta["constraining_index"] = k_min
    star.meta["min_wall_fraction"] = min_wall_fraction
    star.meta["center_offset_px"] = float(np.linalg.norm(placement - gauge.center))
    return star


def star_from_polygon(poly, theta: float, alpha: float, **kwargs) -> StarTarget:
    return generate_star(poly.to_gauge(), theta, alpha, **kwargs)


def star_vertices_for_condition(
    gauge: Gauge, theta: float, alpha: float, min_radius: float = 0.0
) -> np.ndarray:
    return generate_star(gauge, theta, alpha, min_radius=min_radius).vertices


def outline_scale(star: StarTarget, canvas_size: float = CANVAS_SIZE) -> float:
    """Normalised star size (outer radius / canvas) for reporting."""
    return star.outer_radius / canvas_size
