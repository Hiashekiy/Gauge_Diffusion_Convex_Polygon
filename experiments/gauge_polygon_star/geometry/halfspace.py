"""Half-space representation  P = {x : n_j^T x <= b_j}  and Chebyshev center."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from .polygon import CANVAS_SIZE, PolygonValidationError


@dataclass
class Halfspaces:
    """Unit outward normals, offsets, Chebyshev center and the ``d`` vector."""

    normals: np.ndarray  # (M, 2) unit outward normals
    offsets: np.ndarray  # (M,)   b_j = n_j^T p_j
    center: np.ndarray  # (2,)   Chebyshev center c
    inradius: float  # maximal inscribed radius r_in
    canvas_size: float = CANVAS_SIZE
    lp_status: str = "ok"

    def __post_init__(self) -> None:
        self.normals = np.asarray(self.normals, dtype=np.float64)
        self.offsets = np.asarray(self.offsets, dtype=np.float64).reshape(-1)
        self.center = np.asarray(self.center, dtype=np.float64).reshape(2)
        if self.normals.ndim != 2 or self.normals.shape[1] != 2:
            raise ValueError(f"normals must be (M,2), got {self.normals.shape}")
        if self.normals.shape[0] != self.offsets.shape[0]:
            raise ValueError("normals/offsets length mismatch")

    # ---------------------------------------------------------------- build
    @classmethod
    def from_vertices(cls, vertices: np.ndarray, canvas_size: float = CANVAS_SIZE) -> "Halfspaces":
        v = np.asarray(vertices, dtype=np.float64)
        if v.ndim != 2 or v.shape[1] != 2 or v.shape[0] < 3:
            raise PolygonValidationError("bad_shape", "need an (M>=3, 2) vertex array")
        nxt = np.roll(v, -1, axis=0)
        e = nxt - v
        norm = np.linalg.norm(e, axis=1)
        if np.any(norm <= 0):
            raise PolygonValidationError("degenerate_vertex", "zero-length polygon edge")
        # CCW vertices -> outward unit normal (e_y, -e_x) / ||e||
        normals = np.stack([e[:, 1], -e[:, 0]], axis=1) / norm[:, None]
        offsets = np.einsum("ij,ij->i", normals, v)
        center, radius, status = chebyshev_center(normals, offsets)
        hs = cls(
            normals=normals,
            offsets=offsets,
            center=center,
            inradius=float(radius),
            canvas_size=canvas_size,
            lp_status=status,
        )
        if status != "optimal":
            raise PolygonValidationError(
                "chebyshev_failed", f"Chebyshev LP status {status}", {"lp_status": status}
            )
        if hs.d.min() <= 0:
            raise PolygonValidationError(
                "center_on_boundary",
                "Chebyshev center is not strictly inside the polygon",
                {"min_d": float(hs.d.min())},
            )
        return hs

    # ------------------------------------------------------------- derived
    @property
    def m(self) -> int:
        return int(self.normals.shape[0])

    @property
    def d(self) -> np.ndarray:
        """d_j = b_j - n_j^T c > 0 (distance from center to face j)."""
        return self.offsets - self.normals @ self.center

    def sorted_by_normal_angle(self) -> "Halfspaces":
        ang = np.arctan2(self.normals[:, 1], self.normals[:, 0])
        order = np.argsort(ang, kind="stable")
        return Halfspaces(
            normals=self.normals[order],
            offsets=self.offsets[order],
            center=self.center,
            inradius=self.inradius,
            canvas_size=self.canvas_size,
            lp_status=self.lp_status,
        )

    # --------------------------------------------------------- evaluations
    def signed_margins(self, points: np.ndarray) -> np.ndarray:
        """b_j - n_j^T x, shape (..., M); positive means strictly inside."""
        p = np.asarray(points, dtype=np.float64)
        return self.offsets - p @ self.normals.T

    def max_violation(self, points: np.ndarray) -> np.ndarray | float:
        """max_j (n_j^T x - b_j)_+ , shape (...) (0 when inside)."""
        viol = -self.signed_margins(points)
        return np.maximum(viol, 0.0).max(axis=-1)

    def contains(self, points: np.ndarray, tol: float = 0.0) -> np.ndarray | bool:
        return self.max_violation(points) <= tol

    def gauge(self, points: np.ndarray) -> np.ndarray | float:
        """g_P(x - c) for absolute points x."""
        p = np.asarray(points, dtype=np.float64) - self.center
        return (p @ self.normals.T / self.d).max(axis=-1)

    def ray_distances(
        self, directions: np.ndarray, eps: float = 1e-10, origin: np.ndarray | None = None
    ) -> np.ndarray:
        """r_P(u) = min_{j: n_j^T u > eps} d_j / (n_j^T u) for unit directions u.

        d_j = b_j - n_j^T origin is measured from 'origin' (the Chebyshev center
        when omitted).  A star placed away from the Chebyshev center needs the
        ray distances from its own center, which the 'origin' argument supplies.
        """
        u = np.asarray(directions, dtype=np.float64)
        single = u.ndim == 1
        u2 = u.reshape(-1, 2)
        num = u2 @ self.normals.T  # (K, M)
        safe = num > eps
        if origin is None:
            dist = self.d
        else:
            o = np.asarray(origin, dtype=np.float64).reshape(2)
            dist = self.offsets - self.normals @ o
            if float(dist.min()) <= 0.0:
                raise PolygonValidationError(
                    "origin_outside",
                    "ray origin is not strictly inside the polygon",
                    {"origin": o.tolist(), "min_margin": float(dist.min())},
                )
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(safe, dist[None, :] / np.where(safe, num, 1.0), np.inf)
        r = ratios.min(axis=1)
        if not np.all(np.isfinite(r)):
            raise PolygonValidationError(
                "unbounded_direction",
                "ray did not hit the polygon boundary (unbounded polygon?)",
            )
        return r[0] if single else r

    def to_gauge(self):
        from .gauge import Gauge

        return Gauge(self)

    def as_dict(self) -> dict:
        return {
            "normals": self.normals.tolist(),
            "offsets": self.offsets.tolist(),
            "center": self.center.tolist(),
            "inradius": self.inradius,
            "d": self.d.tolist(),
            "edge_count": self.m,
            "canvas_size": self.canvas_size,
        }


def chebyshev_center(
    normals: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, float, str]:
    """Largest inscribed circle: max r s.t. n_j^T c + r <= b_j (unit normals)."""
    n = np.asarray(normals, dtype=np.float64)
    b = np.asarray(offsets, dtype=np.float64)
    # variables [c_x, c_y, r];  maximise r  <=>  minimise -r
    a_ub = np.hstack([n, np.ones((n.shape[0], 1))])
    res = linprog(
        c=np.array([0.0, 0.0, -1.0]),
        A_ub=a_ub,
        b_ub=b,
        bounds=[(None, None), (None, None), (0.0, None)],
        method="highs",
    )
    if not res.success:
        raise PolygonValidationError(
            "chebyshev_failed", f"Chebyshev LP failed: {res.message}", {"status": res.message}
        )
    center = np.asarray(res.x[:2], dtype=np.float64)
    radius = float(res.x[2])
    return center, radius, "optimal"
