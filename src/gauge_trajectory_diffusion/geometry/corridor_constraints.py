"""Consecutive convex corridors and the point-wise polygons they induce.

The trajectory has ``N`` points, so it spans ``N - 1`` consecutive convex corridors
``C_1 .. C_{N-1}``.  The constraint polygons are built so that *both* endpoints of
segment ``i`` lie in ``C_i``:

    P_1 = C_1,   P_i = C_{i-1} ∩ C_i  (2 <= i <= N-1),   P_N = C_{N-1}.

Since ``C_i`` is convex, ``x_i in P_i`` and ``x_{i+1} in P_{i+1}`` imply the whole
segment lies in ``C_i``; that is the reason the intersected polygons, not the raw
corridors, are what the Gauge map uses for the interior points.

A corridor is stored as a half-space set ``n_j^T x <= b_j`` with unit outward normals,
which makes intersection a concatenation (plus de-duplication of coincident faces) and
needs no polygon clipping.  Redundant faces are harmless for the Gauge map: a redundant
constraint can never be the maximiser of ``n_j^T v / d_j`` at an interior point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gauge_polygon_star.geometry.halfspace import Halfspaces, chebyshev_center
from gauge_polygon_star.geometry.polygon import PolygonValidationError

from .pointwise_gauge import PointwisePolygons

DEFAULT_MIN_INRADIUS = 1e-3
DEDUPE_NORMAL_TOL = 1e-7
DEDUPE_OFFSET_TOL = 1e-7
UNIT_NORMAL_TOL = 1e-6


class CorridorError(ValueError):
    """Raised when corridors are malformed, empty, degenerate or not adjacent."""


@dataclass(frozen=True)
class HalfspaceSet:
    """A convex set ``{x : n_j^T x <= b_j}`` with unit outward normals."""

    normals: np.ndarray  # (J, 2)
    offsets: np.ndarray  # (J,)

    def __post_init__(self) -> None:
        normals = np.asarray(self.normals, dtype=np.float64)
        offsets = np.asarray(self.offsets, dtype=np.float64).reshape(-1)
        if normals.ndim != 2 or normals.shape[1] != 2:
            raise CorridorError(f"normals must be (J, 2), got {normals.shape}")
        if normals.shape[0] < 3:
            raise CorridorError(
                f"a bounded 2-D convex set needs at least 3 half-spaces, got {normals.shape[0]}"
            )
        if offsets.shape[0] != normals.shape[0]:
            raise CorridorError("normals/offsets length mismatch")
        if not np.all(np.isfinite(normals)) or not np.all(np.isfinite(offsets)):
            raise CorridorError("half-space coefficients must be finite")
        norms = np.linalg.norm(normals, axis=1)
        if np.any(np.abs(norms - 1.0) > UNIT_NORMAL_TOL):
            raise CorridorError(
                f"normals must be unit length (max error {float(np.abs(norms - 1).max()):.3e})"
            )
        object.__setattr__(self, "normals", normals)
        object.__setattr__(self, "offsets", offsets)

    # ------------------------------------------------------------- construction
    @classmethod
    def from_vertices(cls, vertices: np.ndarray) -> "HalfspaceSet":
        """Counter-clockwise vertices -> outward half-spaces."""
        hs = Halfspaces.from_vertices(np.asarray(vertices, dtype=np.float64))
        return cls(normals=hs.normals, offsets=hs.offsets)

    @classmethod
    def rectangle(cls, xmin: float, ymin: float, xmax: float, ymax: float) -> "HalfspaceSet":
        if not (xmax > xmin and ymax > ymin):
            raise CorridorError(f"empty rectangle ({xmin}, {ymin})-({xmax}, {ymax})")
        return cls(
            normals=np.array([[-1.0, 0.0], [0.0, -1.0], [1.0, 0.0], [0.0, 1.0]]),
            offsets=np.array([-xmin, -ymin, xmax, ymax]),
        )

    @classmethod
    def from_polygon_arrays(
        cls, center: np.ndarray, normals: np.ndarray, distances: np.ndarray
    ) -> "HalfspaceSet":
        """Rebuild the half-spaces from a centre, the outward normals and the ``d`` vector."""
        c = np.asarray(center, dtype=np.float64).reshape(2)
        n = np.asarray(normals, dtype=np.float64)
        d = np.asarray(distances, dtype=np.float64).reshape(-1)
        return cls(normals=n, offsets=d + n @ c)

    # ------------------------------------------------------------------ basics
    @property
    def num_faces(self) -> int:
        return int(self.normals.shape[0])

    def center_inradius(self) -> tuple[np.ndarray, float]:
        """Chebyshev centre and inradius; raises when the set is empty or degenerate."""
        try:
            center, radius, _status = chebyshev_center(self.normals, self.offsets)
        except PolygonValidationError as exc:  # LP reported infeasible / failed
            raise CorridorError(f"half-space set has no Chebyshev centre: {exc}") from exc
        if not np.all(np.isfinite(center)) or not np.isfinite(radius):
            raise CorridorError("Chebyshev LP returned a non-finite centre or radius")
        if radius <= 0.0:
            raise CorridorError(
                f"half-space intersection is empty or degenerate (inradius {radius:.3e})"
            )
        return center, float(radius)

    def gauge(self, points: np.ndarray, center: np.ndarray | None = None) -> np.ndarray:
        """``max_j n_j^T (x - c) / d_j`` for absolute points ``(..., 2)``."""
        c = self.center_inradius()[0] if center is None else np.asarray(center, dtype=np.float64)
        d = self.offsets - self.normals @ c
        if np.any(d <= 0.0):
            raise CorridorError("centre is not strictly inside the half-space set")
        faces = (np.asarray(points, dtype=np.float64) - c) @ (self.normals / d[:, None]).T
        return faces.max(axis=-1)

    def max_violation(self, points: np.ndarray) -> np.ndarray:
        """``max_j (n_j^T x - b_j)_+``, zero when the point is inside."""
        p = np.asarray(points, dtype=np.float64)
        return np.maximum(p @ self.normals.T - self.offsets, 0.0).max(axis=-1)

    def contains(self, points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        return self.max_violation(points) <= tol

    def intersect(self, other: "HalfspaceSet") -> "HalfspaceSet":
        return intersect_halfspaces(self, other)


def intersect_halfspaces(a: HalfspaceSet, b: HalfspaceSet) -> HalfspaceSet:
    """Intersection of two half-space sets, with coincident faces de-duplicated."""
    normals = np.concatenate([a.normals, b.normals], axis=0)
    offsets = np.concatenate([a.offsets, b.offsets], axis=0)
    keep = np.ones(normals.shape[0], dtype=bool)
    for i in range(normals.shape[0]):
        if not keep[i]:
            continue
        same = (
            (np.linalg.norm(normals[i + 1 :] - normals[i], axis=1) <= DEDUPE_NORMAL_TOL)
            & (np.abs(offsets[i + 1 :] - offsets[i]) <= DEDUPE_OFFSET_TOL)
        )
        keep[i + 1 :] &= ~same
    return HalfspaceSet(normals=normals[keep], offsets=offsets[keep])


def corridor_from_vertices(vertices: np.ndarray) -> HalfspaceSet:
    """Convenience wrapper around :meth:`HalfspaceSet.from_vertices`."""
    return HalfspaceSet.from_vertices(vertices)


@dataclass
class PolygonArrays:
    """Point-wise polygons in the exact layout of the batch interface."""

    centers: np.ndarray  # (N, 2)
    normals: np.ndarray  # (N, Jmax, 2)
    distances: np.ndarray  # (N, Jmax)
    mask: np.ndarray  # (N, Jmax) bool

    def as_torch(self, batch: int = 1) -> PointwisePolygons:
        """Broadcast to ``batch`` samples and return the torch container."""
        import torch

        if batch < 1:
            raise ValueError(f"batch must be >= 1, got {batch}")
        return PointwisePolygons(
            centers=torch.as_tensor(self.centers, dtype=torch.float32).unsqueeze(0).expand(batch, -1, -1),
            normals=torch.as_tensor(self.normals, dtype=torch.float32).unsqueeze(0).expand(batch, -1, -1, -1),
            distances=torch.as_tensor(self.distances, dtype=torch.float32).unsqueeze(0).expand(batch, -1, -1),
            mask=torch.as_tensor(self.mask, dtype=torch.bool).unsqueeze(0).expand(batch, -1, -1),
        )

    def stacked(self, others: list["PolygonArrays"]) -> "PolygonArrays":
        """Stack several samples that share the same ``Jmax``."""
        arrays = [self, *others]
        jmax = self.normals.shape[1]
        for arr in arrays:
            if arr.normals.shape[1] != jmax:
                raise CorridorError(
                    f"cannot stack polygons with different Jmax ({arr.normals.shape[1]} vs {jmax})"
                )
        return PolygonArrays(
            centers=np.stack([a.centers for a in arrays], axis=0),
            normals=np.stack([a.normals for a in arrays], axis=0),
            distances=np.stack([a.distances for a in arrays], axis=0),
            mask=np.stack([a.mask for a in arrays], axis=0),
        )


def polygons_from_halfspaces(
    sets: list[HalfspaceSet],
    *,
    min_inradius: float = DEFAULT_MIN_INRADIUS,
) -> PolygonArrays:
    """One polygon per trajectory point, padded to the widest one."""
    if not sets:
        raise CorridorError("at least one polygon is required")
    centers = []
    normals = []
    distances = []
    for spec in sets:
        center, radius = spec.center_inradius()
        if radius < min_inradius:
            raise CorridorError(
                f"polygon is degenerate: inradius {radius:.3e} < min_inradius {min_inradius:.3e}"
            )
        d = spec.offsets - spec.normals @ center
        if np.any(d <= 0.0):
            raise CorridorError("polygon centre is not strictly inside every half-space")
        centers.append(center)
        normals.append(spec.normals)
        distances.append(d)
    jmax = max(n.shape[0] for n in normals)
    n_points = len(sets)
    padded_normals = np.zeros((n_points, jmax, 2), dtype=np.float64)
    padded_distances = np.full((n_points, jmax), 1.0, dtype=np.float64)
    padded_mask = np.zeros((n_points, jmax), dtype=bool)
    for i, (n, d) in enumerate(zip(normals, distances)):
        j = n.shape[0]
        padded_normals[i, :j] = n
        padded_distances[i, :j] = d
        padded_mask[i, :j] = True
    return PolygonArrays(
        centers=np.stack(centers, axis=0),
        normals=padded_normals,
        distances=padded_distances,
        mask=padded_mask,
    )


def build_pointwise_polygons(
    corridors: list[HalfspaceSet],
    *,
    min_inradius: float = DEFAULT_MIN_INRADIUS,
) -> PolygonArrays:
    """``P_1 = C_1``, ``P_i = C_{i-1} ∩ C_i``, ``P_N = C_{N-1}``."""
    if not corridors:
        raise CorridorError("at least one corridor is required")
    n_points = len(corridors) + 1
    polygons: list[HalfspaceSet] = [corridors[0]]
    for i in range(1, n_points - 1):
        polygons.append(intersect_halfspaces(corridors[i - 1], corridors[i]))
    polygons.append(corridors[-1])
    if len(polygons) != n_points:
        raise CorridorError(
            f"built {len(polygons)} polygons for {len(corridors)} corridors, expected {n_points}"
        )
    return polygons_from_halfspaces(polygons, min_inradius=min_inradius)


def validate_adjacent_shared_corridor(
    points: np.ndarray,
    corridors: list[HalfspaceSet],
    *,
    tol: float = 1e-9,
) -> dict:
    """Check the ``(x_i, x_{i+1}) ⊂ C_i`` relation that makes the polyline safe."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise CorridorError(f"points must be (N, 2), got {pts.shape}")
    if pts.shape[0] != len(corridors) + 1:
        raise CorridorError(
            f"{pts.shape[0]} points need {pts.shape[0] - 1} corridors, got {len(corridors)}"
        )
    worst = []
    for i, corridor in enumerate(corridors):
        worst.append(float(np.max(corridor.max_violation(pts[i : i + 2]))))
    worst_arr = np.asarray(worst)
    return {
        "max_violation": float(worst_arr.max()) if worst_arr.size else 0.0,
        "per_corridor": worst_arr.tolist(),
        "ok": bool(np.all(worst_arr <= tol)),
    }


def broadcast_polygon(spec: HalfspaceSet, n_points: int, *, batch: int = 1) -> PointwisePolygons:
    """The same polygon copied to every trajectory point (guided / generic mode)."""
    if n_points < 1:
        raise CorridorError(f"n_points must be >= 1, got {n_points}")
    arrays = polygons_from_halfspaces([spec] * n_points)
    return arrays.as_torch(batch)
