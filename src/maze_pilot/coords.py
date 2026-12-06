"""Coordinate conventions for the maze pilot.

Two frames, each with one definition here:

* the **image frame** indexes the occupancy array directly.  Cell ``(row, col)`` has
  its origin at ``(col * resolution, row * resolution)`` and row grows downwards.
  The PSE adapter and the exact cell traversal work in this frame, because that is
  what the rasterised training data uses;
* the **physical frame** is the one the trajectory network sees.  Cell ``(row, col)``
  is centred at ``(x, y) = ((col + 0.5) * resolution, (height - row - 0.5) *
  resolution)`` and y grows upwards.  This is exactly :class:`MapGeometry` with
  ``origin_x = origin_y = 0``.

Exported datasets use the physical frame.  The conversion is a translation plus a
reflection of y, so half-spaces must transform their normals and offsets as well as
their boundary points.  ``image_to_physical_xy`` and
``image_halfspaces_to_physical`` are the only supported crossings; flipping only a
trajectory silently leaves the map tokens and the convex corridors in another frame.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np


class CoordinateError(ValueError):
    """Raised when a coordinate cannot be interpreted under the project convention."""


def grid_shape(grid: np.ndarray) -> Tuple[int, int]:
    """Return ``(height, width)`` = ``(rows, cols)`` of a 2-D occupancy array."""

    arr = np.asarray(grid)
    if arr.ndim != 2:
        raise CoordinateError(f"occupancy grid must be 2-D, got shape {arr.shape}")
    return int(arr.shape[0]), int(arr.shape[1])


def cell_to_xy(row: float, col: float, resolution: float, origin_xy=(0.0, 0.0)) -> Tuple[float, float]:
    """Image-frame coordinate of cell ``(row, col)``'s top-left reference point."""

    if resolution <= 0:
        raise CoordinateError(f"resolution must be positive, got {resolution!r}")
    return (origin_xy[0] + float(col) * resolution, origin_xy[1] + float(row) * resolution)


def xy_to_cell(x: float, y: float, resolution: float, origin_xy=(0.0, 0.0)) -> Tuple[int, int]:
    """``(row, col)`` of the cell that contains an image-frame point ``(x, y)``.

    Image-frame cells span ``[i - 0.5, i + 0.5) * resolution`` so ``round`` is the
    containing cell, matching ``supercover_ray_cast`` in the ellipse package.
    """

    if resolution <= 0:
        raise CoordinateError(f"resolution must be positive, got {resolution!r}")
    col = int(round((float(x) - origin_xy[0]) / resolution))
    row = int(round((float(y) - origin_xy[1]) / resolution))
    return row, col


def cells_to_xy(cells: Iterable[Sequence[float]], resolution: float) -> np.ndarray:
    """``(N, 2)`` ``[row, col]`` -> ``(N, 2)`` image-frame ``[x, y]``."""

    arr = np.asarray(list(cells), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CoordinateError(f"cells must be (N, 2) [row, col], got shape {arr.shape}")
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 1] * resolution
    out[:, 1] = arr[:, 0] * resolution
    return out


def xy_to_cells(points: np.ndarray, resolution: float) -> np.ndarray:
    """``(N, 2)`` metric ``[x, y]`` -> integer ``[row, col]`` cells."""

    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CoordinateError(f"points must be (N, 2) [x, y], got shape {arr.shape}")
    cols = np.rint(arr[:, 0] / resolution).astype(int)
    rows = np.rint(arr[:, 1] / resolution).astype(int)
    return np.stack([rows, cols], axis=1)


def maze_start_goal_to_metric(start_xy: Sequence[int], goal_xy: Sequence[int], resolution: float):
    """Convert JSON ``[x, y]`` cell indices into metric ``[x, y]`` points."""

    start = np.array(
        [float(start_xy[0]) * resolution, float(start_xy[1]) * resolution], dtype=np.float64
    )
    goal = np.array(
        [float(goal_xy[0]) * resolution, float(goal_xy[1]) * resolution], dtype=np.float64
    )
    return start, goal


def image_to_physical_xy(points, resolution: float, height: int) -> np.ndarray:
    """Map image-frame ``[x, y]`` points to the physical y-up pixel-centre frame."""

    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CoordinateError(f"points must be (N, 2), got shape {arr.shape}")
    if resolution <= 0:
        raise CoordinateError(f"resolution must be positive, got {resolution!r}")
    if int(height) <= 0:
        raise CoordinateError(f"height must be positive, got {height!r}")
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0] + 0.5 * resolution
    out[:, 1] = (float(height) - 0.5) * resolution - arr[:, 1]
    return out


def physical_to_image_xy(points, resolution: float, height: int) -> np.ndarray:
    """Inverse of :func:`image_to_physical_xy`; used to read legacy exports."""

    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CoordinateError(f"points must be (N, 2), got shape {arr.shape}")
    if resolution <= 0:
        raise CoordinateError(f"resolution must be positive, got {resolution!r}")
    if int(height) <= 0:
        raise CoordinateError(f"height must be positive, got {height!r}")
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0] - 0.5 * resolution
    out[:, 1] = (float(height) - 0.5) * resolution - arr[:, 1]
    return out


def image_halfspaces_to_physical(A, b, resolution: float, height: int):
    """Transform ``A x <= b`` from the image frame to the physical frame.

    ``A`` is ``(..., 2)`` and ``b`` is ``(...)``.  A point reflection changes the
    normal to ``(A_x, -A_y)``; substituting the translation into the offset gives
    ``b' = b + n' . t`` with ``t = (0.5 r, (height - 0.5) r)``.
    """

    normals = np.asarray(A, dtype=np.float64)
    offsets = np.asarray(b, dtype=np.float64)
    if normals.shape[-1] != 2:
        raise CoordinateError(f"half-space normals must end in 2, got {normals.shape}")
    if offsets.shape != normals.shape[:-1]:
        raise CoordinateError(
            f"half-space offsets {offsets.shape} do not match normals {normals.shape[:-1]}"
        )
    if resolution <= 0 or int(height) <= 0:
        raise CoordinateError("resolution and height must be positive")
    t = np.array([0.5 * resolution, (float(height) - 0.5) * resolution])
    new_normals = normals.copy()
    new_normals[..., 1] *= -1.0
    new_offsets = offsets + np.einsum("...c,c->...", new_normals, t)
    return new_normals, new_offsets


def physical_halfspaces_to_image(A, b, resolution: float, height: int):
    """Inverse of :func:`image_halfspaces_to_physical`."""

    normals = np.asarray(A, dtype=np.float64)
    offsets = np.asarray(b, dtype=np.float64)
    if normals.shape[-1] != 2 or offsets.shape != normals.shape[:-1]:
        raise CoordinateError("half-space arrays must have shapes (..., 2) and (...)")
    t = np.array([0.5 * resolution, (float(height) - 0.5) * resolution])
    new_normals = normals.copy()
    new_normals[..., 1] *= -1.0
    # The inverse subtracts n' . t (the physical normal dotted with the translation),
    # not the already-reflected image normal.
    new_offsets = offsets - np.einsum("...c,c->...", normals, t)
    return new_normals, new_offsets


def physical_extent(width: int, height: int, resolution: float):
    """``(xmin, ymin, xmax, ymax)`` of the physical pixel-centre frame."""

    return (0.0, 0.0, float(width) * resolution, float(height) * resolution)


def assert_point_in_cell(point_xy: Sequence[float], cell: Sequence[int], resolution: float) -> None:
    """Raise :class:`CoordinateError` when ``point_xy`` is not inside ``cell``."""

    row, col = xy_to_cell(point_xy[0], point_xy[1], resolution)
    if (row, col) != (int(cell[0]), int(cell[1])):
        raise CoordinateError(
            f"point {tuple(float(v) for v in point_xy)} maps to cell {(row, col)} "
            f"not {tuple(int(v) for v in cell)}"
        )


def arc_length_resample(points: np.ndarray, count: int) -> np.ndarray:
    """Resample a polyline to ``count`` points equally spaced in arc length.

    The first and last points are preserved exactly (they are the sample
    endpoints) and the result is guaranteed to lie on the input polyline.
    """

    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CoordinateError(f"points must be (N, 2), got shape {arr.shape}")
    if count < 2:
        raise CoordinateError(f"count must be >= 2, got {count}")
    if arr.shape[0] < 2:
        raise CoordinateError("cannot resample a polyline with fewer than 2 points")

    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 1e-12:
        return np.repeat(arr[:1], count, axis=0)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, count)
    index = np.clip(np.searchsorted(cumulative, targets, side="right") - 1, 0, len(seg) - 1)
    span = np.maximum(cumulative[index + 1] - cumulative[index], 1e-12)
    weight = (targets - cumulative[index]) / span
    out = arr[index] + weight[:, None] * (arr[index + 1] - arr[index])
    out[0] = arr[0]
    out[-1] = arr[-1]
    return out
