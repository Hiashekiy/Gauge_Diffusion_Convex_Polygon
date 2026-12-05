"""8-connected A* search on the maze grid, with corner-cut prevention.

The search works in cell indices ``(row, col)``; metric conversion happens in
:mod:`maze_pilot.coords`.  A diagonal move is only allowed when both orthogonal
neighbours are free, so a path can never squeeze between two diagonally touching
obstacles -- a move that looks valid on a 4-neighbour raster but cuts a wall
corner in the continuous world.

The second path for a pair is produced by adding a small deterministic penalty to
each cell's entry cost (a "route perturbation"), then keeping it only when it stays
within the length budget and differs enough from the first path.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import SearchConfig

_MOVES_8 = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)
_MOVES_4 = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0))


class SearchError(RuntimeError):
    """Raised when no admissible path exists or a path fails validation."""


@dataclass
class PathResult:
    cells: np.ndarray  # (N, 2) int [row, col]
    cost: float
    length_m: float
    variant: int
    tie_break_seed: int
    expanded: int
    penalty_strength: float = 0.0

    @property
    def num_cells(self) -> int:
        return int(self.cells.shape[0])


def _hash01(row: int, col: int, seed: int) -> float:
    """Deterministic pseudo-random value in ``[0, 1)`` for one cell."""

    h = (int(row) * 73856093) ^ (int(col) * 19349663) ^ (int(seed) * 83492791)
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFF) / float(0x1000000)


def octile_heuristic(row: int, col: int, goal_row: int, goal_col: int) -> float:
    dr = abs(row - goal_row)
    dc = abs(col - goal_col)
    return float(max(dr, dc) + (math.sqrt(2.0) - 1.0) * min(dr, dc))


def _neighbours(row: int, col: int, blocked: np.ndarray, connectivity: int):
    moves = _MOVES_8 if connectivity == 8 else _MOVES_4
    h, w = blocked.shape
    for dr, dc, cost in moves:
        nr, nc = row + dr, col + dc
        if not (0 <= nr < h and 0 <= nc < w):
            continue
        if blocked[nr, nc]:
            continue
        if dr != 0 and dc != 0:
            # both orthogonal cells must be free: no corner cutting
            if blocked[row, nc] or blocked[nr, col]:
                continue
        yield nr, nc, cost


def astar(
    blocked: np.ndarray,
    start_rc: Sequence[int],
    goal_rc: Sequence[int],
    cfg: SearchConfig,
    penalties: Optional[np.ndarray] = None,
    max_expansions: int = 4_000_000,
) -> PathResult:
    """Shortest 8-connected path from ``start_rc`` to ``goal_rc`` (cell indices)."""

    blocked = np.asarray(blocked, dtype=bool)
    h, w = blocked.shape
    start = (int(start_rc[0]), int(start_rc[1]))
    goal = (int(goal_rc[0]), int(goal_rc[1]))
    for name, (r, c) in (("start", start), ("goal", goal)):
        if not (0 <= r < h and 0 <= c < w):
            raise SearchError(f"{name} cell {start if name == 'start' else goal} outside grid")
        if blocked[r, c]:
            raise SearchError(f"{name} cell {(r, c)} is occupied")
    if penalties is not None and np.asarray(penalties).shape != blocked.shape:
        raise SearchError("penalties must have the same shape as the occupancy grid")

    cost_scale = cfg.diagonal_cost / math.sqrt(2.0)
    open_heap: List[Tuple[float, float, float, int, int]] = []
    g_score = {start: 0.0}
    came_from: dict = {}
    h0 = octile_heuristic(*start, *goal)
    heapq.heappush(open_heap, (h0, _hash01(*start, cfg.seed), 0.0, start[0], start[1]))
    closed = set()
    expanded = 0

    while open_heap:
        _f, _tie, g, row, col = heapq.heappop(open_heap)
        node = (row, col)
        if node in closed:
            continue
        closed.add(node)
        expanded += 1
        if expanded > max_expansions:
            raise SearchError(f"A* exceeded {max_expansions} expansions")
        if node == goal:
            cells = [node]
            while cells[-1] in came_from:
                cells.append(came_from[cells[-1]])
            cells.reverse()
            cells_arr = np.asarray(cells, dtype=np.int64)
            length = path_length_m(cells_arr, 1.0)
            return PathResult(
                cells=cells_arr,
                cost=float(g),
                length_m=float(length),
                variant=0,
                tie_break_seed=cfg.seed,
                expanded=expanded,
            )
        for nr, nc, step in _neighbours(row, col, blocked, cfg.connectivity):
            if (nr, nc) in closed:
                continue
            step_cost = step * cost_scale
            if penalties is not None:
                step_cost += float(penalties[nr, nc])
            tentative = g + step_cost
            if tentative < g_score.get((nr, nc), math.inf) - 1e-12:
                g_score[(nr, nc)] = tentative
                came_from[(nr, nc)] = node
                f = tentative + octile_heuristic(nr, nc, *goal)
                heapq.heappush(
                    open_heap, (f, _hash01(nr, nc, cfg.seed), tentative, nr, nc)
                )
    raise SearchError(f"no path from {start} to {goal}")


def path_length_m(cells: np.ndarray, resolution_m: float) -> float:
    """Euclidean length of a cell-index polyline, in metres."""

    arr = np.asarray(cells, dtype=np.float64)
    if arr.shape[0] < 2:
        return 0.0
    d = np.diff(arr, axis=0)
    return float(np.linalg.norm(d, axis=1).sum() * resolution_m)


def cell_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Jaccard overlap of the two cell sets (0 = disjoint, 1 = identical)."""

    set_a = {tuple(int(v) for v in row) for row in np.asarray(a)}
    set_b = {tuple(int(v) for v in row) for row in np.asarray(b)}
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / float(len(set_a | set_b))


def validate_cells(blocked: np.ndarray, cells: np.ndarray, cfg: SearchConfig) -> None:
    """Assert that a cell path obeys the movement rules; raise :class:`SearchError`."""

    arr = np.asarray(cells, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise SearchError(f"cells must be (N, 2), got {arr.shape}")
    h, w = blocked.shape
    for r, c in arr:
        if not (0 <= r < h and 0 <= c < w) or blocked[r, c]:
            raise SearchError(f"cell {(r, c)} is outside the grid or occupied")
    allowed = {(dr, dc) for dr, dc, _ in (_MOVES_8 if cfg.connectivity == 8 else _MOVES_4)}
    for (r0, c0), (r1, c1) in zip(arr[:-1], arr[1:]):
        dr, dc = int(r1 - r0), int(c1 - c0)
        if (dr, dc) not in allowed:
            raise SearchError(f"illegal move {dr, dc} from {(r0, c0)} to {(r1, c1)}")
        if dr != 0 and dc != 0 and (blocked[r0, c1] or blocked[r1, c0]):
            raise SearchError(f"corner cut at {(r0, c0)} -> {(r1, c1)}")


def find_paths(
    blocked: np.ndarray,
    start_rc: Sequence[int],
    goal_rc: Sequence[int],
    cfg: SearchConfig,
    resolution_m: float,
    count: int = 2,
) -> List[PathResult]:
    """Return up to ``count`` distinct paths: the optimal one plus perturbations."""

    blocked = np.asarray(blocked, dtype=bool)
    base = astar(blocked, start_rc, goal_rc, cfg)
    base.length_m = path_length_m(base.cells, resolution_m)
    paths = [base]
    if count <= 1:
        return paths

    strengths = (0.15, 0.3, 0.6, 1.2, 2.4, 4.0, 6.0, 9.0)
    attempts = 0
    for strength in strengths[: max(1, cfg.max_attempts)]:
        attempts += 1
        seed = cfg.seed + 1000 * attempts
        h, w = blocked.shape
        rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        eps = np.zeros((h, w), dtype=np.float64)
        flat = ((rows.astype(np.int64) * 73856093)
                ^ (cols.astype(np.int64) * 19349663)
                ^ np.int64(seed * 83492791)) & 0xFFFFFFFF
        flat = (flat ^ (flat >> 13)) * 1274126177 & 0xFFFFFFFF
        flat = ((flat ^ (flat >> 16)) & 0xFFFFFF) / float(0x1000000)
        eps = flat * strength
        eps[blocked] = math.inf
        try:
            cand = astar(blocked, start_rc, goal_rc, cfg, penalties=eps)
        except SearchError:
            continue
        cand.length_m = path_length_m(cand.cells, resolution_m)
        if cand.length_m > cfg.max_length_ratio * base.length_m:
            continue
        if any(cell_overlap(cand.cells, other.cells) > cfg.max_overlap for other in paths):
            continue
        cand.variant = len(paths)
        cand.tie_break_seed = seed
        cand.penalty_strength = float(strength)
        paths.append(cand)
        if len(paths) >= count:
            break
    return paths
