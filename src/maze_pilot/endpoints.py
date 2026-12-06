"""Endpoint-pair sampling with an explicit difficulty stratum.

The plan asks for two endpoint pairs per map: the dataset's own ``start``/``goal``
as the baseline, plus one sampled pair chosen to differ in difficulty.  Difficulty
is the *detour ratio*

.. math::

    \\rho = \\frac{\\text{collision-free shortest path length}}
                 {\\text{straight-line distance}}

with strata ``direct`` (:math:`\\rho < 1.15`), ``medium`` (:math:`1.15 \\le \\rho <
1.6`) and ``detour`` (:math:`\\rho \\ge 1.6`).  The sampled pair is forced into a
stratum different from the baseline whenever one exists, so the pilot is not six
copies of the easy case.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .coords import image_to_physical_xy
from .config import PilotConfig
from .maps import MazeMap
from .search import SearchError, astar, cell_overlap, path_length_m

STRATA = ("direct", "medium", "detour")


class EndpointError(RuntimeError):
    """Raised when no admissible endpoint pair can be sampled."""


@dataclass
class EndpointPair:
    pair_id: str
    start_cell: Tuple[int, int]
    goal_cell: Tuple[int, int]
    start_xy: np.ndarray
    goal_xy: np.ndarray
    stratum: str
    detour_ratio: float
    straight_distance_m: float
    shortest_length_m: float
    map_height: int = 0
    resolution_m: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        if self.map_height > 0:
            # The attributes stay in the image frame for the pipeline; the exported
            # record is in the physical frame the network consumes.
            start = image_to_physical_xy(self.start_xy[None], self.resolution_m, self.map_height)[0]
            goal = image_to_physical_xy(self.goal_xy[None], self.resolution_m, self.map_height)[0]
        else:
            start, goal = self.start_xy, self.goal_xy
        return {
            "pair_id": self.pair_id,
            "start_cell_xy": [int(self.start_cell[0]), int(self.start_cell[1])],
            "goal_cell_xy": [int(self.goal_cell[0]), int(self.goal_cell[1])],
            "start_xy_m": [float(v) for v in start],
            "goal_xy_m": [float(v) for v in goal],
            "coordinate_frame": "physical_y_up_pixel_centre" if self.map_height > 0 else "image_y_down",
            "stratum": self.stratum,
            "detour_ratio": float(self.detour_ratio),
            "straight_distance_m": float(self.straight_distance_m),
            "shortest_length_m": float(self.shortest_length_m),
        }


def classify_stratum(ratio: float) -> str:
    if ratio < 1.15:
        return "direct"
    if ratio < 1.6:
        return "medium"
    return "detour"


def _describe(maze: MazeMap, cfg: PilotConfig, start_cell, goal_cell, pair_id: str) -> EndpointPair:
    blocked = maze.blocked
    path = astar(blocked, start_cell, goal_cell, cfg.search)
    length = path_length_m(path.cells, maze.resolution_m)
    straight = float(
        math.hypot(
            (start_cell[0] - goal_cell[0]) * maze.resolution_m,
            (start_cell[1] - goal_cell[1]) * maze.resolution_m,
        )
    )
    if straight <= 1e-9:
        raise EndpointError(f"{pair_id}: start and goal coincide")
    ratio = length / straight
    start_xy = np.array([start_cell[1] * maze.resolution_m, start_cell[0] * maze.resolution_m])
    goal_xy = np.array([goal_cell[1] * maze.resolution_m, goal_cell[0] * maze.resolution_m])
    return EndpointPair(
        pair_id=pair_id,
        start_cell=(int(start_cell[0]), int(start_cell[1])),
        goal_cell=(int(goal_cell[0]), int(goal_cell[1])),
        start_xy=start_xy,
        goal_xy=goal_xy,
        stratum=classify_stratum(ratio),
        detour_ratio=float(ratio),
        straight_distance_m=straight,
        shortest_length_m=float(length),
        map_height=maze.height,
        resolution_m=float(maze.resolution_m),
    )


def _option(cfg: PilotConfig, key: str, default):
    node = cfg.raw.get("endpoints", {})
    return node.get(key, default)


def sample_pairs(maze: MazeMap, cfg: PilotConfig, count: int = 2) -> List[EndpointPair]:
    """Baseline pair plus ``count - 1`` sampled pairs in different strata."""

    pairs: List[EndpointPair] = []
    base = _describe(maze, cfg, maze.start_cell, maze.goal_cell, "base")
    pairs.append(base)
    if count <= 1:
        return pairs

    rng = np.random.default_rng(int(_option(cfg, "seed", cfg.selection_seed)))
    free = np.argwhere(maze.free_mask)
    if free.shape[0] < 2:
        raise EndpointError(f"{maze.instance}: fewer than two free cells")
    diagonal_m = math.hypot(maze.width, maze.height) * maze.resolution_m
    min_sep_m = float(_option(cfg, "min_pair_separation_ratio", 0.35)) * diagonal_m
    min_endpoint_gap_m = float(_option(cfg, "min_endpoint_spacing_cells", 12)) * maze.resolution_m
    max_attempts = int(_option(cfg, "sampling_attempts", 600))
    base_cells = {tuple(base.start_cell), tuple(base.goal_cell)}
    wanted = [s for s in STRATA if s != base.stratum]

    def far_from_base(r: int, c: int) -> bool:
        return all(
            math.hypot((r - br) * maze.resolution_m, (c - bc) * maze.resolution_m) >= min_endpoint_gap_m
            for br, bc in base_cells
        )

    for _ in range(max_attempts):
        if len(pairs) >= count:
            break
        i, j = rng.integers(0, free.shape[0], size=2)
        sr, sc = (int(free[i][0]), int(free[i][1]))
        gr, gc = (int(free[j][0]), int(free[j][1]))
        if (sr, sc) == (gr, gc):
            continue
        straight = math.hypot((sr - gr) * maze.resolution_m, (sc - gc) * maze.resolution_m)
        if straight < min_sep_m:
            continue
        if not (far_from_base(sr, sc) and far_from_base(gr, gc)):
            continue
        if any(
            cell_overlap(
                np.array([(sr, sc), (gr, gc)]),
                np.array([(p.start_cell[0], p.start_cell[1]), (p.goal_cell[0], p.goal_cell[1])]),
            )
            >= 1.0
            for p in pairs
        ):
            continue
        try:
            cand = _describe(maze, cfg, (sr, sc), (gr, gc), f"alt_{len(pairs)}")
        except (SearchError, EndpointError):
            continue
        if cand.stratum not in wanted:
            continue
        pairs.append(cand)
        wanted.remove(cand.stratum)

    if len(pairs) < count:
        raise EndpointError(
            f"{maze.instance}: sampled {len(pairs) - 1} of {count - 1} additional pairs "
            f"(wanted strata {wanted})"
        )
    return pairs
