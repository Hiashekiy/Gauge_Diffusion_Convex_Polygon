"""Loading and describing one maze instance from ``data/dataset``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .coords import (
    CoordinateError,
    image_to_physical_xy,
    maze_start_goal_to_metric,
    physical_extent,
)


@dataclass(frozen=True)
class MazeMap:
    """One maze grid plus the metric scale chosen for the pilot."""

    instance: str
    num_vertices: int
    grid: np.ndarray
    resolution_m: float
    start_cell: Tuple[int, int]
    goal_cell: Tuple[int, int]
    start_xy: np.ndarray
    goal_xy: np.ndarray
    source_size: int

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])

    @property
    def blocked(self) -> np.ndarray:
        return self.grid.astype(bool)

    @property
    def free_mask(self) -> np.ndarray:
        return self.grid == 0

    @property
    def extent(self) -> Tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)`` of the **image** frame.

        The pipeline's adapter, occupancy lookup and QP all work in image coordinates,
        so this remains the raster frame.  Exported metadata uses
        :attr:`physical_extent` instead.
        """

        return (
            -0.5 * self.resolution_m,
            -0.5 * self.resolution_m,
            (self.width - 0.5) * self.resolution_m,
            (self.height - 0.5) * self.resolution_m,
        )

    @property
    def physical_extent(self) -> Tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)`` of the y-up pixel-centre frame."""

        return physical_extent(self.width, self.height, self.resolution_m)

    @property
    def start_xy_physical(self) -> np.ndarray:
        return image_to_physical_xy(self.start_xy[None], self.resolution_m, self.height)[0]

    @property
    def goal_xy_physical(self) -> np.ndarray:
        return image_to_physical_xy(self.goal_xy[None], self.resolution_m, self.height)[0]

    @property
    def free_fraction(self) -> float:
        return float(self.free_mask.mean())

    def to_dict(self) -> Dict[str, object]:
        return {
            "instance": self.instance,
            "num_vertices": int(self.num_vertices),
            "grid_size": int(self.source_size),
            "resolution_m": float(self.resolution_m),
            "height": self.height,
            "width": self.width,
            "free_fraction": self.free_fraction,
            "start_cell_xy": [int(self.start_cell[0]), int(self.start_cell[1])],
            "goal_cell_xy": [int(self.goal_cell[0]), int(self.goal_cell[1])],
            "start_xy_m": [float(v) for v in self.start_xy_physical],
            "goal_xy_m": [float(v) for v in self.goal_xy_physical],
            "coordinate_frame": "physical_y_up_pixel_centre",
        }


def load_maze(dataset_root: Path, instance: str, resolution_m: float) -> MazeMap:
    """Read ``mazes/<instance>.json`` and convert it to the metric convention."""

    path = Path(dataset_root) / "mazes" / f"{instance}.json"
    if not path.is_file():
        raise FileNotFoundError(f"maze file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("grid", "start", "goal"):
        if key not in raw:
            raise CoordinateError(f"{path.name} is missing '{key}'")

    grid = np.asarray(raw["grid"], dtype=np.uint8)
    if grid.ndim != 2:
        raise CoordinateError(f"{path.name}: grid must be 2-D, got shape {grid.shape}")
    if not set(np.unique(grid)).issubset({0, 1}):
        raise CoordinateError(f"{path.name}: grid values must be 0/1")

    start_json = [int(v) for v in raw["start"]]
    goal_json = [int(v) for v in raw["goal"]]
    h, w = grid.shape
    for name, cell in (("start", start_json), ("goal", goal_json)):
        x, y = cell
        if not (0 <= x < w and 0 <= y < h):
            raise CoordinateError(f"{path.name}: {name} {cell} outside {w}x{h} grid")
        if grid[y, x] != 0:
            raise CoordinateError(f"{path.name}: {name} {cell} is occupied")

    start_xy, goal_xy = maze_start_goal_to_metric(start_json, goal_json, resolution_m)
    num_vertices = int(instance.rsplit("_", 1)[0].split("_")[-1]) if "_" in instance else 0
    return MazeMap(
        instance=instance,
        num_vertices=num_vertices,
        grid=grid,
        resolution_m=float(resolution_m),
        # JSON stores [x, y]; internal cells are (row, col) = (y, x).
        start_cell=(start_json[1], start_json[0]),
        goal_cell=(goal_json[1], goal_json[0]),
        start_xy=start_xy,
        goal_xy=goal_xy,
        source_size=int(w),
    )


def select_maps(
    dataset_root: Path,
    specs,
    resolution_m: float,
    seed: int,
) -> list:
    """Load the maps named by ``specs`` and verify each one is usable."""

    maps = []
    for spec in specs:
        instance = str(spec["instance"])
        maze = load_maze(dataset_root, instance, resolution_m)
        declared = int(spec.get("resolution", maze.source_size))
        if declared != maze.source_size:
            raise CoordinateError(
                f"{instance}: configuration declares grid size {declared} but the file is "
                f"{maze.source_size}"
            )
        if int(spec.get("num_vertices", maze.num_vertices)) != maze.num_vertices:
            raise CoordinateError(
                f"{instance}: configuration declares {spec['num_vertices']} vertices but the "
                f"file name says {maze.num_vertices}"
            )
        maps.append(maze)
    if not maps:
        raise CoordinateError("no maps selected")
    return maps


def _seed_rows(seed: int):
    return np.random.default_rng(int(seed))
