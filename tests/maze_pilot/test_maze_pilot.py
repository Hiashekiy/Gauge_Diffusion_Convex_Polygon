"""Tests for the orthogonal maze pilot sampler.

Every case builds a tiny synthetic maze, so the suite is fast and does not depend on
``data/dataset``.  The assertions follow the APIs that ``scripts/run_maze_pilot.py``
actually calls; if an API changes, the test fails rather than drifting.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from maze_pilot.config import ConfigError, SearchConfig, load_config
from maze_pilot.coords import (
    CoordinateError,
    arc_length_resample,
    cell_to_xy,
    cells_to_xy,
    maze_start_goal_to_metric,
    xy_to_cell,
)
from maze_pilot.maps import load_maze
from maze_pilot.pse_adapter import AdapterError, PSEAdapter
from maze_pilot.search import SearchError, astar, cell_overlap, find_paths
from maze_pilot.validate import halfspace_violations, segment_collisions


def _open_grid(size: int = 9) -> np.ndarray:
    grid = np.zeros((size, size), dtype=np.uint8)
    grid[0, :] = 1
    grid[-1, :] = 1
    grid[:, 0] = 1
    grid[:, -1] = 1
    return grid


def _corridor_grid() -> np.ndarray:
    """Open room with a wall that has one opening at column 5, row 3."""

    grid = _open_grid(11)
    grid[3:8, 5] = 1
    return grid


# --------------------------------------------------------------------------- coords


def test_cell_to_xy_and_back():
    assert cell_to_xy(2, 5, 0.4) == pytest.approx((2.0, 0.8))
    assert xy_to_cell(2.0, 0.8, 0.4) == (2, 5)
    # cells are [row, col]; metric points are [x, y]
    assert cells_to_xy([[0, 0], [1, 2]], 0.4).tolist() == [[0.0, 0.0], [0.8, 0.4]]


def test_start_goal_json_is_xy_not_row_col():
    start, goal = maze_start_goal_to_metric([8, 2], [1, 7], 0.4)
    assert start.tolist() == pytest.approx([3.2, 0.8])
    assert goal.tolist() == pytest.approx([0.4, 2.8])
    assert xy_to_cell(*start, 0.4) == (2, 8)


def test_xy_to_cell_rejects_negative_resolution():
    with pytest.raises(CoordinateError):
        xy_to_cell(1.0, 1.0, 0.0)
    with pytest.raises(CoordinateError):
        cell_to_xy(1, 1, -0.4)


def test_arc_length_resample_keeps_endpoints_and_spacing():
    path = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 3.0], [5.0, 3.0]])
    out = arc_length_resample(path, 9)
    assert out.shape == (9, 2)
    assert out[0] == pytest.approx(path[0])
    assert out[-1] == pytest.approx(path[-1])
    steps = np.linalg.norm(np.diff(out, axis=0), axis=1)
    assert np.allclose(steps, steps[0], atol=1e-9)


# --------------------------------------------------------------------------- search


def test_astar_uses_eight_neighbourhood_without_corner_cutting():
    grid = _corridor_grid()
    path = astar(grid.astype(bool), (2, 2), (8, 8), SearchConfig())
    cells = path.cells
    steps = np.abs(np.diff(cells, axis=0))
    assert steps.max() == 1
    for (r0, c0), (r1, c1) in zip(cells[:-1], cells[1:]):
        if abs(r1 - r0) == 1 and abs(c1 - c0) == 1:
            assert grid[r0, c1] == 0 and grid[r1, c0] == 0, "diagonal squeezed a corner"


def test_astar_rejects_occupied_endpoint():
    grid = _open_grid()
    with pytest.raises(SearchError):
        astar(grid.astype(bool), (0, 0), (2, 2), SearchConfig())


def test_find_paths_returns_distinct_shortest_first():
    grid = _open_grid(12)
    grid[2:10, 6] = 1
    paths = find_paths(grid.astype(bool), (5, 1), (5, 10), SearchConfig(), 0.4, 2)
    assert len(paths) == 2
    assert paths[0].length_m <= paths[1].length_m + 1e-9
    assert cell_overlap(paths[0].cells, paths[1].cells) <= 0.7


# --------------------------------------------------------------------------- adapter


def test_adapter_requires_positive_scale():
    with pytest.raises(AdapterError):
        PSEAdapter(resolution_m=0.0)
    with pytest.raises(AdapterError):
        PSEAdapter(resolution_m=float("nan"))


def test_adapter_rejects_missing_checkpoint(tmp_path: Path):
    with pytest.raises(AdapterError):
        PSEAdapter(resolution_m=0.4, checkpoint=str(tmp_path / "nope.pt"))


def test_adapter_rejects_wrong_package_version(monkeypatch):
    import ellipsenet

    monkeypatch.setattr(ellipsenet, "__version__", "2.9.0")
    with pytest.raises(AdapterError):
        PSEAdapter(resolution_m=0.4)


def test_adapter_inference_shapes_on_synthetic_maze():
    adapter = PSEAdapter(resolution_m=0.4)
    grid = _open_grid(9)
    path = np.array([[0.8 + 1.2 * i / 7.0, 0.8 + 1.2 * i / 7.0] for i in range(8)])
    chain = adapter.infer(grid, path)
    assert chain.centres.shape == (8, 2)
    assert np.all(chain.a >= 1.0 - 1e-6)
    assert np.all(chain.b >= 0.5 - 1e-6)
    assert np.all(chain.b <= chain.a + 1e-6)


# --------------------------------------------------------------------------- validation


def test_segment_collision_detects_crossing_wall():
    grid = _open_grid(9)
    grid[:, 4] = 1
    traj = np.array([[0.8, 0.8], [2.4, 0.8]])  # rows 2, crosses the wall at column 4
    _first, bad = segment_collisions(grid.astype(bool), traj, 0.4)
    assert bad >= 1


def test_segment_collision_accepts_free_straight_line():
    grid = _open_grid(9)
    traj = np.array([[0.8, 0.8], [2.4, 0.8]])
    _first, bad = segment_collisions(grid.astype(bool), traj, 0.4)
    assert bad == 0


def test_halfspace_violation_flags_point_outside_rectangle():
    A = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])
    b = np.array([-0.8, 2.4, -0.8, 2.4])

    class _Regions:
        def __len__(self):
            return 2

        def region(self, index):
            return A, b

    traj = np.array([[1.0, 1.0], [3.0, 1.0]])
    worst, bad = halfspace_violations(traj, _Regions())
    assert worst == pytest.approx(0.6)
    assert bad >= 1


def test_config_rejects_missing_psenet_block(tmp_path: Path):
    text = Path("configs/pilot/maze_pilot.yaml").read_text(encoding="utf-8")
    broken = text.replace("psenet:", "psenet_missing:", 1)
    path = tmp_path / "bad.yaml"
    path.write_text(broken, encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_maze_reads_start_goal_as_xy(tmp_path: Path):
    root = tmp_path / "dataset"
    (root / "mazes").mkdir(parents=True)
    payload = {"grid": _open_grid(9).tolist(), "start": [2, 1], "goal": [7, 6], "size": 9}
    (root / "mazes" / "maze_50_1.json").write_text(json.dumps(payload), encoding="utf-8")
    maze = load_maze(root, "maze_50_1", 0.4)
    assert maze.start_cell == (1, 2)
    assert maze.goal_cell == (6, 7)
