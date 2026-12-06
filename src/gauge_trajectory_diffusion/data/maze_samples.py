"""Dataset adapter: orthogonal-maze pilot samples -> training tensors.

The pilot writes one directory per sample under ``<root>/maps/<map>/samples/<id>/``.
Each sample carries the optimised 128-point trajectory in metres, the per-point
convex regions as half spaces, the occupancy grid and the endpoint pair.  This module
turns that on-disk representation into the tensors :class:`TrajectoryBatch` expects.

Geometry conventions match the rest of the package: metres, y up, cell ``(row, col)``
centred at ``(x, y) = ((col + 0.5)*r, (H - row - 0.5)*r)``; see
:class:`MapGeometry`.  Datasets written before the coordinate fix used the raster
frame (``x = col*r``, ``y = row*r``, row down); :func:`load_sample` converts those
legacy arrays on read and never exposes an unmarked frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..utils.coordinate_transform import MapGeometry
from maze_pilot.coords import (
    image_halfspaces_to_physical,
    image_to_physical_xy,
)

MIN_PLANE_DISTANCE = 1e-4
PHYSICAL_FRAME = "physical_y_up_pixel_centre"
# P_0 = R_0, P_i = R_{i-1} intersect R_i, P_{N-1} = R_{N-2}.  The last point closes
# segment N-2, so it must not additionally be intersected with the final station region.
# The scheme marker makes a file from an earlier layout unloadable instead of silently
# wrong.
INTERSECTION_SCHEME = "pointwise_gauge_p_i_is_r_i_minus_1_and_r_i_v2"
GT_INSIDE_TOLERANCE = 1e-3
LEGACY_IMAGE_FRAME = "image_y_down_integer_cell"


class MazeSampleError(RuntimeError):
    """Raised when a pilot sample cannot be loaded into training tensors."""


@dataclass(frozen=True)
class MazeSample:
    sample_id: str
    map_id: str
    directory: Path
    trajectory: np.ndarray        # (N, 2) metres
    region_A: np.ndarray          # (N, J, 2) unit outward normals, padded
    region_b: np.ndarray          # (N, J)
    region_n: np.ndarray          # (N,)
    occupancy: np.ndarray         # (H, W) uint8, 1 = obstacle
    start_goal: np.ndarray        # (2, 2) metres, row 0 = start
    resolution_m: float
    metadata: Dict
    centres: Optional[np.ndarray] = None   # (N, 2) Chebyshev centres, stored by postprocess
    coordinate_frame: str = PHYSICAL_FRAME


def _read_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def scan_samples(root: Path, require_valid: bool = True,
                 require_postprocess: bool = True) -> List[Path]:
    """Return every sample directory that holds the four required files."""

    root = Path(root)
    found: List[Path] = []
    for meta in sorted((root / "maps").glob("*/samples/*/metadata.json")):
        directory = meta.parent
        if not (directory / "sample.npz").is_file():
            continue
        if require_valid:
            validation = directory / "validation.json"
            if not validation.is_file():
                continue
            if not bool(_read_json(validation).get("ok", False)):
                continue
        if require_postprocess and "gauge_margin" not in _read_json(meta):
            # Samples that never went through the gauge-margin postprocess keep a ground
            # truth pinned on the half-space boundary (g ~ 1); the gauge map sends those
            # points to infinity, so they are unusable for training.
            continue
        found.append(directory)
    return found


def load_sample(directory: Path) -> MazeSample:
    directory = Path(directory)
    meta = _read_json(directory / "metadata.json")
    data = np.load(directory / "sample.npz")
    required = ("region_A", "region_b", "region_n_planes", "trajectory_xy", "occupancy")
    missing = [key for key in required if key not in data]
    if missing:
        raise MazeSampleError(f"{directory.name}: sample.npz is missing {missing}")

    trajectory = np.asarray(data["trajectory_xy"], dtype=np.float64)
    if trajectory.ndim != 2 or trajectory.shape[1] != 2:
        raise MazeSampleError(f"{directory.name}: trajectory must be (N, 2)")
    if not np.all(np.isfinite(trajectory)):
        raise MazeSampleError(f"{directory.name}: trajectory has non-finite values")

    sample_frame = str(data["coordinate_frame"]) if "coordinate_frame" in data else ""
    meta_frame = str(meta.get("coordinate_frame", ""))
    if sample_frame and meta_frame and sample_frame != meta_frame:
        raise MazeSampleError(
            f"{directory.name}: sample.npz frame {sample_frame!r} disagrees with "
            f"metadata frame {meta_frame!r}"
        )
    frame = sample_frame or meta_frame or LEGACY_IMAGE_FRAME
    if frame not in (PHYSICAL_FRAME, LEGACY_IMAGE_FRAME):
        raise MazeSampleError(f"{directory.name}: unknown coordinate frame {frame!r}")

    height = int(np.asarray(data["occupancy"]).shape[0])
    resolution = float(meta["map"]["resolution_m"])
    region_A = np.asarray(data["region_A"], dtype=np.float64)
    region_b = np.asarray(data["region_b"], dtype=np.float64)
    centres = (np.asarray(data["region_center"], dtype=np.float64)
               if "region_center" in data else None)
    start_goal = np.asarray(
        [np.asarray(meta["pair"]["start_xy_m"], dtype=np.float64),
         np.asarray(meta["pair"]["goal_xy_m"], dtype=np.float64)]
    )
    if frame == LEGACY_IMAGE_FRAME:
        trajectory = image_to_physical_xy(trajectory, resolution, height)
        start_goal = image_to_physical_xy(start_goal, resolution, height)
        region_A, region_b = image_halfspaces_to_physical(region_A, region_b, resolution, height)
        if centres is not None:
            centres = image_to_physical_xy(centres, resolution, height)
        meta = dict(meta)
        meta["coordinate_frame_original"] = LEGACY_IMAGE_FRAME
        meta["coordinate_frame"] = PHYSICAL_FRAME

    return MazeSample(
        sample_id=str(meta["sample_id"]),
        map_id=str(meta["map"]["instance"]),
        directory=directory,
        trajectory=trajectory,
        region_A=region_A,
        region_b=region_b,
        region_n=np.asarray(data["region_n_planes"], dtype=np.int64),
        centres=centres,
        occupancy=np.asarray(data["occupancy"], dtype=np.uint8),
        start_goal=start_goal,
        resolution_m=resolution,
        metadata=meta,
        coordinate_frame=PHYSICAL_FRAME,
    )


def chebyshev_centres(region_A: np.ndarray, region_b: np.ndarray, region_n: np.ndarray) -> np.ndarray:
    """Chebyshev centre of each region: the point maximising the inscribed radius.

    The gauge map needs a centre strictly inside each polygon so that every distance
    ``b_j - n_j . c`` is positive.  The Chebyshev centre is the canonical choice and
    keeps the gauge magnitude comparable across stations.
    """

    from scipy.optimize import linprog

    n = region_A.shape[0]
    centres = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        k = int(region_n[i])
        A = region_A[i, :k]
        b = region_b[i, :k]
        # maximise r  <=>  minimise -r, subject to A c + r <= b, r >= 0
        res = linprog(
            c=np.array([0.0, 0.0, -1.0]),
            A_ub=np.hstack([A, np.ones((k, 1))]),
            b_ub=b,
            bounds=[(None, None), (None, None), (0.0, None)],
            method="highs",
        )
        if res.status != 0:
            raise MazeSampleError(f"region {i}: Chebyshev centre is infeasible ({res.message})")
        centres[i] = res.x[:2]
    return centres


@lru_cache(maxsize=32)
def _load_map_arrays(directory: str, resolution_m: float):
    """Occupancy and signed distance for one map, cached per worker process."""

    sample = load_sample(Path(directory))
    blocked = sample.occupancy.astype(bool)
    from ellipsenet.data.sdf import signed_distance_m

    sdf = signed_distance_m(blocked, resolution_m)
    return blocked, sdf.astype(np.float32)


def _load_intersection(sample: MazeSample):
    """Read the per-point regions, refusing anything that is not the current scheme."""

    path = sample.directory / "intersection.npz"
    if not path.exists():
        raise MazeSampleError(
            f"{sample.sample_id}: intersection.npz is missing; run "
            f"scripts/prepare_intersection_regions.py --overwrite on this dataset"
        )
    with np.load(path) as zz:
        scheme = str(zz["scheme"]) if "scheme" in zz.files else ""
        if scheme != INTERSECTION_SCHEME:
            raise MazeSampleError(
                f"{sample.sample_id}: intersection.npz scheme {scheme!r} is not "
                f"{INTERSECTION_SCHEME!r}; rebuild it instead of loading stale regions"
            )
        frame = str(zz["coordinate_frame"]) if "coordinate_frame" in zz.files else ""
        if frame != PHYSICAL_FRAME:
            raise MazeSampleError(
                f"{sample.sample_id}: intersection.npz frame {frame!r} is not "
                f"{PHYSICAL_FRAME!r}; rebuild it"
            )
        return (
            zz["region_A"].astype(np.float64),
            zz["region_b"].astype(np.float64),
            zz["region_n_planes"].astype(np.int64),
            zz["region_center"].astype(np.float64),
        )


def sample_arrays(sample: MazeSample) -> Dict[str, np.ndarray]:
    """Convert one sample into padded numpy arrays ready for collation."""

    blocked, sdf = _load_map_arrays(str(sample.directory), sample.resolution_m)

    # Point i is constrained to P_i, the intersection of the two station regions that
    # share segment i, so segment i stays inside one convex region.  The file is built by
    # scripts/prepare_intersection_regions.py; there is no fallback, because the single
    # station region is the conditioning this layout replaces.
    region_a, region_b, region_n, centres = _load_intersection(sample)
    n, jmax = region_a.shape[0], region_a.shape[1]
    if n != len(sample.trajectory):
        raise MazeSampleError(
            f"{sample.sample_id}: {n} intersection regions for "
            f"{len(sample.trajectory)} trajectory points"
        )

    normals = region_a.astype(np.float32)
    offsets = region_b - np.einsum("njc,nc->nj", region_a, centres)
    distances = offsets.astype(np.float32)
    mask = np.arange(jmax)[None, :] < region_n[:, None]
    if np.any(distances[mask] < MIN_PLANE_DISTANCE):
        raise MazeSampleError(f"{sample.sample_id}: a half-space has non-positive distance")

    # Every GT point must lie strictly inside its own P_i, otherwise the corridor the
    # model is conditioned on does not contain the trajectory it must reproduce.
    slack = np.einsum("njc,nc->nj", region_a, sample.trajectory - centres) - offsets
    worst = float(np.max(np.where(mask, slack, -np.inf)))
    if worst > GT_INSIDE_TOLERANCE:
        raise MazeSampleError(
            f"{sample.sample_id}: GT violates its own intersection region by "
            f"{worst:.3e} m; rebuild intersection.npz"
        )
    distances = np.where(mask, distances, 1.0)

    return {
        "trajectory": sample.trajectory.astype(np.float32),
        "polygon_center": centres.astype(np.float32),
        "polygon_normals": normals,
        "polygon_distances": distances,
        "polygon_mask": mask,
        "sample_mask": np.ones(n, dtype=bool),
        "occupancy": blocked.astype(np.float32)[None],
        "sdf": sdf[None],
        # Network input and final sampling both use the effective endpoints, i.e. the
        # first and last GT points; the requested pair is kept for statistics only.
        "start_goal": np.stack(
            [sample.trajectory[0], sample.trajectory[-1]]
        ).astype(np.float32),
        "start_goal_requested": sample.start_goal.astype(np.float32),
        "resolution_m": np.float32(sample.resolution_m),
        "shape": np.asarray(blocked.shape, dtype=np.int32),
    }


def collate_maze_samples(items: Sequence[Dict[str, np.ndarray]]):
    """Stack per-sample arrays into a :class:`TrajectoryBatch`."""

    import torch

    from ..data.batch import TrajectoryBatch

    jmax = max(int(item["polygon_normals"].shape[1]) for item in items)
    padded = []
    for item in items:
        normals = item["polygon_normals"]
        distances = item["polygon_distances"]
        mask = item["polygon_mask"]
        j = normals.shape[1]
        if j < jmax:
            pad = jmax - j
            normals = np.concatenate([normals, np.zeros((normals.shape[0], pad, 2), np.float32)], 1)
            distances = np.concatenate([distances, np.ones((distances.shape[0], pad), np.float32)], 1)
            mask = np.concatenate([mask, np.zeros((mask.shape[0], pad), bool)], 1)
        padded.append({**item, "polygon_normals": normals,
                       "polygon_distances": distances, "polygon_mask": mask})

    stack = lambda key, dtype: torch.from_numpy(np.stack([p[key] for p in padded])).to(dtype)
    shape = padded[0]["shape"]
    first = padded[0]
    geom = MapGeometry(
        width=int(shape[1]), height=int(shape[0]), resolution=float(first["resolution_m"])
    )
    if any(int(p["shape"][0]) != int(shape[0]) or int(p["shape"][1]) != int(shape[1]) for p in padded):
        raise MazeSampleError("all samples in a batch must share one map size")
    return TrajectoryBatch(
        trajectory_gt=stack("trajectory", torch.float32),
        polygon_center=stack("polygon_center", torch.float32),
        polygon_normals=stack("polygon_normals", torch.float32),
        polygon_distances=stack("polygon_distances", torch.float32),
        polygon_mask=stack("polygon_mask", torch.bool),
        sample_mask=stack("sample_mask", torch.bool),
        map_occ=stack("occupancy", torch.float32),
        map_sdf=stack("sdf", torch.float32),
        start_goal=stack("start_goal", torch.float32),
        map_meta=geom,
    )


def map_level_split(sample_ids: Sequence[str], fractions=(0.8, 0.1, 0.1), seed: int = 20261205):
    """Split by map id so the same maze never appears in two splits."""

    maps = sorted({sid.split("__")[0] for sid in sample_ids})
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(maps))
    n_train = int(round(fractions[0] * len(maps)))
    n_val = int(round(fractions[1] * len(maps)))
    train = {maps[i] for i in order[:n_train]}
    val = {maps[i] for i in order[n_train:n_train + n_val]}
    test = set(maps) - train - val
    return {"train": train, "val": val, "test": test}
