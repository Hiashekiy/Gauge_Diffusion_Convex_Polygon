"""Rescale the 160 m c32 dataset (0.625 m/cell) to the training grid (0.4 m/cell).

The source maps are 256 x 256 cells covering a 160 m square: ``x_m = (x_norm + 1) * 80``.
Our trajectory model expects 0.4 m cells, so the occupancy is nearest-upsampled to
400 x 400 and padded by 8 blocked cells to 416 x 416 (divisible by 32 for the encoder).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import linprog

from gauge_trajectory_diffusion.utils.coordinate_transform import MapGeometry

C32_RESOLUTION_M = 0.625
TARGET_RESOLUTION_M = 0.4
SCENE_HALF_M = 80.0
PAD_CELLS = 8
TARGET_CELLS = int(round(2.0 * SCENE_HALF_M / TARGET_RESOLUTION_M))


@dataclass(frozen=True)
class C32Arrays:
    occupancy: np.ndarray          # (N, 256, 256) uint8, 0 = free
    path: np.ndarray               # (N, 128, 2) normalised
    curve: np.ndarray              # (N, 128, 2) teacher
    conditions: np.ndarray         # (N, 2, 2)
    alm_a: np.ndarray              # (N, 128, P, 2)
    alm_b: np.ndarray              # (N, 128, P)
    alm_valid: np.ndarray          # (N, 128)


def load_c32(root: Path, split: str = "test") -> C32Arrays:
    d = Path(root) / split
    return C32Arrays(
        occupancy=np.load(d / "occupancy.npy"),
        path=np.load(d / "pdg_path_points.npy"),
        curve=np.load(d / "curve_gt.npy"),
        conditions=np.load(d / "conditions.npy"),
        alm_a=np.load(d / "alm_cell_a.npy"),
        alm_b=np.load(d / "alm_cell_b.npy"),
        alm_valid=np.load(d / "alm_cell_valid.npy"),
    )


def normalised_to_metres(xy: np.ndarray) -> np.ndarray:
    return (np.asarray(xy, dtype=np.float64) + 1.0) * SCENE_HALF_M


def upsample_occupancy(occupancy: np.ndarray) -> np.ndarray:
    """Nearest-neighbour resample of one (256, 256) map onto the 0.4 m grid."""
    occupancy = np.asarray(occupancy)
    n_src = occupancy.shape[0]
    idx = ((np.arange(TARGET_CELLS) + 0.5) * TARGET_RESOLUTION_M / C32_RESOLUTION_M).astype(int)
    idx = np.clip(idx, 0, n_src - 1)
    return occupancy[np.ix_(idx, idx)]


def padded_occupancy(occupancy: np.ndarray) -> np.ndarray:
    return np.pad(upsample_occupancy(occupancy), PAD_CELLS, constant_values=1)


def build_map(occupancy: np.ndarray, resolution_m: float, multiple: int = 32):
    """Resample one c32 map onto a square grid of the requested cell size."""
    n = int(round(2.0 * SCENE_HALF_M / resolution_m))
    idx = ((np.arange(n) + 0.5) * resolution_m / C32_RESOLUTION_M).astype(int)
    idx = np.clip(idx, 0, occupancy.shape[0] - 1)
    occ = np.asarray(occupancy)[np.ix_(idx, idx)]
    pad = (-n) % multiple
    pad0, pad1 = pad // 2, pad - pad // 2
    occ = np.pad(occ, ((pad0, pad1), (pad0, pad1)), constant_values=1)
    geom = MapGeometry(
        width=occ.shape[1],
        height=occ.shape[0],
        resolution=resolution_m,
        origin_x=-pad0 * resolution_m,
        origin_y=-pad0 * resolution_m,
    )
    return occ, geom


def target_geometry() -> MapGeometry:
    return MapGeometry(
        width=TARGET_CELLS + 2 * PAD_CELLS,
        height=TARGET_CELLS + 2 * PAD_CELLS,
        resolution=TARGET_RESOLUTION_M,
        origin_x=-PAD_CELLS * TARGET_RESOLUTION_M,
        origin_y=-PAD_CELLS * TARGET_RESOLUTION_M,
    )


def chebyshev_centre(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Centre of the largest inscribed ball of {x : a x <= b} (a rows unit normals)."""
    c = np.zeros(2)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape[0] == 0:
        return c
    # maximise r s.t. a c + r <= b  ->  variables [cx, cy, r]
    res = linprog(
        c=np.array([0.0, 0.0, -1.0]),
        A_ub=np.hstack([a, np.ones((a.shape[0], 1))]),
        b_ub=b,
        bounds=[(None, None), (None, None), (0.0, None)],
        method="highs",
    )
    if res.status == 0:
        c = res.x[:2]
    return c


def alm_to_pointwise(a: np.ndarray, b: np.ndarray, valid: np.ndarray,
                     intersect: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert (N, 128, P, 2)/(N, 128, P) ALM cells to per-point half-spaces in metres.

    With ``intersect`` the point polygon is ``A_i ∩ A_{i+1}``, so that the segment
    ``[q_i, q_{i+1}]`` lies inside a single convex set (the pipeline's safety argument).
    """
    n, k, p = b.shape
    if intersect:
        p = 2 * p
    normals = np.zeros((n, k, p, 2), dtype=np.float64)
    distances = np.zeros((n, k, p), dtype=np.float64)
    centres = np.zeros((n, k, 2), dtype=np.float64)
    mask = np.zeros((n, k, p), dtype=bool)
    for i in range(n):
        for j in range(k):
            ok = np.isfinite(b[i, j]) & (np.abs(a[i, j]).sum(axis=1) > 0.5)
            if not ok.any() or not valid[i, j]:
                continue
            planes = []
            for kk in ((j, j + 1) if intersect else (j,)):
                if kk >= k or not valid[i, kk]:
                    continue
                okk = np.isfinite(b[i, kk]) & (np.abs(a[i, kk]).sum(axis=1) > 0.5)
                if okk.any():
                    planes.append((a[i, kk][okk], b[i, kk][okk]))
            if not planes:
                continue
            aa = np.concatenate([q[0] for q in planes]).astype(np.float64)
            bb_raw = np.concatenate([q[1] for q in planes]).astype(np.float64)
            aa = aa / np.linalg.norm(aa, axis=1, keepdims=True)
            # x_norm = x_m / 80 - 1  =>  a x_m <= 80 (b + a_x + a_y)
            bb = 80.0 * (bb_raw + aa[:, 0] + aa[:, 1])
            if aa.shape[0] < 3:
                continue
            centre = chebyshev_centre(aa, bb)
            d = bb - aa @ centre
            m = len(aa)
            normals[i, j, :m] = aa
            distances[i, j, :m] = np.maximum(d, 1e-4)
            mask[i, j, :m] = True
            centres[i, j] = centre
    return centres, normals, distances, mask


def regions_from_path(
    path_m: np.ndarray,
    occupancy: np.ndarray,
    resolution_m: float,
    num_rays: int = 16,
    radius_m: float = 3.0,
    margin_m: float = 0.05,
    intersect: bool = True,
    pad_cells: int = PAD_CELLS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convex free regions around each station, built from exact ray casts.

    Each region is the inscribed polygon of the free distances from the station along
    ``num_rays`` directions, so it is a subset of the free space near that station.
    """
    from ellipsenet.geometry.exact import supercover_ray_cast

    n = path_m.shape[0]
    jmax = 2 * num_rays if intersect else num_rays
    centre = np.asarray(path_m, dtype=np.float64)
    normals = np.zeros((1, n, jmax, 2))
    distances = np.zeros((1, n, jmax))
    mask = np.zeros((1, n, jmax), dtype=bool)

    angles = 2.0 * np.pi * np.arange(num_rays) / num_rays
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    # free distance per station and ray (metres)
    free = np.zeros((n, num_rays))
    for i in range(n):
        x0 = centre[i, 0] / resolution_m + pad_cells
        y0 = centre[i, 1] / resolution_m + pad_cells
        for r, u in enumerate(dirs):
            d_cells, hit = supercover_ray_cast(occupancy, x0, y0, u[0], u[1], radius_m / resolution_m)
            free[i, r] = d_cells * resolution_m if hit else radius_m

    for i in range(n):
        planes = []
        for k in ((i, i + 1) if (intersect and i + 1 < n) else (i,)):
            shift = centre[k] - centre[i]
            d = np.maximum(free[k] - margin_m, 1e-3)
            dd = d - dirs @ shift
            keep = dd > 1e-2
            if keep.sum() >= 3:
                planes.append((dirs[keep], dd[keep]))
        if not planes:
            d = np.maximum(free[i] - margin_m, 1e-3)
            planes.append((dirs.copy(), d))
        aa = np.concatenate([q[0] for q in planes])
        bb = np.concatenate([q[1] for q in planes])
        if len(aa) < 3:
            d = np.maximum(free[i] - margin_m, 1e-3)
            aa, bb = dirs.copy(), d
        m = min(len(aa), jmax)
        aa, bb = aa[:m], bb[:m]
        normals[0, i, :m] = aa
        distances[0, i, :m] = bb
        mask[0, i, :m] = True
    return centre[None], normals, distances, mask
