"""Dataset loading and fast in-memory torch tensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..geometry.polygon import CANVAS_SIZE
from ..models.condition_encoder import N_GLOBAL

#: width of the globals written before the star centre became an input
LEGACY_N_GLOBAL = 8

KEYS_NUMPY = (
    "polygon_vertices",
    "halfspace_normals",
    "halfspace_offsets",
    "halfspace_d",
    "gauge_center",
    "inradius",
    "edge_count",
    "star_controls",
    "star_vertices",
    "latent_vertices",
    "min_boundary_margin",
    "max_latent_norm",
    "outer_radius",
    "star_area",
    "polygon_area",
    "aspect_ratio",
    "irregularity",
    "tau",
    "edge_bias",
    "seed",
    "min_gauge_complement",
)


def build_conditions(arrays: dict[str, np.ndarray], canvas_size: float = CANVAS_SIZE) -> tuple:
    """Return (edge_feats, edge_mask, globals) as float32 / bool arrays."""
    normals = np.asarray(arrays["halfspace_normals"], dtype=np.float64)
    d = np.asarray(arrays["halfspace_d"], dtype=np.float64)
    edge_count = np.asarray(arrays["edge_count"]).astype(np.int64)
    n, m_max, _ = normals.shape
    mask = np.arange(m_max)[None, :] < edge_count[:, None]
    edge_feats = np.concatenate([normals, d[:, :, None] / canvas_size], axis=2)
    edge_feats = np.where(mask[:, :, None], edge_feats, 0.0).astype(np.float32)

    center = np.asarray(arrays["gauge_center"], dtype=np.float64)
    inradius = np.asarray(arrays["inradius"], dtype=np.float64)
    controls = np.asarray(arrays["star_controls"], dtype=np.float64)
    area = np.asarray(arrays["polygon_area"], dtype=np.float64)
    # legacy datasets (pre random placement) have no star_center array: the star sat at
    # the Chebyshev centre, which the 8-dim global layout already carries
    star_center = arrays.get("star_center")
    theta = controls[:, 0]
    alpha = controls[:, 1]
    glob = np.stack(
        [
            center[:, 0] / canvas_size,
            center[:, 1] / canvas_size,
            inradius / canvas_size,
            edge_count / 32.0,
            np.sin(theta),
            np.cos(theta),
            alpha,
            area / (canvas_size**2),
        ],
        axis=1,
    )
    if star_center is not None:
        star_center = np.asarray(star_center, dtype=np.float64)
        glob = np.concatenate([glob, star_center / canvas_size], axis=1)
    glob = glob.astype(np.float32)
    assert glob.shape[1] in (LEGACY_N_GLOBAL, N_GLOBAL), (glob.shape, N_GLOBAL)
    return edge_feats, mask.astype(bool), glob


@dataclass
class SplitData:
    """One split held in memory: numpy arrays + GPU-ready condition tensors."""

    name: str
    arrays: dict[str, np.ndarray]
    edge_feats: torch.Tensor
    edge_mask: torch.Tensor
    globals: torch.Tensor
    canvas_size: float = CANVAS_SIZE

    @property
    def n(self) -> int:
        return int(self.edge_feats.shape[0])

    def star(self) -> torch.Tensor:
        return torch.from_numpy(self.arrays["star_vertices"].astype(np.float32))

    def latent(self) -> torch.Tensor:
        return torch.from_numpy(self.arrays["latent_vertices"].astype(np.float32))

    def subset(self, idx: np.ndarray, name: str | None = None) -> "SplitData":
        arrays = {k: v[idx] for k, v in self.arrays.items()}
        return SplitData(
            name=name or f"{self.name}[{idx.size}]",
            arrays=arrays,
            edge_feats=self.edge_feats[idx],
            edge_mask=self.edge_mask[idx],
            globals=self.globals[idx],
            canvas_size=self.canvas_size,
        )

    def to(self, device) -> "SplitData":
        return SplitData(
            name=self.name,
            arrays=self.arrays,
            edge_feats=self.edge_feats.to(device),
            edge_mask=self.edge_mask.to(device),
            globals=self.globals.to(device),
            canvas_size=self.canvas_size,
        )


def load_split(path: str | Path, canvas_size: float = CANVAS_SIZE, name: str | None = None) -> SplitData:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    edge_feats, mask, glob = build_conditions(arrays, canvas_size)
    return SplitData(
        name=name or path.stem,
        arrays=arrays,
        edge_feats=torch.from_numpy(edge_feats),
        edge_mask=torch.from_numpy(mask),
        globals=torch.from_numpy(glob),
        canvas_size=canvas_size,
    )


class StarConditionDataset(Dataset):
    """Thin torch Dataset wrapper (reference implementation / debugging)."""

    def __init__(self, split: SplitData) -> None:
        self.split = split

    def __len__(self) -> int:
        return self.split.n

    def __getitem__(self, i: int) -> dict:
        return {
            "index": i,
            "edge_feats": self.split.edge_feats[i],
            "edge_mask": self.split.edge_mask[i],
            "globals": self.split.globals[i],
            "star": torch.from_numpy(self.split.arrays["star_vertices"][i].astype(np.float32)),
            "latent": torch.from_numpy(self.split.arrays["latent_vertices"][i].astype(np.float32)),
        }


def build_condition_single(
    poly,
    theta: float,
    alpha: float,
    canvas_size: float = CANVAS_SIZE,
    m_max: int = 32,
    center=None,
) -> dict[str, np.ndarray]:
    """Condition tensors for one user-drawn polygon (same encoding as the dataset).

    center is the star centre the sampler should place the star at; it defaults to
    the Chebyshev centre, which is where the pre-2026 dataset always put the star.
    """
    hs = poly.to_halfspaces()
    star_center = np.asarray(hs.center if center is None else center, dtype=np.float64).reshape(2)
    hs_sorted = hs.sorted_by_normal_angle()
    m = hs_sorted.m
    edge = np.zeros((1, m_max, 3), dtype=np.float32)
    mask = np.zeros((1, m_max), dtype=bool)
    edge[0, :m, :2] = hs_sorted.normals
    edge[0, :m, 2] = hs_sorted.d / canvas_size
    mask[0, :m] = True
    glob = np.array(
        [
            [
                hs.center[0] / canvas_size,
                hs.center[1] / canvas_size,
                hs.inradius / canvas_size,
                m / 32.0,
                float(np.sin(theta)),
                float(np.cos(theta)),
                float(alpha),
                float(poly.area()) / canvas_size**2,
                float(star_center[0]) / canvas_size,
                float(star_center[1]) / canvas_size,
            ]
        ],
        dtype=np.float32,
    )
    assert glob.shape[1] == N_GLOBAL
    return {"edge_feats": edge, "edge_mask": mask, "globals": glob}
