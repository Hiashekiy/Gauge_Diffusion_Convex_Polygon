"""The batch interface between data, Gauge geometry, the map encoder and the losses.

Shapes (``B`` samples, ``N`` trajectory points, ``Jmax`` padded polygon faces):

    trajectory_gt      (B, N, 2)      physical GT points
    polygon_center     (B, N, 2)      interior centre of the polygon constraining point i
    polygon_normals    (B, N, Jmax, 2)
    polygon_distances  (B, N, Jmax)   d_ij = b_ij - n_ij^T c_i > 0 on valid faces
    polygon_mask       (B, N, Jmax)   False on right padding
    sample_mask        (B, N)         False on padded trajectory points
    map_occ            (B, 1, H, W)   1 on obstacles
    map_sdf            (B, 1, H, W)   positive in free space, negative inside obstacles
    start_goal         (B, 2, 2)      [start, goal]

The polygons live here but never reach the network: the model only sees the trajectory
state after the point-wise Gauge map, plus the map.  This container is the one place
where the two representations meet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..geometry.pointwise_gauge import PointwisePolygons
from ..utils.coordinate_transform import MapGeometry


class BatchError(ValueError):
    """Raised when a batch has inconsistent shapes or invalid geometry metadata."""


@dataclass
class TrajectoryBatch:
    trajectory_gt: torch.Tensor
    polygon_center: torch.Tensor
    polygon_normals: torch.Tensor
    polygon_distances: torch.Tensor
    polygon_mask: torch.Tensor
    sample_mask: torch.Tensor
    map_occ: torch.Tensor
    map_sdf: torch.Tensor
    start_goal: torch.Tensor
    map_meta: MapGeometry = field(default_factory=MapGeometry)

    def __post_init__(self) -> None:
        self.validate()

    # ---------------------------------------------------------------- checks
    def validate(self) -> None:
        if not isinstance(self.map_meta, MapGeometry):
            raise BatchError(
                f"map_meta must be a MapGeometry, got {type(self.map_meta).__name__}"
            )
        if self.trajectory_gt.dim() != 3 or self.trajectory_gt.shape[-1] != 2:
            raise BatchError(f"trajectory_gt must be (B, N, 2), got {tuple(self.trajectory_gt.shape)}")
        b, n = self.trajectory_gt.shape[:2]
        if self.polygon_center.shape != (b, n, 2):
            raise BatchError(f"polygon_center must be {(b, n, 2)}, got {tuple(self.polygon_center.shape)}")
        if self.polygon_normals.dim() != 4 or self.polygon_normals.shape[:2] != (b, n):
            raise BatchError(
                f"polygon_normals must be (B={b}, N={n}, Jmax, 2), got {tuple(self.polygon_normals.shape)}"
            )
        j = self.polygon_normals.shape[2]
        if self.polygon_normals.shape[-1] != 2:
            raise BatchError("polygon_normals last dimension must be 2")
        if self.polygon_distances.shape != (b, n, j):
            raise BatchError(f"polygon_distances must be {(b, n, j)}, got {tuple(self.polygon_distances.shape)}")
        if self.polygon_mask.shape != (b, n, j):
            raise BatchError(f"polygon_mask must be {(b, n, j)}, got {tuple(self.polygon_mask.shape)}")
        if self.polygon_mask.dtype != torch.bool:
            raise BatchError(f"polygon_mask must be bool, got {self.polygon_mask.dtype}")
        if self.sample_mask.shape != (b, n):
            raise BatchError(f"sample_mask must be {(b, n)}, got {tuple(self.sample_mask.shape)}")
        if self.sample_mask.dtype != torch.bool:
            raise BatchError(f"sample_mask must be bool, got {self.sample_mask.dtype}")
        for name in ("map_occ", "map_sdf"):
            tensor = getattr(self, name)
            if tensor.dim() != 4 or tensor.shape[0] != b or tensor.shape[1] != 1:
                raise BatchError(f"{name} must be (B={b}, 1, H, W), got {tuple(tensor.shape)}")
            if tensor.shape[2] != self.map_meta.height or tensor.shape[3] != self.map_meta.width:
                raise BatchError(
                    f"{name} is {tensor.shape[2]}x{tensor.shape[3]} but map_meta says "
                    f"{self.map_meta.height}x{self.map_meta.width}"
                )
        if self.start_goal.shape != (b, 2, 2):
            raise BatchError(f"start_goal must be {(b, 2, 2)}, got {tuple(self.start_goal.shape)}")
        for name in (
            "trajectory_gt",
            "polygon_center",
            "polygon_normals",
            "polygon_distances",
            "map_occ",
            "map_sdf",
            "start_goal",
        ):
            if not torch.isfinite(getattr(self, name)).all():
                raise BatchError(f"{name} contains non-finite values")
        if bool((~self.polygon_mask.any(dim=-1)[self.sample_mask]).any()):
            raise BatchError("every valid trajectory point needs at least one polygon face")
        valid_d = self.polygon_distances[self.polygon_mask]
        if valid_d.numel() and bool((valid_d <= 0).any()):
            raise BatchError(
                f"polygon distances must be > 0 on valid faces, got min {float(valid_d.min()):.3e}"
            )

    # --------------------------------------------------------------- helpers
    @property
    def batch(self) -> int:
        return int(self.trajectory_gt.shape[0])

    @property
    def num_points(self) -> int:
        return int(self.trajectory_gt.shape[1])

    @property
    def num_faces(self) -> int:
        return int(self.polygon_normals.shape[2])

    def polys(self) -> PointwisePolygons:
        """The geometry container used by the Gauge maps (shares the tensors, no copy)."""
        return PointwisePolygons(
            centers=self.polygon_center,
            normals=self.polygon_normals,
            distances=self.polygon_distances,
            mask=self.polygon_mask,
        )

    def to(self, device=None, dtype=None) -> "TrajectoryBatch":
        kwargs = {} if dtype is None else {"dtype": dtype}
        move = lambda t: t.to(device=device, **kwargs)  # noqa: E731
        return TrajectoryBatch(
            trajectory_gt=move(self.trajectory_gt),
            polygon_center=move(self.polygon_center),
            polygon_normals=move(self.polygon_normals),
            polygon_distances=move(self.polygon_distances),
            polygon_mask=self.polygon_mask.to(device=device),
            sample_mask=self.sample_mask.to(device=device),
            map_occ=move(self.map_occ),
            map_sdf=move(self.map_sdf),
            start_goal=move(self.start_goal),
            map_meta=self.map_meta,
        )

    def replace(self, **changes) -> "TrajectoryBatch":
        """Copy with a few fields replaced (used by the samplers to swap polygons)."""
        data = {
            "trajectory_gt": self.trajectory_gt,
            "polygon_center": self.polygon_center,
            "polygon_normals": self.polygon_normals,
            "polygon_distances": self.polygon_distances,
            "polygon_mask": self.polygon_mask,
            "sample_mask": self.sample_mask,
            "map_occ": self.map_occ,
            "map_sdf": self.map_sdf,
            "start_goal": self.start_goal,
            "map_meta": self.map_meta,
        }
        data.update(changes)
        return TrajectoryBatch(**data)

    def densities(self) -> dict:
        """Cheap diagnostics used by tests and by the training log."""
        return {
            "batch": self.batch,
            "num_points": self.num_points,
            "num_faces": self.num_faces,
            "valid_points": int(self.sample_mask.sum()),
            "mean_faces_per_point": float(self.polygon_mask.sum(dim=-1)[self.sample_mask].float().mean()),
        }
