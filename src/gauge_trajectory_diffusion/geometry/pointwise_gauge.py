"""Point-wise Gauge maps: every trajectory point carries its own convex polygon.

The formula is exactly the one already verified for the pentagram experiment,

    g_{P_i}(v)      = max_{j valid}  n_{ij}^T v / d_{ij}
    F_{P_i,lam}(z)  = c_i + (z - c_i) / (1 + g_{P_i}(z - c_i) / lam)

only the batch layout changes: ``(B, N)`` polygons instead of ``(B,)``.  Rather than
re-implementing the algebra, the torch entry points flatten ``(sample, point)`` into the
open axis and call :mod:`gauge_polygon_star.geometry.gauge_torch`, so there is exactly
one differentiable implementation of the map.  The NumPy entry points are the reference
used by data preparation and by the cross-checks against ``gauge.Gauge``.

``canvas_size`` is only the internal unit scale of the shared implementation (it divides
``d`` and the centre, then multiplies them back); ``1.0`` means "the numbers are already
in physical units".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from gauge_polygon_star.geometry import gauge_torch
from gauge_polygon_star.geometry.gauge import MIN_DENOM, InverseMapDomainError

# Only genuine out-of-domain failures are recoverable: a malformed-geometry
# GeometryError must surface instead of being projected back and hidden.
INVERSE_ERRORS = (InverseMapDomainError, gauge_torch.InverseMapDomainError)

_DEFAULT_CANVAS = 1.0
_PAD_DISTANCE = 1.0


@dataclass
class PointwisePolygons:
    """``N`` convex polygons per sample, one per trajectory point.

    ``distances`` (``d_{ij} = b_{ij} - n_{ij}^T c_i``) must be strictly positive wherever
    ``mask`` is True.  Padding slots are expected to hold ``1.0`` and a False mask; they
    are never selected by the maximum and never divide.
    """

    centers: torch.Tensor  # (B, N, 2)
    normals: torch.Tensor  # (B, N, J, 2)
    distances: torch.Tensor  # (B, N, J)
    mask: torch.Tensor  # (B, N, J) bool

    def __post_init__(self) -> None:
        if self.centers.dim() != 3 or self.centers.shape[-1] != 2:
            raise ValueError(f"centers must be (B, N, 2), got {tuple(self.centers.shape)}")
        b, n = self.centers.shape[:2]
        if self.normals.dim() != 4 or self.normals.shape[:2] != (b, n) or self.normals.shape[-1] != 2:
            raise ValueError(f"normals must be (B={b}, N={n}, J, 2), got {tuple(self.normals.shape)}")
        j = self.normals.shape[2]
        if self.distances.shape != (b, n, j):
            raise ValueError(f"distances must be {(b, n, j)}, got {tuple(self.distances.shape)}")
        if self.mask.shape != (b, n, j):
            raise ValueError(f"mask must be {(b, n, j)}, got {tuple(self.mask.shape)}")
        if self.mask.dtype != torch.bool:
            raise ValueError(f"mask must be bool, got {self.mask.dtype}")
        if not self.centers.is_floating_point() or not self.normals.is_floating_point():
            raise ValueError("centers and normals must be floating point")
        if not torch.isfinite(self.centers).all():
            raise ValueError("centers contain non-finite values")
        if not torch.isfinite(self.normals).all():
            raise ValueError("normals contain non-finite values")
        if bool((~self.mask.any(dim=-1)).any()):
            raise ValueError("every point needs at least one valid polygon face")
        valid_d = self.distances[self.mask]
        if not torch.isfinite(valid_d).all():
            raise ValueError("distances contain non-finite values on valid faces")
        if bool((valid_d <= 0).any()):
            raise ValueError(
                f"distances must be > 0 on valid faces, got min {float(valid_d.min()):.3e}"
            )

    # ------------------------------------------------------------- shape info
    @property
    def batch(self) -> int:
        return int(self.centers.shape[0])

    @property
    def points(self) -> int:
        return int(self.centers.shape[1])

    @property
    def num_faces(self) -> int:
        return int(self.normals.shape[2])

    def to(self, device=None, dtype=None) -> "PointwisePolygons":
        kwargs = {}
        if dtype is not None:
            kwargs["dtype"] = dtype
        return PointwisePolygons(
            centers=self.centers.to(device=device, **kwargs),
            normals=self.normals.to(device=device, **kwargs),
            distances=self.distances.to(device=device, **kwargs),
            mask=self.mask.to(device=device),
        )

    def subset(self, index: int) -> "PointwisePolygons":
        """A batch-1 view of one sample, used for per-sample numerical repairs."""
        index = int(index)
        if not 0 <= index < self.batch:
            raise IndexError(f"sample index {index} out of range for batch {self.batch}")
        return PointwisePolygons(
            centers=self.centers[index:index + 1],
            normals=self.normals[index:index + 1],
            distances=self.distances[index:index + 1],
            mask=self.mask[index:index + 1],
        )

    def expand(self, batch: int) -> "PointwisePolygons":
        """Broadcast a batch-1 polygon set to ``batch`` samples (shares the tensors).

        Used by the generic-polygon sampler and by ``lambda_max`` calibration, where the
        same constraint family must be applied to every member of a batch.
        """
        batch = int(batch)
        if batch < 1:
            raise ValueError(f"batch must be >= 1, got {batch}")
        if self.batch == batch:
            return self
        if self.batch != 1:
            raise ValueError(
                f"cannot expand a batch of {self.batch} polygon sets to {batch}; only a "
                "single shared set can be broadcast"
            )
        return PointwisePolygons(
            centers=self.centers.expand(batch, -1, -1),
            normals=self.normals.expand(batch, -1, -1, -1),
            distances=self.distances.expand(batch, -1, -1),
            mask=self.mask.expand(batch, -1, -1),
        )

    def edge_inputs(self, canvas_size: float = _DEFAULT_CANVAS):
        """Flatten to the ``(B*N)`` layout the shared implementation expects."""
        b, n, j = self.centers.shape[0], self.centers.shape[1], self.normals.shape[2]
        feats = torch.cat(
            [self.normals, (self.distances / float(canvas_size)).unsqueeze(-1)], dim=-1
        )
        return (
            feats.reshape(b * n, j, 3),
            self.mask.reshape(b * n, j),
            (self.centers / float(canvas_size)).reshape(b * n, 2),
        )


# --------------------------------------------------------------------- helpers
def _flatten(z: torch.Tensor, polys: PointwisePolygons) -> tuple[torch.Tensor, int, int]:
    if z.dim() != 3 or z.shape[-1] != 2:
        raise ValueError(f"z must be (B, N, 2), got {tuple(z.shape)}")
    if z.shape[:2] != polys.centers.shape[:2]:
        raise ValueError(
            f"z has shape {tuple(z.shape)} but the polygons are {tuple(polys.centers.shape[:2])}"
        )
    b, n = z.shape[:2]
    return z.reshape(b * n, 1, 2), b, n


def _lambda_per_point(lam, polys: PointwisePolygons, dtype) -> torch.Tensor:
    """Broadcast ``lam`` (scalar or ``(B,)``) to one factor per flattened point."""
    if isinstance(lam, torch.Tensor):
        lam_t = lam.to(dtype=dtype)
    else:
        lam_t = torch.as_tensor(lam, dtype=dtype)
    if lam_t.dim() == 0:
        return lam_t.expand(polys.batch * polys.points)
    if lam_t.dim() == 1 and lam_t.numel() == polys.batch:
        return lam_t.reshape(-1, 1).expand(polys.batch, polys.points).reshape(-1)
    if lam_t.dim() == 1 and lam_t.numel() == polys.batch * polys.points:
        return lam_t
    raise ValueError(
        f"lambda must be a scalar, (B={polys.batch},) or (B*N={polys.batch * polys.points},), "
        f"got {tuple(lam_t.shape)}"
    )


# ------------------------------------------------------------------- torch API
def gauge_values(
    z: torch.Tensor,
    polys: PointwisePolygons,
    canvas_size: float = _DEFAULT_CANVAS,
) -> torch.Tensor:
    """``g_{P_i}(z_i)``, shape ``(B, N)``, differentiable in ``z``."""
    flat, b, n = _flatten(z, polys)
    feats, mask, glob = polys.edge_inputs(canvas_size)
    g = gauge_torch.gauge_values(flat, feats, mask, glob, canvas_size)
    return g.reshape(b, n)


def forward(
    z: torch.Tensor,
    polys: PointwisePolygons,
    lam=1.0,
    canvas_size: float = _DEFAULT_CANVAS,
) -> torch.Tensor:
    """``x_i = F_{P_i, lam}(z_i)``, shape ``(B, N, 2)``."""
    flat, b, n = _flatten(z, polys)
    feats, mask, glob = polys.edge_inputs(canvas_size)
    lam_flat = _lambda_per_point(lam, polys, z.dtype).to(z.device)
    x = gauge_torch.expanded_forward(flat, feats, mask, glob, lam_flat, canvas_size)
    return x.reshape(b, n, 2)


def inverse(
    x: torch.Tensor,
    polys: PointwisePolygons,
    lam=1.0,
    canvas_size: float = _DEFAULT_CANVAS,
    min_denom: float = MIN_DENOM,
) -> torch.Tensor:
    """``F_{P_i, lam}^{-1}(x_i)``; raises instead of clipping when a point is outside."""
    flat, b, n = _flatten(x, polys)
    feats, mask, glob = polys.edge_inputs(canvas_size)
    lam_flat = _lambda_per_point(lam, polys, x.dtype).to(x.device)
    z = gauge_torch.expanded_inverse(flat, feats, mask, glob, lam_flat, canvas_size, min_denom)
    return z.reshape(b, n, 2)


# ------------------------------------------------------------------- NumPy API
def _validate_numpy(centers, normals, distances, mask):
    """Validate the arrays and promote an unbatched ``(N, ...)`` input to ``(1, N, ...)``."""
    centers = np.asarray(centers, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    distances = np.asarray(distances, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    promoted = centers.ndim == 2
    if promoted:
        centers = centers[None]
        normals = normals[None]
        distances = distances[None]
        mask = mask[None]
    if centers.ndim != 3 or centers.shape[-1] != 2:
        raise ValueError(f"centers must be (B, N, 2), got {centers.shape}")
    b, n = centers.shape[:2]
    if normals.shape[:2] != (b, n) or normals.shape[-1] != 2:
        raise ValueError(f"normals must be {(b, n)} + (J, 2), got {normals.shape}")
    j = normals.shape[2]
    if distances.shape != (b, n, j) or mask.shape != (b, n, j):
        raise ValueError("distances and mask must match the normals shape")
    return centers, normals, distances, mask, promoted


def gauge_values_numpy(z, centers, normals, distances, mask) -> np.ndarray:
    """NumPy ``g_{P_i}(z_i)``, shape ``(B, N)`` (padding faces are ignored)."""
    centers, normals, distances, mask, promoted = _validate_numpy(
        centers, normals, distances, mask
    )
    z = np.asarray(z, dtype=np.float64)
    if promoted:
        z = z[None]
    rel = z - centers
    num = np.einsum("bnd,bnjd->bnj", rel, normals)
    safe_d = np.where(mask, distances, 1.0)
    vals = np.where(mask, num / safe_d, -np.inf)
    g = vals.max(axis=-1)
    return g[0] if promoted else g


def _check_lambda_numpy(lam, shape) -> np.ndarray:
    lam_arr = np.asarray(lam, dtype=np.float64)
    if np.any(~np.isfinite(lam_arr)):
        raise ValueError("expansion factor lambda must be finite")
    if np.any(lam_arr < 1.0):
        raise ValueError(
            f"expansion factor lambda must be >= 1, got min {float(lam_arr.min()):.6g}"
        )
    try:
        np.broadcast_shapes(lam_arr.shape, shape)
    except ValueError as exc:
        raise ValueError(
            f"lambda of shape {lam_arr.shape} does not broadcast against {shape}"
        ) from exc
    return lam_arr


def forward_numpy(z, centers, normals, distances, mask, lam=1.0) -> np.ndarray:
    """NumPy ``F_{P_i, lam}(z_i)``, shape ``(B, N, 2)``."""
    centers, normals, distances, mask, promoted = _validate_numpy(
        centers, normals, distances, mask
    )
    z = np.asarray(z, dtype=np.float64)
    if promoted:
        z = z[None]
    lam_arr = _check_lambda_numpy(lam, (centers.shape[0], centers.shape[1]))
    g = gauge_values_numpy(z, centers, normals, distances, mask)
    scale = 1.0 + g / (lam_arr[..., None] if lam_arr.ndim == 2 else lam_arr)
    out = centers + (z - centers) / scale[..., None]
    return out[0] if promoted else out


def inverse_numpy(
    x,
    centers,
    normals,
    distances,
    mask,
    lam=1.0,
    min_denom: float = MIN_DENOM,
) -> np.ndarray:
    """NumPy ``F_{P_i, lam}^{-1}(x_i)``; raises :class:`InverseMapDomainError` on failure."""
    centers, normals, distances, mask, promoted = _validate_numpy(
        centers, normals, distances, mask
    )
    x = np.asarray(x, dtype=np.float64)
    if promoted:
        x = x[None]
    lam_arr = _check_lambda_numpy(lam, (centers.shape[0], centers.shape[1]))
    g = gauge_values_numpy(x, centers, normals, distances, mask)
    denom = 1.0 - g / (lam_arr[..., None] if lam_arr.ndim == 2 else lam_arr)
    bad = ~np.isfinite(denom) | (denom < min_denom)
    if np.any(bad):
        worst = float(np.nanmin(denom)) if np.size(denom) else float("nan")
        raise InverseMapDomainError(
            f"{int(np.sum(bad))} point(s) outside the expanded inverse-map domain "
            f"(min 1 - g/lambda = {worst:.3e} < {min_denom})",
            gauge_values=g,
        )
    out = centers + (x - centers) / denom[..., None]
    return out[0] if promoted else out
