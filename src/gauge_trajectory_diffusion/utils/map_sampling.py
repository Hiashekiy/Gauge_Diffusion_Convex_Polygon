"""Sampling a feature map (or the SDF) at physical trajectory points.

Two rules from the specification are enforced here rather than at the call sites:

* the query coordinate is always the physical pre-image produced by the Gauge map,
  never the latent ``z_t`` and never the standardised ``u_t``;
* a query outside the map is never clamped to the border.  Feature queries return a
  validity mask so the caller can substitute a fixed out-of-bounds marker, and the SDF
  query returns an analytic continuation that keeps a non-zero gradient, so the
  collision loss can still pull an escaped point back.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .coordinate_transform import MapCoordinateError, MapGeometry


def _prepare_grid(xy: torch.Tensor, geom: MapGeometry) -> tuple[torch.Tensor, torch.Tensor]:
    if xy.dim() != 3 or xy.shape[-1] != 2:
        raise MapCoordinateError(f"query points must be (B, N, 2), got {tuple(xy.shape)}")
    grid = geom.physical_to_grid(xy)
    valid = geom.inside(xy)
    return grid, valid


def sample_feature_map(
    feature: torch.Tensor,
    xy: torch.Tensor,
    geom: MapGeometry,
    *,
    padding_mode: str = "zeros",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear sample ``feature`` at physical points ``xy``.

    Returns ``(values, valid)`` with ``values`` shaped ``(B, C, N)`` and ``valid`` shaped
    ``(B, N)``.  ``values`` is *not* masked: reading it without ``valid`` is a bug at the
    call site, which is why both are returned together.
    """
    if feature.dim() != 4:
        raise MapCoordinateError(f"feature map must be (B, C, H, W), got {tuple(feature.shape)}")
    b, c, hf, wf = feature.shape
    grid, valid = _prepare_grid(xy, geom)
    if grid.shape[0] != b:
        raise MapCoordinateError(
            f"query batch {grid.shape[0]} does not match the feature batch {b}"
        )
    expected = geom.feature_size(geom.width // wf)
    if expected != (hf, wf):
        raise MapCoordinateError(
            f"feature map {hf}x{wf} does not match the {geom.width}x{geom.height} map geometry"
        )
    n = grid.shape[1]
    sampled = F.grid_sample(
        feature,
        grid.reshape(b, 1, n, 2).to(feature.dtype),
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=False,
    )
    return sampled.reshape(b, c, n), valid


def sample_feature_maps(
    features: list[torch.Tensor] | tuple[torch.Tensor, ...],
    xy: torch.Tensor,
    geom: MapGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample several feature maps and concatenate them along the channel axis."""
    if not features:
        raise MapCoordinateError("at least one feature map is required")
    values = []
    valid = None
    for feature in features:
        value, v = sample_feature_map(feature, xy, geom)
        values.append(value)
        valid = v if valid is None else (valid & v)
    return torch.cat(values, dim=1), valid


def sdf_with_outside_continuation(
    sdf: torch.Tensor,
    xy: torch.Tensor,
    geom: MapGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample the signed distance field, ``(B, N)``, with an analytic outside value.

    Inside the map the value is the bilinear interpolation of ``sdf``.  Outside, the
    value is ``-distance_to_map_rectangle`` (the same sign convention as the field:
    positive is free space).  This is continuous on the border and keeps a gradient, so
    a point that leaves the map is penalised and can be pushed back; clamping the
    coordinate to the border would freeze the gradient at zero.
    """
    if sdf.dim() != 4 or sdf.shape[1] != 1:
        raise MapCoordinateError(f"sdf must be (B, 1, H, W), got {tuple(sdf.shape)}")
    values, valid = sample_feature_map(sdf, xy, geom)
    values = values[:, 0, :]
    outside = -geom.outside_distance(xy)
    return torch.where(valid, values, outside.to(values.dtype)), valid
