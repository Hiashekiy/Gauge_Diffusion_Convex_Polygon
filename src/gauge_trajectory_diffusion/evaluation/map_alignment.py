"""Map-alignment helpers: prove that a physical point is looked up at the right cell.

The trap this module exists for: sampling a feature map with grid coordinates when the
caller supplied physical coordinates (or vice versa) still returns a plausible tensor.
The check is a ramp map whose value at a pixel *is* the physical coordinate of that
pixel; sampling it at physical points must reproduce the coordinate, at every scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..utils.coordinate_transform import MapGeometry
from ..utils.map_sampling import sample_feature_map


@dataclass
class AlignmentReport:
    max_error: float
    axis: str
    num_points: int
    valid_fraction: float

    @property
    def ok(self) -> bool:
        return self.max_error <= 1e-5

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "max_error": self.max_error,
            "axis": self.axis,
            "num_points": self.num_points,
            "valid_fraction": self.valid_fraction,
        }


def ramp_map(geom: MapGeometry, axis: str = "x") -> torch.Tensor:
    """``(1, 1, H, W)`` whose value at a pixel centre is that pixel's physical coordinate."""
    rows = torch.arange(geom.height, dtype=torch.float64)
    cols = torch.arange(geom.width, dtype=torch.float64)
    x = geom.origin_x + (cols + 0.5) * geom.resolution
    y = geom.origin_y + (geom.height - rows - 0.5) * geom.resolution
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    if axis == "x":
        values = grid_x
    elif axis == "y":
        values = grid_y
    else:
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")
    return values.to(torch.float32).reshape(1, 1, geom.height, geom.width)


def physical_coordinate_error(
    geom: MapGeometry, axis: str = "x", num_points: int = 512, seed: int = 0
) -> dict:
    """Sample the ramp at random interior physical points and report the error."""
    ramp = ramp_map(geom, axis)
    gen = torch.Generator().manual_seed(int(seed))
    pad = 2.0 * geom.resolution
    xmin, ymin, xmax, ymax = geom.extent
    lo = torch.tensor([xmin + pad, ymin + pad], dtype=torch.float64)
    hi = torch.tensor([xmax - pad, ymax - pad], dtype=torch.float64)
    xy = lo + (hi - lo) * torch.rand((1, int(num_points), 2), generator=gen, dtype=torch.float64)
    values, valid = sample_feature_map(ramp, xy, geom)
    expected = xy[..., 0] if axis == "x" else xy[..., 1]
    err = (values[0, 0].to(torch.float64) - expected[0]).abs()
    return {
        "axis": axis,
        "num_points": int(num_points),
        "max_error": float(err.max()),
        "mean_error": float(err.mean()),
        "valid_fraction": float(valid.to(torch.float64).mean()),
    }


def alignment_report(geom: MapGeometry, num_points: int = 512) -> AlignmentReport:
    """Both axes, worst error wins."""
    reports = [physical_coordinate_error(geom, axis, num_points) for axis in ("x", "y")]
    worst = max(reports, key=lambda r: r["max_error"])
    return AlignmentReport(
        max_error=float(worst["max_error"]),
        axis=str(worst["axis"]),
        num_points=int(num_points),
        valid_fraction=float(min(r["valid_fraction"] for r in reports)),
    )


def check_scale_consistency(
    geom: MapGeometry, scales: tuple[int, ...] = (8, 16, 32), num_points: int = 128, seed: int = 1
) -> dict:
    """A ramp survives down-sampling, so every scale must reproduce the same coordinate.

    If a scale is looked up with the wrong cell grid, the error grows with the scale
    factor, which is exactly what this check will show.
    """
    gen = torch.Generator().manual_seed(int(seed))
    xmin, ymin, xmax, ymax = geom.extent
    report: dict = {}
    for scale in scales:
        import torch.nn.functional as F

        # Stay a half coarse pixel away from the border: bilinear sampling of the outermost
        # coarse pixel is damped by zero padding, which is a property of the sampler, not a
        # misalignment, and would otherwise mask the signal this check exists for.
        pad = 0.5 * float(scale) * geom.resolution
        lo = torch.tensor([xmin + pad, ymin + pad], dtype=torch.float64)
        hi = torch.tensor([xmax - pad, ymax - pad], dtype=torch.float64)
        xy = lo + (hi - lo) * torch.rand((1, int(num_points), 2), generator=gen, dtype=torch.float64)
        ramp = ramp_map(geom, "x")
        down = F.avg_pool2d(ramp, kernel_size=int(scale), stride=int(scale))
        values, valid = sample_feature_map(down, xy, geom)
        err = (values[0, 0].to(torch.float64) - xy[..., 0][0]).abs()
        report[f"1/{scale}"] = {
            "feature_shape": list(down.shape[-2:]),
            "max_error": float(err.max()),
            "valid_fraction": float(valid.to(torch.float64).mean()),
        }
    return report
