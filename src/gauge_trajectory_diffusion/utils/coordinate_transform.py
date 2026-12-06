"""The single physical <-> pixel <-> feature-grid conversion used everywhere.

Conventions fixed by this module (and checked by ``tests/trajectory``):

* pixel coordinates are continuous: pixel ``(row, col)`` has its centre at
  ``col`` / ``row``, x to the right, y up, so row 0 is the top of the image;
* the physical coordinate of a pixel centre is ``(origin_x + (col + 0.5) * res,
  origin_y + (height - row - 0.5) * res)``;
* a feature map with stride ``s`` is sampled with ``torch.nn.functional.grid_sample``
  and ``align_corners=False``; its normalised coordinate is derived from the *pixel*
  coordinate only, ``gx = (2 col + 1) / width - 1``, which is independent of ``s``
  because a stride-``s`` cell centre sits at pixel ``f * s + (s - 1) / 2``.

Keeping one implementation matters: the network, the collision loss and the map
alignment tests must agree bit for bit, or a wrong-looking loss silently comes from a
half-pixel shift rather than from the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


class MapCoordinateError(ValueError):
    """Raised when map geometry or a query tensor has an impossible shape."""


@dataclass(frozen=True)
class MapGeometry:
    """Pixel grid of the map and the affine map from pixels to physical metres.

    ``origin_x`` / ``origin_y`` is the physical coordinate of the map corner that
    belongs to pixel ``(row = height - 1, col = 0)``, i.e. the lower-left corner.
    """

    width: int = 256
    height: int = 256
    resolution: float = 0.05
    origin_x: float = 0.0
    origin_y: float = 0.0
    tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if int(self.width) < 1 or int(self.height) < 1:
            raise MapCoordinateError(
                f"map size must be positive, got {self.width}x{self.height}"
            )
        if not self.resolution > 0.0:
            raise MapCoordinateError(f"resolution must be > 0, got {self.resolution}")
        object.__setattr__(self, "width", int(self.width))
        object.__setattr__(self, "height", int(self.height))
        object.__setattr__(self, "resolution", float(self.resolution))
        object.__setattr__(self, "origin_x", float(self.origin_x))
        object.__setattr__(self, "origin_y", float(self.origin_y))

    # ------------------------------------------------------------- geometry
    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(xmin, ymin, xmax, ymax)`` of the physical map rectangle."""
        return (
            self.origin_x,
            self.origin_y,
            self.origin_x + self.width * self.resolution,
            self.origin_y + self.height * self.resolution,
        )

    @property
    def span(self) -> float:
        """Shortest map side in physical units, used as the outside-distance scale."""
        return min(self.width, self.height) * self.resolution

    def feature_size(self, stride: int) -> tuple[int, int]:
        """``(height, width)`` of the feature map with the given stride."""
        stride = int(stride)
        if stride < 1:
            raise MapCoordinateError(f"stride must be >= 1, got {stride}")
        if self.width % stride or self.height % stride:
            raise MapCoordinateError(
                f"stride {stride} does not divide the {self.width}x{self.height} map"
            )
        return self.height // stride, self.width // stride

    # ------------------------------------------------------------ transforms
    def physical_to_pixel(self, xy: torch.Tensor) -> torch.Tensor:
        """Physical ``(..., 2)`` -> continuous ``(col, row)``; no clamping."""
        _check_points(xy)
        x = xy[..., 0]
        y = xy[..., 1]
        col = (x - self.origin_x) / self.resolution - 0.5
        row = self.height - (y - self.origin_y) / self.resolution - 0.5
        return torch.stack([col, row], dim=-1)

    def pixel_to_physical(self, colrow: torch.Tensor) -> torch.Tensor:
        """Continuous ``(col, row)`` -> physical ``(..., 2)``."""
        _check_points(colrow)
        x = self.origin_x + (colrow[..., 0] + 0.5) * self.resolution
        y = self.origin_y + (self.height - colrow[..., 1] - 0.5) * self.resolution
        return torch.stack([x, y], dim=-1)

    def pixel_to_grid(self, colrow: torch.Tensor) -> torch.Tensor:
        """Continuous pixel coordinate -> ``grid_sample`` coordinate (``align_corners=False``)."""
        _check_points(colrow)
        gx = (2.0 * colrow[..., 0] + 1.0) / self.width - 1.0
        gy = (2.0 * colrow[..., 1] + 1.0) / self.height - 1.0
        return torch.stack([gx, gy], dim=-1)

    def grid_to_pixel(self, grid: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`pixel_to_grid`."""
        _check_points(grid)
        col = (grid[..., 0] + 1.0) * self.width / 2.0 - 0.5
        row = (grid[..., 1] + 1.0) * self.height / 2.0 - 0.5
        return torch.stack([col, row], dim=-1)

    def physical_to_grid(self, xy: torch.Tensor) -> torch.Tensor:
        """Physical ``(..., 2)`` -> ``grid_sample`` coordinate; values outside the map are kept."""
        return self.pixel_to_grid(self.physical_to_pixel(xy))

    def grid_to_physical(self, grid: torch.Tensor) -> torch.Tensor:
        """Inverse of :meth:`physical_to_grid`."""
        return self.pixel_to_physical(self.grid_to_pixel(grid))

    # ------------------------------------------------------------- inside test
    def normalized(self, xy: torch.Tensor) -> torch.Tensor:
        """Fractional position ``(u, v)`` in ``[0, 1]`` across the map; ``v`` grows upwards."""
        _check_points(xy)
        u = (xy[..., 0] - self.origin_x) / (self.width * self.resolution)
        v = (xy[..., 1] - self.origin_y) / (self.height * self.resolution)
        return torch.stack([u, v], dim=-1)

    def inside(self, xy: torch.Tensor) -> torch.Tensor:
        """Boolean ``(...,)`` mask: True when the point is inside the map rectangle.

        The test is inclusive at the boundary and uses a tolerance relative to the map
        side, because a point produced by a Gauge map at ``g = 1`` lands exactly on the
        wall and floating point rounding decides the last bit.
        """
        uv = self.normalized(xy)
        tol = float(self.tolerance)
        lo = uv >= -tol
        hi = uv <= 1.0 + tol
        return lo.all(dim=-1) & hi.all(dim=-1)

    def outside_distance(self, xy: torch.Tensor) -> torch.Tensor:
        """Euclidean distance from the map rectangle, zero inside (differentiable).

        Every interior point has dx = dy = 0, and sqrt has an infinite derivative there.
        The collision loss never reads that branch for interior points, but the masked
        branch still receives a zero gradient, and zero times infinity is nan: one
        interior sample would poison the whole map term.  The square root is taken on a
        substitute value of one wherever the offset is exactly zero, so the branch carries
        a zero gradient instead of nan.
        """
        xmin, ymin, xmax, ymax = self.extent
        dx = torch.clamp(xmin - xy[..., 0], min=0.0) + torch.clamp(xy[..., 0] - xmax, min=0.0)
        dy = torch.clamp(ymin - xy[..., 1], min=0.0) + torch.clamp(xy[..., 1] - ymax, min=0.0)
        squared = dx * dx + dy * dy
        positive = squared > 0.0
        safe = torch.where(positive, squared, torch.ones_like(squared))
        return torch.where(positive, torch.sqrt(safe), torch.zeros_like(squared))

    # ----------------------------------------------------------- serialisation
    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "resolution": self.resolution,
            "origin_x": self.origin_x,
            "origin_y": self.origin_y,
            "tolerance": self.tolerance,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MapGeometry":
        if not isinstance(data, dict):
            raise MapCoordinateError(f"map geometry record must be a dict, got {type(data).__name__}")
        missing = [k for k in ("width", "height", "resolution") if k not in data]
        if missing:
            raise MapCoordinateError(f"map geometry record is missing {missing}")
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            resolution=float(data["resolution"]),
            origin_x=float(data.get("origin_x", 0.0)),
            origin_y=float(data.get("origin_y", 0.0)),
            tolerance=float(data.get("tolerance", 1e-6)),
        )


def _check_points(points: torch.Tensor) -> None:
    if not isinstance(points, torch.Tensor):
        raise MapCoordinateError(f"expected a torch tensor, got {type(points).__name__}")
    if points.dim() < 1 or points.shape[-1] != 2:
        raise MapCoordinateError(f"points must be (..., 2), got {tuple(points.shape)}")
    if not points.is_floating_point():
        raise MapCoordinateError(f"points must be floating point, got {points.dtype}")
