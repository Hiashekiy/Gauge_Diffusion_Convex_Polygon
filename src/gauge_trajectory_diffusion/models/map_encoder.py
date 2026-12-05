"""Two-branch multi-scale map encoder.

Occupancy and SDF keep their own stem and their own residual stack, and are only fused
after both have reached 1/8 resolution: occupancy carries where the obstacle *is*, the
SDF carries how far free space *extends*, and fusing at the input would let one of them
overwrite the other before either has been differentiated.

Output tokens, ``1344 = 32^2 + 16^2 + 8^2`` at a 256 x 256 map:

    features[8]   (B, 256, 32, 32)
    features[16]  (B, 256, 16, 16)
    features[32]  (B, 256,  8,  8)
    tokens        (B, 1344, 256)      flattened, each token carries a 2-D positional code
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..utils.coordinate_transform import MapGeometry
from .embeddings import sinusoidal_2d

DEFAULT_SCALES = (8, 16, 32)
#: physical length that maps to one unit of the positional encoding (metres)
DEFAULT_POS_REFERENCE = 10.0


def feature_physical_coordinates(
    geom: MapGeometry, height: int, width: int
) -> torch.Tensor:
    """Physical ``(x, y)`` of every cell centre, row-major, shape ``(height*width, 2)``.

    A feature cell covers ``stride = geom.height / height`` map pixels; its centre sits
    half a stride inside the block, which is the pixel centre the sampler also uses.

    The downsampling path must agree with this convention: a ``3x3 / stride 2 / pad 1``
    convolution puts its receptive-field centre at pixel ``s*j`` (not ``s*j + (s-1)/2``),
    which would shift the 1/8 features by 3.5 pixels and the 1/32 features by 15.5 pixels
    relative to the coordinates computed here.  ``ConvNormAct`` therefore uses
    ``kernel == stride`` with no padding whenever it downsamples, so that cell ``j`` of a
    1/s map really is the box ``[s*j, s*j + s - 1]`` averaged.

    Row 0 is the top of the map, so ``y`` decreases as the row index grows.
    """
    stride_x = geom.width / float(width)
    stride_y = geom.height / float(height)
    rows = torch.arange(height, dtype=torch.float64)
    cols = torch.arange(width, dtype=torch.float64)
    x = (cols + 0.5) * stride_x * geom.resolution + geom.origin_x
    y = (geom.height - (rows + 0.5) * stride_y) * geom.resolution + geom.origin_y
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1).to(torch.float32)


class ConvNormAct(nn.Module):
    """Conv + norm + activation, with the stride-2 case aligned to the area convention.

    ``kernel == stride`` and ``padding == 0`` when downsampling: output ``j`` then covers
    input ``[s*j, s*j + s - 1]`` and its centre sits at ``s*j + (s-1)/2``, exactly the
    coordinate :func:`feature_physical_coordinates` assigns to cell ``j``.  A 3x3 stride-2
    convolution would centre at ``s*j`` instead and silently offset every map token.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        groups: int = 8,
        kernel_size: int | None = None,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if kernel_size is None:
            kernel_size = 3 if stride == 1 else stride
        if padding is None:
            padding = 1 if stride == 1 else 0
        if stride > 1 and kernel_size != stride:
            raise ValueError(
                f"downsampling must use kernel == stride for centre alignment, got "
                f"kernel {kernel_size} with stride {stride}"
            )
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding)
        self.norm = nn.GroupNorm(min(groups, out_ch), out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, channels), channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(groups, channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = self.conv2(self.act(self.norm2(h)))
        return self.act(x + h)


class BranchEncoder(nn.Module):
    """One single-channel map -> 1/8-resolution feature stack."""

    def __init__(self, base: int = 32, groups: int = 8) -> None:
        super().__init__()
        self.stem = ConvNormAct(1, base, stride=2, groups=groups)              # 1/2
        self.stage2 = ConvNormAct(base, base, stride=1, groups=groups)
        self.stage4 = ConvNormAct(base, base * 2, stride=2, groups=groups)      # 1/4
        self.stage4b = ResBlock(base * 2, groups)
        self.stage8 = ConvNormAct(base * 2, base * 4, stride=2, groups=groups)  # 1/8
        self.stage8b = ResBlock(base * 4, groups)

    @property
    def out_channels(self) -> int:
        return int(self.stage8.conv.out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage2(h)
        h = self.stage4(h)
        h = self.stage4b(h)
        h = self.stage8(h)
        return self.stage8b(h)


class MapEncoder(nn.Module):
    """Occupancy + SDF -> multi-scale features and a flat token sequence."""

    def __init__(
        self,
        hidden: int = 256,
        base: int = 32,
        scales: tuple[int, ...] = DEFAULT_SCALES,
        groups: int = 8,
        pos_reference: float = DEFAULT_POS_REFERENCE,
    ) -> None:
        super().__init__()
        if tuple(scales) != tuple(sorted(scales)):
            raise ValueError(f"scales must be ascending, got {scales}")
        if scales[0] != 8:
            raise ValueError(f"the fused branch is at 1/8 resolution, got scales {scales}")
        if not pos_reference > 0.0:
            raise ValueError(f"pos_reference must be positive, got {pos_reference}")
        self.pos_reference = float(pos_reference)
        self.scales = tuple(int(s) for s in scales)
        self.hidden = int(hidden)
        self.occ = BranchEncoder(base, groups)
        self.sdf = BranchEncoder(base, groups)
        fused_in = self.occ.out_channels + self.sdf.out_channels
        self.fuse = nn.Sequential(
            nn.Conv2d(fused_in, hidden, 1),
            nn.GroupNorm(min(groups, hidden), hidden),
            nn.SiLU(),
            ResBlock(hidden, groups),
        )
        self.down = nn.ModuleList(
            [
                nn.Sequential(
                    ConvNormAct(hidden, hidden, stride=2, groups=groups),
                    ResBlock(hidden, groups),
                )
                for _ in range(len(self.scales) - 1)
            ]
        )
        self.pos_proj = nn.ModuleList([nn.Linear(hidden, hidden) for _ in self.scales])

    def forward(
        self, occupancy: torch.Tensor, sdf: torch.Tensor, geom: MapGeometry
    ) -> dict:
        if occupancy.dim() != 4 or occupancy.shape[1] != 1:
            raise ValueError(f"occupancy must be (B, 1, H, W), got {tuple(occupancy.shape)}")
        if sdf.shape != occupancy.shape:
            raise ValueError(
                f"occupancy and sdf must have the same shape, got {tuple(occupancy.shape)} "
                f"and {tuple(sdf.shape)}"
            )
        fused = self.fuse(torch.cat([self.occ(occupancy), self.sdf(sdf)], dim=1))
        features: dict[int, torch.Tensor] = {}
        tokens = []
        level = fused
        for index, scale in enumerate(self.scales):
            if index > 0:
                level = self.down[index - 1](level)
            expected = geom.feature_size(scale)
            if tuple(level.shape[-2:]) != expected:
                raise ValueError(
                    f"scale 1/{scale} produced {tuple(level.shape[-2:])}, expected {expected}; "
                    f"map is {geom.height}x{geom.width}"
                )
            features[scale] = level
            tokens.append(self._tokens(level, scale, geom))
        return {"features": features, "tokens": torch.cat(tokens, dim=1)}

    def _tokens(self, feature: torch.Tensor, scale: int, geom: MapGeometry) -> torch.Tensor:
        """Flatten one scale and add the positional code of each cell's physical centre."""
        b, c, hf, wf = feature.shape
        xy = feature_physical_coordinates(geom, hf, wf).to(device=feature.device, dtype=feature.dtype)
        pos = sinusoidal_2d(xy[:, 0] / self.pos_reference, xy[:, 1] / self.pos_reference, c)
        pos = pos.reshape(1, hf * wf, c)
        pos = self.pos_proj[self.scales.index(scale)](pos)
        return feature.reshape(b, c, hf * wf).transpose(1, 2) + pos
