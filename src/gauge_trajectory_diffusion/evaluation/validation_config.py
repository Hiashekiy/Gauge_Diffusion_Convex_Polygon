"""Wiring the ``validation:`` block of the YAML into the safety checks.

The YAML block alone proves nothing.  A run that sets ``use_occupancy_traversal: true`` but
never passes an occupancy grid would otherwise report "no collision" after only the SDF
sampling check, which is a different (weaker) test.  This module makes that failure loud:
requesting traversal without a grid raises instead of silently degrading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .geometry_validation import (
    DEFAULT_COLLISION_SPACING_FRACTION,
    SafetyReport,
    validate_trajectory,
)
from ..utils.coordinate_transform import MapGeometry


class ValidationConfigError(ValueError):
    """Raised when the validation settings cannot be honoured."""


@dataclass(frozen=True)
class ValidationConfig:
    """The ``validation:`` block, with the semantics each field actually has."""

    robot_radius: float = 0.0
    safe_clearance: float = 0.0
    collision_spacing_fraction: float = DEFAULT_COLLISION_SPACING_FRACTION
    use_occupancy_traversal: bool = True

    def validate(self) -> None:
        if self.robot_radius < 0.0:
            raise ValidationConfigError(f"robot_radius must be >= 0, got {self.robot_radius}")
        if self.safe_clearance < 0.0:
            raise ValidationConfigError(
                f"safe_clearance must be >= 0, got {self.safe_clearance}"
            )
        if not 0.0 < self.collision_spacing_fraction <= 1.0:
            raise ValidationConfigError(
                "collision_spacing_fraction must be in (0, 1], got "
                f"{self.collision_spacing_fraction}"
            )

    @property
    def required_clearance(self) -> float:
        """Distance the SDF must exceed: robot body plus safety margin."""
        return float(self.robot_radius) + float(self.safe_clearance)

    def to_kwargs(self, geom: MapGeometry, occupancy=None) -> dict:
        """Keyword arguments for :func:`validate_trajectory`.

        Raises when traversal is requested and no raster was supplied, because the
        alternative -- quietly running the SDF-only check -- would misreport the result.
        """
        self.validate()
        if self.use_occupancy_traversal and occupancy is None:
            raise ValidationConfigError(
                "validation.use_occupancy_traversal is true but no occupancy raster was "
                "passed; pass occupancy=map_occ or set use_occupancy_traversal: false "
                "and treat the result as an SDF approximation only"
            )
        return {
            "safe_clearance": self.required_clearance,
            "collision_spacing": self.collision_spacing_fraction * float(geom.resolution),
            "occupancy": occupancy if self.use_occupancy_traversal else None,
            "require_occupancy": self.use_occupancy_traversal,
        }

    @classmethod
    def from_dict(cls, block: dict | None) -> "ValidationConfig":
        block = dict(block or {})
        cfg = cls(
            robot_radius=float(block.get("robot_radius", 0.0)),
            safe_clearance=float(block.get("safe_clearance", 0.0)),
            collision_spacing_fraction=float(
                block.get("collision_spacing_fraction", DEFAULT_COLLISION_SPACING_FRACTION)
            ),
            use_occupancy_traversal=bool(block.get("use_occupancy_traversal", True)),
        )
        cfg.validate()
        return cfg


def load_config(path: str | Path) -> ValidationConfig:
    """Read the ``validation:`` block from a YAML config file."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValidationConfigError(f"{path} does not contain a mapping")
    return ValidationConfig.from_dict(data.get("validation"))


def validate_with_config(
    trajectory,
    polygons,
    corridors,
    start_goal,
    sdf,
    geom: MapGeometry,
    config: ValidationConfig | None = None,
    occupancy=None,
) -> SafetyReport:
    """`validate_trajectory` with the clearance and raster policy from the config."""
    config = config or ValidationConfig()
    kwargs = config.to_kwargs(geom, occupancy=occupancy)
    return validate_trajectory(
        trajectory,
        polygons,
        corridors,
        start_goal,
        sdf,
        geom,
        **kwargs,
    )
