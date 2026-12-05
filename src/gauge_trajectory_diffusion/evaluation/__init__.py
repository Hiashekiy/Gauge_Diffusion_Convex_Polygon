"""Evaluation: geometric safety and map-coordinate alignment."""

from __future__ import annotations

from .geometry_validation import SafetyReport, validate_batch, validate_trajectory
from .map_alignment import AlignmentReport, alignment_report, check_scale_consistency, ramp_map
from .validation_config import (
    ValidationConfig,
    ValidationConfigError,
    load_config,
    validate_with_config,
)

__all__ = [
    "AlignmentReport",
    "SafetyReport",
    "ValidationConfig",
    "ValidationConfigError",
    "alignment_report",
    "check_scale_consistency",
    "load_config",
    "ramp_map",
    "validate_batch",
    "validate_trajectory",
    "validate_with_config",
]
