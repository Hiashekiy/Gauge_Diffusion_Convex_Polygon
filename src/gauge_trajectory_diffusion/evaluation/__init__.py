"""Evaluation: geometric safety and map-coordinate alignment."""

from __future__ import annotations

from .geometry_validation import SafetyReport, validate_batch, validate_trajectory
from .map_alignment import AlignmentReport, alignment_report, check_scale_consistency, ramp_map

__all__ = [
    "AlignmentReport",
    "SafetyReport",
    "alignment_report",
    "check_scale_consistency",
    "ramp_map",
    "validate_batch",
    "validate_trajectory",
]
