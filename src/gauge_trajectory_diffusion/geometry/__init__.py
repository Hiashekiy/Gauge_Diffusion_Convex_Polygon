"""Geometric building blocks: point-wise Gauge maps and convex corridor constraints."""

from __future__ import annotations

from .corridor_constraints import (
    CorridorError,
    HalfspaceSet,
    PolygonArrays,
    broadcast_polygon,
    build_pointwise_polygons,
    corridor_from_vertices,
    intersect_halfspaces,
    polygons_from_halfspaces,
    validate_adjacent_shared_corridor,
)
from .pointwise_gauge import (
    INVERSE_ERRORS,
    PointwisePolygons,
    forward,
    forward_numpy,
    gauge_values,
    gauge_values_numpy,
    inverse,
    inverse_numpy,
)

__all__ = [
    "CorridorError",
    "HalfspaceSet",
    "INVERSE_ERRORS",
    "PointwisePolygons",
    "PolygonArrays",
    "broadcast_polygon",
    "build_pointwise_polygons",
    "corridor_from_vertices",
    "forward",
    "forward_numpy",
    "gauge_values",
    "gauge_values_numpy",
    "intersect_halfspaces",
    "inverse",
    "inverse_numpy",
    "polygons_from_halfspaces",
    "validate_adjacent_shared_corridor",
]
