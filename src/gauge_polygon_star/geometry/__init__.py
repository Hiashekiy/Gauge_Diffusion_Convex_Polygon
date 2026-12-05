"""Geometry core: convex polygons, half-spaces, gauge maps, stars."""

from .gauge import Gauge, InverseMapDomainError, MIN_DENOM
from .halfspace import Halfspaces, chebyshev_center
from .polygon import (
    CANVAS_SIZE,
    Polygon,
    PolygonValidationError,
    canonicalize_polygon,
    polygon_area,
    signed_area,
)
from .random_polygon import PROFILES, SamplerSpec, sample_polygon
from .star_generator import RHO, StarGenerationError, StarTarget, generate_star, star_directions
from .star_placement import StarPlacementSpec, sample_interior_point, sample_star

__all__ = [
    "CANVAS_SIZE",
    "Gauge",
    "InverseMapDomainError",
    "MIN_DENOM",
    "Halfspaces",
    "chebyshev_center",
    "Polygon",
    "PolygonValidationError",
    "canonicalize_polygon",
    "polygon_area",
    "signed_area",
    "PROFILES",
    "SamplerSpec",
    "sample_polygon",
    "RHO",
    "StarGenerationError",
    "StarTarget",
    "generate_star",
    "star_directions",
    "StarPlacementSpec",
    "sample_interior_point",
    "sample_star",
]
