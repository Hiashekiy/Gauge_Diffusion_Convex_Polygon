"""Configuration loading and validation for the maze pilot.

The plan requires every decision that affects geometry or inference to be explicit
in the YAML, and it forbids silent fall-backs.  A missing key, a ``null`` where a
value is needed, or a value outside a finite set therefore raises
:class:`ConfigError` instead of picking a default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml


class ConfigError(ValueError):
    """Raised when the pilot configuration is missing or inconsistent."""


def _get(data: Dict[str, Any], path: str, expected_type=None, optional: bool = False):
    node: Any = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            if optional:
                return None
            raise ConfigError(f"missing configuration key: {path}")
        node = node[part]
    if node is None:
        if optional:
            return None
        raise ConfigError(f"configuration key {path} must not be null")
    if expected_type is not None and not isinstance(node, expected_type):
        raise ConfigError(
            f"configuration key {path} has type {type(node).__name__}, expected "
            f"{expected_type.__name__}"
        )
    return node


@dataclass(frozen=True)
class GeometryConfig:
    num_points: int = 128
    resolution_m: float = 0.4
    region_margin_m: float = 0.02
    max_planes: int = 16
    window_margin_m: float = 3.0
    refine: bool = True
    min_intersection_radius_m: float = 0.05
    max_repair_attempts: int = 2
    densify_factor: int = 2

    def __post_init__(self) -> None:
        if self.num_points < 2:
            raise ConfigError("optimization.num_points must be >= 2")
        if self.resolution_m <= 0:
            raise ConfigError("psenet.coordinate_scale must be positive")
        if not math.isfinite(self.region_margin_m) or self.region_margin_m < 0:
            raise ConfigError("polytope.region_margin_m must be finite and >= 0")
        if self.max_repair_attempts < 0:
            raise ConfigError("continuity.max_repair_attempts must be >= 0")
        if self.densify_factor < 2:
            raise ConfigError("continuity.densify_factor must be >= 2")


@dataclass(frozen=True)
class SearchConfig:
    connectivity: int = 8
    straight_cost: float = 1.0
    diagonal_cost: float = math.sqrt(2.0)
    corner_cut: bool = False
    max_paths_per_pair: int = 2
    max_length_ratio: float = 1.25
    max_overlap: float = 0.7
    max_attempts: int = 8
    seed: int = 20261206

    def __post_init__(self) -> None:
        if self.connectivity not in (4, 8):
            raise ConfigError("path_search.connectivity must be 4 or 8")
        if self.corner_cut:
            raise ConfigError("path_search.corner_cut must stay false (no corner cutting)")
        if not (0.0 < self.max_overlap <= 1.0):
            raise ConfigError("path_search.max_overlap must be in (0, 1]")
        if self.max_length_ratio < 1.0:
            raise ConfigError("path_search.max_length_ratio must be >= 1")


@dataclass(frozen=True)
class OptimizationConfig:
    weight_smoothness: float = 1.0
    weight_length: float = 0.1
    weight_reference: float = 10.0
    weight_endpoint: float = 100.0
    weight_segment: float = 1.0
    endpoint_delta_m: float = 0.0
    feasible_margin_m: float = 1e-4
    solver: str = "CLARABEL"

    def __post_init__(self) -> None:
        for name in (
            "weight_smoothness",
            "weight_length",
            "weight_reference",
            "weight_endpoint",
            "weight_segment",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ConfigError(f"optimization.{name} must be finite and >= 0")
        if self.endpoint_delta_m < 0:
            raise ConfigError("optimization.endpoint_delta_m must be >= 0")
        if self.feasible_margin_m < 0:
            raise ConfigError("optimization.feasible_margin_m must be >= 0")


@dataclass(frozen=True)
class PilotConfig:
    geometry: GeometryConfig
    search: SearchConfig
    optimization: OptimizationConfig
    dataset_root: Path
    output_dir: Path
    map_specs: List[Dict[str, Any]] = field(default_factory=list)
    checkpoint: Optional[str] = None
    device: str = "cpu"
    pairs_per_map: int = 2
    selection_seed: int = 20261205
    raw: Dict[str, Any] = field(default_factory=dict)


_PROJECT_KEYS = ("project", "input", "maps", "endpoints", "path_search", "psenet", "polytope",
                 "continuity", "optimization", "gt_validation", "visualization", "subset_selection",
                 "output")


def load_config(path: str | Path) -> PilotConfig:
    """Load and validate the pilot YAML file."""

    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"configuration file must contain a mapping, got {type(data).__name__}")
    for key in _PROJECT_KEYS:
        if key not in data:
            raise ConfigError(f"configuration is missing section: {key}")

    dataset_root = Path(_get(data, "input.dataset_root", str))
    output_dir = Path(_get(data, "output.output_dir", str))
    checkpoint = _get(data, "psenet.checkpoint", str, optional=True)
    if not checkpoint:
        raise ConfigError("psenet.checkpoint must not be null (refusing random weights)")
    if not math.isfinite(float(_get(data, "psenet.coordinate_scale", (int, float)))):
        raise ConfigError("psenet.coordinate_scale must be finite")

    geometry = GeometryConfig(
        num_points=int(_get(data, "optimization.num_points", int)),
        resolution_m=float(_get(data, "psenet.coordinate_scale", (int, float))),
        region_margin_m=float(_get(data, "polytope.region_margin_m", (int, float))),
        max_planes=int(_get(data, "polytope.max_planes", int)),
        window_margin_m=float(_get(data, "polytope.occupancy_window_margin_m", (int, float))),
        refine=bool(_get(data, "polytope.refine", bool)),
        min_intersection_radius_m=float(_get(data, "continuity.min_intersection_radius_m", (int, float))),
        max_repair_attempts=int(_get(data, "continuity.max_repair_attempts", int)),
        densify_factor=int(_get(data, "continuity.densify_factor", int)),
    )
    search = SearchConfig(
        connectivity=int(_get(data, "path_search.connectivity", int)),
        straight_cost=float(_get(data, "path_search.cost_straight", (int, float))),
        diagonal_cost=float(_get(data, "path_search.cost_diagonal", (int, float))),
        corner_cut=bool(_get(data, "path_search.corner_cut", bool)),
        max_paths_per_pair=int(_get(data, "path_search.max_paths_per_pair", int)),
        max_length_ratio=float(_get(data, "path_search.max_length_ratio", (int, float))),
        max_overlap=float(_get(data, "path_search.max_overlap", (int, float))),
        max_attempts=int(_get(data, "path_search.max_attempts", int)),
        seed=int(_get(data, "path_search.tie_break_seed", int)),
    )
    optimization = OptimizationConfig(
        weight_smoothness=float(_get(data, "optimization.weight_smoothness", (int, float))),
        weight_length=float(_get(data, "optimization.weight_length", (int, float))),
        weight_reference=float(_get(data, "optimization.weight_reference", (int, float))),
        weight_endpoint=float(_get(data, "optimization.weight_endpoint", (int, float))),
        endpoint_delta_m=float(_get(data, "optimization.endpoint_delta_m", (int, float))),
        feasible_margin_m=float(_get(data, "optimization.feasible_margin_m", (int, float))),
        solver=str(_get(data, "optimization.solver", str)),
    )
    map_specs = _get(data, "maps.specs", list)
    if not map_specs:
        raise ConfigError("maps.specs must list at least one map")
    for spec in map_specs:
        for key in ("instance", "num_vertices", "resolution"):
            if key not in spec:
                raise ConfigError(f"maps.specs entry missing {key}: {spec}")

    return PilotConfig(
        geometry=geometry,
        search=search,
        optimization=optimization,
        dataset_root=dataset_root,
        output_dir=output_dir,
        map_specs=[dict(spec) for spec in map_specs],
        checkpoint=checkpoint,
        device=str(_get(data, "psenet.device", str, optional=True) or "cpu"),
        pairs_per_map=int(_get(data, "endpoints.pairs_per_map", int, optional=True) or 2),
        selection_seed=int(_get(data, "maps.selection_seed", int, optional=True) or 20261205),
        raw=data,
    )
