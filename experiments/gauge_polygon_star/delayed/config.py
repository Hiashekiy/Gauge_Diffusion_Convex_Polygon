"""Typed view over ``configs/delayed_polygon_gauge.yaml`` (plan section 10).

The plan forbids hard-coding the trigger timestep, the noise schedule and the
data dimension, so every one of those values is read from the YAML and echoed
into the resolved manifest.  ``pi``-like constants are not configurable; only
the numbers the plan calls "配置项" live here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..utils import load_yaml

DEFAULT_CONFIG = "delayed_polygon_gauge"


STAR_FIELD_WIDTHS = {"center": 2, "orientation_sin_cos": 2, "scale": 1}


@dataclass
class StarConditionConfig:
    fields: tuple[str, ...] = ("center", "orientation_sin_cos", "scale")
    null_token: bool = True
    hidden: int = 128
    out_dim: int = 128

    @property
    def n_inputs(self) -> int:
        """(o_x, o_y, sin theta, cos theta, r) = 5 numbers for the plan's field set."""
        unknown = [f for f in self.fields if f not in STAR_FIELD_WIDTHS]
        if unknown:
            raise ValueError(f"unknown star condition field(s) {unknown}")
        return int(sum(STAR_FIELD_WIDTHS[f] for f in self.fields))

    @classmethod
    def from_dict(cls, data: dict) -> "StarConditionConfig":
        return cls(
            fields=tuple(data.get("fields", cls.fields)),
            null_token=bool(data.get("null_token", True)),
            hidden=int(data.get("hidden", 128)),
            out_dim=int(data.get("out_dim", 128)),
        )


@dataclass
class PolygonConditionConfig:
    null_token: bool = True
    max_edges: int = 10
    edge_features: tuple[str, ...] = ("normal_x", "normal_y", "offset")
    include_reference_point: bool = True
    freeze_after_trigger: bool = True
    edge_hidden: int = 128
    out_dim: int = 128

    @property
    def n_edge_features(self) -> int:
        return len(self.edge_features)

    @classmethod
    def from_dict(cls, data: dict) -> "PolygonConditionConfig":
        return cls(
            null_token=bool(data.get("null_token", True)),
            max_edges=int(data.get("max_edges", 10)),
            edge_features=tuple(data.get("edge_features", cls.edge_features)),
            include_reference_point=bool(data.get("include_reference_point", True)),
            freeze_after_trigger=bool(data.get("freeze_after_trigger", True)),
            edge_hidden=int(data.get("edge_hidden", 128)),
            out_dim=int(data.get("out_dim", 128)),
        )


@dataclass
class PolygonGeneratorConfig:
    """Plan §5.2: deterministic support-distance construction, no rejection sampling.

    ``mu_j ~ U(clearance_fraction * r)`` stands off the non-cut faces, ``K`` (1-3,
    growing if needed) carries a single ``tau`` cut depth solved by bisection.
    """

    source: str = "predicted_clean_star"
    use_real_obstacles: bool = False
    min_edges: int = 5
    max_edges: int = 10
    min_cut_edges: int = 1
    max_cut_edges: int = 3
    collision_target: float = 0.22
    collision_ratio_min: float = 0.15
    collision_ratio_max: float = 0.30
    clearance_fraction: tuple[float, float] = (0.05, 0.20)
    center_offset_fraction: float = 0.08
    center_margin_fraction: float = 0.02
    normal_phase_jitter: float = 0.2
    normal_gap_tol: float = 1e-9
    bisection_iters: int = 40
    min_offset_rel: float = 1e-5
    min_radius_px: float = 1e-6
    spread_ratio_floor: float = 1e-3
    area_rel_floor: float = 1e-4
    max_vertex_radius_fraction: float = 50.0
    deterministic_seed: bool = True

    #: keys of the retired random rejection generator; accepted (ignored) so that
    #: checkpoints and configs written before plan §5.2 still load.
    LEGACY_KEYS = (
        "max_attempts",
        "delta_adapt",
        "min_area_px2",
        "cut_depth_fraction",
        "active_edge_tol_px",
    )

    @classmethod
    def from_dict(cls, data: dict) -> "PolygonGeneratorConfig":
        cfg = cls()
        for key, value in data.items():
            if key in cls.LEGACY_KEYS:
                continue
            if not hasattr(cfg, key):
                raise KeyError(f"unknown polygon_generator key {key!r}")
            if key in ("clearance_fraction",):
                value = tuple(float(v) for v in value)
            setattr(cfg, key, value)
        if cfg.use_real_obstacles:
            raise ValueError(
                "use_real_obstacles must stay false: the polygon is a synthetic "
                "geometric condition, never a real obstacle map"
            )
        if cfg.source != "predicted_clean_star":
            raise ValueError(f"unsupported polygon source {cfg.source!r}")
        if not (0.0 <= cfg.collision_ratio_min < cfg.collision_ratio_max <= 1.0):
            raise ValueError("collision ratio window must satisfy 0 <= min < max <= 1")
        if not (cfg.collision_ratio_min <= cfg.collision_target <= cfg.collision_ratio_max):
            raise ValueError("collision_target must lie inside the acceptance window")
        if cfg.max_edges > 10:
            raise ValueError("plan section 1 fixes max_edges = 10")
        if not (1 <= cfg.min_cut_edges <= cfg.max_cut_edges <= cfg.max_edges):
            raise ValueError("need 1 <= min_cut_edges <= max_cut_edges <= max_edges")
        if not (0.0 <= cfg.center_offset_fraction < 1.0):
            raise ValueError("center_offset_fraction must be in [0, 1)")
        return cfg


@dataclass
class StarFeatureConfig:
    max_fit_residual: float = 0.60
    min_scale_px: float = 3.0
    inner_ratio_range: tuple[float, float] = (0.05, 0.90)

    @classmethod
    def from_dict(cls, data: dict) -> "StarFeatureConfig":
        cfg = cls()
        for key, value in data.items():
            if not hasattr(cfg, key):
                raise KeyError(f"unknown star_features key {key!r}")
            if key == "inner_ratio_range":
                value = tuple(float(v) for v in value)
            setattr(cfg, key, value)
        return cfg


@dataclass
class GaugeScheduleConfig:
    """λ_m = 19 G_m, kept as a *reported diagnostic* of the cut depth.

    Plan §4.4 retires the per-step λ_t schedule from the reverse process: the DDIM
    state stays in latent space and the Gauge decoder runs exactly once with
    λ = 1, so nothing here feeds the sampler any more.
    """

    initial_relative_displacement: float = 0.05
    initial_scale_rule: str = "19 * max_gauge"
    interpolation: str = "log_smoothstep"
    final_lambda: float = 1.0
    progress_source: str = "log_snr"
    apply_to: str = "predicted_clean_vertices"

    @property
    def lambda_multiplier(self) -> float:
        """``lambda_m = 19 G_m`` with 19 = (1 - eps) / eps for eps = 0.05."""
        eps = float(self.initial_relative_displacement)
        if not (0.0 < eps < 1.0):
            raise ValueError(f"initial_relative_displacement must be in (0,1), got {eps}")
        return (1.0 - eps) / eps

    @classmethod
    def from_dict(cls, data: dict) -> "GaugeScheduleConfig":
        cfg = cls()
        for key in (
            "initial_relative_displacement",
            "initial_scale_rule",
            "interpolation",
            "final_lambda",
            "progress_source",
            "apply_to",
            "feedback_to_ddim",
        ):
            if key == "feedback_to_ddim":
                # retired by plan §4.4: the switch no longer exists anywhere in the
                # pipeline, so a legacy value is inert.  It is *accepted* here only so
                # that pre-§5.2 configs (and checkpoints) stay readable.
                continue
            if key in data:
                setattr(cfg, key, data[key])
        if cfg.interpolation != "log_smoothstep":
            raise ValueError(f"unsupported interpolation {cfg.interpolation!r}")
        if cfg.progress_source != "log_snr":
            raise ValueError(f"unsupported progress source {cfg.progress_source!r}")
        if abs(float(cfg.final_lambda) - 1.0) > 0.0:
            raise ValueError("plan section 6.3 requires lambda_final == 1 exactly")
        return cfg


@dataclass
class DelayedConfig:
    trigger_timestep: int = 700
    star_condition: StarConditionConfig = field(default_factory=StarConditionConfig)
    polygon_condition: PolygonConditionConfig = field(default_factory=PolygonConditionConfig)
    polygon_generator: PolygonGeneratorConfig = field(default_factory=PolygonGeneratorConfig)
    star_features: StarFeatureConfig = field(default_factory=StarFeatureConfig)
    gauge_schedule: GaugeScheduleConfig = field(default_factory=GaugeScheduleConfig)

    @classmethod
    def from_dict(cls, data: dict) -> "DelayedConfig":
        if not bool(data.get("enabled", True)):
            raise ValueError("delayed_polygon_condition.enabled is false")
        cfg = cls(
            trigger_timestep=int(data["trigger_timestep"]),
            star_condition=StarConditionConfig.from_dict(data.get("star_condition", {})),
            polygon_condition=PolygonConditionConfig.from_dict(data.get("polygon_condition", {})),
            polygon_generator=PolygonGeneratorConfig.from_dict(data.get("polygon_generator", {})),
            star_features=StarFeatureConfig.from_dict(data.get("star_features", {})),
            gauge_schedule=GaugeScheduleConfig.from_dict(data.get("gauge_schedule", {})),
        )
        if cfg.polygon_condition.max_edges != cfg.polygon_generator.max_edges:
            raise ValueError("polygon_condition.max_edges must equal polygon_generator.max_edges")
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "trigger_timestep": self.trigger_timestep,
            "star_condition": vars(self.star_condition),
            "polygon_condition": vars(self.polygon_condition),
            "polygon_generator": vars(self.polygon_generator),
            "star_features": vars(self.star_features),
            "gauge_schedule": vars(self.gauge_schedule),
        }


@dataclass
class ExperimentConfig:
    raw: dict
    delayed: DelayedConfig
    diffusion: dict
    model: dict
    train: dict
    canvas_size: float = 128.0

    @property
    def data_dim(self) -> int:
        return int(self.model["data_dim"])

    @property
    def num_timesteps(self) -> int:
        return int(self.diffusion["num_timesteps"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.raw.get("method"),
            "diffusion": self.diffusion,
            "delayed_polygon_condition": self.delayed.to_dict(),
            "model": self.model,
            "train": self.train,
            "canvas_size": self.canvas_size,
            "config_path": self.raw.get("_config_path"),
        }

    @classmethod
    def load(
        cls,
        config: str | Path = DEFAULT_CONFIG,
        canvas_size: float | None = None,
    ) -> "ExperimentConfig":
        raw = load_yaml(config)
        if canvas_size is None:
            data_cfg = load_yaml("data")
            canvas_size = float(data_cfg.get("canvas_size", 128.0))
        return cls(
            raw=raw,
            delayed=DelayedConfig.from_dict(raw["delayed_polygon_condition"] if "delayed_polygon_condition" in raw else raw["delayed"]),
            diffusion=dict(raw["diffusion"]),
            model=dict(raw["model"]),
            train=dict(raw["train"]),
            canvas_size=float(canvas_size),
        )


def halfspace_count(cfg: DelayedConfig) -> int:
    """Padded edge count for the polygon condition encoder."""
    return int(cfg.polygon_condition.max_edges)


PI = math.pi
