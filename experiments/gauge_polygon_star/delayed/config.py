"""Typed view over ``configs/delayed_polygon_gauge.yaml``（v3 方案 §16 配置参数）。

方案禁止把触发时间步、噪声表、数据维度写死在代码里，因此这些值一律从 YAML 读入并
回显到 manifest。这里新增 v3 的三组配置：

* :class:`PolygonGeneratorConfig` —— 支撑距离 + 离线标定余量 ``rho_cal`` + 非负松弛 ``mu``
  （**不再有** 碰撞比窗口 / 切入深度 / 拒绝采样）；
* :class:`CalibrationConfig` —— ``gamma_target``、密集方向数、余量 pad、桥噪声比例；
* :class:`LambdaScheduleConfig` / :class:`BridgeConfig` —— 切换倍率、时变 λ、后期桥积分。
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
    """v3 §5：支撑距离构造 + 切入边 + 单调碰撞比二分（无拒绝采样）。

    ``P_0`` 由 ``d_j = h_j + mu_j`` 保证包含整颗预测星；切入选中的 1~3 条边用统一标量
    ``tau`` 收缩为 ``d_j(tau) = (1 - tau) h_j``，再由精确弧长碰撞比关于 tau 的单调性
    二分到 ``C* = 0.22``，实际值必须落在 ``[0.15, 0.30]``（方案 §5.2.6 / §5.2.7）。
    """

    source: str = "predicted_clean_star"
    use_real_obstacles: bool = False
    min_edges: int = 5
    max_edges: int = 10
    #: 非切入边的随机松弛 ``mu_j / r ~ U(slack_fraction)``（方案 §5.2.4 建议 0.05~0.20）
    slack_fraction: tuple[float, float] = (0.05, 0.20)
    #: 目标碰撞比例与实际可接受区间（方案 §8.B）
    collision_target: float = 0.22
    collision_ratio_min: float = 0.15
    collision_ratio_max: float = 0.30
    #: 初始切入边数量区间与二分次数（方案 §5.2.7）
    min_cut_edges: int = 1
    max_cut_edges: int = 3
    bisection_iters: int = 40
    #: 切入深度下限 ``d_min = max(min_offset_rel * r, 1e-9)``
    min_offset_rel: float = 1e-5
    center_offset_fraction: float = 0.08
    center_margin_fraction: float = 0.02
    normal_phase_jitter: float = 0.2
    normal_gap_tol: float = 1e-9
    min_radius_px: float = 1e-6
    spread_ratio_floor: float = 1e-3
    area_rel_floor: float = 1e-4
    max_vertex_radius_fraction: float = 50.0
    deterministic_seed: bool = True

    #: 已退役的键（更早的随机拒绝构造），读入即忽略
    LEGACY_KEYS = (
        "rho_cal_default",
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
            if key == "clearance_fraction":  # v2 名字 → v3 的 slack_fraction
                cfg.slack_fraction = (float(min(value)), float(max(value)))
                continue
            if not hasattr(cfg, key):
                raise KeyError(f"unknown polygon_generator key {key!r}")
            if key == "slack_fraction":
                value = tuple(float(v) for v in value)
            setattr(cfg, key, value)
        if cfg.use_real_obstacles:
            raise ValueError(
                "use_real_obstacles must stay false: the polygon is a synthetic "
                "geometric condition, never a real obstacle map"
            )
        if cfg.source != "predicted_clean_star":
            raise ValueError(f"unsupported polygon source {cfg.source!r}")
        if cfg.max_edges > 10:
            raise ValueError("plan section 1 fixes max_edges = 10")
        if not (2 <= cfg.min_edges <= cfg.max_edges):
            raise ValueError("need 2 <= min_edges <= max_edges")
        lo, hi = cfg.slack_fraction
        if lo < 0.0 or hi < lo:
            raise ValueError("slack_fraction must satisfy 0 <= lo <= hi")
        if not (0.0 <= cfg.center_offset_fraction < 1.0):
            raise ValueError("center_offset_fraction must be in [0, 1)")
        if not (0.0 < cfg.collision_target < 1.0):
            raise ValueError("collision_target must be in (0, 1)")
        if not (0.0 <= cfg.collision_ratio_min <= cfg.collision_target <= cfg.collision_ratio_max):
            raise ValueError("need 0 <= ratio_min <= target <= ratio_max")
        if not (1 <= cfg.min_cut_edges <= cfg.max_cut_edges <= cfg.max_edges):
            raise ValueError("need 1 <= min_cut_edges <= max_cut_edges <= max_edges")
        if cfg.min_offset_rel <= 0.0:
            raise ValueError("min_offset_rel must be positive")
        return cfg


@dataclass
class CalibrationConfig:
    """v3 §7：``rho_cal`` 与 ``sigma_b`` 的离线标定设置。"""

    gamma_target: float = 0.85
    n_directions: int = 720
    #: 角度离散化 + 浮点余量（相对 r），加到 rho_cal 上
    delta_rho: float = 0.02
    #: 桥噪声尺度 = bridge_noise_fraction * 训练集 Gauge 坐标 RMS
    bridge_noise_fraction: float = 0.10
    chunk: int = 500
    seed: int = 20261204
    #: 标定后用实际生成器复核训练集 GT 可逆率（必须 100%）
    verify_all: bool = True

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationConfig":
        cfg = cls()
        for key, value in data.items():
            if not hasattr(cfg, key):
                raise KeyError(f"unknown calibration key {key!r}")
            setattr(cfg, key, value)
        if not (0.0 < cfg.gamma_target < 1.0):
            raise ValueError("gamma_target must be in (0, 1)")
        if cfg.n_directions < 64:
            raise ValueError("n_directions must be >= 64")
        if cfg.delta_rho < 0.0 or cfg.bridge_noise_fraction < 0.0:
            raise ValueError("delta_rho / bridge_noise_fraction must be non-negative")
        return cfg


@dataclass
class LambdaScheduleConfig:
    """v3 §8：切换倍率 ``(1+eps)/eps`` 与时变 ``lam(tau)`` 调度参数。"""

    relative_displacement_eps: float = 0.05
    lambda_floor: float = 2.0
    delta_lambda: float = 1.0
    interpolation: str = "log_smoothstep"
    final_lambda: float = 1.0

    @property
    def lambda_multiplier(self) -> float:
        eps = float(self.relative_displacement_eps)
        if not (0.0 < eps < 1.0):
            raise ValueError(f"relative_displacement_eps must be in (0,1), got {eps}")
        return (1.0 + eps) / eps

    @classmethod
    def from_dict(cls, data: dict) -> "LambdaScheduleConfig":
        cfg = cls()
        for key, value in data.items():
            if key in ("initial_relative_displacement",):  # v2 名字
                cfg.relative_displacement_eps = float(value)
                continue
            if key in ("initial_scale_rule", "progress_source", "apply_to", "feedback_to_ddim"):
                continue  # 退役字段：读入即忽略
            if not hasattr(cfg, key):
                raise KeyError(f"unknown lambda_schedule key {key!r}")
            setattr(cfg, key, value)
        if cfg.interpolation != "log_smoothstep":
            raise ValueError(f"unsupported interpolation {cfg.interpolation!r}")
        if abs(float(cfg.final_lambda) - 1.0) > 0.0:
            raise ValueError("plan section 8.2 requires lambda_final == 1 exactly")
        if not (0.0 < cfg.relative_displacement_eps < 1.0):
            raise ValueError("relative_displacement_eps must be in (0,1)")
        if cfg.lambda_floor < 1.0 or cfg.delta_lambda < 0.0:
            raise ValueError("need lambda_floor >= 1 and delta_lambda >= 0")
        return cfg


@dataclass
class BridgeConfig:
    """v3 §9–§10：条件随机桥 + Heun 积分 + 损失权重。"""

    n_steps: int = 20
    loss_weight: float = 1.0
    #: 桥噪声下限（标定给出 sigma_b 时以标定值为准）
    sigma_b_default: float = 0.0
    tau_sampling: str = "uniform"

    @classmethod
    def from_dict(cls, data: dict) -> "BridgeConfig":
        cfg = cls()
        for key, value in data.items():
            if not hasattr(cfg, key):
                raise KeyError(f"unknown bridge key {key!r}")
            setattr(cfg, key, value)
        if cfg.n_steps < 1:
            raise ValueError("bridge.n_steps must be >= 1")
        if cfg.tau_sampling != "uniform":
            raise ValueError(f"unsupported tau_sampling {cfg.tau_sampling!r}")
        if cfg.sigma_b_default < 0.0:
            raise ValueError("sigma_b_default must be non-negative")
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
class DelayedConfig:
    trigger_timestep: int = 700
    star_condition: StarConditionConfig = field(default_factory=StarConditionConfig)
    polygon_condition: PolygonConditionConfig = field(default_factory=PolygonConditionConfig)
    polygon_generator: PolygonGeneratorConfig = field(default_factory=PolygonGeneratorConfig)
    star_features: StarFeatureConfig = field(default_factory=StarFeatureConfig)
    lambda_schedule: LambdaScheduleConfig = field(default_factory=LambdaScheduleConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    bridge: BridgeConfig = field(default_factory=BridgeConfig)

    @classmethod
    def from_dict(cls, data: dict) -> "DelayedConfig":
        if not bool(data.get("enabled", True)):
            raise ValueError("delayed_polygon_condition.enabled is false")
        schedule = data.get("lambda_schedule", data.get("gauge_schedule", {}))
        cfg = cls(
            trigger_timestep=int(data["trigger_timestep"]),
            star_condition=StarConditionConfig.from_dict(data.get("star_condition", {})),
            polygon_condition=PolygonConditionConfig.from_dict(data.get("polygon_condition", {})),
            polygon_generator=PolygonGeneratorConfig.from_dict(data.get("polygon_generator", {})),
            star_features=StarFeatureConfig.from_dict(data.get("star_features", {})),
            lambda_schedule=LambdaScheduleConfig.from_dict(schedule),
            calibration=CalibrationConfig.from_dict(data.get("calibration", {})),
            bridge=BridgeConfig.from_dict(data.get("bridge", {})),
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
            "lambda_schedule": vars(self.lambda_schedule),
            "calibration": vars(self.calibration),
            "bridge": vars(self.bridge),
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

def make_diffusion(cfg: "ExperimentConfig"):
    """从配置构造 ``GaussianDiffusion``（训练/标定/采样共用同一套超参）。"""
    from ..diffusion.gaussian_diffusion import GaussianDiffusion

    dcfg = dict(cfg.diffusion)
    return GaussianDiffusion(
        num_timesteps=int(dcfg["num_timesteps"]),
        schedule=str(dcfg.get("schedule", "cosine")),
        cosine_s=float(dcfg.get("cosine_s", 0.008)),
        abar_min=float(dcfg.get("abar_min", 1e-3)),
    )
