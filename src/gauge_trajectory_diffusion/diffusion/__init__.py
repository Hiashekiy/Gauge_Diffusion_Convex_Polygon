"""Diffusion chain, schedule, scalers and sampling for the trajectory model."""

from __future__ import annotations

from .gauge_schedule import (
    GaugeSchedule,
    ScheduleError,
    build_schedule,
    calibrate_lambda_max,
    deterministic_subset,
    schedule_from_config,
    stratified_timesteps,
)
from .process import LossConfig, ProcessError, TrajectoryDiffusionProcess
from .sample import (
    SampleResult,
    SamplingError,
    generic_polygon,
    polygons_from_corridors,
    restore_start_goal,
    sample,
    sample_guided,
    sample_with_corridors,
)
from .scalers import (
    ScalerError,
    TrajectoryScalers,
    fit_gauge_input_scaler,
    fit_latent_scaler,
)
from .train import TrainingConfig, TrainingError, TrajectoryTrainer, build_trainer

__all__ = [
    "GaugeSchedule",
    "LossConfig",
    "ProcessError",
    "SampleResult",
    "SamplingError",
    "ScalerError",
    "ScheduleError",
    "TrajectoryDiffusionProcess",
    "TrajectoryScalers",
    "TrajectoryTrainer",
    "TrainingConfig",
    "TrainingError",
    "build_schedule",
    "build_trainer",
    "calibrate_lambda_max",
    "deterministic_subset",
    "fit_gauge_input_scaler",
    "fit_latent_scaler",
    "generic_polygon",
    "polygons_from_corridors",
    "restore_start_goal",
    "sample",
    "sample_guided",
    "sample_with_corridors",
    "schedule_from_config",
    "stratified_timesteps",
]
