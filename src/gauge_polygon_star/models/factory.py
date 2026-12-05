"""Model factories driven purely by the run config (single source of truth)."""

from __future__ import annotations

from .condition_encoder import ConditionEncoder
from .denoiser import MLPDenoiser


def build_encoder(mcfg: dict, n_global: int | None = None) -> ConditionEncoder:
    return ConditionEncoder(
        cond_dim=mcfg["cond_dim"],
        edge_hidden=mcfg["edge_hidden"],
        global_hidden=mcfg.get("global_hidden", mcfg["edge_hidden"]),
        n_edge_layers=mcfg.get("n_edge_layers", 2),
        n_global_layers=mcfg.get("n_global_layers", 2),
        dropout=mcfg.get("dropout", 0.0),
        n_global=n_global or mcfg.get("n_global", 8),
        pool_mode=mcfg.get("pool_mode", "per_direction"),
        n_directions=mcfg.get("n_directions", 10),
        direction_hidden=mcfg.get("direction_hidden", 64),
        use_context=mcfg.get("use_context", True),
    )


def build_denoiser(mcfg: dict) -> MLPDenoiser:
    return MLPDenoiser(
        data_dim=mcfg["data_dim"],
        cond_dim=mcfg["cond_dim"],
        hidden=mcfg["hidden"],
        n_blocks=mcfg["n_blocks"],
        time_dim=mcfg["time_dim"],
        dropout=mcfg.get("dropout", 0.0),
        use_gauge_time_condition=mcfg.get("use_gauge_time_condition", False),
    )
