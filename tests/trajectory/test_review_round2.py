"""Regression tests for the second review round.

Four issues, each with a test that fails on the pre-fix code:

1. map features were offset from their physical coordinates (``3x3 / stride 2 / pad 1``
   centres at ``s*j`` instead of ``s*j + (s-1)/2``),
2. the cosine schedule was stepped per batch although ``T_max`` is in epochs,
3. the gauge-input scaler fitted its statistics on the first ``max_samples`` rows,
4. ``validation.use_occupancy_traversal`` never reached the safety check.

The grid traversal's corner rule (5) is covered as a symmetry property.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch
import yaml

from gauge_trajectory_diffusion.diffusion.scalers import fit_gauge_input_scaler
from gauge_trajectory_diffusion.diffusion.train import TrajectoryTrainer, TrainingConfig
from gauge_trajectory_diffusion.evaluation import (
    ValidationConfig,
    ValidationConfigError,
    load_config,
    validate_with_config,
)
from gauge_trajectory_diffusion.evaluation.geometry_validation import segment_occupancy_hit
from gauge_trajectory_diffusion.models.map_encoder import (
    MapEncoder,
    feature_physical_coordinates,
)
from gauge_trajectory_diffusion.utils.coordinate_transform import MapGeometry

CONFIG_PATH = "configs/trajectory/map_conditioned_pointwise_gauge.yaml"


# ---------------------------------------------------------------- 1. map features
def test_every_downsampling_conv_matches_the_area_convention():
    """Any stride>1 conv must use ``kernel == stride`` and no padding.

    That is the only choice for which cell ``j`` of a ``1/s`` map covers pixels
    ``[s*j, s*j + s - 1]``, i.e. the boxes ``feature_physical_coordinates`` describes.
    A 3x3 stride-2 conv centres on ``s*j`` and shifts the 1/32 tokens by 15.5 pixels.
    """
    model = MapEncoder(hidden=16, base=8)
    down = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d) and m.stride[0] > 1]
    assert down, "the encoder must contain downsampling convolutions"
    for conv in down:
        assert conv.kernel_size[0] == conv.stride[0]
        assert conv.padding[0] == 0


def test_downsampling_conv_partitions_the_input_without_overlap():
    """One input pixel must land in exactly one output cell.

    ``kernel == stride == 2`` with no padding makes cell ``j`` read ``{2j, 2j+1}``; a 3x3
    stride-2 convolution reads ``{2j-1, 2j, 2j+1}`` and splits an odd pixel across two
    cells, which is the observable signature of the half-cell offset.
    """
    from gauge_trajectory_diffusion.models.map_encoder import ConvNormAct

    conv = ConvNormAct(1, 1, stride=2)
    zeros = torch.zeros(1, 1, 64, 64)
    base = conv.conv(zeros)
    for p in (11, 12, 43):
        impulse = torch.zeros(1, 1, 64, 64)
        impulse[0, 0, 20, p] = 1.0
        diff = (conv.conv(impulse) - base).abs()[0, 0]
        cells = diff.gt(1e-12).nonzero()
        assert cells.shape[0] == 1, f"pixel {p} leaked into {cells.shape[0]} cells"
        assert int(cells[0, 1]) == p // 2


# ---------------------------------------------------------------- 2. LR schedule
def test_scheduler_steps_once_per_epoch_not_per_batch(tiny_model, process):
    trainer = TrajectoryTrainer(
        tiny_model, process, TrainingConfig(lr=1e-3, epochs=10, warmup_epochs=0)
    )
    assert trainer.epoch == 0
    lr1 = trainer.on_epoch_end()
    lr2 = trainer.on_epoch_end()
    assert trainer.epoch == 2
    assert trainer.scheduler.last_epoch == 2
    assert lr1 == pytest.approx(trainer.cosine_lr_at(1), rel=1e-6)
    assert lr2 == pytest.approx(trainer.cosine_lr_at(2), rel=1e-6)
    # two epochs of a ten-epoch cosine: far from the floor, unlike a per-batch schedule
    assert lr2 > trainer.eta_min * 5


def test_train_step_does_not_touch_the_scheduler():
    """The epoch-unit cosine must not also be stepped per batch."""
    source = inspect.getsource(TrajectoryTrainer.train_step)
    assert "scheduler.step" not in source
    assert "scheduler.step()" in inspect.getsource(TrajectoryTrainer.on_epoch_end)


def test_warmup_ramps_linearly_then_hands_over_to_the_cosine(tiny_model, process):
    trainer = TrajectoryTrainer(
        tiny_model, process, TrainingConfig(lr=1e-3, epochs=10, warmup_epochs=4)
    )
    assert trainer.on_epoch_end() == pytest.approx(1e-3 * 1 / 4)
    assert trainer.on_epoch_end() == pytest.approx(1e-3 * 2 / 4)
    assert trainer.epoch == 2


# ---------------------------------------------------------------- 3. scaler sampling
def test_gauge_input_scaler_samples_the_whole_split(diffusion, process):
    """Subsampling must not be ``z0[:max_samples]``.

    A split ordered by map would otherwise fit the pre-image statistics on its first few
    maps.  The rows here are deliberately pathological: the first eight are far away.
    """
    from gauge_trajectory_diffusion.geometry.corridor_constraints import (
        HalfspaceSet,
        broadcast_polygon,
    )

    polygons = broadcast_polygon(HalfspaceSet.rectangle(0.2, 0.2, 30.0, 30.0), 8)
    z0 = torch.full((64, 8, 2), 1.5, dtype=torch.float64)
    z0[:8] = 100.0

    scaler, diag = fit_gauge_input_scaler(
        diffusion,
        process.schedule,
        process.latent_scaler,
        z0,
        polygons,
        timesteps=3,
        max_samples=16,
        seed=7,
    )
    first_sixteen = float(z0[:16].reshape(-1).mean())
    global_mean = float(z0.reshape(-1).mean())
    fitted = float(np.mean(scaler.mean))
    assert diag["split_size"] == 64 and diag["num_samples"] == 16
    assert diag["sample_selection"].startswith("deterministic_subset")
    assert abs(fitted - first_sixteen) > 10.0
    assert abs(fitted - global_mean) < 10.0
    # reproducible: the same seed selects the same rows
    _, again = fit_gauge_input_scaler(
        diffusion,
        process.schedule,
        process.latent_scaler,
        z0,
        polygons,
        timesteps=3,
        max_samples=16,
        seed=7,
    )
    assert again["selected_index"] == diag["selected_index"]


# ---------------------------------------------------------------- 4. validation config
def test_yaml_validation_block_is_loaded():
    cfg = load_config(CONFIG_PATH)
    assert isinstance(cfg, ValidationConfig)
    assert cfg.use_occupancy_traversal is True
    assert cfg.required_clearance == pytest.approx(cfg.robot_radius + cfg.safe_clearance)


def test_requesting_traversal_without_a_raster_fails_loudly():
    cfg = ValidationConfig(use_occupancy_traversal=True, safe_clearance=0.1)
    geom = MapGeometry(width=64, height=64, resolution=0.05)
    with pytest.raises(ValidationConfigError):
        cfg.to_kwargs(geom, occupancy=None)
    # opting out is allowed and explicit
    kwargs = ValidationConfig(use_occupancy_traversal=False).to_kwargs(geom, occupancy=None)
    assert kwargs["occupancy"] is None and kwargs["require_occupancy"] is False


def test_validate_with_config_requires_occupancy_and_reports_hits(process):
    geom = MapGeometry(width=32, height=32, resolution=1.0)
    n = 8
    from gauge_trajectory_diffusion.geometry.corridor_constraints import (
        HalfspaceSet,
        broadcast_polygon,
    )

    corridor = HalfspaceSet.rectangle(0.5, 0.5, 31.0, 31.0)
    polygons = broadcast_polygon(corridor, n)
    occ = np.zeros((1, 1, 32, 32), dtype=np.float32)
    sdf = np.full((1, 1, 32, 32), 5.0, dtype=np.float32)
    traj = np.stack([np.linspace(1.0, 30.0, n), np.linspace(1.0, 30.0, n)], axis=-1)
    start_goal = np.stack([traj[0], traj[-1]])

    corridors = [corridor] * (n - 1)
    with pytest.raises(ValidationConfigError):
        validate_with_config(
            traj, polygons, corridors, start_goal, sdf, geom, ValidationConfig()
        )
    report = validate_with_config(
        traj,
        polygons,
        corridors,
        start_goal,
        sdf,
        geom,
        ValidationConfig(use_occupancy_traversal=True, safe_clearance=0.1),
        occupancy=occ,
    )
    assert report.occupancy_hits == 0
    assert report.collision_spacing == pytest.approx(0.5 * geom.resolution)


# ---------------------------------------------------------------- 5. corner symmetry
def _cell_centre(geom: MapGeometry, c: float, r: float) -> np.ndarray:
    """World point at continuous cell coordinate ``(c, r)``: ``u = c``, ``v = r``."""
    return np.array([c * geom.resolution, (geom.height - r) * geom.resolution])


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 6])
def test_corner_contacts_are_mirror_symmetric(seed):
    """A diagonal segment passing exactly through corners hits the same cells when mirrored.

    Endpoints sit at cell centres so that mirroring maps cell ``[c, c+1]`` onto
    ``[W-c-1, W-c]`` without the half-open ``floor`` ambiguity of a boundary endpoint;
    the crossings in between are exactly on corners, which is where tie-breaking used to
    make the result direction-dependent.
    """
    geom = MapGeometry(width=8, height=8, resolution=0.5)
    rng = np.random.default_rng(seed)
    occ = (rng.random((8, 8)) < 0.15).astype(np.float32)

    k = int(rng.integers(1, 6))
    c0 = int(rng.integers(0, 8 - k))
    r0 = int(rng.integers(0, 8 - k))
    sign = 1 if rng.random() < 0.5 else -1
    r1 = r0 + sign * k
    if not 0 <= r1 < 8:
        r1 = r0 - sign * k
    p0 = _cell_centre(geom, c0 + 0.5, r0 + 0.5)
    p1 = _cell_centre(geom, c0 + k + 0.5, r1 + 0.5)
    hit, leaves = segment_occupancy_hit(occ, p0, p1, geom)

    # Mirroring must move the map too, otherwise the comparison is against a different
    # world.  What is under test is that the *algorithm* is symmetric, not the layout.
    for a, b, mirrored in (
        (
            _cell_centre(geom, 8 - (c0 + 0.5), r0 + 0.5),
            _cell_centre(geom, 8 - (c0 + k + 0.5), r1 + 0.5),
            occ[:, ::-1],
        ),
        (
            _cell_centre(geom, c0 + 0.5, 8 - (r0 + 0.5)),
            _cell_centre(geom, c0 + k + 0.5, 8 - (r1 + 0.5)),
            occ[::-1, :],
        ),
        (
            _cell_centre(geom, 8 - (c0 + 0.5), 8 - (r0 + 0.5)),
            _cell_centre(geom, 8 - (c0 + k + 0.5), 8 - (r1 + 0.5)),
            occ[::-1, ::-1],
        ),
    ):
        other, other_leaves = segment_occupancy_hit(mirrored, a, b, geom)
        assert (other, other_leaves) == (hit, leaves)


def test_corner_touch_against_an_occupied_neighbour_is_a_hit():
    """Touching a corner of an occupied cell counts as a collision (conservative)."""
    geom = MapGeometry(width=4, height=4, resolution=1.0)
    occ = np.zeros((4, 4), dtype=np.float32)
    occ[1, 2] = 1.0  # not on the diagonal, only touched at the corner (2, 2) in (u, v)
    p0 = _cell_centre(geom, 0.5, 0.5)
    p1 = _cell_centre(geom, 3.5, 3.5)
    hit, _ = segment_occupancy_hit(occ, p0, p1, geom)
    assert hit
    # moving the obstacle off that corner removes the hit, so the test is not vacuous
    occ2 = np.zeros((4, 4), dtype=np.float32)
    occ2[3, 0] = 1.0
    assert segment_occupancy_hit(occ2, p0, p1, geom)[0] is False
