"""16.3 — the polygon is a Gauge argument only; it must never be a network input."""

from __future__ import annotations

from pathlib import Path

import torch

from gauge_trajectory_diffusion.data.synthetic import make_synthetic_batch
from gauge_trajectory_diffusion.geometry.corridor_constraints import broadcast_polygon, HalfspaceSet
from gauge_trajectory_diffusion.models import MapConditionedTrajectoryModel

MODELS_DIR = Path(__file__).resolve().parents[2] / "src" / "gauge_trajectory_diffusion" / "models"

BANNED_TOKENS = (
    "polygon_encoder",
    "polygon_condition",
    "polygon_edge",
    "edge_mlp",
    "polygon_embedding",
    "edge_embedding",
)


def test_no_polygon_specific_module_exists():
    files = sorted(p.name for p in MODELS_DIR.glob("*.py"))
    assert files, "the models package should not be empty"
    assert not any("polygon" in name for name in files), files
    text = "\n".join(p.read_text(encoding="utf-8").lower() for p in MODELS_DIR.glob("*.py"))
    for token in BANNED_TOKENS:
        assert token not in text, f"models/ contains a forbidden polygon encoder token: {token!r}"


def test_no_polygon_named_parameter():
    model = MapConditionedTrajectoryModel(hidden=64, layers=1, heads=4, map_base=16)
    offenders = [name for name, _ in model.named_parameters() if "polygon" in name]
    assert offenders == []


def test_different_polygons_change_the_network_input(geom, process):
    batch = make_synthetic_batch(
        num_samples=2,
        num_points=64,
        height=geom.height,
        width=geom.width,
        resolution=geom.resolution,
        seed=3,
    )
    q_t = torch.randn(2, 64, 2)
    t = torch.full((2,), 500, dtype=torch.long)
    small = broadcast_polygon(HalfspaceSet.rectangle(0.2, 0.2, 1.2, 1.2), 64, batch=2)
    large = broadcast_polygon(HalfspaceSet.rectangle(0.2, 0.2, 3.0, 3.0), 64, batch=2)

    u_small, x_small, lam_small, _ = process.denoise_input(q_t, t, small)
    u_large, x_large, lam_large, _ = process.denoise_input(q_t, t, large)
    assert torch.allclose(lam_small, lam_large)
    assert not torch.allclose(u_small, u_large)
    assert not torch.allclose(x_small, x_large)

    model = MapConditionedTrajectoryModel(hidden=64, layers=1, heads=4, map_base=16).eval()
    # AdaLN-Zero starts with a zero output head and zero gates; unscramble the head so the
    # comparison measures the input dependence rather than the initialisation.
    with torch.no_grad():
        model.dit.head.weight.normal_(0.0, 1.0)
        model.dit.head.bias.normal_(0.0, 1.0)
    with torch.no_grad():
        eps_small = model(u_small, x_small, t, process.lambda_and_progress(t)[1],
                          batch.map_occ, batch.map_sdf, batch.start_goal, batch.map_meta)
        eps_large = model(u_large, x_large, t, process.lambda_and_progress(t)[1],
                          batch.map_occ, batch.map_sdf, batch.start_goal, batch.map_meta)
    assert not torch.allclose(eps_small, eps_large)
