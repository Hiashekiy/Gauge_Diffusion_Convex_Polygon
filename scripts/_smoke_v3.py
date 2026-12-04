"""Plumbing smoke test for the v3 pipeline (no training, no checkpoints).

The "model" is a stub that always predicts the same clean star, so the polygon,
hand-off, bridge and decode code paths all run on *valid* rows.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from experiments.gauge_polygon_star.data.dataset import load_split
from experiments.gauge_polygon_star.delayed.config import ExperimentConfig, make_diffusion
from experiments.gauge_polygon_star.delayed.sampling import sample_delayed_batch
from experiments.gauge_polygon_star.delayed.train import (
    BankTensors,
    build_condition_bank,
    condition_embedding,
    evaluate_batch,
    loss_bridge,
    loss_pre,
    update_ema,
)
from experiments.gauge_polygon_star.models.normalization import CoordScaler

NPZ = "outputs/gauge_polygon_star/data/dataset_20261203_181659/val.npz"


class OracleStub(nn.Module):
    """Predicts one fixed clean star so every downstream stage sees a valid star."""

    def __init__(self, diffusion, x0_flat, dim: int) -> None:
        super().__init__()
        self.diffusion = diffusion
        self.register_buffer("x0", torch.as_tensor(x0_flat, dtype=torch.float32))
        self.dummy = nn.Parameter(torch.zeros(dim))
        self.dim = dim

    def condition(self, batch, **_kwargs):
        return self.dummy.unsqueeze(0).expand(int(batch), -1)

    def forward(self, x, t, cond):
        eps = self.diffusion.eps_from_x0(x, t, self.x0.expand_as(x))
        return eps + 0.0 * self.dummy.sum()

    def forward_post(self, z, tau, cond_emb, log_lambda):
        return torch.zeros_like(z) + 0.0 * self.dummy.sum()


def main() -> None:
    cfg = ExperimentConfig.load("delayed_polygon_gauge")
    cfg.delayed.polygon_generator.slack_fraction = (0.0, 0.15)
    split = load_split(NPZ, canvas_size=float(cfg.canvas_size), name="val")
    stars = np.asarray(split.arrays["star_vertices"], dtype=np.float64)[:64]
    scaler = CoordScaler.from_data(stars)
    diffusion = make_diffusion(cfg)
    canonical = scaler.norm(stars[0]).reshape(-1)
    # the stub predicts one star for every sample, so the label must be that star
    stars = np.repeat(stars[:1], len(stars), axis=0)

    student = OracleStub(diffusion, canonical, int(cfg.data_dim))
    teacher = OracleStub(diffusion, canonical, int(cfg.data_dim))
    teacher.load_state_dict(student.state_dict())

    bank = build_condition_bank(
        teacher,
        stars,
        diffusion,
        scaler,
        cfg,
        rho_cal=0.6,
        sigma_b=0.1,
        seed=0,
        device="cpu",
        chunk=32,
    )
    summary = bank.summary()
    print("[bank] valid", round(bank.valid_fraction, 3), "trigger", round(float(bank.trigger_valid.mean()), 3))
    for key in ("polygon_valid_rate", "pred_containment_rate", "gt_gauge", "lambda_m", "gauge_max_at_trigger"):
        print("   ", key, summary.get(key))

    x0n = torch.as_tensor(scaler.norm(stars).reshape(len(stars), -1), dtype=torch.float32)
    idx = np.nonzero(bank.valid)[0][:16]
    tensors = BankTensors.from_bank(bank, "cpu", idx)
    cond = condition_embedding(student, tensors, float(cfg.canvas_size))
    pre = loss_pre(student, x0n[idx], diffusion, int(cfg.delayed.trigger_timestep))
    bridge = loss_bridge(student, tensors, cond, 0.1, float(cfg.canvas_size))
    (pre + bridge).backward()
    print("[loss] pre", round(float(pre), 6), "bridge", round(float(bridge), 6))

    torch.optim.AdamW(student.parameters(), lr=1e-3).step()
    update_ema(student, teacher, 0.5)

    metrics = evaluate_batch(
        student,
        x0n[idx],
        tensors,
        diffusion,
        0.1,
        float(cfg.canvas_size),
        int(cfg.delayed.trigger_timestep),
        "joint",
    )
    print("[val]", {k: round(float(v), 6) for k, v in metrics.items()})

    batch = sample_delayed_batch(
        student,
        diffusion,
        scaler,
        cfg,
        None,
        n_samples=8,
        steps=8,
        seed=3,
        canvas_size=float(cfg.canvas_size),
        rho_cal=0.6,
        sigma_b=0.1,
        n_bridge_steps=4,
        keep_trajectory=True,
    )
    out = batch.summary()
    for key in (
        "n_valid",
        "n_samples",
        "invalid_reasons",
        "decoded_max_gauge",
        "decoded_max_violation",
        "undecoded_max_gauge",
        "lambda_m",
        "handoff_roundtrip_px",
        "decoder_lambda",
    ):
        print("[sample]", key, out.get(key))
    print("[sample] timesteps", batch.timesteps)
    print("[sample] phases", batch.phases[0].tolist())
    print("[sample] x_final finite", np.isfinite(batch.x_final).all(axis=(1, 2)))
    print("[sample] z_history", None if batch.z_history is None else batch.z_history.shape)
    print("[sample] x0_history", None if batch.x0_history is None else batch.x0_history.shape)


if __name__ == "__main__":
    main()
