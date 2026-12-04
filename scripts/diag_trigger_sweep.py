"""扫描触发步：一步 x0 预测的尺度/形状质量（决定 trigger_timestep）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.gauge_polygon_star.data.dataset import load_split
from experiments.gauge_polygon_star.delayed.config import ExperimentConfig, make_diffusion
from experiments.gauge_polygon_star.delayed.model import DelayedDenoiser, load_model_state
from experiments.gauge_polygon_star.delayed.star_features import extract_star_features
from experiments.gauge_polygon_star.models.normalization import CoordScaler

CKPT = sys.argv[1]


def main() -> int:
    cfg = ExperimentConfig.load("delayed_polygon_gauge")
    split = load_split(
        Path("outputs/gauge_polygon_star/data/dataset_20261203_181659/train.npz"),
        float(cfg.canvas_size),
    )
    star = np.asarray(split.arrays["star_vertices"], dtype=np.float64)[:512]
    scaler = CoordScaler.from_data(star)
    diffusion = make_diffusion(cfg)
    model = DelayedDenoiser(cfg.model, cfg.delayed.star_condition, cfg.delayed.polygon_condition)
    load_model_state(model, CKPT)
    model.eval()

    x0 = torch.from_numpy(scaler.norm(star).reshape(len(star), 20).astype(np.float32))
    cond = model.condition(len(star))
    gt_radius = np.linalg.norm(star - star.mean(axis=1, keepdims=True), axis=2).max(axis=1)
    print(f"{'t':>4} {'RMSE':>7} {'valid':>6} {'radius_ratio':>13} {'resid_p50':>9}")
    for t_m in (800, 750, 700, 650, 600, 550, 500):
        g = torch.Generator().manual_seed(t_m)
        t = torch.full((len(star),), int(t_m))
        noise = torch.randn(x0.shape, generator=g)
        xt = diffusion.q_sample(x0, t, noise)
        with torch.no_grad():
            eps = model(xt, t, cond)
        x0h = diffusion.predict_x0_from_eps(xt, t, eps)
        pred = scaler.denorm(x0h.numpy().reshape(len(star), 10, 2))
        rmse = float(np.sqrt(np.mean((pred - star) ** 2)))
        feat = extract_star_features(pred, cfg.delayed.star_features)
        ratio = np.linalg.norm(pred - pred.mean(axis=1, keepdims=True), axis=2).max(axis=1) / gt_radius
        print(f"{t_m:>4} {rmse:>7.3f} {np.mean(feat.valid):>6.3f} "
              f"{np.median(ratio):>13.3f} {np.percentile(feat.residual, 50):>9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
