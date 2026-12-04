"""v3 采样流水线的端到端契约：潜空间 DDIM → 一次解码（方案 §4、§7.3、§7.4）。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.data.dataset import load_split
from experiments.gauge_polygon_star.delayed.config import ExperimentConfig, make_diffusion
from experiments.gauge_polygon_star.delayed.gauge_map import forward_map, gauge
from experiments.gauge_polygon_star.delayed.model import DelayedDenoiser
from experiments.gauge_polygon_star.delayed.sampling import sample_delayed_batch
from experiments.gauge_polygon_star.models.normalization import CoordScaler
from experiments.gauge_polygon_star.utils import EXPERIMENT_ROOT

DATA = EXPERIMENT_ROOT / "outputs" / "gauge_polygon_star" / "data" / "dataset_20261203_181659"


class _PhysicsStub(torch.nn.Module):
    """``eps`` 预测被换成一个确定的真实星，条件分支仍用真实随机网络。

    随机初始化网络的 x0 预测过不了星形特征检查，端到端契约就无从检验；这里只把
    ``eps`` 变成“使 x0 等于给定星”的值，解码安全性仍由真实代码路径检验。
    """

    def __init__(self, base, scaler, good, tiny, abar):
        super().__init__()
        self.base = base
        self.scaler = scaler
        self.targets = torch.from_numpy(
            np.stack([scaler.norm(good).reshape(20), scaler.norm(tiny).reshape(20)]).astype(np.float32)
        )
        self.register_buffer("abar", torch.as_tensor(abar, dtype=torch.float32))

    def condition(self, n, **kwargs):
        return self.base.condition(n, **kwargs)

    def forward(self, x, t, cond_emb):
        ab = self.abar[t].reshape(-1, 1)
        row = (torch.arange(x.shape[0], device=x.device) % 4 == 0).long()
        x0 = self.targets.to(x.device)[row]
        return (x - ab.sqrt() * x0) / (1.0 - ab).clamp_min(1e-8).sqrt()


@pytest.fixture(scope="module")
def ctx():
    cfg = ExperimentConfig.load("delayed_polygon_gauge")
    stars = load_split(DATA / "test.npz", cfg.canvas_size).arrays["star_vertices"]
    scaler = CoordScaler.from_data(stars)
    torch.manual_seed(0)
    base = DelayedDenoiser(cfg.model, cfg.delayed.star_condition, cfg.delayed.polygon_condition)
    base.eval()
    diffusion = make_diffusion(cfg)
    model = _PhysicsStub(base, scaler, stars[1], stars[0] * 0.02, diffusion.alphas_cumprod)  # type: ignore[attr-defined]
    model.eval()
    return cfg, scaler, model, diffusion


def test_pipeline_contract(ctx):
    cfg, scaler, model, diffusion = ctx
    out = sample_delayed_batch(
        model, diffusion, scaler, cfg.delayed, n_samples=6, steps=12, seed=0,
        canvas_size=cfg.canvas_size,
    )
    assert set(np.unique(out.phases)).issubset({0, 1, 2})
    assert out.timesteps[0] == diffusion.num_timesteps - 1
    assert out.trigger_index >= 0
    # 触发之后的每一步都带条件
    assert np.all(out.phases[out.trigger_index:] >= 1)

    idx = np.nonzero(out.valid)[0]
    assert idx.size > 0
    for i in idx[:4]:
        hs = out.polygons.hs.subset([i])
        assert np.all(gauge(out.x_final[i:i + 1], hs) < 1.0)
        # 解码 = D_{P_m}(X0_raw_final)，只做一次
        redo = forward_map(out.x0_raw_final[i:i + 1], hs, 1.0)
        assert np.allclose(redo[0], out.x_final[i], atol=1e-9)
        assert out.decoded_gauge[i] == pytest.approx(float(gauge(out.x_final[i:i + 1], hs).max()), abs=1e-9)


def test_invalid_samples_are_marked_not_silently_fixed(ctx):
    cfg, scaler, model, diffusion = ctx
    out = sample_delayed_batch(
        model, diffusion, scaler, cfg.delayed, n_samples=4, steps=8, seed=3,
        canvas_size=cfg.canvas_size,
    )
    for i in np.nonzero(~out.valid)[0]:
        assert out.reasons[i] != "ok"
        assert np.isnan(out.x_final[i]).all()


def test_raw_prediction_may_be_outside_while_the_decode_is_inside(ctx):
    cfg, scaler, model, diffusion = ctx
    out = sample_delayed_batch(
        model, diffusion, scaler, cfg.delayed, n_samples=8, steps=12, seed=1,
        canvas_size=cfg.canvas_size,
    )
    idx = np.nonzero(out.valid)[0]
    assert idx.size > 0
    assert np.all(out.decoded_gauge[idx] < 1.0)
    assert np.all(out.decoded_violation[idx] <= 1e-9)
    # 原始预测越界是允许的，但必须被如实记录
    assert np.isfinite(out.raw_final_gauge[idx]).all()
    assert np.isfinite(out.raw_gauge[idx]).any()


def test_samples_are_reproducible(ctx):
    cfg, scaler, model, diffusion = ctx
    a = sample_delayed_batch(model, diffusion, scaler, cfg.delayed, n_samples=3,
                             steps=8, seed=7, canvas_size=cfg.canvas_size)
    b = sample_delayed_batch(model, diffusion, scaler, cfg.delayed, n_samples=3,
                             steps=8, seed=7, canvas_size=cfg.canvas_size)
    assert np.allclose(np.nan_to_num(a.x_final), np.nan_to_num(b.x_final))
    assert np.array_equal(a.valid, b.valid)


def test_summary_reports_insurance_statistics(ctx):
    cfg, scaler, model, diffusion = ctx
    out = sample_delayed_batch(model, diffusion, scaler, cfg.delayed, n_samples=6, steps=10,
                               seed=11, canvas_size=cfg.canvas_size)
    summary = out.summary()
    for key in ("trigger_star_valid_rate", "polygon_valid_rate", "collision_target_rate",
                "decoded_max_gauge", "raw_final_max_gauge"):
        assert key in summary
