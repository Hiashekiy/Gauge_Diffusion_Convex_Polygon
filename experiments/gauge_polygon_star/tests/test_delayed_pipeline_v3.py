"""v3 采样流水线的端到端契约（方案 §9、§10.3）。

链路：物理无条件 DDIM 到 ``t_m`` → 由预测建 ``P_m`` → 精确 hand-off ``x_tm→z_m``
→ 时变倍率 Gauge 桥（Heun）→ 单次 Decoder ``F_{P_m,1}``。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.data.dataset import load_split
from experiments.gauge_polygon_star.delayed.config import ExperimentConfig, make_diffusion
from experiments.gauge_polygon_star.delayed.gauge_map import forward_map, gauge
from experiments.gauge_polygon_star.delayed.model import DelayedDenoiser
from experiments.gauge_polygon_star.delayed.sampling import PHASE_LABELS, sample_delayed_batch
from experiments.gauge_polygon_star.models.normalization import CoordScaler
from experiments.gauge_polygon_star.utils import EXPERIMENT_ROOT

DATA = EXPERIMENT_ROOT / "outputs" / "gauge_polygon_star" / "data" / "dataset_20261203_181659"


class _Stub(torch.nn.Module):
    """``eps`` 被换成“使 x0 等于给定真实星”的值，其余分支走真实随机网络。

    随机初始化网络的 x0 预测过不了星形特征检查，端到端契约就无从检验；桥头则保留
    真实网络（它只影响 ``z_1``，不影响 hand-off 与解码的数学契约）。
    """

    def __init__(self, base, scaler, good, abar):
        super().__init__()
        self.base = base
        self.register_buffer(
            "target", torch.from_numpy(scaler.norm(good).reshape(20).astype(np.float32))
        )
        self.register_buffer("abar", torch.as_tensor(abar, dtype=torch.float32))

    def condition(self, n, **kwargs):
        return self.base.condition(n, **kwargs)

    def forward(self, x, t, cond_emb):
        ab = self.abar[t].reshape(-1, 1)
        x0 = self.target.to(x.device).expand_as(x)
        return (x - ab.sqrt() * x0) / (1.0 - ab).clamp_min(1e-8).sqrt()

    def forward_post(self, z, tau, cond_emb, log_lambda):
        return self.base.forward_post(z, tau, cond_emb, log_lambda)


@pytest.fixture(scope="module")
def ctx():
    cfg = ExperimentConfig.load("delayed_polygon_gauge")
    stars = load_split(DATA / "test.npz", cfg.canvas_size).arrays["star_vertices"]
    scaler = CoordScaler.from_data(stars)
    torch.manual_seed(0)
    base = DelayedDenoiser(cfg.model, cfg.delayed.star_condition, cfg.delayed.polygon_condition)
    base.eval()
    diffusion = make_diffusion(cfg)
    model = _Stub(base, scaler, stars[1], diffusion.alphas_cumprod)
    model.eval()
    return cfg, scaler, model, diffusion


def _sample(ctx, n=6, steps=12, seed=0, **kw):
    cfg, scaler, model, diffusion = ctx
    return sample_delayed_batch(
        model,
        diffusion,
        scaler,
        cfg,
        None,
        n_samples=n,
        steps=steps,
        seed=seed,
        canvas_size=float(cfg.canvas_size),
        rho_cal=0.6,
        sigma_b=0.1,
        n_bridge_steps=6,
        **kw,
    )


def test_pipeline_contract(ctx):
    out = _sample(ctx)
    assert set(np.unique(out.phases)).issubset({0, 1, 2})
    assert out.phases[:, -1].max() == 1  # 触发步 = 物理网格末步
    assert np.all(out.phases[:, :-1] == 0)

    _, scaler, _, _ = ctx
    idx = np.nonzero(out.valid)[0]
    assert idx.size > 0
    for i in idx:
        hs_px = out.polygons.hs.subset([i])
        hs_norm = out.polygons.hs.to_normalized(scaler.std, scaler.mean).subset([i])
        x_norm = scaler.norm(out.x_final[i : i + 1])
        assert np.all(gauge(x_norm, hs_norm) < 1.0)
        # 解码只做一次且 λ=1：x_final == F_{P_m,1}(z_1)
        redo = forward_map(out.z_final[i : i + 1].reshape(1, 10, 2), hs_norm, 1.0)
        assert np.allclose(redo[0], x_norm[0], atol=1e-6)
        assert out.decoded_gauge[i] == pytest.approx(
            float(gauge(x_norm, hs_norm).max()), abs=1e-9
        )
        assert np.all(gauge(out.x_final[i : i + 1], hs_px) < 1.0)
        assert out.lambda_m[i] > out.gauge_max_m[i]
        assert out.handoff_roundtrip[i] <= 1e-9


def test_invalid_samples_are_marked_not_silently_fixed(ctx):
    out = _sample(ctx, n=4, steps=8, seed=3)
    for i in np.nonzero(~out.valid)[0]:
        assert out.reasons[i] != "ok"
        assert np.isnan(out.x_final[i]).all()


def test_raw_prediction_may_be_outside_while_the_decode_is_inside(ctx):
    out = _sample(ctx, n=8, steps=12, seed=1)
    idx = np.nonzero(out.valid)[0]
    assert idx.size > 0
    assert np.all(out.decoded_gauge[idx] < 1.0)
    assert np.all(out.decoded_violation[idx] <= 1e-9)
    # 网络原始输出允许在 P 外，但必须逐步如实记录（§11 最终安全 vs 网络原始输出）
    assert np.isfinite(out.raw_gauge[idx]).all()
    for i in idx:
        hs = out.polygons.hs.subset([i])
        expect = float(gauge(out.x0_history[i, -1][None], hs).max())
        assert out.raw_gauge[i, -1] == pytest.approx(expect, abs=1e-9)


def test_phase_labels_cover_every_state():
    assert PHASE_LABELS == {0: "null", 1: "trigger", 2: "conditioned"}


def test_samples_are_reproducible(ctx):
    a = _sample(ctx, n=3, steps=8, seed=7)
    b = _sample(ctx, n=3, steps=8, seed=7)
    assert np.allclose(np.nan_to_num(a.x_final), np.nan_to_num(b.x_final))
    assert np.array_equal(a.valid, b.valid)
    assert np.allclose(a.z_final, b.z_final)


def test_summary_reports_the_plan_statistics(ctx):
    out = _sample(ctx, n=6, steps=10, seed=11)
    summary = out.summary()
    for key in (
        "trigger_star_valid_rate",
        "polygon_valid_rate",
        "decoded_max_gauge",
        "decoded_max_violation",
        "undecoded_max_gauge",
        "lambda_m",
        "gauge_max_at_trigger",
        "handoff_roundtrip_px",
        "decoder_lambda",
    ):
        assert key in summary
    assert summary["decoder_lambda"] == 1.0
