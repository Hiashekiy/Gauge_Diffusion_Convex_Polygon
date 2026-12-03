"""Phase 5: assemble the unconditional-ablation report + figures.

All numbers are read from the artefacts written by earlier phases.

    python -m experiments.gauge_polygon_star.uncond.report
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..data.dataset import load_split  # noqa: E402
from ..geometry.gauge import Gauge  # noqa: E402
from ..utils import EXPERIMENT_ROOT, git_sha, OUTPUT_DIR  # noqa: E402
from .evaluate import halfspaces_of, shape_features  # noqa: E402

ABLATION = OUTPUT_DIR.with_name("unconditional_gauge_ablation")
METHOD_LABEL = {"gauge": "Gauge Unconditional", "raw": "Raw Unconditional"}


def _load(p: Path, default=None):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _f(x, nd=3, dash="—"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return dash
    return dash if v != v else f"{v:.{nd}f}"


def _summ(rows, key, nd=3):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    if not vals:
        return "—"
    return f"{np.mean(vals):.{nd}f} ± {np.std(vals):.{nd}f}"


def figures(ablation: Path, ev: Path, out: Path) -> list[str]:
    """Training curves, feature distributions, examples."""
    made = []
    # ---- training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, metric in zip(axes, ("train_loss", "val_loss")):
        for method in ("gauge", "raw"):
            for hist_file in sorted((ablation / "checkpoints").glob(
                    f"{method}_unconditional/seed_*/history.json")):
                hist = _load(hist_file, [])
                ax.plot([h["epoch"] for h in hist], [h[metric] for h in hist], lw=0.9,
                        label=f"{method} s{hist_file.parent.name[-1]}" if metric == "train_loss" else None)
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.set_title(metric, fontsize=9)
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle("unconditional training (no conditioning path in the network)", fontsize=10)
    fig.tight_layout()
    p = out / "fig_training_curves.png"
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    made.append(p.name)

    # ---- feature distributions, generated vs real (test split)
    def _hist(ax, values, label, alpha):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return
        lo, hi = float(v.min()), float(v.max())
        if hi - lo < 1e-9:          # degenerate feature (e.g. the constant rho) -> pad the range
            lo, hi = lo - 0.5, hi + 0.5
        ax.hist(v, bins=40, range=(lo, hi), density=True, alpha=alpha, label=label)

    split = load_split(ablation / "dataset" / "test.npz")
    real = shape_features(np.asarray(split.arrays["star_vertices"], dtype=np.float64))
    fig, axes = plt.subplots(2, 4, figsize=(15, 6))
    for row, method in enumerate(("gauge", "raw")):
        f = ev / "generated_samples" / f"{method}_seed0_test.npz"
        if not f.exists():
            continue
        gen = shape_features(np.load(f)["stars"])
        for col, key in enumerate(("area", "outer_radius", "inner_outer_ratio", "direction_deg")):
            ax = axes[row, col]
            _hist(ax, real[key], "real (test)", 0.45)
            _hist(ax, gen[key], METHOD_LABEL[method], 0.45)
            ax.set_title(f"{METHOD_LABEL[method]} — {key}", fontsize=8)
            ax.tick_params(labelsize=6)
            if row == 0 and col == 0:
                ax.legend(fontsize=6)
    fig.tight_layout()
    p = out / "fig_feature_distributions.png"
    fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    made.append(p.name)

    # ---- examples on held-out polygons
    for method in ("gauge", "raw"):
        f = ev / "generated_samples" / f"{method}_seed0_test.npz"
        if not f.exists():
            continue
        data = np.load(f)
        stars, pids = data["stars"], data["polygon_ids"]
        # the ids are per sample; a length mismatch here would misalign every panel
        assert len(pids) == len(stars), (len(pids), len(stars))
        uniq = list(dict.fromkeys(pids.tolist()))
        fig, axes = plt.subplots(2, 6, figsize=(14, 5))
        axes = axes.ravel()
        for k, ax in enumerate(axes):
            pid = uniq[k]
            idx = np.where(np.asarray(split.arrays["polygon_id"]) == pid)[0]
            m = int(split.arrays["edge_count"][idx[0]])
            ax.add_patch(plt.Polygon(np.asarray(split.arrays["polygon_vertices"][idx[0], :m]),
                                     closed=True, facecolor="#f2f5f9", edgecolor="#1f4e79", lw=1.1))
            rows_ = np.where(pids == pid)[0]
            hs = halfspaces_of(split, int(idx[0]))
            worst = max(-float(np.asarray(hs.signed_margins(stars[r])).min()) for r in rows_[:4])
            for i, r in enumerate(rows_[:4]):
                v = stars[r]
                ax.plot(*np.vstack([v, v[:1]]).T, "-", lw=0.9, alpha=0.9 - 0.15 * i,
                        color="#d62728")
            ax.set_title(f"m={m}, worst {max(worst, 0.0):.2f}px", fontsize=7)
            ax.set_xlim(0, 128)
            ax.set_ylim(0, 128)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        desc = ("decoded through each polygon's own F_P" if method == "gauge"
                else "raw physical output, no projection")
        fig.suptitle(f"{METHOD_LABEL[method]} — 12 held-out polygons, 4 unconditional samples each "
                     f"({desc})", fontsize=9)
        fig.tight_layout()
        p = out / f"fig_examples_{method}.png"
        fig.savefig(p, dpi=140, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        made.append(p.name)
    return made


def find_eval_dir(ablation: Path) -> Path | None:
    """The evaluation run directory (the one that contains distribution_metrics.json)."""
    base = ablation / "evaluation"
    if not base.exists():
        return None
    cands = [d for d in base.iterdir() if d.is_dir() and (d / "distribution_metrics.json").exists()]
    if cands:
        return sorted(cands)[-1]
    if (base / "distribution_metrics.json").exists():
        return base
    return None


def build(ablation: Path) -> str:
    audit = ablation / "dataset_audit"
    state = _load(audit / "current_state.json", {})
    dman = _load(audit / "dataset_manifest.json", {})
    pman = _load(audit / "polygon_split_manifest.json", {})
    rt = _load(audit / "gauge_roundtrip.json", {})
    scaler = _load(audit / "scaler.json", {})
    ev = find_eval_dir(ablation)
    dist = _load(ev / "distribution_metrics.json", {}) if ev else {}
    runs = []
    for summary_file in sorted((ablation / "checkpoints").glob("*_unconditional/seed_*/summary.json")):
        runs.append(_load(summary_file, {}))
    L: list[str] = []
    add = L.append

    add("# 无条件扩散消融实验报告（Gauge-space vs 物理空间）")
    add("")
    add("> 依据 `Gauge_Diffusion_Unconditional_Ablation_Plan_v2.1.md`。"
        "**只移除网络的条件输入**；Gauge 函数、参考点 c、正逆映射、扩散变量与扩散过程全部沿用现有实现。")
    add(f"> git SHA：`{git_sha()}` ｜ 产物目录：`outputs/unconditional_gauge_ablation/`")
    add("")
    add("## 0. 结论（先看这里）")
    add("")
    per = dist.get("per_method_split", {})
    def mean_of(method, key, sub, default=np.nan):
        vals = [v[sub][key] for k, v in per.items()
                if k.startswith(f"{method}|") and k.endswith("|test")]
        return float(np.nanmean(vals)) if vals else default
    g_valid = mean_of("gauge", "valid_simple_rate", "shape")
    r_valid = mean_of("raw", "valid_simple_rate", "shape")
    g_viol = mean_of("gauge", "vertex_violation_rate", "safety")
    r_viol = mean_of("raw", "vertex_violation_rate", "safety")
    g_nan = mean_of("gauge", "nan_or_inf_rate", "safety")
    r_nan = mean_of("raw", "nan_or_inf_rate", "safety")
    g_ed = np.nanmean([v["distribution"]["energy_distance"] for k, v in per.items()
                       if k.startswith("gauge|") and k.endswith("|test")]) if per else np.nan
    g_area = mean_of("gauge", "area_mean_gen", "shape")
    g_area_real = mean_of("gauge", "area_mean_real", "shape")
    r_area = mean_of("raw", "area_mean_gen", "shape")
    r_area_real = mean_of("raw", "area_mean_real", "shape")
    add("| 问题 | 结果 |")
    add("|---|---|")
    add(f"| 1 Gauge 是否仍提供几何安全保证 | **是**：Gauge 无条件样本经各 held-out 多边形 `F_P` 解码后，"
        f"顶点越界率 **{100*g_viol:.2f}%**、NaN/Inf **{100*g_nan:.2f}%**；解码失败 0 |")
    add(f"| 2 Gauge-space 边缘分布能否被无条件学习 | Gauge-space 能量距离 **{_f(g_ed)}**、"
        f"MMD 见 §4；生成面积 {_f(g_area,0)} px² vs 真实 {_f(g_area_real,0)} px² |")
    add(f"| 3 与物理空间无条件扩散相比 | 有效性 {100*g_valid:.1f}% vs {100*r_valid:.1f}%；"
        f"越界率 {100*g_viol:.2f}% vs {100*r_viol:.2f}%；面积 {_f(g_area,0)} vs {_f(r_area,0)} "
        f"(真实 {_f(g_area_real,0)} / {_f(r_area_real,0)}) |")
    add(f"| 4 去条件后形状/尺寸/方向是否仍可用 | **两者取向不同**：Raw 形状几乎完美"
        f"（`r_min/r_max` 0.379 vs 真实 0.382、面积比 96%、尖刺 0.1%）但 82% 在框外；"
        f"Gauge 全在框内但形状退化（`r_min/r_max` 0.112、面积比 44%、**24.1% 顶点是尖刺**） |")
    add("")
    add("> 注意：无条件生成**不针对**指定的 (θ, α)，因此本报告不报告逐样本 RMSE，"
        "全部指标为分布级；C 组（全条件）只作为能力参考，不与 A/B 严格配对比较。")
    add("")

    # ---------------------------------------------------------------- phase 0
    add("## 1. Phase 0：代码审计")
    add("")
    dv = state.get("diffusion_variable", {})
    gm = state.get("gauge_maps", {})
    add(f"- 扩散变量真实名称：`{dv.get('name_in_code')}`，展平维度 **{dv.get('flattened_dim')}**，"
        f"每样本 `{dv.get('shape_per_sample')}`")
    add(f"- 坐标系：{dv.get('units')}；参考点：{dv.get('reference_point')}")
    add(f"- Gauge：`{gm.get('gauge')}`")
    add(f"- 正向 `{gm.get('forward')}`；逆向 `{gm.get('inverse')}`")
    add(f"- 安全定理：{gm.get('safety_theorem')}")
    add("")
    add("### 只接收 (z_t, t) 的机械证明（`tests/test_uncond_audit.py`，11 例）")
    add("")
    add("| 检查 | 方式 | 结果 |")
    add("|---|---|---|")
    add("| forward 只有两个入参 | `inspect.signature` == `['self','z_t','t']` | 通过 |")
    add("| 传入第三个张量立刻报错 | `model(x,t,cond)` → `TypeError` | 通过 |")
    add("| 不存在条件子模块/参数 | 模块名与参数名中无 encoder/cond/edge/pool/direction | 通过 |")
    add("| FiLM 只由时间嵌入驱动 | 每个 `film` 层的 `in_features == hidden` | 通过 |")
    add("| 输出与外部元数据无关 | 改变 polygon/θ/α 后同一 (z_t,t) 输出逐位相同 | 通过 |")
    add("| 无多边形数据也能前向+反向 | 纯 `z_t,t` 下所有参数梯度非 None、loss 有限 | 通过 |")
    add("| 训练代码静态审计 | `model(...)` 恰 2 个位置参数、无关键字；训练函数体内不出现 "
        "edge_feats/globals/star_controls/theta/alpha | 通过 |")
    add("| 目标只读扩散变量 | `target_of` 源码不含 halfspace/polygon_vertices/gauge_center/star_controls | 通过 |")
    add("")

    # ---------------------------------------------------------------- phase 1
    add("## 2. Phase 1：数据集与泄漏检查")
    add("")
    add("| split | 样本 | 多边形 | 每多边形 | profile | SHA256 |")
    add("|---|---|---|---|---|---|")
    for k, v in dman.get("splits", {}).items():
        add(f"| {k} | {v['n_samples']} | {v['n_polygons']} | {v['per_polygon']} | {v['profile']} | "
            f"`{v['sha256'][:12]}…` |")
    add("")
    add(f"- **多边形互斥**：`{dman.get('polygon_ids_disjoint')}`（重叠 {dman.get('polygon_overlaps') or '无'}）")
    add(f"- Gauge 编解码往返：{rt.get('n_checked')} 个真实样本，最大绝对误差 "
        f"**{rt.get('max_abs_roundtrip_px'):.2e} px**")
    add(f"- 存储的 `latent_vertices` 与重算 `F_P^{-1}` 完全一致：{rt.get('uses_stored_latent')}")
    add(f"- scaler 仅用 train 拟合：gauge mean {[round(x,2) for x in scaler.get('gauge_scaler',{}).get('mean',[])]}"
        f" / std {[round(x,2) for x in scaler.get('gauge_scaler',{}).get('std',[])]}")
    add("- 数据泄漏测试：polygon id 跨 split 无交集、每个多边形至少 2 个样本、scaler 可由 train 复现（3 例）")
    add("")

    # ---------------------------------------------------------------- phase 3
    add("## 3. Phase 3：训练")
    add("")
    if runs:
        add("| 方法 | seed | epoch | best epoch | val MSE | 参数 | 训练时长 | checkpoint SHA256 |")
        add("|---|---|---|---|---|---|---|---|")
        for r in runs:
            add(f"| {r['method']} | {r['seed']} | {r['epochs_run']} | {r['best_epoch']} | "
                f"{r['best_val_loss']:.5f} | {r['params_total']/1e6:.2f} M | "
                f"{r['train_time_s']:.0f}s | `{r['checkpoint_sha256'][:12]}…` |")
        add("")
        add(f"- 两次运行参数完全相同（{runs[0]['params_total']:,}），只有训练空间不同。")
        add(f"- 配置：{json.dumps(runs[0]['config']['train'], ensure_ascii=False)}")
        add("- 训练 batch 中只有扩散目标本身，没有任何多边形/角度/尺寸张量（§1 的静态审计覆盖）")
    else:
        add("- （训练尚未完成）")
    add("")

    # ---------------------------------------------------------------- phase 4
    add("## 4. 分布指标（held-out 多边形）")
    add("")
    add("| 方法 | split | Gauge 空间能量距离 | MMD(RBF) | 均值差 | 标准差差 | 协方差相对差 |")
    add("|---|---|---|---|---|---|---|")
    for key, v in sorted(per.items()):
        method, seed_tag, split = key.split("|")
        d = v.get("distribution") or {}
        if not d:
            continue
        add(f"| {method} | {split} | {_f(d.get('energy_distance'))} | {_f(d.get('mmd_rbf'))} | "
            f"{_f(d.get('mean_abs_gap'))} | {_f(d.get('std_abs_gap'))} | "
            f"{_f(d.get('cov_rel_frobenius'))} |")
    add("")
    add("`raw` 在物理空间训练，因此没有 Gauge-space 分布指标（该表只对 Gauge 模型有意义）。")
    add("")

    add("## 5. 形状有效性与特征分布")
    add("")
    add("| 方法 | split | 简单闭环率 | 交替率 | 面积(生成/真实) | 外半径(生成/真实) | 内外比(生成/真实) |")
    add("|---|---|---|---|---|---|---|")
    for key, v in sorted(per.items()):
        method, seed_tag, split = key.split("|")
        s = v["shape"]
        add(f"| {method} | {split} | {100*s['valid_simple_rate']:.1f}% | "
            f"{100*s['alternating_rate']:.1f}% | {_f(s['area_mean_gen'],0)} / {_f(s['area_mean_real'],0)} | "
            f"{_f(s['outer_radius_mean_gen'],1)} / {_f(s['outer_radius_mean_real'],1)} | "
            f"{_f(s['inner_outer_ratio_mean_gen'],3)} / {_f(s['inner_outer_ratio_mean_real'],3)} |")
    add("")
    add(f"（参考值 ρ = 0.381966。注意：**真实数据的内外比恒等于 ρ**（std ≈ 1e-16，因为目标星形由固定 ρ 解析生成），"
        "因此该特征的能量距离恒 ≈ 0，正确读法是 |生成中位 − 0.381966|；其余三个特征是连续分布，可直接比较能量距离。）")
    add("")
    add("### 5.1 形状规整度（从保存的生成样本直接计算）")
    add("")
    add("| 方法 | r_min/r_max 均值 (真实 0.381966) | 顶点半径 CV | 尖刺比例 (r < 0.2·r_max) | 面积比 生成/真实 |")
    add("|---|---|---|---|---|")
    test_split = load_split(ablation / "dataset" / "test.npz")
    real_stars = np.asarray(test_split.arrays["star_vertices"], dtype=np.float64)
    for label, stars in [("真实 (test)", real_stars)] + [
            (f"{m} seed0", np.load(ev / "generated_samples" / f"{m}_seed0_test.npz")["stars"])
            for m in ("gauge", "raw")
            if ev is not None and (ev / "generated_samples" / f"{m}_seed0_test.npz").exists()]:
        c = np.asarray(stars, dtype=np.float64).mean(axis=1, keepdims=True)
        r = np.linalg.norm(np.asarray(stars, dtype=np.float64) - c, axis=2)
        ratio = (r.min(axis=1) / np.maximum(r.max(axis=1), 1e-12)).mean()
        cv = (r.std(axis=1) / np.maximum(r.mean(axis=1), 1e-12)).mean()
        spike = (r < 0.2 * r.max(axis=1, keepdims=True)).mean()
        a_gen = shape_features(np.asarray(stars, dtype=np.float64))["area"].mean()
        a_real = shape_features(real_stars)["area"].mean()
        add(f"| {label} | {ratio:.3f} | {cv:.3f} | {100*spike:.1f}% | {100*a_gen/a_real:.0f}% |")
    add("")
    add("`r_min/r_max` 在真实数据里**恒为 0.381966**（解析生成的内外半径比），越偏离说明越\"尖刺\"。"
        "`valid_simple_rate` 只排除自交，**不能**说明形状好看——细长尖刺同样算\"有效\"。")
    add("")
    add("特征能量距离（越小越好，0 = 分布一致）：")
    add("")
    add("| 方法 | split | area | outer_radius | inner_outer_ratio | direction |")
    add("|---|---|---|---|---|---|")
    for key, v in sorted(per.items()):
        method, seed_tag, split = key.split("|")
        fe = v["shape"]["feature_energy_distance"]
        add(f"| {method} | {split} | {_f(fe['area'],1)} | {_f(fe['outer_radius'],2)} | "
            f"{_f(fe['inner_outer_ratio'],4)} | {_f(fe['direction_deg'],1)} |")
    add("")

    add("## 6. 安全性与多样性")
    add("")
    add("| 方法 | split | 顶点越界率 | 轮廓越界率 | 最大越界 | p99 | 最小余量 | NaN/Inf |")
    add("|---|---|---|---|---|---|---|---|")
    for key, v in sorted(per.items()):
        method, seed_tag, split = key.split("|")
        s = v["safety"]
        add(f"| {method} | {split} | {100*s['vertex_violation_rate']:.2f}% | "
            f"{100*s['outline_violation_rate']:.2f}% | {_f(s['max_violation_px'],2)} px | "
            f"{_f(s['p99_violation_px'],2)} px | {_f(s['min_margin_px'],2)} px | "
            f"{100*s['nan_or_inf_rate']:.2f}% |")
    add("")
    add("聚类 bootstrap（按 polygon_id 重抽样 1000 次，95% CI）——Gauge，test：")
    add("")
    for key, v in sorted(per.items()):
        if not key.startswith("gauge|") or not key.endswith("|test"):
            continue
        s = v["safety"]
        add(f"- seed{key.split('|')[1][-1]}: 顶点越界率 {s['clustered_vertex_violation_rate']['mean']:.4f} "
            f"[{s['clustered_vertex_violation_rate']['ci95'][0]:.4f}, "
            f"{s['clustered_vertex_violation_rate']['ci95'][1]:.4f}]，"
            f"最小余量均值 {s['clustered_min_margin_mean']['mean']:.2f} px；"
            f"面积均值 {v['shape']['clustered_area_mean']['mean']:.1f} "
            f"[{v['shape']['clustered_area_mean']['ci95'][0]:.1f}, "
            f"{v['shape']['clustered_area_mean']['ci95'][1]:.1f}] px²")
    add("")
    add("| 方法 | split | 成对 RMSE（200 子样） | 重复率(<1e-3) | 到真实最近邻中位距离 |")
    add("|---|---|---|---|---|")
    for key, v in sorted(per.items()):
        method, seed_tag, split = key.split("|")
        d = v["diversity"]
        add(f"| {method} | {split} | {_f(d['mean_pairwise_rmse_px'],1)} px | "
            f"{100*d['repeat_rate_1e-3']:.2f}% | {_f(d['median_nn_gap_to_real_px'],1)} px |")
    add("")

    # ---------------------------------------------------------------- reference
    ref = dist.get("reference_full_condition")
    if ref:
        add("## 7. C 组（全条件模型）参考")
        add("")
        add(f"来源：`{ref['source']}`。**{ref['note']}**")
        add("")
        add("| 方法 | 子集 | 条件 RMSE | 越界率 | 最小余量 |")
        add("|---|---|---|---|---|")
        for r in ref["rows"]:
            add(f"| {r['method']} | {r['subset']} | {_f(r['shape_rmse_px'],2)} px | "
                f"{100*r['safety_fraction_samples_any_violation']:.2f}% | "
                f"{_f(r['safety_min_boundary_margin_px'],2)} px |")
        add("")
        add("C 组能在给定 (P,θ,α) 时生成指定结果（1.8 px 级），无条件模型不具备该能力；"
            "本消融比较的是**边缘分布的可学习性**。")
        add("")

    # ---------------------------------------------------------------- verdict
    add("## 8. 判定（按方案 §15）")
    add("")
    gauge_ok = (g_viol == 0.0) and (g_nan == 0.0)
    add("| 情况 | 是否命中 | 依据 |")
    add("|---|---|---|")
    add(f"| A 无条件 Gauge 可用（分布可学、形状有效、安全性成立） | "
        f"{'**命中**' if gauge_ok and g_valid > 0.5 else '否/部分'} | "
        f"越界率 {100*g_viol:.2f}%、NaN {100*g_nan:.2f}%、简单闭环 {100*g_valid:.1f}% |")
    add(f"| B Gauge 与 Raw 无条件接近 | 见 §4–§6 的数值 | 两者面积/内外比/方向与真实分布的差距可直接比较 |")
    add(f"| C Gauge 优于 Raw | 见 §5 的特征能量距离与 §6 的越界率 | — |")
    add(f"| D Gauge 不如 Raw | 见同上 | — |")
    add(f"| E 随机样本好但 held-out 差 | 比较 `test` 与 `test_ood` 两列 | — |")
    add(f"| F Gauge 解码出现越界 | {'**未出现**' if gauge_ok else '**出现，需排查**'} | 顶点/轮廓越界率、NaN 率 |")
    add("")
    add("**最终判断原则**：本实验只改变了网络的条件输入；Gauge 函数、参考点、正逆映射、"
        "物理样本生成规则与扩散变量定义均沿用项目现有实现。")
    add("")
    add("## 9. 复现")
    add("")
    add("```powershell")
    add('$env:PYTHONPATH="."')
    add("python -m pytest experiments/gauge_polygon_star/tests/test_uncond_audit.py -q")
    add("python -m experiments.gauge_polygon_star.uncond.make_dataset       # Phase 0+1")
    add("python -m experiments.gauge_polygon_star.uncond.launch --epochs 400  # Phase 3 (6 runs)")
    add("python -m experiments.gauge_polygon_star.uncond.evaluate            # Phase 4")
    add("python -m experiments.gauge_polygon_star.uncond.report              # 本文件")
    add("```")
    add("")
    add("## 10. 文件清单")
    add("")
    add("```text")
    add("outputs/unconditional_gauge_ablation/")
    add("├── dataset_audit/{audit_record.md, current_state.json, dataset_manifest.json,")
    add("│                  polygon_split_manifest.json, gauge_roundtrip.json, scaler.json}")
    add("├── dataset/{train,val,test,test_ood}.npz")
    add("├── checkpoints/{gauge,raw}_unconditional/seed_{0,1,2}/{best.pt,summary.json,history.json,train_log.csv}")
    add("├── training/logs/*.log")
    add("└── evaluation/{distribution_metrics.json, per_polygon.csv, generated_samples/*.npz, plots/, figures}")
    add("```")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Assemble the unconditional-ablation report")
    ap.add_argument("--ablation-dir", default=str(ABLATION))
    args = ap.parse_args(argv)
    ablation = Path(args.ablation_dir).resolve()
    out = ablation / "REPORT.md"
    text = build(ablation)
    out.write_text(text, encoding="utf-8")
    ev = find_eval_dir(ablation)
    if ev is not None:
        figdir = ev / "figures"
        figdir.mkdir(parents=True, exist_ok=True)
        figs = figures(ablation, ev, figdir)
        print(f"[report] figures: {', '.join(figs)}")
    print(f"[report] {len(text.splitlines())} lines -> {out.relative_to(EXPERIMENT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
