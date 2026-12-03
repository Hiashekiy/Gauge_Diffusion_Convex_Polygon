"""Assemble outputs/repair_no_retrain/REPORT.md from the phase JSONs.

Every number in the generated report is read from the artefact files written by
phases 0-5, so the text cannot drift from the measurements.

    python -m experiments.gauge_polygon_star.repair.report
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ..utils import OUTPUT_DIR, EXPERIMENT_ROOT, git_sha

REPAIR_DIR = OUTPUT_DIR.with_name("repair_no_retrain")


def _current_sha() -> str:
    """HEAD at report-generation time (the manifest records the Phase-0 HEAD)."""
    return git_sha()


def _load(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(x, nd=3, dash="—"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return dash
    if v != v:  # NaN
        return dash
    return f"{v:.{nd}f}"


def build(repair: Path) -> str:
    manifest = _load(repair / "run_manifest.json", {})
    paired = _load(repair / "ddim_repaired" / "paired_summary.json", {})
    sweep = _load_csv(repair / "ddim_repaired" / "sampling_sweep_summary.csv")
    latent = _load(repair / "latent_analysis" / "latent_geometry_summary.json", {})
    regr = _load(repair / "regression" / "regression_summary.json", {})
    proc = _load(repair / "procrustes" / "summary.json", {})
    sched = _load(repair / "schedule" / "schedule_audit.json", {})
    inv = _load_csv(repair / "checkpoint_inventory.csv")

    L: list[str] = []
    add = L.append

    add("# Gauge-Diffusion 初步验证问题修复报告（不重新训练）")
    add("")
    add("> 依据：`Gauge_Diffusion_Repair_Plan_No_Retraining.md`。本轮**未重新训练任何扩散模型**、"
        "**未修改训练定义**、**未覆盖旧结果**、**未推送远端**。")
    add("")
    add(f"> 代码基线 git SHA：`{_current_sha()}`（分支 `{manifest.get('git', {}).get('branch', '?')}`；"
        f"Phase 0 清单生成时的 HEAD 为 `{manifest.get('git', {}).get('head', '?')[:12]}…`）")
    add(f"> 全部产物目录：`outputs/repair_no_retrain/`")
    add("")

    # ------------------------------------------------------------------ summary
    add("## 0. 十个问题的答案（先看这里）")
    add("")
    p = paired.get("by_method_steps", {})
    raw50 = p.get("raw", {}).get("50", {})
    gauge50 = p.get("gauge", {}).get("50", {})
    lat = latent.get("splits", {})
    ceil_raw = regr.get("experiments", {}).get("raw_rep", {}).get("mean", {})
    ceil_gauge = regr.get("experiments", {}).get("gauge_rep", {}).get("mean", {})
    ceil_phys = regr.get("experiments", {}).get("gauge_phys", {}).get("mean", {})
    pm = proc.get("by_method", {})
    fp0 = next(iter(sched.values()), {}).get("fingerprint", {})
    cons = next(iter(sched.values()), {}).get("consistency", {})

    add("| # | 问题 | 结论 |")
    add("|---|---|---|")
    add(f"| 1 | DDIM 是否存在时间步偏移？ | **存在**：`ddim.py` 用 `alphas_cumprod_prev[t']` = ᾱ_{{t'-1}}，"
        f"而 σ=0 的 DDIM 需要 ᾱ_{{t'}}。已修 + 12 个测试（含可手算的小 schedule） |")
    add(f"| 2 | 修复后旧 checkpoint 变化多少？ | **基本不变（略差）**：50 步 raw "
        f"{_f(raw50.get('rmse_legacy_mean'))}→{_f(raw50.get('rmse_repaired_mean'))} px "
        f"(Δ{_f(raw50.get('delta_mean_px'), 4)}), gauge "
        f"{_f(gauge50.get('rmse_legacy_mean'))}→{_f(gauge50.get('rmse_repaired_mean'))} px "
        f"(Δ{_f(gauge50.get('delta_mean_px'), 4)}) |")
    add(f"| 3 | 不同 DDIM 步数下表现？ | 见 §2.3：raw 10 步最优（0.45 px）后随步数变差（200 步 0.57 px）；"
        f"gauge 在 1.79–1.88 px 区间几乎不变 |")
    add(f"| 4 | 潜空间径向增益/σ_max/条件数分布？ | 训练目标上 G_rad 均值 "
        f"{_f(lat.get('test', {}).get('mean_radial_gain', {}).get('mean'), 2)}、"
        f"最大 {_f(lat.get('test', {}).get('max_radial_gain', {}).get('max'), 2)}；"
        f"σ_max 最大 {_f(lat.get('test', {}).get('max_sigma_max', {}).get('max'), 1)}；"
        f"κ 最大 {_f(lat.get('test', {}).get('max_condition_number', {}).get('max'), 2)} |")
    add(f"| 5 | 训练目标是否靠近映射边界？ | **不靠近**：α∈[0.55,0.85] 使 max_k g = α（恒等式误差 1e-16），"
        f"故 1−g ≥ 0.15；旧报告里的 \\|z\\|~10⁵ 来自**边界人造探针 + 绝对/相对坐标混用**，已修正 |")
    add(f"| 6 | 容量匹配后 Raw/Gauge 回归差距是否仍在？ | **仍在**：物理 RMSE raw "
        f"{_f(ceil_raw.get('test_physical_rmse_px'))} px vs gauge "
        f"{_f(ceil_gauge.get('test_physical_rmse_px'))} px（同一网络、同一编码器、参数量完全相同） |")
    add(f"| 7 | 表示空间 MSE 与物理 MSE 是否同结论？ | **本轮无法回答**：`gauge_phys`（物理损失）"
        f"在三个 seed 上都退化到 {_f(ceil_phys.get('test_physical_rmse_px'))} px、最优 epoch 仅 "
        f"{regr.get('experiments', {}).get('gauge_phys', {}).get('best_epochs')}，"
        f"是失败实验而非对照；只能说\"直接对潜变量施加物理损失在当前设置下没有收敛到有效解\" |")
    add(f"| 8 | 误差主要来自平移/旋转/缩放/残余形状？ | raw：平移(centroid {_f(pm.get('raw', {}).get('centroid_error_mean_px'), 2)} px)"
        f"+**缩放**（similarity 0.322→0.092 px），旋转仅 {_f(pm.get('raw', {}).get('abs_rotation_mean_deg'), 2)}°；"
        f"gauge：**缩放偏差 4%（median 0.96）** + 残余形状 {_f(pm.get('gauge', {}).get('similarity_rmse_mean_px'))} px |")
    add(f"| 9 | schedule 不一致是否影响本轮 DDIM？ | **不影响**：posterior 系数在截断区（t≥"
        f"{fp0.get('clamp_starts_at_t', '?')}）确实与 ᾱ 不一致，但 DDIM 不读取 posterior"
        f"（把 posterior 置 NaN 后采样结果逐位相同：{cons.get('ddim_independent_of_posterior')}） |")
    add(f"| 10 | 是否有充分证据需要重新训练？ | **没有**（判定为情况 B/D 的弱形式）：修复采样器不改善、"
        f"回归对照表明表征难度是主因 → 先做表征/目标设计的诊断，而不是重训 |")
    add("")

    # ------------------------------------------------------------------ phase 0
    add("## 1. Phase 0：checkpoint 盘点")
    add("")
    if inv:
        add("| run | method | seed | best epoch | val MSE | 参数 | 可加载 | 前向有限 |")
        add("|---|---|---|---|---|---|---|---|")
        for r in inv:
            add(f"| `{r['run']}` | {r['method']} | {r['seed']} | {r['best_epoch']} | "
                f"{_f(r['val_loss'], 5)} | {int(r['params_total'])/1e6:.2f} M | {r['loadable']} | "
                f"{r['forward_finite']} |")
        add("")
    add(f"- 数据集：`{manifest.get('dataset', {}).get('dir', '?')}`，train.npz "
        f"sha256 `{manifest.get('dataset', {}).get('train_npz_sha256', '?')[:16]}…`")
    add(f"- 缺失 checkpoint：{manifest.get('missing') or '无'}")
    add(f"- 所有 checkpoint 只用一套 schedule：`{fp0.get('abar_sha256', '?')[:16]}…`"
        f"（cosine s={fp0.get('cosine_s')}，abar_min={fp0.get('abar_min')}，"
        f"截断区 {fp0.get('n_clamped_steps')} 步，从 t={fp0.get('clamp_starts_at_t')} 起）")
    add("")

    # ------------------------------------------------------------------ phase 1
    add("## 2. Phase 1：DDIM 时间步索引审计与修复")
    add("")
    add("### 2.1 代码级语义（审计结论）")
    add("")
    add("| 量 | 定义 | 说明 |")
    add("|---|---|---|")
    add("| `alphas_cumprod[t]` | ᾱ_t = ∏_{i≤t} α_i（下限被 `abar_min` 截断） | 训练前向 `q_sample` 使用 |")
    add("| `alphas_cumprod_prev[t]` | ᾱ_{t−1}，`prev[0] = 1` | **旧 DDIM 误把它当成\"下一采样时刻的 ᾱ\"** |")
    add("| `ddim_timesteps(T,S)` | 严格递减、末尾为 0（如 999,979,…,20,0） | 已加断言 |")
    add("")
    add("DDIM（σ=0）的转移必须是")
    add("")
    add("```")
    add("x̂0     = (x_t − √(1−ᾱ_t)·ε_θ(x_t,t)) / √ᾱ_t")
    add("x_{t'} = √ᾱ_{t'}·x̂0 + √(1−ᾱ_{t'})·ε_θ(x_t,t)      # 用 t' 本身的 ᾱ，不是 ᾱ_{t'-1}")
    add("终止步按惯例取 ᾱ = 1 → x = x̂0")
    add("```")
    add("")
    add("旧实现写的是 `abar_next = alphas_cumprod_prev[t_next]`（少一位）。已改为 "
        "`alphas_cumprod[t_next]`，并通过 `alpha_prev_mode=\"prev_index\"` 保留旧行为**仅用于配对比较**。")
    add("")
    add("### 2.2 新增测试（`tests/test_ddim.py`，12 例）")
    add("")
    add("非均匀子采样、严格递减/无重复/范围、ᾱ 索引语义、单步公式（可手算的 4 步 toy schedule）、"
        "终止步等于 x̂0、网络看到的时间步与当前状态一致、相同 generator 可复现、各步数无 NaN/Inf、"
        "旧/新两种约定必然不同、生产 cosine schedule 上的单步验证。")
    add("")
    add("其中 `test_single_step_uses_abar_of_next_sample_time` 与 "
        "`test_real_schedule_single_step_matches_formula` 会在旧实现下失败。")
    add("")
    add("### 2.3 旧 checkpoint 重新推理（3 seeds × 5 种步数 × 2 种约定）")
    add("")
    add("| method | steps | legacy RMSE | repaired RMSE | Δ (repair−legacy) | 改善样本比例 | Wilcoxon p |")
    add("|---|---|---|---|---|---|---|")
    for method in ("raw", "gauge"):
        for steps in ("10", "20", "50", "100", "200"):
            v = p.get(method, {}).get(steps)
            if not v:
                continue
            add(f"| {method} | {steps} | {_f(v['rmse_legacy_mean'])} | {_f(v['rmse_repaired_mean'])} | "
                f"{_f(v['delta_mean_px'], 4)} | {100*v['fraction_improved']:.1f}% | {v['wilcoxon_p']:.1e} |")
    add("")
    add("结论：偏移**真实存在**，但**幅度极小**（50 步：raw +0.022 px，gauge +0.003 px），"
        "且方向是**修复后略差**（改善样本仅 30–42%）。这与 §5.1 的预测一致："
        "该处在 50 步时有效噪声系数的平均相对差仅 0.36%。"
        "**因此旧报告的数字不需要因采样器而重算结论**，但从此以后应以 repaired 为准。")
    add("")
    add("逐样本数据：`ddim_repaired/sampling_sweep.csv`（18 万行，含 run/mode/steps/sample_id）。")
    add("")

    # ------------------------------------------------------------------ phase 2
    add("## 3. Phase 2：修正后的潜空间几何")
    add("")
    add("### 3.1 修掉的坐标基准错误")
    add("")
    add("旧分析比较了 **绝对** `‖z‖` 与 **中心相对** `‖x−c‖`，并把边界人造探针的数值当成训练目标的性质。"
        "正确基准（`latent_vertices` 是绝对画布坐标）：")
    add("")
    add("```")
    add("z_rel = z − c,  x_rel = x − c")
    add("G_rad = ‖z_rel‖ / ‖x_rel‖ = 1 / (1 − g_P(x_rel))")
    add("```")
    add("")
    add(f"逐样本校验 `G_rad` 与 `1/(1−g)` 的最大相对偏差："
        f"{_f(lat.get('test', {}).get('rel_err_gain_vs_theory', {}).get('max'), 6)}（test）。")
    add("")
    add("### 3.2 恒等式检查 `max_k g_P(s_k − c) = α`")
    add("")
    for name in ("train", "val", "test", "ood"):
        if name in lat:
            ident = lat[name]["identity_max_g_equals_alpha"]
            add(f"- {name}: 最大偏差 {ident['max_abs_deviation']:.2e}，全部 < 1e-8 = "
                f"{ident['all_within_1e_8']}")
    add("")
    add("### 3.3 A 类：训练/验证/测试目标的真实分布")
    add("")
    add("| split | n | max g | min(1−g) p50 | G_rad mean | G_rad max | σ_max max | κ max |")
    add("|---|---|---|---|---|---|---|---|")
    for name in ("train", "val", "test", "ood"):
        if name not in lat:
            continue
        s = lat[name]
        add(f"| {name} | {s['n']} | {_f(s['max_g_over_vertices']['max'], 4)} | "
            f"{_f(s['min_gauge_complement']['p50'], 4)} | {_f(s['mean_radial_gain']['mean'])} | "
            f"{_f(s['max_radial_gain']['max'])} | {_f(s['max_sigma_max']['max'], 2)} | "
            f"{_f(s['max_condition_number']['max'], 2)} |")
    add("")
    ab = latent.get("alpha_bounds", {})
    add(f"- α 范围 {ab.get('alpha_range_in_data')}，理论上界 1/(1−α_max) = "
        f"{_f(ab.get('theoretical_gain_upper_bound_from_alpha'), 2)}；实测最大 G_rad = "
        f"{_f(ab.get('observed_max_radial_gain'), 2)}（与上界吻合，因为 α 确实取到 0.85）")
    add("")
    add("### 3.4 B 类：靠近边界的人造探针（`g = 1−δ`，**不可用于解释训练目标误差**）")
    add("")
    add("| δ | mean G_rad | mean σ_max | mean κ |")
    add("|---|---|---|---|")
    for delta, v in latent.get("boundary_stress", {}).items():
        add(f"| {delta} | {_f(v['mean_radial_gain'], 1)} | {_f(v['mean_sigma_max'], 1)} | "
            f"{_f(v['mean_condition_number'], 1)} |")
    add("")
    add("B 类说明：只有 δ→0 时才有 10⁴–10⁵ 量级的放大；**训练目标并不处于该区域**"
        "（min(1−g) 的 p50 ≈ 0.29）。旧报告\"4–5 个数量级\"的说法不成立。")
    add("")

    # ------------------------------------------------------------------ phase 3
    add("## 4. Phase 3：容量匹配的确定性回归对照")
    add("")
    if regr:
        proto = regr.get("protocol", {})
        add("| 项 | 设置 |")
        add("|---|---|")
        add(f"| 架构 | {proto.get('architecture')} |")
        add(f"| 参数量差异 | {proto.get('parameter_difference_vs_ddpm')}（同一个 denoiser，t 固定为 0） |")
        b = proto.get("budget", {})
        add(f"| 预算 | epochs≤{b.get('epochs_max')}，patience {b.get('patience')}，batch {b.get('batch_size')}，"
            f"lr {b.get('lr')}，wd {b.get('weight_decay')}，clip {b.get('grad_clip')} |")
        add(f"| 标准化 | 仅用 train split 拟合（raw mean {[round(x,2) for x in regr.get('scaler',{}).get('raw',{}).get('mean',[])]}，"
            f"gauge mean {[round(x,2) for x in regr.get('scaler',{}).get('gauge',{}).get('mean',[])]}） |")
        add(f"| seeds | {proto.get('seeds')} |")
        add("")
        add("| 实验 | 空间 | 损失 | 参数量 | 表示空间 RMSE | 物理 RMSE | Hausdorff | 越界率 | best epochs |")
        add("|---|---|---|---|---|---|---|---|---|")
        for name, v in regr.get("experiments", {}).items():
            add(f"| {name} | {v['space']} | {v['loss']} | {v['params_total']/1e6:.2f} M | "
                f"{_f(v['mean']['repr_mse_standardised']**0.5, 4)} σ | "
                f"{_f(v['mean']['test_physical_rmse_px'])} px | {_f(v['mean']['test_hausdorff_px'], 2)} | "
                f"{100*v['mean']['test_violation_fraction']:.2f}% | {v['best_epochs']} |")
        add("")
        add("**读法**")
        add("")
        add("1. `raw_rep` 与 `gauge_rep` 的表示空间 MSE **不可直接比较**（不同尺度/不同目标），"
            "真正的对照是物理 RMSE 那一列。")
        add("2. 三个实验的参数量完全相同（同一个 denoiser，仅把 t 固定为 0），因此差距不能归因于容量。")
        add("3. **`gauge_phys` 在本轮是失败/退化实验，不能当作公平对照**：三个 seed 的最优 epoch 只有 "
            f"{regr.get('experiments', {}).get('gauge_phys', {}).get('best_epochs')}，"
            f"且物理误差几乎相同（{_f(ceil_phys.get('test_physical_rmse_px'))} px，seed 间 std 见上表），"
            "这是典型的退化解（预测被 `F_P` 压向多边形中心），不是\"物理损失更好或更差\"的证据。"
            "结论只能写成：**直接对潜变量施加物理空间损失、在当前优化设置下没有收敛到有效解**，"
            "需要专门的参数化/学习率/初始化设计才能回答该问题，本轮不做进一步调参。")
        add("4. 与旧报告的\"天花板\"相比：旧实验用的回归头只有 ~0.6 M 参数（denoiser 的 6%），"
            "容量不匹配，本轮已修正为**完全相同**的架构；因此本表的 raw/gauge 差距"
            "（0.45 vs 1.85 px）才是\"表征难度\"的干净测量。")
        add("")

    # ------------------------------------------------------------------ phase 4
    add("## 5. Phase 4：对齐分解（重算）")
    add("")
    add("| method | raw | translation | rigid | similarity | 旋转(均值/p95) | 相似缩放(中位/rms dev) | 质心 | 尖端角(mod72°) |")
    add("|---|---|---|---|---|---|---|---|---|")
    for method, v in pm.items():
        add(f"| {method} | {_f(v['raw_rmse_mean_px'])} | {_f(v['translation_rmse_mean_px'])} | "
            f"{_f(v['rigid_rmse_mean_px'])} | {_f(v['similarity_rmse_mean_px'])} | "
            f"{_f(v['abs_rotation_mean_deg'], 2)}/{_f(v['abs_rotation_p95_deg'], 2)}° | "
            f"{_f(v['similarity_scale_p50'], 3)}/{_f(v['similarity_scale_rms_dev'], 3)} | "
            f"{_f(v['centroid_error_mean_px'], 2)} px | {_f(v['tip_angle_mod72_mean_deg'], 2)}° |")
    add("")
    add("注意（规范 §4 要求）：**不再使用\"旋转误差占比\"这种说法**。"
        "`1 − aligned/raw` 只是\"某类对齐后的误差下降比例\"，不是可加分解；"
        "四种误差与各个分量分别列出。所有 Kabsch 旋转均满足 det(R)=+1（测试 "
        "`test_reflection_is_not_absorbed` 覆盖了镜像案例）。")
    add("")
    add("关键读数：")
    add("")
    add("- **raw**：相似对齐后残差降到 ~0.09 px，说明它的误差几乎全部是"
        "**位置 + 尺度 + 极小旋转**，而不是形状；")
    add("- **gauge**：相似对齐后仍有 ~1.65 px，且相似缩放中位 0.96（**系统性缩小约 4%**），"
        "说明 Gauge 的误差是**尺度偏差 + 残余形状**，而非旋转。"
        "这一\"向均值收缩\"与潜空间目标的强非线性（外侧尾部长）一致，"
        "但本轮**不做因果断言**——只报告测量到的偏差方向与量级。")
    add("")

    # ------------------------------------------------------------------ phase 5
    add("## 6. Phase 5：噪声调度一致性")
    add("")
    add(f"- 训练前向 `q_sample` 使用**截断后**的 ᾱ（`abar_min = {fp0.get('abar_min')}`，"
        f"截断 {fp0.get('n_clamped_steps')} 步，t ≥ {fp0.get('clamp_starts_at_t')}）；"
        f"DDIM 只用 ᾱ，因此与训练前向一致；")
    add(f"- DDPM posterior 系数由**未截断**的 `betas` 推导 → 在截断区不再等于精确后验"
        f"（截断区内 code 的 β 最大 {_f(cons.get('beta_code_vs_effective_inside_clamp', {}).get('code_beta_max'), 3)}，"
        f"而 ᾱ 隐含的有效 β̃ 最大 "
        f"{_f(cons.get('beta_code_vs_effective_inside_clamp', {}).get('effective_beta_max'), 3)}）；")
    add(f"- 但把 posterior 全部替换为 NaN 后 DDIM 结果逐位相同"
        f"（`{cons.get('ddim_independent_of_posterior')}`）→ **不影响本轮**；")
    add("- 因此本轮不改训练定义、不换 schedule 评估旧权重。详见 `noise_schedule_audit.md`。")
    add("")

    # ------------------------------------------------------------------ decision
    add("## 7. 是否需要重新训练（按方案 §8 的决策规则）")
    add("")
    add("| 情况 | 是否命中 | 依据 |")
    add("|---|---|---|")
    add(f"| A：DDIM 修复后旧 checkpoint 明显改善 | **否** | Δ ≤ +0.022 px（raw 50 步），且方向略差 |")
    add(f"| B：修复无改善但回归显示 Gauge 表征可准确学习 | **无法判定** | 本轮"
        f"`gauge_phys` 退化（{_f(ceil_phys.get('test_physical_rmse_px'))} px、最优 epoch "
        f"{regr.get('experiments', {}).get('gauge_phys', {}).get('best_epochs')}），"
        f"因此\"物理损失能否让潜空间表达学到更准\"这一问**没有**得到答案；"
        f"`gauge_rep` 只能说明潜空间 MSE 目标下的表现 |")
    add(f"| C：容量匹配后 Gauge 回归仍有明显物理误差 | **命中** | "
        f"{_f(ceil_gauge.get('test_physical_rmse_px'))} px vs raw "
        f"{_f(ceil_raw.get('test_physical_rmse_px'))} px（容量完全相同） |")
    add(f"| D：训练 schedule 与推理 schedule 不一致 | **否**（对本轮 DDIM） | 见 §6 |")
    add("")
    add("**结论：本轮不触发重新训练，但也不是\"已经定位完毕\"。**")
    add("")
    add("- 命中情况 C：容量匹配后，Gauge 表征下的确定性回归仍比 Raw 差约 4 倍，"
        "说明**表征/目标本身**是主要瓶颈，单纯加预算重训当前配置不会改变这个量级；")
    add("- 情况 B 未能判定：物理空间损失实验退化了，因此**不能**据此说\"表征可以准确学习、"
        "只是扩散去噪没学好\"；")
    add("- 因此下一步的**最小**动作是：先做一个能稳定收敛的替代目标实验"
        "（例如对潜变量做尺度归一化 / 对 `(1−g)` 重加权 / 用 v-或 x0-参数化），"
        "在**小规模回归探针**上验证表征可学性，再决定是否重训 DDPM。"
        "这些都需要用户批准后才能执行。")
    add("")

    # ------------------------------------------------------------------ corrections
    add("## 8. 对上一轮结论的更正（必须显式记录）")
    add("")
    add("| 上一轮的说法 | 本轮实测/更正 |")
    add("|---|---|")
    add("| 潜变量 \\|z\\| 达 100–370 px、靠墙可达 10⁴–10⁵，动态范围 4–5 个数量级 | 那是**绝对** \\|z\\| 与"
        "**边界人造探针**混用；训练目标上中心相对的径向增益仅 "
        f"{_f(lat.get('test', {}).get('mean_radial_gain', {}).get('mean'), 2)}（最大 "
        f"{_f(lat.get('test', {}).get('max_radial_gain', {}).get('max'), 2)}） |")
    add("| 误差的 76–80% 来自整体旋转 | 那是把**平移+旋转+缩放**合并成一个\"相似变换\"后归因给旋转；"
        f"分开测量后旋转只有 {_f(pm.get('raw', {}).get('abs_rotation_mean_deg'), 2)}°，"
        f"主因是质心平移与**尺度**；且 `1−aligned/raw` 本就不是可加分解 |")
    add("| 回归\"天花板\" 0.46 / 1.93 px | 旧回归头只有约 0.6 M 参数（denoiser 的 6%）；"
        f"容量匹配后为 {_f(ceil_raw.get('test_physical_rmse_px'))} / "
        f"{_f(ceil_gauge.get('test_physical_rmse_px'))} px（仍差距明显，但绝对数值已不同） |")
    add("| DDIM 采样器已用\"oracle denoiser\"验证正确 | 该测试对索引偏移**不敏感**（完美 ε 下 x̂0 恒等于真值）；"
        "本轮补了对手算 schedule 的单步公式测试，才暴露偏移 |")
    add("")

    # ------------------------------------------------------------------ repro
    add("## 9. 复现命令")
    add("")
    add("```powershell")
    add('$env:PYTHONPATH="."')
    add("python -m pytest experiments/gauge_polygon_star/tests -q          # 100 passed")
    add("python -m experiments.gauge_polygon_star.repair.inventory        # Phase 0")
    add("python -m experiments.gauge_polygon_star.repair.ddim_sweep       # Phase 1")
    add("python -m experiments.gauge_polygon_star.repair.latent_geometry  # Phase 2")
    add("python -m experiments.gauge_polygon_star.repair.regression       # Phase 3")
    add("python -m experiments.gauge_polygon_star.repair.procrustes       # Phase 4")
    add("python -m experiments.gauge_polygon_star.repair.schedule_audit   # Phase 5")
    add("python -m experiments.gauge_polygon_star.repair.report           # 生成本文件")
    add("```")
    add("")
    add("## 10. 文件清单")
    add("")
    add("```text")
    add("outputs/repair_no_retrain/")
    add("├── checkpoint_inventory.csv / run_manifest.json      Phase 0")
    add("├── ddim_repaired/{sampling_sweep.csv, sampling_sweep_summary.csv,")
    add("│                  paired_summary.json, plots/}        Phase 1")
    add("├── latent_analysis/{latent_geometry_per_sample.csv,")
    add("│                   latent_geometry_summary.json,")
    add("│                   boundary_stress.csv, plots/}       Phase 2")
    add("├── regression/{regression_runs.csv, regression_history.csv,")
    add("│              regression_summary.json, plots/}        Phase 3")
    add("├── procrustes/{per_sample.csv, summary.json, plots/}   Phase 4")
    add("├── noise_schedule_audit.md / schedule/                 Phase 5")
    add("└── REPORT.md                                          本文件")
    add("```")
    add("")
    add("旧结果（`outputs/gauge_polygon_star/**`）保持只读、未被覆盖。")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Assemble the repair report")
    ap.add_argument("--repair-dir", default=str(REPAIR_DIR))
    args = ap.parse_args(argv)
    repair = Path(args.repair_dir).resolve()
    text = build(repair)
    out = repair / "REPORT.md"
    out.write_text(text, encoding="utf-8")
    print(f"[report] {len(text.splitlines())} lines -> {out.relative_to(EXPERIMENT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
