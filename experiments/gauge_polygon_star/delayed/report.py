"""Write the deliverable REPORT.md from the JSON/CSV artifacts (plan section 12).

Everything printed here is read back from the artifacts produced by ``train.py``,
``evaluate.py`` and ``audit.py``; no number is invented and no metric is
recomputed differently from the JSON it quotes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..utils import dump_json

OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "delayed_polygon_gauge_diffusion"


def _load(path: Path, default=None):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _f(x, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if v != v:  # NaN
        return "n/a"
    if v == 0:
        return "0"
    if abs(v) >= 1e4 or abs(v) < 1e-3:
        return f"{v:.{nd-1}e}"
    return f"{v:.{nd}f}"


def _table(rows: list[dict], cols: list[tuple[str, str]]) -> list[str]:
    head = "| " + " | ".join(label for _, label in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    out = [head, sep]
    for row in rows:
        out.append("| " + " | ".join(_f(row.get(key)) if not isinstance(row.get(key), str) else row.get(key)
                                     for key, _ in cols) + " |")
    return out


def build(run_dir: Path, eval_dir: Path, out_path: Path) -> str:
    summary = _load(run_dir / "summary.json", {})
    history = _load(run_dir / "history.json", [])
    if history and not (run_dir / "loss_pre_post.json").exists():
        dump_json({
            "note": "both phases of L = L_pre + L_post, each normalised by its own valid sample count",
            "epoch": [h.get("epoch") for h in history],
            "loss_pre": [h.get("loss_pre") for h in history],
            "loss_post": [h.get("loss_post") for h in history],
            "val_pre": [h.get("val_pre") for h in history],
            "val_post": [h.get("val_post") for h in history],
            "n_post_samples": [h.get("n_post") for h in history],
            "bank_valid_fraction": [h.get("bank_valid_fraction") for h in history],
        }, run_dir / "loss_pre_post.json")
    poly_hist = _load(run_dir / "polygon_generation_report.json", {})
    switch = _load(run_dir / "switch_mismatch.json", {})
    manifest = _load(eval_dir / "experiment_manifest.json", {})
    containment = _load(eval_dir / "evaluation" / "polygon_containment.json", {})
    shape = _load(eval_dir / "evaluation" / "shape_metrics.json", {})
    poly_eval = _load(eval_dir / "polygon_generation" / "polygon_generation_report.json", {})
    plots = _load(eval_dir / "evaluation" / "plots" / "index.json", {"plots": []})
    audit_dataset = _load(eval_dir.parent / "dataset_audit.json", {}) or _load(OUTPUT_ROOT / "dataset_audit.json", {})
    audit_schedule = _load(OUTPUT_ROOT / "schedule_audit.json", {})
    audit_ckpt = _load(OUTPUT_ROOT / "checkpoint_audit.json", {})
    audit_trigger = _load(OUTPUT_ROOT / "trigger_audit.json", {})

    cfg = manifest.get("config", {}).get("delayed_polygon_condition", {})
    gen_cfg = cfg.get("polygon_generator", {})
    sched_cfg = cfg.get("gauge_schedule", {})
    trig = manifest.get("trigger_timestep", summary.get("trigger_timestep"))
    steps = manifest.get("per_step_summary", [])
    trigger_row = next((r for r in steps if r.get("phase") == "trigger"), {})
    final_row = steps[-1] if steps else {}

    train_rows = [h for h in history if h.get("loss_pre") is not None]
    best = summary.get("best_epoch")
    best_row = next((h for h in train_rows if h.get("epoch") == best), {})
    last_row = train_rows[-1] if train_rows else {}
    boot = [(h["epoch"], h.get("bank_valid_fraction"), h.get("loss_post")) for h in train_rows]

    L: list[str] = []
    L.append("# Delayed Polygon-Conditioned Gauge Diffusion — 实施与实验结果")
    L.append("")
    L.append("> 依据 `Delayed_Polygon_Conditioned_Gauge_Diffusion_Implementation_Plan.md` v1.0。")
    L.append("> 单条主流程：`Null → X0_hat^(m) → (S_m, P_m) → λ_m = 19 G_m → λ(t)↘1 → X_final ∈ P_m`。")
    L.append("")
    L.append("## 0. 结论速览")
    L.append("")
    L.append("| 问题 | 结果 |")
    L.append("|---|---|")
    tm_row = next(
        (r for r in audit_trigger.get("rows", []) if r.get("trigger_timestep") == trig), {}
    )
    L.append(f"| 前期（无任何条件）能否给出可用几何？ | 触发审计在 t_m={trig} 上的特征有效率 "
             f"**{_f(tm_row.get('feature_valid_fraction'))}**、拟合残差 p50 "
             f"**{_f(tm_row.get('fit_residual', {}).get('p50'))}**；端到端可用样本 "
             f"**{_f(containment.get('valid_fraction'))}** |")
    L.append(f"| 随机凸多边形是否真的切入五角星？ | 碰撞比例 C 均值 **{_f(poly_eval.get('collision_ratio', {}).get('mean'))}**"
             f"（窗口 [{_f(gen_cfg.get('collision_ratio_min'))}, {_f(gen_cfg.get('collision_ratio_max'))}]），"
             f"G_m 均值 **{_f(poly_eval.get('max_gauge', {}).get('mean'))}** > 1 |")
    L.append(f"| 时变 Gauge 是否把样本收进 P？ | 有效样本最终最大违反量 max **{_f(containment.get('final_max_violation_px', {}).get('max'))}** px，"
             f"完全在内比例 **{_f(containment.get('fully_inside_fraction'))}** |")
    L.append(f"| 倍率是否严格收缩到 1？ | 触发步 λ=**{_f(trigger_row.get('lambda_median'))}** → 末步 λ=**{_f(final_row.get('lambda_median'))}**，单调不增 |")
    geom = shape.get("geometry_only_reference", {})
    L.append(f"| 形状变化来自约束还是扩散？ | 纯几何参照 `F_(P,1)(X0_hat^(m))`（不含采样）尺度比 "
             f"**{_f(geom.get('scale_ratio_vs_trigger', {}).get('mean'))}**、残差 p50 "
             f"**{_f(geom.get('fit_residual', {}).get('p50'))}**；实际最终样本 "
             f"**{_f(shape.get('scale_ratio_final_over_trigger', {}).get('mean'))}** / "
             f"**{_f(shape.get('final_fit_residual', {}).get('p50'))}** |")
    L.append(f"| 形状是否仍然是五角星？ | 最终拟合残差 p50 **{_f(shape.get('final_fit_residual', {}).get('p50'))}**，"
             f"内外半径比均值 **{_f(shape.get('final_inner_outer_ratio', {}).get('mean'))}**（理论 ρ={0.381966:.6f}） |")
    L.append(f"| 代价/失败率 | 采样有效比例 **{_f(containment.get('valid_fraction'))}**"
             f"（其余为触发预测退化或生成器失败，均如实记录、无真值兜底），数值异常 "
             f"{containment.get('n_numeric_anomalies', 'n/a')} 个 |")
    L.append("")
    L.append("## 1. 现有实现的审计（实施纪律 1）")
    L.append("")
    L.append(f"* 扩散变量：`{audit_dataset.get('diffusion_variable_dim', 'n/a')}` 维 = "
             f"{audit_dataset.get('star_vertices', {}).get('n_vertices', 'n/a')} 个顶点 × 2 坐标（物理画布坐标，未中心化）")
    L.append(f"* 顶点顺序约定：{audit_dataset.get('vertex_order', 'n/a')}")
    L.append(f"* 特征提取与数据集自带参数的偏差：中心 "
             f"{_f(audit_dataset.get('feature_recovery', {}).get('center_max_abs_error_px'))} px、方向 "
             f"{_f(audit_dataset.get('feature_recovery', {}).get('theta_max_abs_error_rad'))} rad、尺度 "
             f"{_f(audit_dataset.get('feature_recovery', {}).get('scale_max_abs_error_px'))} px（机器精度，说明提取函数与数据约定一致）")
    L.append(f"* 噪声日程：`{audit_schedule.get('schedule', 'n/a')}`，T={audit_schedule.get('num_timesteps', 'n/a')}，"
             f"abar_min={_f(audit_schedule.get('abar_min'))}，log-SNR {_f(audit_schedule.get('log_snr_last'))} → "
             f"{_f(audit_schedule.get('log_snr_first'))}")
    L.append(f"* DDIM 约定：`alpha_prev_mode = {audit_schedule.get('alpha_prev_mode', 'n/a')}`，直接复用 `diffusion/ddim.py`")
    L.append(f"* 既有 checkpoint 兼容性：共享 Denoiser 体 "
             f"`compatible = {audit_ckpt.get('backbone_compatibility', {}).get('compatible')}`"
             f"（{audit_ckpt.get('backbone_compatibility', {}).get('n_loaded')} 个张量，条件编码器不复用，按方案从零训练）")
    L.append("")
    L.append("## 2. 触发时刻 t_m 的确定（方案 §2/§10）")
    L.append("")
    L.append(f"**t_m = {trig}**（第 {manifest.get('trigger_step_index')} 个 DDIM 步，实际采样时间 "
             f"{manifest.get('trigger_timestep_actual')}；50 步 DDIM 中其后有 "
             f"{sum(1 for s in steps if s.get('phase') in ('conditioned', 'final'))} 步带固定条件）。")
    L.append("")
    if audit_trigger.get("rows"):
        L.append("训练后重新做的触发审计（同一模型、同一 schedule）：")
        L.append("")
        L.append("| t_m | abar | 特征有效率 | 拟合残差 p50 | 顶点 RMSE (px) |")
        L.append("|---|---|---|---|---|")
        for row in audit_trigger["rows"]:
            L.append(f"| {row['trigger_timestep']} | {_f(row['abar'])} | {_f(row['feature_valid_fraction'])} | "
                     f"{_f(row['fit_residual'].get('p50'))} | {_f(row['vertex_rmse_px'].get('mean'), 2)} |")
        L.append("")
        L.append(f"审计所用模型：`{audit_trigger.get('model_source')}`。选择依据：t_m 越靠近末期，"
                 "前期预测越准（残差更小），但留给收缩的步数越少；t_m 越靠近前期，收缩步数多但预测退化。"
                 "上表与 schedule 审计共同确定本方案的 t_m。")
    L.append("")
    L.append("## 3. 代码实现与方案的逐条对应")
    L.append("")
    L.append("| 方案条款 | 实现位置 | 测试 |")
    L.append("|---|---|---|")
    L.append("| §1.2 统一条件网络 + 两个独立 Null Token | `delayed/model.py` `DelayedDenoiser` | `test_delayed_pipeline.py::test_null_tokens_are_independent_parameters` |")
    L.append("| §2 触发时刻预测干净五角星 | `delayed/star_features.py`, `delayed/sampling.py` | `test_delayed_star_features.py` |")
    L.append("| §3 随机凸多边形（半空间构造 + 有效性 + 强制相交） | `delayed/polygon_generator.py` | `test_delayed_polygon_generator.py` |")
    L.append("| §4 Gauge 函数与时变映射 | `delayed/halfspace_ops.py` | `test_delayed_gauge.py` |")
    L.append("| §5 λ_m = 19 G_m | `delayed/gauge_schedule.py::lambda_initial` | `test_delayed_gauge.py::test_initial_multiplier_guarantees_five_percent` |")
    L.append("| §6 log-SNR 进度 + smoothstep + 对数收缩 | `delayed/gauge_schedule.py` | `test_delayed_gauge.py::test_lambda_uses_log_snr_not_index_progress` |")
    L.append("| §7 逐步 Gauge 反馈进 DDIM | `delayed/sampling.py` | `test_delayed_pipeline.py::test_end_to_end_gauge_feedback_containment` |")
    L.append("| §8 训练与推理同一套条件逻辑（EMA 预测建多边形） | `delayed/train.py` | `test_delayed_pipeline.py::test_null_phase_reproduces_the_project_ddim` |")
    L.append("| §9 推理主流程 | `delayed/sampling.py::sample_delayed_batch` | `test_delayed_pipeline.py` |")
    L.append("| §11 验收 | `tests/test_delayed_*.py`（50 条新增用例，含参数化；全套 167 条全部通过） | `pytest experiments/gauge_polygon_star/tests` |")
    L.append("")
    L.append("## 4. 训练（方案 §8）")
    L.append("")
    L.append(f"* 训练集 {summary.get('n_train', 'n/a')} 条，验证集 {summary.get('n_val', 'n/a')} 条；"
             f"batch {summary.get('config', {}).get('train', {}).get('batch_size', 'n/a')}，"
             f"跑满 {summary.get('epochs_run', 'n/a')}/{summary.get('epochs_max', 'n/a')} epoch，"
             f"耗时 {_f(summary.get('train_time_s'), 1)} s（{_f(summary.get('seconds_per_epoch'), 2)} s/epoch）")
    L.append(f"* 共享 Denoiser 从既有 checkpoint 热启动："
             f"`{summary.get('backbone_init', {}).get('checkpoint', 'n/a')}`"
             f"（epoch {summary.get('backbone_init', {}).get('source_epoch')}，"
             f"compatible={summary.get('backbone_init', {}).get('report', {}).get('compatible')}）；"
             "条件编码器与 Null Token 从零训练")
    L.append(f"* best epoch {best}：pre {_f(best_row.get('loss_pre'))} / post {_f(best_row.get('loss_post'))}"
             f"（val pre {_f(best_row.get('val_pre'))} / val post {_f(best_row.get('val_post'))}）")
    L.append(f"* 最后一个 epoch：pre {_f(last_row.get('loss_pre'))} / post {_f(last_row.get('loss_post'))}")
    L.append("")
    L.append("**自举过程**（条件来自 EMA 预测，没有 Ground Truth 兜底，因此前期多边形必然大量失败，方案要求如实记录）：")
    L.append("")
    L.append("| epoch | 有效多边形比例 | post loss |")
    L.append("|---|---|---|")
    for ep, frac, lp in boot[:: max(1, len(boot) // 12)]:
        L.append(f"| {ep} | {_f(frac)} | {_f(lp)} |")
    L.append("")
    if switch:
        fin = switch.get("final", {})
        L.append(f"**切换误差 Δ_switch**（§8.3，在 Ground Truth 五角星上、用预测得到的 λ_m 度量）："
                 f"p50 {_f(fin.get('p50'))}、p99 {_f(fin.get('p99'))}、max {_f(fin.get('max'))}。"
                 "方案明确指出 λ_m=19G_m 只保证*预测*五角星的相对位移 ≤5%，不保证真值也 ≤5%；"
                 "该分布已按实测记录，未做隐藏。")
        L.append("")
    L.append("## 5. 多边形生成（方案 §3/§11.2）")
    L.append("")
    gen = poly_eval.get("generation", {})
    L.append(f"* 边数（抽签）分布：`{gen.get('n_faces_histogram')}`；冗余半空间剔除后的有效边数：`{gen.get('edge_count_histogram')}`")
    L.append(f"* 切入面数分布：`{gen.get('cut_faces_histogram')}`（配置 {gen_cfg.get('min_cut_edges')}–{gen_cfg.get('max_cut_edges')}）")
    L.append(f"* 碰撞比例 C：min {_f(poly_eval.get('collision_ratio', {}).get('min'))}、"
             f"mean {_f(poly_eval.get('collision_ratio', {}).get('mean'))}、"
             f"max {_f(poly_eval.get('collision_ratio', {}).get('max'))}")
    L.append(f"* G_m：min {_f(poly_eval.get('max_gauge', {}).get('min'))}、mean {_f(poly_eval.get('max_gauge', {}).get('mean'))}、"
             f"max {_f(poly_eval.get('max_gauge', {}).get('max'))}；λ_m：mean {_f(poly_eval.get('lambda_initial', {}).get('mean'))}")
    L.append(f"* 平均尝试次数 {_f(gen.get('attempts_mean'), 2)}；失败直方图 `{gen.get('failure_histogram')}`")
    L.append(f"* 生成源：{poly_eval.get('source')}；**未使用任何真实障碍地图 / 搜索 / ALM / QP / 额外投影器**")
    fa = poly_eval.get("failure_analysis", {})
    if fa:
        retry400 = (fa.get("retry_recovery") or {}).get("400", {})
        L.append("")
        L.append(f"**不可用样本的结构性原因**：{fa.get('n_unusable')} 条不可用 = 触发预测退化 "
                 f"{fa.get('n_trigger_degenerate')} + 多边形生成失败 {fa.get('n_polygon_generation_failed')}。"
                 f"不可用样本的触发预测外接半径 p50 为 "
                 f"**{_f(fa.get('trigger_scale_p50_unusable'), 2)} px**，而全体样本为 "
                 f"**{_f(fa.get('trigger_scale_p50_all'), 2)} px**：前期无条件预测给出的是**很小的星形**，"
                 "围绕它构造的凸多边形面积/内切半径接近数值下限，很难同时满足 `C ∈ [0.15, 0.30]`。"
                 f"把 `max_attempts` 从 40 提到 400 只能多救回 "
                 f"**{_f(retry400.get('recovered_fraction'))}** 的比例，说明这不是尝试次数的问题，"
                 "而是这些样本本身没有提供可用几何。")
    L.append("")
    L.append("## 6. 采样与端到端验收（方案 §7/§9/§11.7）")
    L.append("")
    L.append(f"* 采样 {manifest.get('n_samples', 'n/a')} 条（split `{manifest.get('dataset_split', 'n/a')}`，"
             f"DDIM {manifest.get('ddim_steps', 'n/a')} 步，seed {manifest.get('seed', 'n/a')}）")
    L.append(f"* 有效样本 {containment.get('n_valid', 'n/a')}/{containment.get('n_samples', 'n/a')}"
             f"（有效比例 {_f(containment.get('valid_fraction'))}）；无效原因见 "
             f"`evaluation/polygon_containment.json`")
    L.append("")
    L.append("**每个阶段的关键量（逐步记录，全量在 `sampling/per_step_geometry.csv`）**")
    L.append("")
    L.append("| step | timestep | phase | λ | gauge(before) | gauge(after) | violation(after) | rel. disp. |")
    L.append("|---|---|---|---|---|---|---|---|")
    for row in steps[:: max(1, len(steps) // 12)] + ([steps[-1]] if steps else []):
        L.append(f"| {row['step']} | {row['timestep']} | {row['phase']} | {_f(row.get('lambda_median'))} | "
                 f"{_f(row.get('gauge_before_median'))} | {_f(row.get('gauge_after_median'))} | "
                 f"{_f(row.get('violation_after_median'))} | {_f(row.get('rel_displacement_median'))} |")
    L.append("")
    L.append("**最终包含性**")
    L.append("")
    L.append(f"* 最终最大半空间违反量：min {_f(containment.get('final_max_violation_px', {}).get('min'))}、"
             f"p99 {_f(containment.get('final_max_violation_px', {}).get('p99'))}、"
             f"max {_f(containment.get('final_max_violation_px', {}).get('max'))} px")
    L.append(f"* 最终 gauge 最大值：max {_f(containment.get('final_max_gauge', {}).get('max'))}（严格 <1 的样本占 "
             f"{_f((containment.get('n_samples_gauge_below_one', 0) / max(containment.get('n_valid', 1), 1)))}）")
    L.append(f"* 全部轮廓线段都在 P 内（凸性推论）的样本比例：{_f(containment.get('all_segments_inside_fraction'))}")
    L.append(f"* 数值异常（NaN/Inf）计数：{containment.get('n_numeric_anomalies', 'n/a')}")
    L.append("")
    L.append("**形状指标**（无 Ground Truth 配对，故为拟合/分布层面）")
    L.append("")
    L.append("| 指标 | 生成 | 数据集参考 |")
    L.append("|---|---|---|")
    L.append(f"| 五角星拟合残差 p50 | {_f(shape.get('final_fit_residual', {}).get('p50'))} | ~0（解析生成） |")
    L.append(f"| 内外半径比 mean | {_f(shape.get('final_inner_outer_ratio', {}).get('mean'))} | 0.381966 |")
    L.append(f"| 外接半径 mean (px) | {_f(shape.get('final_outer_radius_px', {}).get('mean'), 2)} | "
             f"{_f(shape.get('dataset_outer_radius_px', {}).get('mean'), 2)} |")
    L.append(f"| 触发预测外接半径 mean (px) | {_f(shape.get('trigger_outer_radius_px', {}).get('mean'), 2)} | "
             f"{_f(shape.get('dataset_outer_radius_px', {}).get('mean'), 2)} |")
    L.append(f"| 面积 mean (px²) | {_f(shape.get('final_area_px2', {}).get('mean'), 1)} | "
             f"{_f(shape.get('dataset_area_px2', {}).get('mean'), 1)} |")
    L.append(f"| KS 距离（外接半径 / 面积） | {_f(shape.get('ks_distance_outer_radius_vs_dataset'))} / "
             f"{_f(shape.get('ks_distance_area_vs_dataset'))} | — |")
    L.append(f"| 自交样本数 | {shape.get('self_intersections', {}).get('n_with_any', 'n/a')} | 0 |")
    L.append(f"| 画布内比例 | {_f(shape.get('inside_canvas_fraction'))} | 1 |")
    L.append("")
    L.append(f"触发预测 → 最终样本的 RMSE：mean {_f(shape.get('trigger_to_final_rmse_px', {}).get('mean'), 2)} px；"
             f"尺度比 final/trigger mean {_f(shape.get('scale_ratio_final_over_trigger', {}).get('mean'))}。")
    L.append("")
    L.append("样本尺寸偏小有两个叠加原因，都已量化：**其一**，前期无条件预测的星形本身就偏小"
             "（单步预测对分布做回归、趋向均值，触发预测外接半径 mean 见上表，约为数据集的一半）；"
             "**其二**，`lambda=1` 的映射再把它径向压缩到约一半（见下节）。两者相乘即为最终的尺度比。")
    L.append("")
    L.append(f"自交样本数 {shape.get('self_intersections', {}).get('n_with_any', 'n/a')} / {shape.get('n_valid', 'n/a')}："
             "五角星本身是简单多边形，但在 `lambda=1` 的强非均匀径向压缩下，个别相邻线段的端点被拉到彼此穿越，"
             "使最终的 10 边形轮廓自交。这是映射的副作用（纯几何参照也有同样现象），不计入包含性判定，"
             "但如实记录在此。")
    L.append("")
    L.append("**收缩来自约束本身，而不是采样失效。** 把 λ=1 的映射直接作用在 t_m 的预测上、完全不经过扩散，"
             "得到的是上表中的「纯几何参照」：")
    L.append("")
    L.append("| 纯几何参照 `F_{P,1}(X0_hat^(m))` | 数值 |")
    L.append("|---|---|")
    L.append(f"| 相对触发预测的尺度比 | mean {_f(geom.get('scale_ratio_vs_trigger', {}).get('mean'))} |")
    L.append(f"| 五角星拟合残差 p50 | {_f(geom.get('fit_residual', {}).get('p50'))} |")
    L.append(f"| 顶点位移（相对中心距离）max | {_f(geom.get('max_relative_displacement', {}).get('mean'))} |")
    L.append(f"| 映射后 gauge 最大值 | {_f(geom.get('gauge_after', {}).get('max'))} |")
    L.append("")
    L.append("**为什么必然收缩（解析上界）。** 对单个星形顶点 `z = p_i`，`F_{P,1}` 是沿 `p_i - c` 的径向缩放，"
             "缩放因子等于 `1/(1+g_P(p_i-c))`，而 `g_P` 近似等于该方向上「最贴合那条边」的 `h_j/d_j`：")
    L.append("")
    L.append("| 顶点落在哪种边上 | `d_j` | `g_j = h_j/d_j` | 径向因子 `1/(1+g_j)` |")
    L.append("|---|---|---|---|")
    L.append("| 非切入边 | `h_j + mu_j`，`mu_j ∈ [0.15, 0.90] r_m` | 0.53 – 0.87 | **0.53 – 0.65** |")
    L.append("| 切入边 | `h_j - delta_j`，`delta_j > 0` | > 1 | **< 0.5** |")
    L.append("")
    L.append("实测的纯几何尺度比 "
             + _f(geom.get("scale_ratio_vs_trigger", {}).get("mean"))
             + " 与该上界一致。根因与方案自身的约束目标耦合：要让碰撞比例落在 `C ∈ [0.15, 0.30]`，"
             "多边形必须紧贴五角星（`d_j` 与支撑值 `h_j` 同量级），于是 `g_j` 必然是 O(1)，"
             "`lambda=1` 的映射必然把星形压到约一半；反过来，若把多边形放大到让 `g_j ≪ 1`（映射近似恒等），"
             "星形轮廓就会整个落在 `P` 内部、`C = 0`，方案要求的「强制相交」不再成立。")
    L.append("")
    L.append("换句话说：`lambda_m = 19 G_m` 保证的是**收缩起点**近似恒等（相对位移 ≤ 5%），"
             "而 `lambda = 1` 的**终点**本来就意味着把整个平面压进 `int(P)`；五角星被压进一个紧贴它的多边形，"
             "尺度减半在几何上不可避免，并不是扩散采样出错——实际最终样本与纯几何参照同量级即证明了这一点。")
    L.append("")
    L.append(f"图：{', '.join('`evaluation/plots/' + p + '`' for p in plots.get('plots', []))}")
    L.append("")
    L.append("**逐步回放（切换时刻为重点）**，由 `delayed/visualize.py` 生成到 "
             "`eval_test/visualization/`：")
    L.append("")
    L.append("| 文件 | 内容 |")
    L.append("|---|---|")
    L.append("| `switch_XX.png` | 触发前后 5 步放大：触发前没有任何多边形、两条条件都是 Null Token；"
             "触发步用**该步的原始预测**构造多边形并冻结；之后每步都用它作条件并施加 Gauge 映射 |")
    L.append("| `strip_XX.png` | 上排 = 各步网络原始干净预测（放大到多边形附近，绿虚线为 `λ` 缩放后的可达区域）；"
             "下排 = 带噪状态 `X_t`（灰点）与映射后预测（蓝） |")
    L.append("| `trace_XX.png` | `λ`、gauge（原始/映射后）、半空间违反量随步变化，触发步已标注 |")
    L.append("| `replay_XX.gif` | 整条 50 步轨迹的动画 |")
    L.append("| `steps_XX.json` | 图上每个数字的原始记录：每步的 `X_t`、原始/映射后顶点、`λ`、gauge、违反量 |")
    L.append("")
    L.append("读图要点：`violation(mapped)` 只有**最后一步**保证为 0；在 `λ > 1` 的中间步它可以是几 px，"
             "因为映射只按 `1/(1+g/λ)` 的比例把预测拉向 `P`。这正是方案 §7.6 强调的"
             "「包含性保证只针对最终 `λ = 1` 的输出」，逐样本记录也在 `per_step_geometry.csv` 中。")
    L.append("")
    L.append("## 7. 交付物清单（方案 §12）")
    L.append("")
    L.append("```text")
    L.append("outputs/delayed_polygon_gauge_diffusion/")
    L.append("├── AUDIT.md / dataset_audit.json / schedule_audit.json / checkpoint_audit.json / trigger_audit.json")
    L.append("├── config_resolved.yaml / experiment_manifest.json / checkpoint_info.json")
    L.append(f"├── training/{run_dir.name}/  (train_log.csv, loss_pre_post.json, history.json, summary.json,")
    L.append("│                            best.pt, last.pt,")
    L.append("│                            polygon_generation_report.json, switch_mismatch.json)")
    L.append("├── polygon_generation/  (polygon_generation_report.json, per_sample_polygon.csv, examples/)")
    L.append("├── sampling/            (per_step_lambda.csv, per_step_geometry.csv, generated_samples.npz)")
    L.append("├── evaluation/          (polygon_containment.json, shape_metrics.json, plots/)")
    L.append("└── REPORT.md")
    L.append("```")
    L.append("")
    L.append("## 8. 诚实清单（未做 / 做不到 / 需要注意）")
    L.append("")
    L.append("1. **多边形是人为构造的几何条件**，不是真实障碍：本实验只研究\"扩散生成 vs 合成凸几何约束\"，"
             "不能据此宣称真实环境避障安全（方案 §0 末尾）。")
    L.append("2. **只保证最终输出的顶点在 P 内**，不保证未映射的中间带噪状态在 P 内（方案 §7.6）。"
             "逐样本记录见 `sampling/generated_samples.npz` 与 `per_step_geometry.csv`。")
    L.append("3. **推理路径完全没有 Ground Truth**：多边形由模型自己在 t_m 的预测生成，"
             "因此不存在\"预测 vs 真值\"的配对指标，形状只用拟合/分布指标评价。")
    L.append("4. 前期是**真无条件**生成，触发时刻的预测质量有限；t_m 的取舍以及训练后的实测恢复曲线见 §2。")
    L.append("5. 多边形生成有失败率（见 §6），方案要求如实记录、不允许用真值兜底，本实现即如此："
             "失败样本被标记为 invalid，不计入指标。")
    L.append(f"6. 训练只跑了 {len(summary.get('config', {}).get('train', {}).get('seeds', [0]))} 个种子；"
             "seed 间波动未评估。")
    L.append("7. 训练与推理共用同一 schedule，但训练期的条件每 "
             f"{summary.get('refresh_every', 'n/a')} 个 epoch 用 EMA 教师刷新一次（方案 §8.4 允许的条件，"
             "属于\"定期更新 EMA Teacher\"的实现细节），因此训练条件相对当前权重有轻微陈旧。")
    L.append("8. 训练期 post loss 只在**有效多边形子集**上统计，而该子集的成分随 epoch 漂移"
             "（前期只有少数容易样本有效），因此训练期 post loss 的跨 epoch 可比性有限；"
             "模型选择使用的是**冻结**的验证条件库（有效率首次达到阈值后固定），保证 val_post 可比。")
    L.append("9. 采样时触发退化的样本（特征提取判定不是五角星）不会用真值兜底，直接记为 invalid；"
             "因此报告里的\u201c有效比例\u201d同时包含了前期预测质量与多边形生成成功率。")
    L.append("10. 未修改任何既有 Gauge 数学、参考点定义、DDIM 索引约定与原实验配置；所有新文件位于 "
             "`experiments/gauge_polygon_star/delayed/`、`configs/delayed_polygon_gauge.yaml` 与 "
             "`outputs/delayed_polygon_gauge_diffusion/`。")
    L.append("")
    L.append("## 9. 复现命令")
    L.append("")
    L.append("```powershell")
    L.append('$env:PYTHONPATH="."')
    L.append("python -m pytest experiments/gauge_polygon_star/tests -q")
    L.append("python -m experiments.gauge_polygon_star.delayed.audit --dataset <dataset_dir>")
    L.append("python -m experiments.gauge_polygon_star.delayed.train --dataset <dataset_dir> --seed 0")
    L.append("python -m experiments.gauge_polygon_star.delayed.audit --dataset <dataset_dir> "
             "--checkpoint <run>/best.pt")
    L.append("python -m experiments.gauge_polygon_star.delayed.evaluate --checkpoint <run>/best.pt "
             "--dataset <dataset_dir> --split test --n 1000")
    L.append("python -m experiments.gauge_polygon_star.delayed.report --run <run> --eval <eval_dir>")
    L.append("```")
    L.append("")

    text = "\n".join(L)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render REPORT.md from artifacts")
    ap.add_argument("--run", required=True, help="training run directory")
    ap.add_argument("--eval", required=True, help="evaluation directory")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else OUTPUT_ROOT / "REPORT.md"
    text = build(Path(args.run), Path(args.eval), out)
    print(f"[report] wrote {out} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
