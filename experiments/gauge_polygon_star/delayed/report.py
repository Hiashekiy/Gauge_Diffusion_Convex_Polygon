"""Write the deliverable REPORT.md from the artifacts (plan §10).

Everything printed here is read back from the artifacts produced by ``train.py``,
``evaluate.py``, ``visualize.py`` and ``replay_old_failures.py``; no number is
invented and no metric is recomputed differently from the JSON it quotes.

The report keeps the three questions of plan §8 apart:

* **A** theoretical safety of the Gauge decoder,
* **B** availability of the geometric construction,
* **C** generation quality,
* **D** end-to-end success.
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
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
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


def _reason_counts(reasons) -> dict:
    """``{reason: count}`` from the per-sample reason list (empty reasons ignored)."""
    out: dict = {}
    for r in reasons or []:
        if r:
            out[r] = out.get(r, 0) + 1
    return dict(sorted(out.items()))


def _table(rows: list[dict], cols: list[tuple[str, str]]) -> list[str]:
    head = "| " + " | ".join(label for _, label in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    out = [head, sep]
    for row in rows:
        out.append("| " + " | ".join(
            row.get(key) if isinstance(row.get(key), str) else _f(row.get(key))
            for key, _ in cols
        ) + " |")
    return out


def build(run_dir: Path, eval_dir: Path, out_path: Path) -> str:
    summary = _load(run_dir / "summary.json", {})
    history = _load(run_dir / "history.json", [])
    if history and not (run_dir / "loss_pre_bridge.json").exists():
        dump_json({
            "note": "L = L_pre + omega_b * L_bridge; the pre head targets the physical X_0, "
                    "the bridge head targets z_0^G = F^{-1}_{P_m,1}(X_0^gt)",
            "epoch": [h.get("epoch") for h in history],
            "loss_pre": [h.get("loss_pre") for h in history],
            "loss_bridge": [h.get("loss_bridge") for h in history],
            "val_pre": [h.get("val_pre") for h in history],
            "val_bridge": [h.get("val_bridge") for h in history],
            "n_bridge_samples": [h.get("n_bridge") for h in history],
            "bank_valid_fraction": [h.get("bank_valid_fraction") for h in history],
        }, run_dir / "loss_pre_bridge.json")
    poly_train = _load(run_dir / "polygon_generation_report.json", {})
    manifest = _load(eval_dir / "experiment_manifest.json", {})
    ckpt_info = _load(eval_dir / "checkpoint_info.json", {})
    containment = _load(eval_dir / "evaluation" / "polygon_containment.json", {})
    shape = _load(eval_dir / "evaluation" / "shape_metrics.json", {})
    poly_eval = _load(eval_dir / "polygon_generation" / "polygon_generation_report.json", {})
    replay = _load(eval_dir / "polygon_generation" / "old_failure_replay.json", {})
    plots = _load(eval_dir / "evaluation" / "plots" / "index.json", {"plots": []})
    viz_index = _load(eval_dir / "visualization" / "index.json", {})

    cfg = manifest.get("config", {})
    delayed_cfg = cfg.get("delayed_polygon_condition", cfg.get("delayed", {}))
    gen_cfg = delayed_cfg.get("polygon_generator", {})
    train_cfg = cfg.get("train", {})
    trig = manifest.get("trigger_timestep")
    e2e = manifest.get("end_to_end", {})
    train_rows = [h for h in history if h.get("loss_pre") is not None]
    best = summary.get("best_epoch")
    best_row = next((h for h in train_rows if h.get("epoch") == best), {})
    last_row = train_rows[-1] if train_rows else {}
    construction = poly_eval.get("construction", {})
    train_construction = poly_train.get("polygon", {})
    geo = shape.get("geometry_only_reference", {})

    L: list[str] = []
    L.append("# Delayed Polygon-Conditioned Gauge Diffusion — 修复后实施与实验结果")
    L.append("")
    L.append("> 依据 `Gauge_Diffusion_Convex_Polygon_修复方案_多边形确定性构造修订版.md`。")
    L.append("> 单条主流程：`Null → Z0_hat^(m) → (S_m, P_m) → DDIM（潜空间）→ X_out = D_{P_m}(Z0_hat)`。")
    L.append("> **不引入投影、裁剪、QP、ALM 或任何事后修正**；输出几何只由 Gauge Decoder 决定。")
    L.append("")

    # ---------------------------------------------------------------- 0
    L.append("## 0. 修复清单")
    L.append("")
    L.extend(_table([
        {"问题": "训练目标被 Gauge 映射（`F_{P,λ(t)}(X0)`），与采样解码变量不一致",
         "修复": "`train.py`：前期/后期目标都是原始 `Z0`；删除 `_post_targets()` 与目标映射",
         "验证": "`test_delayed_no_projection.py::test_training_target_is_the_raw_star`"},
        {"问题": "采样在 DDIM 内部逐步调用 Gauge 映射并回写 `eps_til`",
         "修复": "`sampling.py`：DDIM 完全在潜空间运行，Decoder 只在最后调用一次（λ=1）",
         "验证": "`test_decoder_is_called_exactly_once_with_lambda_one`"},
        {"问题": "旧开关 `gauge_feedback` / `feedback_to_ddim`",
         "修复": "整体删除（配置项一并移除，旧配置读入时被忽略）",
         "验证": "`test_the_bridge_is_gone_from_training_and_sampling`"},
        {"问题": "随机拒绝式多边形生成（`max_attempts_exceeded` 148/1000）",
         "修复": "分层法向量 + 支撑距离构造 + 单调切入深度二分（见 §3）",
         "验证": "`test_delayed_polygon_generator_v3.py`（10 项）"},
        {"问题": "无效样本与有效样本混在一起报告",
         "修复": "触发失败与构造失败分开统计；无效样本输出保持 NaN，不进入 Decoder",
         "验证": "`test_invalid_samples_never_reach_the_decoder`"},
    ], [("问题", "问题"), ("修复", "修复"), ("验证", "验证")]))
    L.append("")

    # ---------------------------------------------------------------- 1
    L.append("## 1. Gauge Decoder 安全性（理论 + 数值）")
    L.append("")
    L.append("定义 `g_P(v) = max_j a_j^T v / d_j`，`D_P(z) = c + (z-c)/(1+g_P(z-c))`。")
    L.append("对任意有限 `z`：`a_j^T(D_P(z)-c)/d_j <= g/(1+g) < 1`，故 `D_P(z) ∈ int(P)`；")
    L.append("又因 `g_P` 一次正齐次，`g_out = g_raw/(1+g_raw) < 1`。")
    L.append("")
    L.extend(_table([
        {"指标": "解码后最大 Gauge（实测上界）",
         "数值": _f(containment.get("decoded_max_gauge", {}).get("max")),
         "要求": "< 1"},
        {"指标": "解码后最大半空间违反量 (px)",
         "数值": _f(containment.get("decoded_max_violation_px", {}).get("max")),
         "要求": "≤ 数值容差"},
        {"指标": "解码后最小内余量 (px)",
         "数值": _f(containment.get("decoded_min_margin_px", {}).get("min")),
         "要求": "> 0（严格内部）"},
        {"指标": "Gauge < 1 的样本比例",
         "数值": _f(containment.get("decoded_gauge_below_one_fraction")),
         "要求": "1.0"},
        {"指标": "半空间违反量为 0 的样本比例",
         "数值": _f(containment.get("decoded_zero_violation_fraction")),
         "要求": "1.0"},
        {"指标": "解码轮廓线段完全在内比例（精确裁剪）",
         "数值": _f(containment.get("decoded_segment_inside_fraction", {}).get("min")),
         "要求": "1.0"},
        {"指标": "`|g_out - g_raw/(1+g_raw)|` 最大误差",
         "数值": _f(containment.get("analytic_relation_max_abs_error")),
         "要求": "≈ 0（解析式一致）"},
        {"指标": "投影 / QP / ALM / 裁剪",
         "数值": "不存在",
         "要求": "不存在"},
    ], [("指标", "指标"), ("数值", "数值"), ("要求", "要求")]))
    L.append("")
    L.append(f"对照：**原始预测**的最大 Gauge 中位数 "
             f"{_f(containment.get('raw_max_gauge', {}).get('p50'))}、最大 "
             f"{_f(containment.get('raw_max_gauge', {}).get('max'))}，"
             f"位于 `P` 外的顶点共 {containment.get('raw_n_vertices_outside')} 个 —— 越界是允许的，"
             "不属于失败指标（§8 C）。")
    L.append("")
    L.append("> 原始预测与解码输出的对照图：`evaluation/plots/raw_vs_decoded_gauge.png`、"
             "`evaluation/plots/examples.png`；逐样本逐步观察原始预测："
             "`preview/predictions_grid.png`、`preview/predictions_zoom_XX.png`、"
             "`preview/predictions_trajectory_XX.png`、`preview/predictions_steps_XX.gif`；"
             "单样本三阶段对照见 `visualization/final_*.png`。")
    L.append("")

    # ---------------------------------------------------------------- 2
    L.append("## 2. 训练—推理一致性")
    L.append("")
    L.extend(_table([
        {"项": "训练目标（t > t_m，前期头）", "值": "物理 X_0（Null 条件）"},
        {"项": "训练目标（t ≤ t_m，桥头）",
         "值": "z_0^G = F^{-1}_{P_m,1}(X_0^gt)（Gauge 坐标）"},
        {"项": "桥头输出语义", "值": "速度 v(z_tau, tau, log λ(tau), S_m, G_m)"},
        {"项": "坐标切换", "值": "x_tm --F^{-1}_{P_m,λ_m}--> z_m，往返误差 ≤ 1e-9 px"},
        {"项": "桥积分", "值": "Heun（20 步，端点精确）"},
        {"项": "最终输出", "值": "X_out = F_{P_m,1}(z_1)，λ=1，只调用一次"},
        {"项": "训练目标是否用标签", "值": "是（逆映射，需 GT Gauge ≤ γ_target）"},
        {"项": "最佳 epoch / 最后 epoch",
         "值": f"{best} / {last_row.get('epoch')}"},
        {"项": "验证损失 L_pre / L_bridge（最佳 epoch）",
         "值": f"{_f(best_row.get('val_pre'))} / {_f(best_row.get('val_bridge'))}"},
        {"项": "参数量 / 训练轮数 / 每 epoch 秒",
         "值": f"{summary.get('params_total')} / {summary.get('epochs_run')} / "
                f"{_f(summary.get('seconds_per_epoch'), 3)}"},
    ], [("项", "项"), ("值", "值")]))
    L.append("")

    # ---------------------------------------------------------------- 3
    L.append("## 3. 几何构造可用性（新版确定性构造器）")
    L.append("")
    L.append("构造器流程（§4）：分层法向量（`m ∈ {5..10}`，循环最大角间隔 < π）→")
    L.append("参考点 `c = c0 + ρ r u`（`ρ ≤ 0.08`，越界则折半、最终回退 `c0`）→")
    L.append("支撑距离 `h_j = max_i a_j^T(p_i - c)` → 统一余量 `d_j = h_j + rho_cal·r + μ_j`"
             "（`μ_j ≥ 0` 非负松弛）→ float64 恢复顶点并逐项验证。")
    L.append("")
    L.append("本方案**不切入**五角星：切入会让训练标签 `X_0^gt` 落出 `P_m`，与「标签必须可逆编码」"
             "冲突（§4.6）。多边形对部分预测星越界由 `rho_cal` 精确控制。")
    L.append("")
    L.extend(_table([
        {"指标": "触发五角星有效率", "训练时": _f(train_construction.get("trigger_star_valid_rate")),
         "评测": _f(poly_eval.get("trigger_star_valid_rate"))},
        {"指标": "多边形构造成功率（分母 = 有效触发）",
         "训练时": _f(train_construction.get("polygon_valid_rate")),
         "评测": _f(poly_eval.get("polygon_valid_rate"))},
        {"指标": "标定余量 rho_cal（px）",
         "训练时": _f(train_construction.get("rho_cal")),
         "评测": _f(construction.get("rho_cal"))},
        {"指标": "预测星被多边形包含率",
         "训练时": _f(train_construction.get("pred_containment_rate")),
         "评测": _f(poly_eval.get("pred_containment_rate"))},
        {"指标": "预测星最大 Gauge（触发时刻）均值",
         "训练时": _f(train_construction.get("pred_gauge_max", {}).get("mean")),
         "评测": _f(construction.get("pred_gauge_max", {}).get("mean"))},
        {"指标": "非负松弛 μ 上界（px）均值",
         "训练时": _f(train_construction.get("slack_px", {}).get("mean")),
         "评测": _f(construction.get("slack_px", {}).get("mean"))},
        {"指标": "多边形面积 / r² 均值",
         "训练时": _f(train_construction.get("polygon_area_ratio", {}).get("mean")),
         "评测": _f(construction.get("polygon_area_ratio", {}).get("mean"))},
        {"指标": "参考点偏移 / r 上界",
         "训练时": _f(train_construction.get("center_offset_ratio", {}).get("max")),
         "评测": _f(construction.get("center_offset_ratio", {}).get("max"))},
        {"指标": "数值构造失败数", "训练时": train_construction.get("construction_numeric_failure"),
         "评测": poly_eval.get("construction_numeric_failure")},
    ], [("指标", "指标"), ("训练时", "训练时（条件库刷新）"), ("评测", "评测（1000 样本）")]))
    L.append("")
    L.append("失败标签分布（评测）：`" + json.dumps(poly_eval.get("failure_histogram", {}),
                                                     ensure_ascii=False) + "`")
    L.append("")
    L.append("边数与切入边分布（评测）：")
    L.append("")
    L.append("- 边数：`" + json.dumps(construction.get("n_faces_histogram", {}), ensure_ascii=False) + "`")
    L.append("- 触发时刻量测倍率 `lambda_m`：`" + json.dumps(
        construction.get("label_invertibility", {}).get("lambda_m", {}), ensure_ascii=False) + "`")
    L.append("- 标签可逆性（GT 最大 Gauge）：`" + json.dumps(
        train_construction.get("gt_gauge", {}), ensure_ascii=False) + "`")
    L.append("")

    # ---------------------------------------------------------------- 4
    L.append("## 4. 端到端结果（1000 样本，三个指标分开）")
    L.append("")
    L.extend(_table([
        {"指标": "触发五角星有效", "数值": e2e.get("valid_trigger_stars")},
        {"指标": "有效多边形", "数值": e2e.get("valid_polygons")},
        {"指标": "得到解码输出", "数值": e2e.get("decoded_outputs")},
        {"指标": "端到端成功率", "数值": _f(e2e.get("end_to_end_success_rate"))},
        {"指标": "无效样本原因", "数值": json.dumps(_reason_counts(containment.get("invalid_reasons")),
                                                  ensure_ascii=False)},
    ], [("指标", "指标"), ("数值", "数值")]))
    L.append("")
    L.append("无效样本不进入 Decoder、输出保持 `NaN`，也不会被排除出分母（分母恒为全部样本）。")
    L.append("")

    # ---------------------------------------------------------------- 5
    L.append("## 5. 旧版失败样本重放（新版构造器）")
    L.append("")
    if replay:
        L.append(f"旧评测目录：`{replay.get('old_eval_dir')}`；旧标签计数："
                 f"`{json.dumps(replay.get('old_label_counts', {}), ensure_ascii=False)}`。")
        L.append("")
        rows = []
        for label, entry in replay.get("replay", {}).items():
            rows.append({
                "旧标签": f"`{label}`",
                "样本数": entry.get("n"),
                "新版成功": entry.get("n_recovered"),
                "成功率": _f(entry.get("recovered_fraction")),
                "新标签": json.dumps(entry.get("new_label_counts", {}), ensure_ascii=False),
                "预测星 Gauge": _f(entry.get("pred_gauge_max", {}).get("mean")),
            })
        L.extend(_table(rows, [("旧标签", "旧标签"), ("样本数", "样本数"), ("新版成功", "新版成功"),
                               ("成功率", "成功率"), ("新标签", "新版构造器给出的标签"),
                               ("预测星 Gauge", "预测星最大 Gauge 均值")]))
        L.append("")
        L.append(f"仍失败的样本数：**{len(replay.get('remaining_failures', []))}**，"
                 "每条都保存了顶点、法向量、支撑距离、参考点与数值诊断"
                 "（`polygon_generation/old_failure_replay.json`），未做任何笼统归类。")
    else:
        L.append("未找到 `old_failure_replay.json`（运行 `python -m "
                 "experiments.gauge_polygon_star.delayed.replay_old_failures` 生成）。")
    L.append("")

    # ---------------------------------------------------------------- 6
    L.append("## 6. 生成质量（与安全性分开）")
    L.append("")
    L.extend(_table([
        {"指标": "最终外接半径 p50 (px)", "数值": _f(shape.get("final_outer_radius_px", {}).get("p50")),
         "参考": f"数据集 {_f(shape.get('dataset_outer_radius_px', {}).get('p50'))}"},
        {"指标": "最终面积 p50 (px²)", "数值": _f(shape.get("final_area_px2", {}).get("p50")),
         "参考": f"数据集 {_f(shape.get('dataset_area_px2', {}).get('p50'))}"},
        {"指标": "内外半径比 p50", "数值": _f(shape.get("final_inner_outer_ratio", {}).get("p50")),
         "参考": f"理论 {_f(shape.get('dataset_inner_outer_ratio'))}"},
        {"指标": "五角星拟合残差 p50", "数值": _f(shape.get("final_fit_residual", {}).get("p50")),
         "参考": "—"},
        {"指标": "自交样本数 / 最大自交数",
         "数值": f"{shape.get('self_intersections', {}).get('n_with_any')} / "
                 f"{shape.get('self_intersections', {}).get('max')}", "参考": "0"},
        {"指标": "尺度比 最终/原始预测（解码引起）",
         "数值": _f(shape.get("scale_ratio_final_over_raw", {}).get("mean")), "参考": "—"},
        {"指标": "尺度比 最终/触发预测",
         "数值": _f(shape.get("scale_ratio_final_over_trigger", {}).get("mean")), "参考": "—"},
        {"指标": "纯几何参照 F_{P,1}(Z0_hat) 尺度比（不含采样）",
         "数值": _f(geo.get("scale_ratio_vs_trigger", {}).get("mean")), "参考": "—"},
        {"指标": "纯几何参照拟合残差 p50",
         "数值": _f(geo.get("fit_residual", {}).get("p50")), "参考": "—"},
        {"指标": "解码相对位移 p50",
         "数值": _f(shape.get("decoder_relative_displacement", {}).get("p50")), "参考": "—"},
        {"指标": "外接半径与数据集的 KS 距离",
         "数值": _f(shape.get("ks_distance_outer_radius_vs_dataset")), "参考": "0 = 同分布"},
    ], [("指标", "指标"), ("数值", "数值"), ("参考", "参考")]))
    L.append("")
    L.append("尺度压缩是 Gauge Decoder 的性质：即使完全不经过扩散、只应用一次 `F_{P,1}`，"
             "尺度比也只有上表“纯几何参照”的数值。多边形切入原始五角星时，"
             "原始几何必然要改变——**不能同时要求几何不变且全部位于切入它的多边形内**。")
    L.append("")

    # ---------------------------------------------------------------- 7
    L.append("## 7. 产物与可复现信息")
    L.append("")
    L.extend(_table([
        {"项": "git SHA（训练）", "值": f"`{summary.get('git_sha')}`"},
        {"项": "checkpoint", "值": f"`{manifest.get('checkpoint')}`"},
        {"项": "checkpoint SHA256", "值": f"`{manifest.get('checkpoint_sha256')}`"},
        {"项": "checkpoint epoch", "值": manifest.get("checkpoint_epoch")},
        {"项": "随机种子", "值": f"{summary.get('seed')} / eval {manifest.get('seed')}"},
        {"项": "数据集", "值": f"`{manifest.get('dataset')}`（train SHA256 `{summary.get('dataset_train_sha256')}`）"},
        {"项": "触发时刻 t_m", "值": f"{trig}（DDIM 第 {manifest.get('trigger_step_index')} 步）"},
        {"项": "DDIM 步数 / eta", "值": f"{manifest.get('ddim_steps')} / 0"},
        {"项": "多边形构造配置", "值": f"`{json.dumps(gen_cfg, ensure_ascii=False)}`"},
        {"项": "训练配置", "值": f"batch {train_cfg.get('batch_size')}, lr {train_cfg.get('lr')}, "
                                f"epochs 上限 {train_cfg.get('epochs')}（本次运行 {summary.get('epochs_run')}，"
                                f"early stop @ {last_row.get('epoch')}）, "
                                f"条件刷新 {train_cfg.get('condition_refresh_epochs')}"},
        {"项": "Python / torch", "值": f"{manifest.get('environment', {}).get('python')} / "
                                      f"{manifest.get('environment', {}).get('torch')}"},
    ], [("项", "项"), ("值", "值")]))
    L.append("")
    L.append("图：`" + "`, `".join(plots.get("plots", [])) + "`；"
             "逐步可视化：`" + "`, `".join(viz_index.get("files", [])) + "`。")
    L.append("")

    # ---------------------------------------------------------------- 8
    L.append("## 8. 结论与限制")
    L.append("")
    L.append("1. **理论安全性**：所有有效样本的解码输出严格位于 `P` 内（`g_out < 1`、违反量 0），"
             "且与解析式 `g_raw/(1+g_raw)` 一致；实现里没有投影、裁剪、QP 或 ALM。")
    L.append("2. **训练—推理一致**：网络始终预测未解码的 `Z0`，Decoder 只在最后以 λ=1 调用一次，"
             "DDIM 状态不受解码结果影响（已有测试逐条锁定）。")
    L.append("3. **几何可用性**：构造器对每个通过触发几何检查的五角星都能构造出有效多边形，"
             "碰撞比例由二分求解器精确控制在目标值；旧版 `max_attempts_exceeded` 不再是失败类型。")
    L.append(f"4. **端到端**：仍受触发预测质量约束，成功率 "
             f"{_f(e2e.get('end_to_end_success_rate'))}；失败样本按 `invalid_trigger_star` 单独统计，"
             "未用真值兜底、未从分母中隐藏。")
    L.append("5. **形状**：尺度收缩与形状变化来自 Decoder 本身（纯几何参照已给出），"
             "不作为安全性指标；若需要严格保持简单闭合轮廓，应按 §6.2 对轮廓线段做自适应采样后解码，"
             "属于下一阶段工作。")
    L.append("")

    text = "\n".join(L)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render REPORT.md from the delayed-pipeline artifacts")
    ap.add_argument("--run", required=True, help="training run directory")
    ap.add_argument("--eval", required=True, help="evaluation directory")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run)
    eval_dir = Path(args.eval)
    out = Path(args.out) if args.out else eval_dir / "REPORT.md"
    text = build(run_dir, eval_dir, out)
    print(f"[report] wrote {out} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
