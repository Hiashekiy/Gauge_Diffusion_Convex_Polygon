# Delayed Polygon-Conditioned Gauge Diffusion — 修复后实施与实验结果

> 依据 `Gauge_Diffusion_Convex_Polygon_修复方案_多边形确定性构造修订版.md`。
> 单条主流程：`Null → Z0_hat^(m) → (S_m, P_m) → DDIM（潜空间）→ X_out = D_{P_m}(Z0_hat)`。
> **不引入投影、裁剪、QP、ALM 或任何事后修正**；输出几何只由 Gauge Decoder 决定。

## 0. 修复清单

| 问题 | 修复 | 验证 |
|---|---|---|
| 训练目标被 Gauge 映射（`F_{P,λ(t)}(X0)`），与采样解码变量不一致 | `train.py`：前期/后期目标都是原始 `Z0`；删除 `_post_targets()` 与目标映射 | `test_delayed_consistency.py::test_training_source_never_maps_the_target` |
| 采样在 DDIM 内部逐步调用 Gauge 映射并回写 `eps_til` | `sampling.py`：DDIM 完全在潜空间运行，Decoder 只在最后调用一次（λ=1） | `test_decoder_is_applied_exactly_once_with_lambda_one` |
| 旧开关 `gauge_feedback` / `feedback_to_ddim` | 整体删除（配置项一并移除，旧配置读入时被忽略） | `test_sampler_never_mentions_the_retired_switch` |
| 随机拒绝式多边形生成（`max_attempts_exceeded` 148/1000） | 分层法向量 + 支撑距离构造 + 单调切入深度二分（见 §3） | `test_delayed_polygon_generator.py`（20 项） |
| 无效样本与有效样本混在一起报告 | 触发失败与构造失败分开统计；无效样本输出保持 NaN，不进入 Decoder | `test_invalid_polygon_never_reaches_the_decoder` |

## 1. Gauge Decoder 安全性（理论 + 数值）

定义 `g_P(v) = max_j a_j^T v / d_j`，`D_P(z) = c + (z-c)/(1+g_P(z-c))`。
对任意有限 `z`：`a_j^T(D_P(z)-c)/d_j <= g/(1+g) < 1`，故 `D_P(z) ∈ int(P)`；
又因 `g_P` 一次正齐次，`g_out = g_raw/(1+g_raw) < 1`。

| 指标 | 数值 | 要求 |
|---|---|---|
| 解码后最大 Gauge（实测上界） | 0.9439 | < 1 |
| 解码后最大半空间违反量 (px) | 0 | ≤ 数值容差 |
| 解码后最小内余量 (px) | 0.0760 | > 0（严格内部） |
| Gauge < 1 的样本比例 | 1.0000 | 1.0 |
| 半空间违反量为 0 的样本比例 | 1.0000 | 1.0 |
| 解码轮廓线段完全在内比例（精确裁剪） | 1.0000 | 1.0 |
| `|g_out - g_raw/(1+g_raw)|` 最大误差 | 4.219e-15 | ≈ 0（解析式一致） |
| 投影 / QP / ALM / 裁剪 | 不存在 | 不存在 |

对照：**原始预测**的最大 Gauge 中位数 3.9458、最大 16.8109，位于 `P` 外的顶点共 7345 个 —— 越界是允许的，不属于失败指标（§8 C）。

> 原始预测与解码输出的对照图：`evaluation/plots/raw_vs_decoded_gauge.png`、`evaluation/plots/examples.png`；逐样本逐步观察原始预测：`preview/predictions_grid.png`、`preview/predictions_zoom_XX.png`、`preview/predictions_trajectory_XX.png`、`preview/predictions_steps_XX.gif`；单样本三阶段对照见 `visualization/final_*.png`。

## 2. 训练—推理一致性

| 项 | 值 |
|---|---|
| 训练目标（t > t_m） | 原始 Z0（Null 条件） |
| 训练目标（t ≤ t_m） | 原始 Z0（冻结的 S_m, P_m 条件） |
| 网络输出语义 | 未解码的潜变量 Z0_hat |
| DDIM 状态更新 | 原始 (Z0_hat, eps)，无 Gauge 反馈 |
| 最终输出 | X_out = D_{P_m}(Z0_hat)，λ=1，只调用一次 |
| 训练目标是否调用映射 | 否（源码中断言） |
| 解码器配置 | single final Gauge decode, lambda = 1, no projection / QP / ALM / clipping |
| 最佳 epoch / 最后 epoch | 104 / 184 |
| 验证损失 L_pre / L_post（最佳 epoch） | 0.0538 / 0.1446 |
| 参数量 / 训练轮数 / 每 epoch 秒 | 9374164 / 184 / 8.406 |

## 3. 几何构造可用性（新版确定性构造器）

构造器流程：分层法向量（`m ∈ {5..10}`，`|ξ_j| ≤ 0.2π/m`，循环最大角间隔 < π）→
参考点 `c = c0 + ρ r u`（`ρ ≤ 0.08`，越界则折半、最终回退 `c0`）→
支撑距离 `h_j = max_i a_j^T(p_i - c)` → 让空 `h_j + μ_j` / 切入 `(1-τ) h_j` →
精确线段—半空间区间求交得 `C(τ)` → 对 `τ` 二分求 `C = C*` → float64 恢复顶点并逐项验证。

| 指标 | 训练时（条件库刷新） | 评测（1000 样本） |
|---|---|---|
| 触发五角星有效率 | 0.9189 | 0.9140 |
| 多边形构造成功率（分母 = 有效触发） | 1.0000 | 1.0000 |
| 碰撞比例达标率（C ∈ [0.15, 0.30]） | 1.0000 | 1.0000 |
| 实际碰撞比例 C 均值 | 0.2200 | 0.2200 |
| 实际碰撞比例 C 极值 | 0.2200 / 0.2200 | 0.2200 / 0.2200 |
| 切入深度 τ 均值 | 0.3638 | 0.3653 |
| 多边形面积 / r² 均值 | 2.5424 | 2.5331 |
| 参考点偏移 / r 上界 | 0.0800 | 0.0798 |
| 数值构造失败数 | 0 | 0 |

失败标签分布（评测）：`{"ok": 914, "invalid_trigger_star": 86}`

边数与切入边分布（评测）：

- 边数：`{"5": 176, "6": 168, "7": 143, "8": 143, "9": 133, "10": 151}`
- 切入边数：`{"1": 314, "2": 293, "3": 307}`

## 4. 端到端结果（1000 样本，三个指标分开）

| 指标 | 数值 |
|---|---|
| 触发五角星有效 | 914 |
| 有效多边形 | 914 |
| 得到解码输出 | 914 |
| 端到端成功率 | 0.9140 |
| 无效样本原因 | {"star_feature:scale_too_small": 63, "star_feature:vertex_order_violated": 23} |

无效样本不进入 Decoder、输出保持 `NaN`，也不会被排除出分母（分母恒为全部样本）。

## 5. 旧版失败样本重放（新版构造器）

旧评测目录：`D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\outputs\delayed_polygon_gauge_diffusion\eval_test`；旧标签计数：`{"degenerate_star": 89, "max_attempts_exceeded": 148, "ok": 763}`。

| 旧标签 | 样本数 | 新版成功 | 成功率 | 新版构造器给出的标签 | C 均值 |
|---|---|---|---|---|---|
| `degenerate_star` | 89 | 0 | 0 | {"invalid_trigger_star": 89} | n/a |
| `max_attempts_exceeded` | 148 | 148 | 1.0000 | {"ok": 148} | 0.2200 |
| `ok` | 763 | 763 | 1.0000 | {"ok": 763} | 0.2200 |

仍失败的样本数：**89**，每条都保存了顶点、法向量、支撑距离、参考点与数值诊断（`polygon_generation/old_failure_replay.json`），未做任何笼统归类。

## 6. 生成质量（与安全性分开）

| 指标 | 数值 | 参考 |
|---|---|---|
| 最终外接半径 p50 (px) | 5.5413 | 数据集 15.2798 |
| 最终面积 p50 (px²) | 48.0736 | 数据集 262.0880 |
| 内外半径比 p50 | 0.5556 | 理论 0.3820 |
| 五角星拟合残差 p50 | 0.2322 | — |
| 自交样本数 / 最大自交数 | 6 / 1 | 0 |
| 尺度比 最终/原始预测（解码引起） | 0.2707 | — |
| 尺度比 最终/触发预测 | 0.5737 | — |
| 纯几何参照 F_{P,1}(Z0_hat) 尺度比（不含采样） | 0.4698 | — |
| 纯几何参照拟合残差 p50 | 0.1484 | — |
| 解码相对位移 p50 | 0.7978 | — |
| 外接半径与数据集的 KS 距离 | 0.7859 | 0 = 同分布 |

尺度压缩是 Gauge Decoder 的性质：即使完全不经过扩散、只应用一次 `F_{P,1}`，尺度比也只有上表“纯几何参照”的数值。多边形切入原始五角星时，原始几何必然要改变——**不能同时要求几何不变且全部位于切入它的多边形内**。

## 7. 产物与可复现信息

| 项 | 值 |
|---|---|
| git SHA（训练） | `38aaf036cec297564b8c7c5ef4dd742b946af795` |
| checkpoint | `outputs/delayed_polygon_gauge_diffusion/training/v2_rawtarget/best.pt` |
| checkpoint SHA256 | `7f9de99f57fe80974e15d0d04205facedcdc9d61dfa066699e0cdb09ab6f1985` |
| checkpoint epoch | 104 |
| 随机种子 | 0 / eval 0 |
| 数据集 | `outputs/gauge_polygon_star/data/dataset_20261203_181659`（train SHA256 `c0d31afd1cb4053a351b53befc8ec8834f91f20bbed56ed713b06c41066d5c39`） |
| 触发时刻 t_m | 700（DDIM 第 15 步） |
| DDIM 步数 / eta | 50 / 0 |
| 多边形构造配置 | `{"source": "predicted_clean_star", "use_real_obstacles": false, "min_edges": 5, "max_edges": 10, "min_cut_edges": 1, "max_cut_edges": 3, "collision_target": 0.22, "collision_ratio_min": 0.15, "collision_ratio_max": 0.3, "clearance_fraction": [0.05, 0.2], "center_offset_fraction": 0.08, "center_margin_fraction": 0.02, "normal_phase_jitter": 0.2, "normal_gap_tol": 1e-09, "bisection_iters": 40, "min_offset_rel": 1e-05, "min_radius_px": 1e-06, "spread_ratio_floor": 0.001, "area_rel_floor": 0.0001, "max_vertex_radius_fraction": 50.0, "deterministic_seed": true}` |
| 训练配置 | batch 256, lr 3e-05, epochs 上限 600（本次运行 184，early stop @ 184）, 条件刷新 5 |
| Python / torch | 3.12.10 / 2.14.0+cpu |

图：`raw_gauge_trace.png`, `raw_vs_decoded_gauge.png`, `collision_ratio_hist.png`, `decoded_violation_hist.png`, `examples.png`, `shape_distributions.png`；逐步可视化：`strip_00.png`, `switch_00.png`, `trace_00.png`, `final_00.png`, `steps_00.json`, `replay_00.gif`, `strip_01.png`, `switch_01.png`, `trace_01.png`, `final_01.png`, `steps_01.json`, `replay_01.gif`, `strip_02.png`, `switch_02.png`, `trace_02.png`, `final_02.png`, `steps_02.json`, `replay_02.gif`。

## 8. 结论与限制

1. **理论安全性**：所有有效样本的解码输出严格位于 `P` 内（`g_out < 1`、违反量 0），且与解析式 `g_raw/(1+g_raw)` 一致；实现里没有投影、裁剪、QP 或 ALM。
2. **训练—推理一致**：网络始终预测未解码的 `Z0`，Decoder 只在最后以 λ=1 调用一次，DDIM 状态不受解码结果影响（已有测试逐条锁定）。
3. **几何可用性**：构造器对每个通过触发几何检查的五角星都能构造出有效多边形，碰撞比例由二分求解器精确控制在目标值；旧版 `max_attempts_exceeded` 不再是失败类型。
4. **端到端**：仍受触发预测质量约束，成功率 0.9140；失败样本按 `invalid_trigger_star` 单独统计，未用真值兜底、未从分母中隐藏。
5. **形状**：尺度收缩与形状变化来自 Decoder 本身（纯几何参照已给出），不作为安全性指标；若需要严格保持简单闭合轮廓，应按 §6.2 对轮廓线段做自适应采样后解码，属于下一阶段工作。
