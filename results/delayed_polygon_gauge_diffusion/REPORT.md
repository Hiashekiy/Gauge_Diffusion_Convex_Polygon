# Delayed Polygon-Conditioned Gauge Diffusion — 实施与实验结果

> 依据 `Delayed_Polygon_Conditioned_Gauge_Diffusion_Implementation_Plan.md` v1.0。
> 单条主流程：`Null → X0_hat^(m) → (S_m, P_m) → λ_m = 19 G_m → λ(t)↘1 → X_final ∈ P_m`。

## 0. 结论速览

| 问题 | 结果 |
|---|---|
| 前期（无任何条件）能否给出可用几何？ | 触发审计在 t_m=700 上的特征有效率 **0.9219**、拟合残差 p50 **0.0381**；端到端可用样本 **0.7630** |
| 随机凸多边形是否真的切入五角星？ | 碰撞比例 C 均值 **0.2155**（窗口 [0.1500, 0.3000]），G_m 均值 **1.7911** > 1 |
| 时变 Gauge 是否把样本收进 P？ | 有效样本最终最大违反量 max **0** px，完全在内比例 **1.0000** |
| 倍率是否严格收缩到 1？ | 触发步 λ=**32.2351** → 末步 λ=**1.0000**，单调不增 |
| 形状变化来自约束还是扩散？ | 纯几何参照 `F_(P,1)(X0_hat^(m))`（不含采样）尺度比 **0.5144**、残差 p50 **0.1701**；实际最终样本 **0.5592** / **0.2654** |
| 形状是否仍然是五角星？ | 最终拟合残差 p50 **0.2654**，内外半径比均值 **0.5687**（理论 ρ=0.381966） |
| 代价/失败率 | 采样有效比例 **0.7630**（其余为触发预测退化或生成器失败，均如实记录、无真值兜底），数值异常 0 个 |

## 1. 现有实现的审计（实施纪律 1）

* 扩散变量：`20` 维 = 10 个顶点 × 2 坐标（物理画布坐标，未中心化）
* 顶点顺序约定：contour order, k = 0..9, even k = outer tip, odd k = inner notch (RHO)
* 特征提取与数据集自带参数的偏差：中心 2.842e-14 px、方向 1.776e-15 rad、尺度 1.421e-14 px（机器精度，说明提取函数与数据约定一致）
* 噪声日程：`cosine`，T=1000，abar_min=0.0010，log-SNR -6.9068 → 10.0945
* DDIM 约定：`alpha_prev_mode = next_timestep (see diffusion/ddim.py)`，直接复用 `diffusion/ddim.py`
* 既有 checkpoint 兼容性：共享 Denoiser 体 `compatible = True`（78 个张量，条件编码器不复用，按方案从零训练）

## 2. 触发时刻 t_m 的确定（方案 §2/§10）

**t_m = 700**（第 15 个 DDIM 步，实际采样时间 699；50 步 DDIM 中其后有 34 步带固定条件）。

训练后重新做的触发审计（同一模型、同一 schedule）：

| t_m | abar | 特征有效率 | 拟合残差 p50 | 顶点 RMSE (px) |
|---|---|---|---|---|
| 900 | 0.0236 | 0.4990 | 0.1693 | 24.67 |
| 800 | 0.0931 | 0.8809 | 0.0449 | 20.50 |
| 750 | 0.1432 | 0.9229 | 0.0338 | 18.90 |
| 700 | 0.2019 | 0.9219 | 0.0381 | 16.75 |
| 650 | 0.2678 | 0.8828 | 0.0462 | 16.73 |
| 600 | 0.3393 | 0.9209 | 0.0349 | 14.55 |
| 500 | 0.4923 | 0.9707 | 0.0280 | 11.75 |
| 400 | 0.6460 | 0.9863 | 0.0262 | 8.74 |
| 300 | 0.7856 | 0.9941 | 0.0306 | 6.36 |

审计所用模型：`delayed_checkpoint:outputs/delayed_polygon_gauge_diffusion/training/delayed_s0/best.pt`。选择依据：t_m 越靠近末期，前期预测越准（残差更小），但留给收缩的步数越少；t_m 越靠近前期，收缩步数多但预测退化。上表与 schedule 审计共同确定本方案的 t_m。

## 3. 代码实现与方案的逐条对应

| 方案条款 | 实现位置 | 测试 |
|---|---|---|
| §1.2 统一条件网络 + 两个独立 Null Token | `delayed/model.py` `DelayedDenoiser` | `test_delayed_pipeline.py::test_null_tokens_are_independent_parameters` |
| §2 触发时刻预测干净五角星 | `delayed/star_features.py`, `delayed/sampling.py` | `test_delayed_star_features.py` |
| §3 随机凸多边形（半空间构造 + 有效性 + 强制相交） | `delayed/polygon_generator.py` | `test_delayed_polygon_generator.py` |
| §4 Gauge 函数与时变映射 | `delayed/halfspace_ops.py` | `test_delayed_gauge.py` |
| §5 λ_m = 19 G_m | `delayed/gauge_schedule.py::lambda_initial` | `test_delayed_gauge.py::test_initial_multiplier_guarantees_five_percent` |
| §6 log-SNR 进度 + smoothstep + 对数收缩 | `delayed/gauge_schedule.py` | `test_delayed_gauge.py::test_lambda_uses_log_snr_not_index_progress` |
| §7 逐步 Gauge 反馈进 DDIM | `delayed/sampling.py` | `test_delayed_pipeline.py::test_end_to_end_gauge_feedback_containment` |
| §8 训练与推理同一套条件逻辑（EMA 预测建多边形） | `delayed/train.py` | `test_delayed_pipeline.py::test_null_phase_reproduces_the_project_ddim` |
| §9 推理主流程 | `delayed/sampling.py::sample_delayed_batch` | `test_delayed_pipeline.py` |
| §11 验收 | `tests/test_delayed_*.py`（50 条新增用例，含参数化；全套 167 条全部通过） | `pytest experiments/gauge_polygon_star/tests` |

## 4. 训练（方案 §8）

* 训练集 20000 条，验证集 2000 条；batch 256，跑满 600/600 epoch，耗时 2421.3 s（4.04 s/epoch）
* 共享 Denoiser 从既有 checkpoint 热启动：`D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\outputs\gauge_polygon_star\runs\raw_s0_20261203_185414\best.pt`（epoch 461，compatible=True）；条件编码器与 Null Token 从零训练
* best epoch 526：pre 0.0454 / post 0.1723（val pre 0.0537 / val post 0.1696）
* 最后一个 epoch：pre 0.0445 / post 0.1702

**自举过程**（条件来自 EMA 预测，没有 Ground Truth 兜底，因此前期多边形必然大量失败，方案要求如实记录）：

| epoch | 有效多边形比例 | post loss |
|---|---|---|
| 1 | 0.0020 | 1.3832 |
| 51 | 0.7395 | 0.1952 |
| 101 | 0.7622 | 0.1860 |
| 151 | 0.7665 | 0.1814 |
| 201 | 0.7876 | 0.1739 |
| 251 | 0.7893 | 0.1752 |
| 301 | 0.7897 | 0.1739 |
| 351 | 0.7917 | 0.1677 |
| 401 | 0.7907 | 0.1729 |
| 451 | 0.7890 | 0.1685 |
| 501 | 0.7938 | 0.1683 |
| 551 | 0.7897 | 0.1696 |

**切换误差 Δ_switch**（§8.3，在 Ground Truth 五角星上、用预测得到的 λ_m 度量）：p50 0.1013、p99 0.2644、max 0.4364。方案明确指出 λ_m=19G_m 只保证*预测*五角星的相对位移 ≤5%，不保证真值也 ≤5%；该分布已按实测记录，未做隐藏。

## 5. 多边形生成（方案 §3/§11.2）

* 边数（抽签）分布：`{'5': 20, '6': 55, '7': 114, '8': 163, '9': 215, '10': 196}`；冗余半空间剔除后的有效边数：`{'3': 17, '4': 174, '5': 307, '6': 201, '7': 50, '8': 14}`
* 切入面数分布：`{'1': 261, '2': 354, '3': 148}`（配置 1–3）
* 碰撞比例 C：min 0.1503、mean 0.2155、max 0.2997
* G_m：min 1.2160、mean 1.7911、max 5.2550；λ_m：mean 34.0314
* 平均尝试次数 10.81；失败直方图 `{'ok': 763, 'degenerate_star': 89, 'max_attempts_exceeded': 148}`
* 生成源：predicted_clean_star (no map, no obstacle data, no ground truth)；**未使用任何真实障碍地图 / 搜索 / ALM / QP / 额外投影器**

**不可用样本的结构性原因**：237 条不可用 = 触发预测退化 89 + 多边形生成失败 148。不可用样本的触发预测外接半径 p50 为 **3.97 px**，而全体样本为 **8.80 px**：前期无条件预测给出的是**很小的星形**，围绕它构造的凸多边形面积/内切半径接近数值下限，很难同时满足 `C ∈ [0.15, 0.30]`。把 `max_attempts` 从 40 提到 400 只能多救回 **0.1941** 的比例，说明这不是尝试次数的问题，而是这些样本本身没有提供可用几何。

## 6. 采样与端到端验收（方案 §7/§9/§11.7）

* 采样 1000 条（split `test`，DDIM 50 步，seed 0）
* 有效样本 763/1000（有效比例 0.7630）；无效原因见 `evaluation/polygon_containment.json`

**每个阶段的关键量（逐步记录，全量在 `sampling/per_step_geometry.csv`）**

| step | timestep | phase | λ | gauge(before) | gauge(after) | violation(after) | rel. disp. |
|---|---|---|---|---|---|---|---|
| 0 | 999 | null | 1.0000 | n/a | n/a | n/a | n/a |
| 4 | 919 | null | 1.0000 | n/a | n/a | n/a | n/a |
| 8 | 839 | null | 1.0000 | n/a | n/a | n/a | n/a |
| 12 | 759 | null | 1.0000 | n/a | n/a | n/a | n/a |
| 16 | 679 | conditioned | 32.1710 | 2.5081 | 2.3204 | 8.6739 | 0.0733 |
| 20 | 599 | conditioned | 31.0081 | 2.7160 | 2.4814 | 9.6747 | 0.0812 |
| 24 | 519 | conditioned | 28.8648 | 2.8388 | 2.5746 | 10.2667 | 0.0909 |
| 28 | 440 | conditioned | 26.1084 | 2.9191 | 2.6114 | 10.5279 | 0.1017 |
| 32 | 360 | conditioned | 22.7965 | 2.9620 | 2.6189 | 10.4564 | 0.1165 |
| 36 | 280 | conditioned | 18.9804 | 2.9640 | 2.5616 | 9.9849 | 0.1369 |
| 40 | 200 | conditioned | 14.6125 | 2.8960 | 2.4167 | 9.0350 | 0.1687 |
| 44 | 120 | conditioned | 9.6078 | 2.7260 | 2.1316 | 7.0185 | 0.2246 |
| 48 | 40 | conditioned | 3.9432 | 2.2011 | 1.4075 | 2.3639 | 0.3599 |
| 49 | 20 | final | 1.0000 | 1.8566 | 0.6499 | 0 | 0.6499 |

**最终包含性**

* 最终最大半空间违反量：min 0、p99 0、max 0 px
* 最终 gauge 最大值：max 0.8651（严格 <1 的样本占 1.0000）
* 全部轮廓线段都在 P 内（凸性推论）的样本比例：1.0000
* 数值异常（NaN/Inf）计数：0

**形状指标**（无 Ground Truth 配对，故为拟合/分布层面）

| 指标 | 生成 | 数据集参考 |
|---|---|---|
| 五角星拟合残差 p50 | 0.2654 | ~0（解析生成） |
| 内外半径比 mean | 0.5687 | 0.381966 |
| 外接半径 mean (px) | 5.93 | 16.31 |
| 触发预测外接半径 mean (px) | 10.52 | 16.31 |
| 面积 mean (px²) | 70.4 | 349.0 |
| KS 距离（外接半径 / 面积） | 0.7764 / 0.6354 | — |
| 自交样本数 | 16 | 0 |
| 画布内比例 | 1.0000 | 1 |

触发预测 → 最终样本的 RMSE：mean 4.34 px；尺度比 final/trigger mean 0.5592。

样本尺寸偏小有两个叠加原因，都已量化：**其一**，前期无条件预测的星形本身就偏小（单步预测对分布做回归、趋向均值，触发预测外接半径 mean 见上表，约为数据集的一半）；**其二**，`lambda=1` 的映射再把它径向压缩到约一半（见下节）。两者相乘即为最终的尺度比。

自交样本数 16 / 763：五角星本身是简单多边形，但在 `lambda=1` 的强非均匀径向压缩下，个别相邻线段的端点被拉到彼此穿越，使最终的 10 边形轮廓自交。这是映射的副作用（纯几何参照也有同样现象），不计入包含性判定，但如实记录在此。

**收缩来自约束本身，而不是采样失效。** 把 λ=1 的映射直接作用在 t_m 的预测上、完全不经过扩散，得到的是上表中的「纯几何参照」：

| 纯几何参照 `F_{P,1}(X0_hat^(m))` | 数值 |
|---|---|
| 相对触发预测的尺度比 | mean 0.5144 |
| 五角星拟合残差 p50 | 0.1701 |
| 顶点位移（相对中心距离）max | 0.6352 |
| 映射后 gauge 最大值 | 0.8401 |

**为什么必然收缩（解析上界）。** 对单个星形顶点 `z = p_i`，`F_{P,1}` 是沿 `p_i - c` 的径向缩放，缩放因子等于 `1/(1+g_P(p_i-c))`，而 `g_P` 近似等于该方向上「最贴合那条边」的 `h_j/d_j`：

| 顶点落在哪种边上 | `d_j` | `g_j = h_j/d_j` | 径向因子 `1/(1+g_j)` |
|---|---|---|---|
| 非切入边 | `h_j + mu_j`，`mu_j ∈ [0.15, 0.90] r_m` | 0.53 – 0.87 | **0.53 – 0.65** |
| 切入边 | `h_j - delta_j`，`delta_j > 0` | > 1 | **< 0.5** |

实测的纯几何尺度比 0.5144 与该上界一致。根因与方案自身的约束目标耦合：要让碰撞比例落在 `C ∈ [0.15, 0.30]`，多边形必须紧贴五角星（`d_j` 与支撑值 `h_j` 同量级），于是 `g_j` 必然是 O(1)，`lambda=1` 的映射必然把星形压到约一半；反过来，若把多边形放大到让 `g_j ≪ 1`（映射近似恒等），星形轮廓就会整个落在 `P` 内部、`C = 0`，方案要求的「强制相交」不再成立。

换句话说：`lambda_m = 19 G_m` 保证的是**收缩起点**近似恒等（相对位移 ≤ 5%），而 `lambda = 1` 的**终点**本来就意味着把整个平面压进 `int(P)`；五角星被压进一个紧贴它的多边形，尺度减半在几何上不可避免，并不是扩散采样出错——实际最终样本与纯几何参照同量级即证明了这一点。

图：`evaluation/plots/lambda_contraction.png`, `evaluation/plots/gauge_contraction.png`, `evaluation/plots/collision_ratio_hist.png`, `evaluation/plots/final_violation_hist.png`, `evaluation/plots/examples.png`, `evaluation/plots/shape_distributions.png`

**逐步回放（切换时刻为重点）**，由 `delayed/visualize.py` 生成到 `eval_test/visualization/`：

| 文件 | 内容 |
|---|---|
| `switch_XX.png` | 触发前后 5 步放大：触发前没有任何多边形、两条条件都是 Null Token；触发步用**该步的原始预测**构造多边形并冻结；之后每步都用它作条件并施加 Gauge 映射 |
| `strip_XX.png` | 上排 = 各步网络原始干净预测（放大到多边形附近，绿虚线为 `λ` 缩放后的可达区域）；下排 = 带噪状态 `X_t`（灰点）与映射后预测（蓝） |
| `trace_XX.png` | `λ`、gauge（原始/映射后）、半空间违反量随步变化，触发步已标注 |
| `replay_XX.gif` | 整条 50 步轨迹的动画 |
| `steps_XX.json` | 图上每个数字的原始记录：每步的 `X_t`、原始/映射后顶点、`λ`、gauge、违反量 |

读图要点：`violation(mapped)` 只有**最后一步**保证为 0；在 `λ > 1` 的中间步它可以是几 px，因为映射只按 `1/(1+g/λ)` 的比例把预测拉向 `P`。这正是方案 §7.6 强调的「包含性保证只针对最终 `λ = 1` 的输出」，逐样本记录也在 `per_step_geometry.csv` 中。

## 7. 交付物清单（方案 §12）

```text
outputs/delayed_polygon_gauge_diffusion/
├── AUDIT.md / dataset_audit.json / schedule_audit.json / checkpoint_audit.json / trigger_audit.json
├── config_resolved.yaml / experiment_manifest.json / checkpoint_info.json
├── training/delayed_s0/  (train_log.csv, loss_pre_post.json, history.json, summary.json,
│                            best.pt, last.pt,
│                            polygon_generation_report.json, switch_mismatch.json)
├── polygon_generation/  (polygon_generation_report.json, per_sample_polygon.csv, examples/)
├── sampling/            (per_step_lambda.csv, per_step_geometry.csv, generated_samples.npz)
├── evaluation/          (polygon_containment.json, shape_metrics.json, plots/)
└── REPORT.md
```

## 8. 诚实清单（未做 / 做不到 / 需要注意）

1. **多边形是人为构造的几何条件**，不是真实障碍：本实验只研究"扩散生成 vs 合成凸几何约束"，不能据此宣称真实环境避障安全（方案 §0 末尾）。
2. **只保证最终输出的顶点在 P 内**，不保证未映射的中间带噪状态在 P 内（方案 §7.6）。逐样本记录见 `sampling/generated_samples.npz` 与 `per_step_geometry.csv`。
3. **推理路径完全没有 Ground Truth**：多边形由模型自己在 t_m 的预测生成，因此不存在"预测 vs 真值"的配对指标，形状只用拟合/分布指标评价。
4. 前期是**真无条件**生成，触发时刻的预测质量有限；t_m 的取舍以及训练后的实测恢复曲线见 §2。
5. 多边形生成有失败率（见 §6），方案要求如实记录、不允许用真值兜底，本实现即如此：失败样本被标记为 invalid，不计入指标。
6. 训练只跑了 1 个种子；seed 间波动未评估。
7. 训练与推理共用同一 schedule，但训练期的条件每 5 个 epoch 用 EMA 教师刷新一次（方案 §8.4 允许的条件，属于"定期更新 EMA Teacher"的实现细节），因此训练条件相对当前权重有轻微陈旧。
8. 训练期 post loss 只在**有效多边形子集**上统计，而该子集的成分随 epoch 漂移（前期只有少数容易样本有效），因此训练期 post loss 的跨 epoch 可比性有限；模型选择使用的是**冻结**的验证条件库（有效率首次达到阈值后固定），保证 val_post 可比。
9. 采样时触发退化的样本（特征提取判定不是五角星）不会用真值兜底，直接记为 invalid；因此报告里的“有效比例”同时包含了前期预测质量与多边形生成成功率。
10. 未修改任何既有 Gauge 数学、参考点定义、DDIM 索引约定与原实验配置；所有新文件位于 `experiments/gauge_polygon_star/delayed/`、`configs/delayed_polygon_gauge.yaml` 与 `outputs/delayed_polygon_gauge_diffusion/`。

## 9. 复现命令

```powershell
$env:PYTHONPATH="."
python -m pytest experiments/gauge_polygon_star/tests -q
python -m experiments.gauge_polygon_star.delayed.audit --dataset <dataset_dir>
python -m experiments.gauge_polygon_star.delayed.train --dataset <dataset_dir> --seed 0
python -m experiments.gauge_polygon_star.delayed.audit --dataset <dataset_dir> --checkpoint <run>/best.pt
python -m experiments.gauge_polygon_star.delayed.evaluate --checkpoint <run>/best.pt --dataset <dataset_dir> --split test --n 1000
python -m experiments.gauge_polygon_star.delayed.report --run <run> --eval <eval_dir>
```
