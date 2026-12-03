# Gauge-Diffusion 初步验证问题修复报告（不重新训练）

> 依据：`Gauge_Diffusion_Repair_Plan_No_Retraining.md`。本轮**未重新训练任何扩散模型**、**未修改训练定义**、**未覆盖旧结果**、**未推送远端**。

> 代码基线 git SHA：`cc7319bd64c86f3fa5e0808a970b0ee04b76f1b5`（分支 `main`；Phase 0 清单生成时的 HEAD 为 `b2d47927bd9b…`）
> 全部产物目录：`outputs/repair_no_retrain/`

## 0. 十个问题的答案（先看这里）

| # | 问题 | 结论 |
|---|---|---|
| 1 | DDIM 是否存在时间步偏移？ | **存在**：`ddim.py` 用 `alphas_cumprod_prev[t']` = ᾱ_{t'-1}，而 σ=0 的 DDIM 需要 ᾱ_{t'}。已修 + 12 个测试（含可手算的小 schedule） |
| 2 | 修复后旧 checkpoint 变化多少？ | **基本不变（略差）**：50 步 raw 0.474→0.496 px (Δ0.0215), gauge 1.856→1.859 px (Δ0.0029) |
| 3 | 不同 DDIM 步数下表现？ | 见 §2.3：raw 10 步最优（0.45 px）后随步数变差（200 步 0.57 px）；gauge 在 1.79–1.88 px 区间几乎不变 |
| 4 | 潜空间径向增益/σ_max/条件数分布？ | 训练目标上 G_rad 均值 2.01、最大 6.66；σ_max 最大 45.1；κ 最大 7.59 |
| 5 | 训练目标是否靠近映射边界？ | **不靠近**：α∈[0.55,0.85] 使 max_k g = α（恒等式误差 1e-16），故 1−g ≥ 0.15；旧报告里的 \|z\|~10⁵ 来自**边界人造探针 + 绝对/相对坐标混用**，已修正 |
| 6 | 容量匹配后 Raw/Gauge 回归差距是否仍在？ | **仍在**：物理 RMSE raw 0.446 px vs gauge 1.847 px（同一网络、同一编码器、参数量完全相同） |
| 7 | 表示空间 MSE 与物理 MSE 是否同结论？ | **本轮无法回答**：`gauge_phys`（物理损失）在三个 seed 上都退化到 9.749 px、最优 epoch 仅 [15, 10, 6]，是失败实验而非对照；只能说"直接对潜变量施加物理损失在当前设置下没有收敛到有效解" |
| 8 | 误差主要来自平移/旋转/缩放/残余形状？ | raw：平移(centroid 0.28 px)+**缩放**（similarity 0.322→0.092 px），旋转仅 0.68°；gauge：**缩放偏差 4%（median 0.96）** + 残余形状 1.650 px |
| 9 | schedule 不一致是否影响本轮 DDIM？ | **不影响**：posterior 系数在截断区（t≥979）确实与 ᾱ 不一致，但 DDIM 不读取 posterior（把 posterior 置 NaN 后采样结果逐位相同：True） |
| 10 | 是否有充分证据需要重新训练？ | **没有**（判定为情况 B/D 的弱形式）：修复采样器不改善、回归对照表明表征难度是主因 → 先做表征/目标设计的诊断，而不是重训 |

## 1. Phase 0：checkpoint 盘点

| run | method | seed | best epoch | val MSE | 参数 | 可加载 | 前向有限 |
|---|---|---|---|---|---|---|---|
| `gauge_s0_20261203_185414` | gauge | 0 | 788 | 0.05149 | 9.64 M | True | True |
| `gauge_s1_20261203_185414` | gauge | 1 | 875 | 0.05127 | 9.64 M | True | True |
| `gauge_s2_20261203_185414` | gauge | 2 | 713 | 0.05210 | 9.64 M | True | True |
| `raw_s0_20261203_185414` | raw | 0 | 461 | 0.00520 | 9.64 M | True | True |
| `raw_s1_20261203_185414` | raw | 1 | 435 | 0.00527 | 9.64 M | True | True |
| `raw_s2_20261203_185414` | raw | 2 | 475 | 0.00403 | 9.64 M | True | True |

- 数据集：`outputs\gauge_polygon_star\data\dataset_20261203_181659`，train.npz sha256 `c0d31afd1cb4053a…`
- 缺失 checkpoint：无
- 所有 checkpoint 只用一套 schedule：`315ea40b5d5af8f9…`（cosine s=0.008，abar_min=0.001，截断区 21 步，从 t=979 起）

## 2. Phase 1：DDIM 时间步索引审计与修复

### 2.1 代码级语义（审计结论）

| 量 | 定义 | 说明 |
|---|---|---|
| `alphas_cumprod[t]` | ᾱ_t = ∏_{i≤t} α_i（下限被 `abar_min` 截断） | 训练前向 `q_sample` 使用 |
| `alphas_cumprod_prev[t]` | ᾱ_{t−1}，`prev[0] = 1` | **旧 DDIM 误把它当成"下一采样时刻的 ᾱ"** |
| `ddim_timesteps(T,S)` | 严格递减、末尾为 0（如 999,979,…,20,0） | 已加断言 |

DDIM（σ=0）的转移必须是

```
x̂0     = (x_t − √(1−ᾱ_t)·ε_θ(x_t,t)) / √ᾱ_t
x_{t'} = √ᾱ_{t'}·x̂0 + √(1−ᾱ_{t'})·ε_θ(x_t,t)      # 用 t' 本身的 ᾱ，不是 ᾱ_{t'-1}
终止步按惯例取 ᾱ = 1 → x = x̂0
```

旧实现写的是 `abar_next = alphas_cumprod_prev[t_next]`（少一位）。已改为 `alphas_cumprod[t_next]`，并通过 `alpha_prev_mode="prev_index"` 保留旧行为**仅用于配对比较**。

### 2.2 新增测试（`tests/test_ddim.py`，12 例）

非均匀子采样、严格递减/无重复/范围、ᾱ 索引语义、单步公式（可手算的 4 步 toy schedule）、终止步等于 x̂0、网络看到的时间步与当前状态一致、相同 generator 可复现、各步数无 NaN/Inf、旧/新两种约定必然不同、生产 cosine schedule 上的单步验证。

其中 `test_single_step_uses_abar_of_next_sample_time` 与 `test_real_schedule_single_step_matches_formula` 会在旧实现下失败。

### 2.3 旧 checkpoint 重新推理（3 seeds × 5 种步数 × 2 种约定）

| method | steps | legacy RMSE | repaired RMSE | Δ (repair−legacy) | 改善样本比例 | Wilcoxon p |
|---|---|---|---|---|---|---|
| raw | 10 | 0.446 | 0.447 | 0.0014 | 35.4% | 5.0e-138 |
| raw | 20 | 0.458 | 0.463 | 0.0048 | 35.5% | 5.1e-148 |
| raw | 50 | 0.474 | 0.496 | 0.0215 | 31.5% | 6.5e-252 |
| raw | 100 | 0.493 | 0.536 | 0.0433 | 31.7% | 1.4e-241 |
| raw | 200 | 0.507 | 0.565 | 0.0578 | 35.9% | 5.1e-154 |
| gauge | 10 | 1.788 | 1.788 | -0.0000 | 42.1% | 1.2e-17 |
| gauge | 20 | 1.827 | 1.828 | 0.0006 | 41.6% | 4.7e-26 |
| gauge | 50 | 1.856 | 1.859 | 0.0029 | 40.1% | 1.4e-37 |
| gauge | 100 | 1.868 | 1.873 | 0.0050 | 40.0% | 1.7e-36 |
| gauge | 200 | 1.882 | 1.882 | 0.0005 | 41.1% | 6.9e-22 |

结论：偏移**真实存在**，但**幅度极小**（50 步：raw +0.022 px，gauge +0.003 px），且方向是**修复后略差**（改善样本仅 30–42%）。这与 §5.1 的预测一致：该处在 50 步时有效噪声系数的平均相对差仅 0.36%。**因此旧报告的数字不需要因采样器而重算结论**，但从此以后应以 repaired 为准。

逐样本数据：`ddim_repaired/sampling_sweep.csv`（18 万行，含 run/mode/steps/sample_id）。

## 3. Phase 2：修正后的潜空间几何

### 3.1 修掉的坐标基准错误

旧分析比较了 **绝对** `‖z‖` 与 **中心相对** `‖x−c‖`，并把边界人造探针的数值当成训练目标的性质。正确基准（`latent_vertices` 是绝对画布坐标）：

```
z_rel = z − c,  x_rel = x − c
G_rad = ‖z_rel‖ / ‖x_rel‖ = 1 / (1 − g_P(x_rel))
```

逐样本校验 `G_rad` 与 `1/(1−g)` 的最大相对偏差：0.000000（test）。

### 3.2 恒等式检查 `max_k g_P(s_k − c) = α`

- train: 最大偏差 9.99e-16，全部 < 1e-8 = True
- val: 最大偏差 6.66e-16，全部 < 1e-8 = True
- test: 最大偏差 8.88e-16，全部 < 1e-8 = True
- ood: 最大偏差 9.99e-16，全部 < 1e-8 = True

### 3.3 A 类：训练/验证/测试目标的真实分布

| split | n | max g | min(1−g) p50 | G_rad mean | G_rad max | σ_max max | κ max |
|---|---|---|---|---|---|---|---|
| train | 20000 | 0.8500 | 0.2997 | 2.034 | 6.666 | 49.41 | 8.51 |
| val | 2000 | 0.8499 | 0.3032 | 2.028 | 6.662 | 46.52 | 7.51 |
| test | 2000 | 0.8500 | 0.2938 | 2.007 | 6.665 | 45.10 | 7.59 |
| ood | 2000 | 0.8499 | 0.2892 | 1.871 | 6.663 | 45.67 | 7.15 |

- α 范围 [0.5500003520419318, 0.8499940937686501]，理论上界 1/(1−α_max) = 6.67；实测最大 G_rad = 6.67（与上界吻合，因为 α 确实取到 0.85）

### 3.4 B 类：靠近边界的人造探针（`g = 1−δ`，**不可用于解释训练目标误差**）

| δ | mean G_rad | mean σ_max | mean κ |
|---|---|---|---|
| 0.1 | 10.0 | 113.4 | 13.3 |
| 0.01 | 100.0 | 11569.7 | 140.2 |
| 0.001 | 1000.0 | 1159392.5 | 1409.2 |
| 0.0001 | 10000.0 | 115963581.8 | 14099.8 |
| 1e-05 | 100000.0 | 11596601585.5 | 141004.9 |

B 类说明：只有 δ→0 时才有 10⁴–10⁵ 量级的放大；**训练目标并不处于该区域**（min(1−g) 的 p50 ≈ 0.29）。旧报告"4–5 个数量级"的说法不成立。

## 4. Phase 3：容量匹配的确定性回归对照

| 项 | 设置 |
|---|---|
| 架构 | unchanged MLPDenoiser (t fixed to 0) + unchanged ConditionEncoder |
| 参数量差异 | 0.0（同一个 denoiser，t 固定为 0） |
| 预算 | epochs≤300，patience 30，batch 256，lr 0.0001，wd 0.0001，clip 1.0 |
| 标准化 | 仅用 train split 拟合（raw mean [64.07, 64.13]，gauge mean [64.08, 64.12]） |
| seeds | [0, 1, 2] |

| 实验 | 空间 | 损失 | 参数量 | 表示空间 RMSE | 物理 RMSE | Hausdorff | 越界率 | best epochs |
|---|---|---|---|---|---|---|---|---|
| gauge_phys | gauge | phys | 9.64 M | 0.8554 σ | 9.749 px | 12.78 | 0.00% | [15, 10, 6] |
| gauge_rep | gauge | repr | 9.64 M | 0.2254 σ | 1.847 px | 4.03 | 0.00% | [164, 188, 203] |
| raw_rep | raw | repr | 9.64 M | 0.0192 σ | 0.446 px | 0.66 | 0.53% | [297, 176, 161] |

**读法**

1. `raw_rep` 与 `gauge_rep` 的表示空间 MSE **不可直接比较**（不同尺度/不同目标），真正的对照是物理 RMSE 那一列。
2. 三个实验的参数量完全相同（同一个 denoiser，仅把 t 固定为 0），因此差距不能归因于容量。
3. **`gauge_phys` 在本轮是失败/退化实验，不能当作公平对照**：三个 seed 的最优 epoch 只有 [15, 10, 6]，且物理误差几乎相同（9.749 px，seed 间 std 见上表），这是典型的退化解（预测被 `F_P` 压向多边形中心），不是"物理损失更好或更差"的证据。结论只能写成：**直接对潜变量施加物理空间损失、在当前优化设置下没有收敛到有效解**，需要专门的参数化/学习率/初始化设计才能回答该问题，本轮不做进一步调参。
4. 与旧报告的"天花板"相比：旧实验用的回归头只有 ~0.6 M 参数（denoiser 的 6%），容量不匹配，本轮已修正为**完全相同**的架构；因此本表的 raw/gauge 差距（0.45 vs 1.85 px）才是"表征难度"的干净测量。

## 5. Phase 4：对齐分解（重算）

| method | raw | translation | rigid | similarity | 旋转(均值/p95) | 相似缩放(中位/rms dev) | 质心 | 尖端角(mod72°) |
|---|---|---|---|---|---|---|---|---|
| gauge | 1.859 | 1.826 | 1.825 | 1.650 | 0.20/0.52° | 0.960/0.076 | 0.31 px | -0.09° |
| raw | 0.496 | 0.367 | 0.322 | 0.092 | 0.68/1.92° | 1.001/0.035 | 0.28 px | -0.15° |
| raw_projection | 0.496 | 0.367 | 0.322 | 0.092 | 0.68/1.92° | 1.001/0.035 | 0.28 px | -0.15° |

注意（规范 §4 要求）：**不再使用"旋转误差占比"这种说法**。`1 − aligned/raw` 只是"某类对齐后的误差下降比例"，不是可加分解；四种误差与各个分量分别列出。所有 Kabsch 旋转均满足 det(R)=+1（测试 `test_reflection_is_not_absorbed` 覆盖了镜像案例）。

关键读数：

- **raw**：相似对齐后残差降到 ~0.09 px，说明它的误差几乎全部是**位置 + 尺度 + 极小旋转**，而不是形状；
- **gauge**：相似对齐后仍有 ~1.65 px，且相似缩放中位 0.96（**系统性缩小约 4%**），说明 Gauge 的误差是**尺度偏差 + 残余形状**，而非旋转。这一"向均值收缩"与潜空间目标的强非线性（外侧尾部长）一致，但本轮**不做因果断言**——只报告测量到的偏差方向与量级。

## 6. Phase 5：噪声调度一致性

- 训练前向 `q_sample` 使用**截断后**的 ᾱ（`abar_min = 0.001`，截断 21 步，t ≥ 979）；DDIM 只用 ᾱ，因此与训练前向一致；
- DDPM posterior 系数由**未截断**的 `betas` 推导 → 在截断区不再等于精确后验（截断区内 code 的 β 最大 0.999，而 ᾱ 隐含的有效 β̃ 最大 0.066）；
- 但把 posterior 全部替换为 NaN 后 DDIM 结果逐位相同（`True`）→ **不影响本轮**；
- 因此本轮不改训练定义、不换 schedule 评估旧权重。详见 `noise_schedule_audit.md`。

## 7. 是否需要重新训练（按方案 §8 的决策规则）

| 情况 | 是否命中 | 依据 |
|---|---|---|
| A：DDIM 修复后旧 checkpoint 明显改善 | **否** | Δ ≤ +0.022 px（raw 50 步），且方向略差 |
| B：修复无改善但回归显示 Gauge 表征可准确学习 | **无法判定** | 本轮`gauge_phys` 退化（9.749 px、最优 epoch [15, 10, 6]），因此"物理损失能否让潜空间表达学到更准"这一问**没有**得到答案；`gauge_rep` 只能说明潜空间 MSE 目标下的表现 |
| C：容量匹配后 Gauge 回归仍有明显物理误差 | **命中** | 1.847 px vs raw 0.446 px（容量完全相同） |
| D：训练 schedule 与推理 schedule 不一致 | **否**（对本轮 DDIM） | 见 §6 |

**结论：本轮不触发重新训练，但也不是"已经定位完毕"。**

- 命中情况 C：容量匹配后，Gauge 表征下的确定性回归仍比 Raw 差约 4 倍，说明**表征/目标本身**是主要瓶颈，单纯加预算重训当前配置不会改变这个量级；
- 情况 B 未能判定：物理空间损失实验退化了，因此**不能**据此说"表征可以准确学习、只是扩散去噪没学好"；
- 因此下一步的**最小**动作是：先做一个能稳定收敛的替代目标实验（例如对潜变量做尺度归一化 / 对 `(1−g)` 重加权 / 用 v-或 x0-参数化），在**小规模回归探针**上验证表征可学性，再决定是否重训 DDPM。这些都需要用户批准后才能执行。

## 8. 对上一轮结论的更正（必须显式记录）

| 上一轮的说法 | 本轮实测/更正 |
|---|---|
| 潜变量 \|z\| 达 100–370 px、靠墙可达 10⁴–10⁵，动态范围 4–5 个数量级 | 那是**绝对** \|z\| 与**边界人造探针**混用；训练目标上中心相对的径向增益仅 2.01（最大 6.66） |
| 误差的 76–80% 来自整体旋转 | 那是把**平移+旋转+缩放**合并成一个"相似变换"后归因给旋转；分开测量后旋转只有 0.68°，主因是质心平移与**尺度**；且 `1−aligned/raw` 本就不是可加分解 |
| 回归"天花板" 0.46 / 1.93 px | 旧回归头只有约 0.6 M 参数（denoiser 的 6%）；容量匹配后为 0.446 / 1.847 px（仍差距明显，但绝对数值已不同） |
| DDIM 采样器已用"oracle denoiser"验证正确 | 该测试对索引偏移**不敏感**（完美 ε 下 x̂0 恒等于真值）；本轮补了对手算 schedule 的单步公式测试，才暴露偏移 |

## 9. 复现命令

```powershell
$env:PYTHONPATH="."
python -m pytest experiments/gauge_polygon_star/tests -q          # 100 passed
python -m experiments.gauge_polygon_star.repair.inventory        # Phase 0
python -m experiments.gauge_polygon_star.repair.ddim_sweep       # Phase 1
python -m experiments.gauge_polygon_star.repair.latent_geometry  # Phase 2
python -m experiments.gauge_polygon_star.repair.regression       # Phase 3
python -m experiments.gauge_polygon_star.repair.procrustes       # Phase 4
python -m experiments.gauge_polygon_star.repair.schedule_audit   # Phase 5
python -m experiments.gauge_polygon_star.repair.report           # 生成本文件
```

## 10. 文件清单

```text
outputs/repair_no_retrain/
├── checkpoint_inventory.csv / run_manifest.json      Phase 0
├── ddim_repaired/{sampling_sweep.csv, sampling_sweep_summary.csv,
│                  paired_summary.json, plots/}        Phase 1
├── latent_analysis/{latent_geometry_per_sample.csv,
│                   latent_geometry_summary.json,
│                   boundary_stress.csv, plots/}       Phase 2
├── regression/{regression_runs.csv, regression_history.csv,
│              regression_summary.json, plots/}        Phase 3
├── procrustes/{per_sample.csv, summary.json, plots/}   Phase 4
├── noise_schedule_audit.md / schedule/                 Phase 5
└── REPORT.md                                          本文件
```

旧结果（`outputs/gauge_polygon_star/**`）保持只读、未被覆盖。
