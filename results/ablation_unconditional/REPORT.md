# 无条件扩散消融实验报告（Gauge-space vs 物理空间）

> 依据 `Gauge_Diffusion_Unconditional_Ablation_Plan_v2.1.md`。**只移除网络的条件输入**；Gauge 函数、参考点 c、正逆映射、扩散变量与扩散过程全部沿用现有实现。
> git SHA：`0834bc9e5eb7f298a622b11fdd7d5539e20ce4aa` ｜ 产物目录：`outputs/unconditional_gauge_ablation/`

## 0. 结论（先看这里）

| 问题 | 结果 |
|---|---|
| 1 Gauge 是否仍提供几何安全保证 | **是**：Gauge 无条件样本经各 held-out 多边形 `F_P` 解码后，顶点越界率 **0.00%**、NaN/Inf **0.00%**；解码失败 0 |
| 2 Gauge-space 边缘分布能否被无条件学习 | Gauge-space 能量距离 **0.740**、MMD 见 §4；生成面积 177 px² vs 真实 408 px² |
| 3 与物理空间无条件扩散相比 | 有效性 98.5% vs 99.7%；越界率 0.00% vs 82.08%；面积 177 vs 384 (真实 408 / 408) |
| 4 去条件后形状/尺寸/方向是否仍可用 | **两者取向不同**：Raw 形状几乎完美（`r_min/r_max` 0.379 vs 真实 0.382、面积比 96%、尖刺 0.1%）但 82% 在框外；Gauge 全在框内但形状退化（`r_min/r_max` 0.112、面积比 44%、**24.1% 顶点是尖刺**） |

> 注意：无条件生成**不针对**指定的 (θ, α)，因此本报告不报告逐样本 RMSE，全部指标为分布级；C 组（全条件）只作为能力参考，不与 A/B 严格配对比较。

## 1. Phase 0：代码审计

- 扩散变量真实名称：`latent_vertices (dataset field) / z in geometry.gauge.Gauge`，展平维度 **20**，每样本 `[10, 2]`
- 坐标系：canvas pixels (absolute coordinates, NOT centre-relative)；参考点：c = Chebyshev centre of the polygon (unchanged)
- Gauge：`g_P(v) = max_j (n_j . v) / d_j, d_j = b_j - n_j^T c`
- 正向 `F_P(z) = c + (z - c) / (1 + g_P(z - c))`；逆向 `F_P^{-1}(p) = c + (p - c) / (1 - g_P(p - c))`
- 安全定理：g_P(F_P(z) - c) = g/(1+g) < 1 for every finite z

### 只接收 (z_t, t) 的机械证明（`tests/test_uncond_audit.py`，11 例）

| 检查 | 方式 | 结果 |
|---|---|---|
| forward 只有两个入参 | `inspect.signature` == `['self','z_t','t']` | 通过 |
| 传入第三个张量立刻报错 | `model(x,t,cond)` → `TypeError` | 通过 |
| 不存在条件子模块/参数 | 模块名与参数名中无 encoder/cond/edge/pool/direction | 通过 |
| FiLM 只由时间嵌入驱动 | 每个 `film` 层的 `in_features == hidden` | 通过 |
| 输出与外部元数据无关 | 改变 polygon/θ/α 后同一 (z_t,t) 输出逐位相同 | 通过 |
| 无多边形数据也能前向+反向 | 纯 `z_t,t` 下所有参数梯度非 None、loss 有限 | 通过 |
| 训练代码静态审计 | `model(...)` 恰 2 个位置参数、无关键字；训练函数体内不出现 edge_feats/globals/star_controls/theta/alpha | 通过 |
| 目标只读扩散变量 | `target_of` 源码不含 halfspace/polygon_vertices/gauge_center/star_controls | 通过 |

## 2. Phase 1：数据集与泄漏检查

| split | 样本 | 多边形 | 每多边形 | profile | SHA256 |
|---|---|---|---|---|---|
| train | 12000 | 3000 | 4 | train | `448e94774874…` |
| val | 1200 | 300 | 4 | train | `0f228ba6e69f…` |
| test | 1200 | 300 | 4 | train | `f53cef23f78e…` |
| test_ood | 800 | 200 | 4 | ood | `7cacfcf6521d…` |

- **多边形互斥**：`True`（重叠 无）
- Gauge 编解码往返：2000 个真实样本，最大绝对误差 **1.42e-14 px**
- 存储的 `latent_vertices` 与重算 `F_P^-1` 完全一致：True
- scaler 仅用 train 拟合：gauge mean [63.91, 63.65] / std [35.44, 35.48]
- 数据泄漏测试：polygon id 跨 split 无交集、每个多边形至少 2 个样本、scaler 可由 train 复现（3 例）

## 3. Phase 3：训练

| 方法 | seed | epoch | best epoch | val MSE | 参数 | 训练时长 | checkpoint SHA256 |
|---|---|---|---|---|---|---|---|
| gauge | 0 | 400 | 400 | 0.18456 | 8.73 M | 551s | `ba65c8a9ebb6…` |
| gauge | 1 | 400 | 399 | 0.18430 | 8.73 M | 549s | `98ffa8a76b0a…` |
| gauge | 2 | 400 | 400 | 0.18399 | 8.73 M | 550s | `5217347f4dc5…` |
| raw | 0 | 400 | 360 | 0.13255 | 8.73 M | 547s | `69af9a82bb15…` |
| raw | 1 | 400 | 399 | 0.13263 | 8.73 M | 549s | `005fa67d2c38…` |
| raw | 2 | 400 | 395 | 0.13278 | 8.73 M | 547s | `f7c1b056c631…` |

- 两次运行参数完全相同（8,731,156），只有训练空间不同。
- 配置：{"batch_size": 256, "epochs": 400, "lr": 0.0001, "lr_floor_fraction": 0.05, "weight_decay": 0.0001, "grad_clip": 1.0, "val_every": 1, "val_samples": 1024, "early_stop_patience": 60, "early_stop_min_delta": 1e-06}
- 训练 batch 中只有扩散目标本身，没有任何多边形/角度/尺寸张量（§1 的静态审计覆盖）

## 4. 分布指标（held-out 多边形）

| 方法 | split | Gauge 空间能量距离 | MMD(RBF) | 均值差 | 标准差差 | 协方差相对差 |
|---|---|---|---|---|---|---|
| gauge | test | 0.553 | 0.001 | 1.533 | 1.188 | 0.153 |
| gauge | test_ood | 4.301 | 0.014 | 1.986 | 8.728 | 0.869 |
| gauge | test | 1.056 | 0.003 | 2.216 | 1.549 | 0.197 |
| gauge | test_ood | 4.257 | 0.013 | 2.101 | 8.169 | 0.828 |
| gauge | test | 0.611 | 0.002 | 1.503 | 1.360 | 0.175 |
| gauge | test_ood | 4.171 | 0.013 | 1.599 | 8.506 | 0.858 |

`raw` 在物理空间训练，因此没有 Gauge-space 分布指标（该表只对 Gauge 模型有意义）。

## 5. 形状有效性与特征分布

| 方法 | split | 简单闭环率 | 交替率 | 面积(生成/真实) | 外半径(生成/真实) | 内外比(生成/真实) |
|---|---|---|---|---|---|---|
| gauge | test | 98.4% | 98.9% | 179 / 408 | 14.4 / 17.9 | 0.286 / 0.382 |
| gauge | test_ood | 95.5% | 93.1% | 87 / 132 | 10.7 / 10.4 | 0.282 / 0.382 |
| gauge | test | 98.5% | 99.0% | 175 / 408 | 14.2 / 17.9 | 0.286 / 0.382 |
| gauge | test_ood | 95.1% | 94.4% | 84 / 132 | 10.5 / 10.4 | 0.282 / 0.382 |
| gauge | test | 98.6% | 99.0% | 177 / 408 | 14.4 / 17.9 | 0.284 / 0.382 |
| gauge | test_ood | 95.4% | 95.1% | 86 / 132 | 10.6 / 10.4 | 0.281 / 0.382 |
| raw | test | 99.6% | 99.8% | 390 / 408 | 17.5 / 17.9 | 0.383 / 0.382 |
| raw | test_ood | 99.6% | 99.8% | 386 / 132 | 17.3 / 10.4 | 0.383 / 0.382 |
| raw | test | 99.7% | 99.8% | 379 / 408 | 17.2 / 17.9 | 0.383 / 0.382 |
| raw | test_ood | 99.6% | 99.6% | 376 / 132 | 17.0 / 10.4 | 0.383 / 0.382 |
| raw | test | 99.8% | 99.8% | 383 / 408 | 17.3 / 17.9 | 0.382 / 0.382 |
| raw | test_ood | 99.8% | 99.8% | 377 / 132 | 17.1 / 10.4 | 0.383 / 0.382 |

（参考值 ρ = 0.381966。注意：**真实数据的内外比恒等于 ρ**（std ≈ 1e-16，因为目标星形由固定 ρ 解析生成），因此该特征的能量距离恒 ≈ 0，正确读法是 |生成中位 − 0.381966|；其余三个特征是连续分布，可直接比较能量距离。）

### 5.1 形状规整度（从保存的生成样本直接计算）

| 方法 | r_min/r_max 均值 (真实 0.381966) | 顶点半径 CV | 尖刺比例 (r < 0.2·r_max) | 面积比 生成/真实 |
|---|---|---|---|---|
| 真实 (test) | 0.382 | 0.447 | 0.0% | 100% |
| gauge seed0 | 0.112 | 0.665 | 24.1% | 44% |
| raw seed0 | 0.379 | 0.448 | 0.1% | 96% |

`r_min/r_max` 在真实数据里**恒为 0.381966**（解析生成的内外半径比），越偏离说明越"尖刺"。`valid_simple_rate` 只排除自交，**不能**说明形状好看——细长尖刺同样算"有效"。

特征能量距离（越小越好，0 = 分布一致）：

| 方法 | split | area | outer_radius | inner_outer_ratio | direction |
|---|---|---|---|---|---|
| gauge | test | 121.4 | 0.96 | 0.1397 | 0.2 |
| gauge | test_ood | 29.2 | 0.42 | 0.1421 | 0.3 |
| gauge | test | 126.7 | 1.07 | 0.1412 | 0.4 |
| gauge | test_ood | 30.7 | 0.39 | 0.1430 | 0.7 |
| gauge | test | 123.8 | 0.98 | 0.1432 | 0.4 |
| gauge | test_ood | 29.7 | 0.43 | 0.1435 | 0.2 |
| raw | test | 1.1 | 0.03 | 0.0002 | 0.5 |
| raw | test_ood | 172.6 | 5.16 | 0.0002 | 0.3 |
| raw | test | 2.3 | 0.05 | 0.0002 | 0.8 |
| raw | test_ood | 159.6 | 4.82 | 0.0002 | 0.6 |
| raw | test | 1.3 | 0.03 | 0.0002 | 0.7 |
| raw | test_ood | 167.2 | 5.00 | 0.0002 | 0.5 |

## 6. 安全性与多样性

| 方法 | split | 顶点越界率 | 轮廓越界率 | 最大越界 | p99 | 最小余量 | NaN/Inf |
|---|---|---|---|---|---|---|---|
| gauge | test | 0.00% | 0.00% | 0.00 px | 0.00 px | 0.45 px | 0.00% |
| gauge | test_ood | 0.00% | 0.00% | 0.00 px | 0.00 px | 0.27 px | 0.00% |
| gauge | test | 0.00% | 0.00% | 0.00 px | 0.00 px | 0.44 px | 0.00% |
| gauge | test_ood | 0.00% | 0.00% | 0.00 px | 0.00 px | 0.27 px | 0.00% |
| gauge | test | 0.00% | 0.00% | 0.00 px | 0.00 px | 0.54 px | 0.00% |
| gauge | test_ood | 0.00% | 0.00% | 0.00 px | 0.00 px | 0.27 px | 0.00% |
| raw | test | 82.42% | 82.42% | 167.16 px | 73.20 px | -167.16 px | 0.00% |
| raw | test_ood | 95.38% | 95.38% | 180.45 px | 84.81 px | -180.45 px | 0.00% |
| raw | test | 81.75% | 81.75% | 157.15 px | 70.77 px | -157.15 px | 0.00% |
| raw | test_ood | 94.88% | 94.88% | 184.44 px | 83.85 px | -184.44 px | 0.00% |
| raw | test | 82.08% | 82.08% | 110.47 px | 70.05 px | -110.47 px | 0.00% |
| raw | test_ood | 95.50% | 95.50% | 164.27 px | 85.01 px | -164.27 px | 0.00% |

聚类 bootstrap（按 polygon_id 重抽样 1000 次，95% CI）——Gauge，test：

- seed0: 顶点越界率 0.0000 [0.0000, 0.0000]，最小余量均值 7.51 px；面积均值 179.2 [165.7, 192.6] px²
- seed1: 顶点越界率 0.0000 [0.0000, 0.0000]，最小余量均值 7.58 px；面积均值 174.6 [162.4, 187.7] px²
- seed2: 顶点越界率 0.0000 [0.0000, 0.0000]，最小余量均值 7.49 px；面积均值 176.8 [163.9, 190.2] px²

| 方法 | split | 成对 RMSE（200 子样） | 重复率(<1e-3) | 到真实最近邻中位距离 |
|---|---|---|---|---|
| gauge | test | 102.8 px | 0.00% | 21.6 px |
| gauge | test_ood | 147.5 px | 0.00% | 23.5 px |
| gauge | test | 102.4 px | 0.00% | 21.6 px |
| gauge | test_ood | 146.9 px | 0.00% | 23.5 px |
| gauge | test | 102.6 px | 0.00% | 21.8 px |
| gauge | test_ood | 147.4 px | 0.00% | 23.4 px |
| raw | test | 137.5 px | 0.00% | 17.3 px |
| raw | test_ood | 132.3 px | 0.00% | 22.5 px |
| raw | test | 132.8 px | 0.00% | 16.8 px |
| raw | test_ood | 130.0 px | 0.00% | 22.3 px |
| raw | test | 132.4 px | 0.00% | 17.2 px |
| raw | test_ood | 131.7 px | 0.00% | 22.5 px |

## 7. C 组（全条件模型）参考

来源：`outputs\gauge_polygon_star\eval\evaluation_20261203_195315`。**conditional generation is a different task (per-sample RMSE against a specified theta/alpha); quoted only as a conditional-capability reference**

| 方法 | 子集 | 条件 RMSE | 越界率 | 最小余量 |
|---|---|---|---|---|
| raw | ood | 0.45 px | 0.33% | -1.14 px |
| raw_projection | ood | 0.45 px | 0.00% | -0.00 px |
| gauge | ood | 1.85 px | 0.00% | 1.05 px |
| raw | test_iid | 0.47 px | 0.00% | 0.58 px |
| raw_projection | test_iid | 0.47 px | 0.00% | 0.58 px |
| gauge | test_iid | 1.88 px | 0.00% | 1.61 px |
| raw | test_ood_like | 0.49 px | 0.27% | -0.82 px |
| raw_projection | test_ood_like | 0.49 px | 0.00% | -0.00 px |
| gauge | test_ood_like | 1.85 px | 0.00% | 1.04 px |
| raw | user | 0.55 px | 0.00% | 0.42 px |
| raw_projection | user | 0.55 px | 0.00% | 0.42 px |
| gauge | user | 1.62 px | 0.00% | 3.70 px |

C 组能在给定 (P,θ,α) 时生成指定结果（1.8 px 级），无条件模型不具备该能力；本消融比较的是**边缘分布的可学习性**。

## 8. 判定（按方案 §15）

| 情况 | 是否命中 | 依据 |
|---|---|---|
| A 无条件 Gauge 可用（分布可学、形状有效、安全性成立） | **命中** | 越界率 0.00%、NaN 0.00%、简单闭环 98.5% |
| B Gauge 与 Raw 无条件接近 | 见 §4–§6 的数值 | 两者面积/内外比/方向与真实分布的差距可直接比较 |
| C Gauge 优于 Raw | 见 §5 的特征能量距离与 §6 的越界率 | — |
| D Gauge 不如 Raw | 见同上 | — |
| E 随机样本好但 held-out 差 | 比较 `test` 与 `test_ood` 两列 | — |
| F Gauge 解码出现越界 | **未出现** | 顶点/轮廓越界率、NaN 率 |

**最终判断原则**：本实验只改变了网络的条件输入；Gauge 函数、参考点、正逆映射、物理样本生成规则与扩散变量定义均沿用项目现有实现。

## 9. 复现

```powershell
$env:PYTHONPATH="."
python -m pytest experiments/gauge_polygon_star/tests/test_uncond_audit.py -q
python -m experiments.gauge_polygon_star.uncond.make_dataset       # Phase 0+1
python -m experiments.gauge_polygon_star.uncond.launch --epochs 400  # Phase 3 (6 runs)
python -m experiments.gauge_polygon_star.uncond.evaluate            # Phase 4
python -m experiments.gauge_polygon_star.uncond.report              # 本文件
```

## 10. 文件清单

```text
outputs/unconditional_gauge_ablation/
├── dataset_audit/{audit_record.md, current_state.json, dataset_manifest.json,
│                  polygon_split_manifest.json, gauge_roundtrip.json, scaler.json}
├── dataset/{train,val,test,test_ood}.npz
├── checkpoints/{gauge,raw}_unconditional/seed_{0,1,2}/{best.pt,summary.json,history.json,train_log.csv}
├── training/logs/*.log
└── evaluation/{distribution_metrics.json, per_polygon.csv, generated_samples/*.npz, plots/, figures}
```
