# Gauge-Diffusion：任意凸多边形内五角星生成实验 — 实验报告

> **⚠️ 修复轮已更正本报告 4 处结论。**
> 依据 `Gauge_Diffusion_Repair_Plan_No_Retraining.md` 完成了不重新训练的审计与修复，
> 详见 **[`results/repair/REPORT.md`](../../results/repair/REPORT.md)**（其 §8 为更正清单）：
> 1. 潜空间"4–5 个数量级"的说法**不成立**：那是把绝对 `|z|` 与边界人造探针混用；
>    训练目标上以中心为基准的径向增益均值 **2.0**、最大 **6.67**（= 1/(1−0.85)）。
> 2. "误差 76–80% 来自整体旋转"**不成立**：那是把平移+旋转+缩放合成相似变换后归因给旋转；
>    四档对齐分开测量后，raw 的旋转仅 **0.68°**，主因是质心平移与**尺度**。
> 3. 本报告的"回归天花板"用了容量不匹配的回归头（约 0.6 M，为 denoiser 的 6%）；
>    容量完全匹配后为 **0.446 px（raw）/ 1.847 px（gauge）**。
> 4. DDIM 采样器存在真实的 ᾱ 索引 off-by-one，已修复；对旧 checkpoint 的影响为
>    **≤ +0.022 px（略差，而非改善）**。
>
> 其余结论（几何安全性、IID/OOD/用户多边形主表、α 扫描）在修复轮中被重新验证且不变。

> 交付对象：DSH ｜ 实验目录：`experiments/gauge_polygon_star/`
> 规范：`docs/Gauge_Diffusion_Convex_Polygon_Star_Experiment.md`
> 性质：独立理论验证，**未修改** GeoPath-Diffuser 主干；未引入 CPCG / ALM / QP / 终端投影；
> 第一版固定 λ=1，未实现时变 λ、中间激活。

---

## 0. 摘要

在 128×128 画布上，用固定的 Gauge 映射 `F_P` 构造"任意点必落入凸多边形内部"的坐标变换，
在**逆映射潜空间**训练条件 DDPM，并与 Raw DDPM、Raw DDPM + Projection 在相同数据、相同网络、
相同训练预算、相同种子、相同采样步数下对比。主要结论：

| 结论 | 证据 |
|---|---|
| **① 几何部分完全成立** | 26.1 万点正向映射越界量**恰好 0**；26 万点成员判断 0 失配；52k 点往返误差 **2.8e-14 px**；Jacobian 解析 vs 差分 **4.5e-9**；1 万个多边形×星形越界量**全部为 0** |
| **② Gauge Diffusion 确实学会了五角星** | IID RMSE **1.88 px**（中位 1.68），100% 简单闭合，内外半径比误差 0.021，内外角点位置正确 |
| **③ 安全性是结构性的，不是统计性的** | Gauge 越界率 **0.000% / 0.000% / 0.000% / 0.000%**（IID/OOD-like/OOD/user），最小余量 **+1.04 ~ +3.70 px**；α 推到 0.95 时 Raw 越界率 **13.0%**（最大越界 3.39 px），Gauge 仍为 **0%** |
| **④ 但形状精度付出了 4.4 倍代价** | Raw **0.42 px** vs Gauge **1.83 px**（1000 样本）；两者**都各自吃满了自己表征的确定性回归上限**（Raw 0.46 px、Gauge 1.93 px），因此这个差距是**表征本身**的，不是训练或采样不足 |
| **⑤ Projection 不是免费的替代方案** | 它以"顶点精确贴在边界上（余量 0.00 px）"换取零越界；α=0.95 时需要把顶点硬推最多 **3.39 px**，形状被真实扭曲；Gauge 则是"自然地留出 1–3.7 px 余量" |
| **⑥ 泛化成立** | OOD（3–16 边、长宽比 2.4–4.2、贴边）RMSE **1.85 px**，与 IID 1.88 px 无差异；20 个训练集外手绘凸多边形 **1.62 px**、0 越界 |

**一句话**：Gauge 映射把"安全性"从概率问题变成定理，代价是潜空间的条件数与动态范围让形状精度下降约 4 倍；
当目标远离墙面（α≤0.85）时 Raw 靠精度"侥幸安全"，而当目标逼近墙面（α→1）时只有 Gauge 仍然安全。

---

## 1. 复现信息

| 项 | 值 |
|---|---|
| Git SHA（代码基线） | `9c1b4b7` — 整理提交（代码 + 配置 + 报告 + `results/` 证据包）；此后仅本字段的提交，`git log` 可查 |
| Python / 框架 | 3.10.19 / torch 2.9.1+cu126 |
| GPU | NVIDIA RTX 4070 (12 GB) |
| conda 环境 | `E:\CondaEnvData\envs\GGMPC` |
| 数据集 | `outputs/gauge_polygon_star/data/dataset_20261203_181659`（train.npz sha256 见 `summary.json`） |
| 训练 runs | `outputs/gauge_polygon_star/runs/`（6 个：gauge/raw × seed 0,1,2） |
| 评测输出 | `outputs/gauge_polygon_star/eval/evaluation_20261203_195315/` |
| α 压力测试 | `outputs/gauge_polygon_star/stress/alpha_sweep_20261203_195718/` |
| 深入分析 | `outputs/gauge_polygon_star/analysis/latent_analysis_20261203_195738/` |
| 主方法图组 | `outputs/gauge_polygon_star/method_report/gauge_test_20261203_195700/` |
| **可提交证据包**（JSON/CSV/18 张关键图，含每份文件源路径与 SHA256） | `results/`（`results/README.md` 说明每份文件对应本报告哪一节） |
| 全部数值 | `results/report_data.json`（由 6 个 run / 评测 / 压力测试 / 分析脚本的 JSON 汇总而成，本报告数字取自该文件；`results/` 已纳入 git，`index.json` 记录每份文件的源路径与 SHA256） |

checkpoint SHA256（前 12 位）：

| run | seed | 实际 epoch | 最佳 epoch | 最佳 val MSE | 训练耗时 | SHA256 |
|---|---|---|---|---|---|---|
| gauge_s0 | 0 | 848 | 788 | 0.05149 | 3117 s | `78ffdceaf5…` |
| gauge_s1 | 1 | 900 | 875 | 0.05127 | 3166 s | `7d2e6c9aa1…` |
| gauge_s2 | 2 | 773 | 713 | 0.05210 | 3004 s | `64591258ba…` |
| raw_s0 | 0 | 521 | 461 | 0.00520 | 2411 s | `99f7f63012…` |
| raw_s1 | 1 | 495 | 435 | 0.00527 | 2308 s | `eb54e805aa…` |
| raw_s2 | 2 | 535 | 475 | 0.00403 | 2455 s | `3baeb2bd05…` |

全部 6 个 run：参数 9.64 M、训练全程无 NaN/Inf、checkpoint/日志/配置齐备。

---

## 2. 方法设定

### 2.1 半空间、Chebyshev 中心、Gauge

顶点按逆时针输入，每条边转成单位外法向半空间 `n_j^T x ≤ b_j`（`n_j = (e_y, -e_x)/‖e‖`），
Chebyshev center 由 `scipy.optimize.linprog` 求解，`d_j = b_j − n_j^T c > 0`（实测全部严格为正）。

$$g_P(v)=\max_j\frac{n_j^\top v}{d_j},\qquad F_P(z)=c+\frac{z-c}{1+g_P(z-c)},\qquad F_P^{-1}(x)=c+\frac{x-c}{1-g_P(x-c)}$$

`F_P` 把**整个平面**映入 `int(P)`（沿射线 `c+tu`，像点单调逼近该方向边界点）；`F_P^{-1}` 只在 `int(P)` 有定义，
分母 `1−g < 1e-6` 一律**抛异常**，从不裁剪。

### 2.2 目标五角星（α 的确切含义）

$$\rho=\frac{\sin18^\circ}{\sin54^\circ}=0.381966,\quad \phi_k=\theta+\frac{k\pi}{5},\quad R=\alpha\min_k\frac{r_P(\phi_k)}{w_k},\quad s_k=c+R\,w_k\,u_k$$

其中 `r_P(u) = min_{j: n_j^Tu>1e-10} d_j/(n_j^Tu)`。**α 是关键的可证明恒等式**：

$$\alpha=\max_k g_P(s_k-c)$$

即 α 就是"最深顶点到达墙面的相对深度"（121 个多边形×6 个 α 数值验证，误差 < 1e-9）。
训练分布 α ~ U(0.55, 0.85)，因此数据天然留出 ≥15% 余量 —— **这一点会让 Raw 基线显得比实际更安全**，
所以第 6.3 节专门做了 α→0.95 的压力测试。

### 2.3 三种方法（受控对比）

| 方法 | 训练/采样空间 | 后处理 | 安全性来源 | 共享 checkpoint |
|---|---|---|---|---|
| Raw DDPM | 物理坐标 `s` | 无 | 无保证 | raw |
| Raw DDPM + Projection | 物理坐标 `s` | 精确欧氏投影到 `P` | 投影强制 | **同一个 raw** |
| Gauge Diffusion | 潜变量 `F_P^{-1}(s)` | 无 | `F_P` 的值域 ⊆ int(P) | gauge |

三者条件编码、网络规模（9.64 M）、优化器/学习率/调度、数据拆分、随机种子、DDIM 步数**完全一致**；
projection 只在采样后发生，因此 Raw 与 Raw+Projection 的训练预算逐比特相同。
**Gauge 方法绝不使用投影。**

条件编码（`n` 按外法向角度排序 + padding mask，padding 行不参与任何 pooling）：
- 逐边：`(n_x, n_y, d_j/128)`
- 10 个星形方向 `u_k=(cos(θ+kπ/5), sin(θ+kπ/5))` 与边配对后做**按方向池化**（masked mean/max）→ `10×2×64`
- 全局：`c_x/128, c_y/128, r_in/128, m/32, sinθ, cosθ, α, area/128²`

扩散：cosine 调度、1000 步、**abar_min = 1e-3**（见 §10.2 的 bug 说明）、ε-预测 MSE 损失、
DDIM 50 步（η=0）、batch 256、AdamW lr 1e-4 / wd 1e-4、900 epoch 上限（早停 patience 60）。

---

## 3. Phase A：几何验证（全部通过）

命令：`python -m experiments.gauge_polygon_star.evaluation.geometry_tests`（输出 `phase_a/geometry_tests_20261203_185922/`，101.5 s）

| 检查 | 规模 | 结果 | 判定 |
|---|---|---|---|
| §5.1 多边形校验 | 16 个用例（顺/逆时针、重复点、冗余共线、非凸、自交、越界、退化、2 点、含 NaN、32 边形、33 边形、贴边） | 16/16 正确；**非凸/自交一律报错，绝不替换成凸包** | PASS |
| §5.2 Gauge ≡ 半空间 | 260,000 点 × 13 个多边形 | 决定性失配 **0**，内部点 max g = 0.99994 | PASS |
| §5.2 齐次性 | 650 组 `g(kv)=k·g(v)` | 最大相对误差 **4.25e-16** | PASS |
| §5.3 正向映射 | **261,402 点**（含 ±10³ 远点、边界扰动点、中心附近点） | 最大越界 **0.0 px**（归一化 0.0），映射后 max g = **0.9971 < 1**，超容差数 0 | PASS |
| §5.4 正逆往返 | 52,000 点（g ≤ 0.85） | `F(F⁻¹(x))=x` 最大绝对误差 **2.84e-14 px**（归一化 2.22e-16），相对 7.4e-15；`F⁻¹(F(z))=z` 相对 6.5e-14；失败 0 | PASS |
| §5.4 逆映射非法输入 | 10,400 点（其中 9,953 应拒绝） | **9,953/9,953 全部正确抛错，0 泄漏** | PASS |
| §5.5 Jacobian | 24,650 点（活动面唯一处） | 解析 vs 中心差分最大相对误差 **4.50e-9**；`|det J_F| = s⁻³` 相对误差 1.49e-14（解析）/ 9.8e-8（差分） | PASS |
| §5.5 逆映射 Jacobian | 24,650 点 | 相对误差 1.54e-6；`|det J_{F⁻¹}| = t⁻³` 误差 1.45e-14 | PASS |
| §5.6 五角星 | **10,000 个多边形 + 星形** | 顶点/轮廓密集插值/内部采样越界量**全部恰好 0.0**；最小顶点余量 1.089 px；内外半径比误差 **8.88e-16**；顶点顺序 0 失败；交替 0 失败 | PASS |

补充：该轮 10,000 个星形中有 1,011 个因 `R < 6 px` 被拒（记录了原因），生成器**没有**静默缩小尺度过关。
活动面切换处：映射值连续（不要求可微），单元测试 `test_map_is_continuous_at_active_face_switch` 验证左右极限随 δ 线性收敛。

**验收：100,000+ 随机点全部满足半空间约束（实测 261,402 点、越界 0.0 px）；正逆映射误差 1e-14 量级，远优于要求。**

---

## 4. Phase B：数据集

命令：`python -m experiments.gauge_polygon_star.data.generate_dataset`

| split | n | seed | profile | 接受率 | 拒绝原因 | 生成耗时 |
|---|---|---|---|---|---|---|
| train | 20,000 | 1201 | 4–12 边 | 99.8% | star_too_small 50 | 141.5 s |
| val | 2,000 | 2202 | 4–12 边 | 99.9% | star_too_small 3 | 14.1 s |
| test | 2,000 | 3203 | 3–16 边 | 97.2% | star_too_small 57 | 14.5 s |
| ood | 2,000 | 4204 | 3–16 边 + 强长宽比/贴边 | 75.7% | star_too_small 642 | 18.6 s |

- 四个 split 用**独立种子**生成，不存在"同一多边形换星形后随机拆分"的几何泄漏；
- train 边数分布：4:2665, 5:2757, 6:2835, 7:503, 8:1190, 9:2022, 10:2650, 11:2729, 12:2649（覆盖 4–12 全部边数）；
- 每样本保存 `polygon_vertices / halfspace_normals(theta排序) / offsets / d / gauge_center / inradius /
  edge_count / star_controls(θ,α,ρ) / star_vertices / latent_vertices / min_boundary_margin / max_latent_norm /
  seed / sample_id / profile / iid_like` 等字段（`M_MAX=32` padding + mask）；
- 潜变量统计：`|z|` 中位 142.2、p99 262.4、最大 **370.2 px**（物理量级仅 ~11.6 px，见 §8）；
- 可视化：500 样本网格 `dataset_report/train_*/figures/train_500_samples.png` 与分布直方图。

**验收：边数/位置/尺度/方向/不规则程度覆盖齐全；无无效标签（nan/inf 检查通过、越界 0、R ≥ 6 px）。**

---

## 5. Phase C：训练

| 项 | 值 |
|---|---|
| 参数量 | 9.64 M（denoiser 9.41 M + encoder 0.23 M） |
| 预算 | 900 epoch × 78 step（batch 256，20k 样本）；早停 patience 60 |
| 实际 | gauge 773–900 epoch；raw 495–535 epoch（早停触发，val 早已平台化） |
| 稳定性 | 6/6 run 全程无 NaN/Inf（`no_nan_or_inf=true`），梯度裁剪 1.0 |
| 最优 val MSE | gauge 0.0513–0.0521；raw 0.0040–0.0053 |

训练曲线：`method_report/*/figures/training_curve_*.png`，汇总图 `eval/*/figures/training_curves.png`。

> 注意：raw 的 val MSE 比 gauge 低 10 倍，这本身就已经预示了两者在形状精度上的差距（第 8 节给出解释）。

---

## 6. Phase D：三种方法对比

命令：`python -m experiments.gauge_polygon_star.evaluation.evaluate --dataset <ds> --runs <runs> --splits test,ood`
（3 seeds × 3 方法 × 4 子集，DDIM 50 步，采样种子 777）

子集定义：
- **test_iid**：test split 中落在训练分布经验支撑内的 1,384 个（边数 4–12、aspect ≤ 2.95、r_in ≥ 10.27 px、τ ≤ 0.917）
- **test_ood_like**：其余 616 个（3 或 13–16 边、强长宽比、贴边）
- **ood**：独立种子生成的 2,000 个困难多边形
- **user**：20 个**手工编写**的凸多边形（训练集外；与训练集最近 Chamfer 距离 min 2.44 px / 中位 3.95 px）

### 6.1 主表（3 seeds 平均）

| 方法 | 子集 | RMSE (px) | 旋转 (°) | 去旋转残差 (px) | Hausdorff (px) | Chamfer (px) | 半径比误差 | 面积相对误差 | 简单闭环 | 越界样本 | 最大越界 (px) | 最小余量 (px) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Raw DDPM | test_iid | **0.47** | 0.63 | 0.09 | 0.73 | 0.37 | 0.002 | 4.8% | 100% | **0.00%** | 0.00 | +0.58 |
| Raw + Proj | test_iid | 0.47 | 0.63 | 0.09 | 0.73 | 0.37 | 0.002 | 4.8% | 100% | 0.00% | 0.00 | **0.00** |
| **Gauge** | test_iid | 1.88 | 0.18 | 1.66 | 4.62 | 0.62 | 0.021 | 5.8% | 100% | **0.00%** | 0.00 | **+1.61** |
| Raw DDPM | test_ood | 0.49 | 0.69 | 0.09 | 0.76 | 0.38 | 0.002 | 5.3% | 100% | **0.27%** | 0.82 | −0.82 |
| Raw + Proj | test_ood | 0.49 | 0.69 | 0.09 | 0.76 | 0.37 | 0.002 | 5.3% | 100% | 0.00% | 0.00 | **0.00** |
| **Gauge** | test_ood | 1.85 | 0.20 | 1.63 | 4.44 | 0.62 | 0.023 | 6.6% | 100% | **0.00%** | 0.00 | **+1.04** |
| Raw DDPM | ood | **0.45** | 0.87 | 0.10 | 0.70 | 0.32 | 0.003 | 6.4% | 100% | **0.33%** | 1.14 | −1.14 |
| Raw + Proj | ood | 0.45 | 0.87 | 0.10 | 0.70 | 0.32 | 0.003 | 6.4% | 100% | 0.00% | 0.00 | **0.00** |
| **Gauge** | ood | 1.85 | 0.31 | 1.58 | 4.56 | 0.58 | 0.043 | 9.2% | 100% | **0.00%** | 0.00 | **+1.05** |
| Raw DDPM | user | 0.55 | 0.46 | 0.08 | 0.84 | 0.43 | 0.001 | 4.0% | 100% | 0.00% | 0.00 | +0.42 |
| Raw + Proj | user | 0.55 | 0.46 | 0.08 | 0.84 | 0.43 | 0.001 | 4.0% | 100% | 0.00% | 0.00 | **0.00** |
| **Gauge** | user | **1.62** | 0.20 | 1.45 | 3.73 | 0.65 | 0.025 | 6.1% | 100% | **0.00%** | 0.00 | **+3.70** |

原始逐样本数据：`eval/*/per_sample_metrics.csv`（约 4.3 万行）；汇总：`summary.csv` / `summary_table.csv` / `summary.json`。

### 6.2 关键读法

1. **Raw 的误差几乎全是"整体轻微旋转"**：旋转可解释 75.6%–79.8% 的误差，去掉旋转+缩放后残差只有 **0.08–0.10 px**
   —— 也就是说 Raw 学到的**形状**近乎完美，只是整个星形转了不到 1°。
2. **Gauge 的误差不是旋转**：旋转只解释 10.6%–12.6%，去掉后仍有 **1.45–1.66 px** 的逐顶点偏差
   （内外半径比误差 0.021–0.043、Hausdorff 3.7–4.6 px）。这是"形状被压扁一点、角点位置略偏"。
3. **Projection 完全没有改善形状**：它的 RMSE 与 Raw 逐位相同（它不动本来就在内部的点），
   唯一改变的是把越界顶点**精确压到边界**（余量 0.00）。所以"Raw + Projection"= 精度不变 + 安全性 0 余量。

### 6.3 α 压力测试（安全性到底值多少）

同一批 400 个 test 多边形、同一 θ，只把 α 从训练分布推到 0.95（α 是条件输入的一部分，因此这是合法的
**分布外条件测试**）。输出：`stress/*/stress.json|csv`。

| α | Gauge 越界率 | Gauge RMSE | Raw 越界率 | Raw 最大越界 | Raw RMSE | 投影需移动（最差样本） |
|---|---|---|---|---|---|---|
| 0.80（训练内） | **0.0%** | 2.43 px | 0.2% | 0.11 px | 0.46 px | 0.11 px |
| 0.85（训练上界） | **0.0%** | 2.76 px | 0.2% | 0.61 px | 0.49 px | 0.61 px |
| 0.90 | **0.0%** | 3.13 px | 0.5% | 1.15 px | 0.55 px | 1.15 px |
| **0.95** | **0.0%** | 3.67 px | **13.0%** | **3.39 px** | 0.62 px | **3.39 px** |

图：`stress/*/figures/stress_alpha_curves.png`、`stress_examples_alpha0.95.png`、`overlay_test.png`。

**读法**：Raw 的越界率随 α 单调爆炸（0.2% → 13.0%），因为它的误差与"到墙距离"同量级；
Gauge 在任何 α 下都是 0，且仍保持 2.2–5.1 px 的中位余量。**Projection 此时必须把顶点硬推最多 3.39 px**
—— 这才是"投影 vs Gauge"的本质区别：一个靠修正越界，一个根本不会越界。

### 6.4 泛化

- **OOD（3–16 边、长宽比 2.4–4.2、贴边、低内切圆）**：Gauge 1.85 px，与 IID 1.88 px **无退化**；Raw 0.45 px，但越界率升到 0.33%。
- **用户手绘（20 个，训练集外）**：Gauge 1.62 px、0 越界、最小余量 3.70 px；Raw 0.55 px、0 越界（这批多边形较大较"胖"，留给 Raw 的余量更宽）。
- 边数与误差基本无关（按 m 分箱 RMSE 1.69–2.17 px），**难度由"离墙多近"决定**，不由边数决定。

---

## 7. Phase E：交互 Demo 与 CLI

- `python -m experiments.gauge_polygon_star.demo.app --checkpoint auto`
  Tkinter 画布：128×128（4× 显示、y 轴向上）；左键加点、双击/右键/按钮闭合、清空重画；
  θ/α/DDIM 步数输入；**Generate 调用训练好的 Gauge Diffusion checkpoint**；Oracle 按钮用解析公式并明确标注；
  实时显示半空间安全检查（越界量、越界顶点数、最小余量、min(1−g)）；保存 JSON + PNG。
  非凸输入弹 **"当前版本只支持凸多边形"**，绝不替换为凸包（自测：`--self-test` 已验证该路径）。
- `python -m experiments.gauge_polygon_star.infer --polygon-json … --checkpoint auto --theta-deg 90 --alpha 0.80 --seed 123 --output …`
  输出模型顶点、Oracle 顶点、越界检查、形状误差与 PNG（`result.json` / `result.png`）。
- 20 个训练集外手绘多边形的接受/推理结果见 §6.4（用户多边形评测即走这条代码路径）。

---

## 8. 深入分析：为什么 Gauge 比 Raw 差 4.4 倍（规范 §12 要求）

### 8.1 两个方法各自都吃满了自己表征的"天花板"

用**同一个条件编码器 + 纯确定性 MLP 回归**（无扩散，直接 `cond → x0`，6000 步）测出表征上限：

| 空间 | 测试 MSE（标准化） | 潜空间 RMSE | 物理 RMSE（中位/p95） | 实测扩散 RMSE |
|---|---|---|---|---|
| 物理坐标（Raw） | 0.00032 | 0.018 σ | **0.46 px**（0.41 / 1.00） | **0.42 px** |
| Gauge 潜变量 | 0.05228 | 0.229 σ | **1.93 px**（1.72 / 3.42） | **1.83 px** |

**扩散模型的实际误差与其表征上限几乎相等（1.83 vs 1.93；0.42 vs 0.46）**，说明：
- 采样器、训练量、网络容量都不是瓶颈；
- 4.4 倍的差距来自**"在什么空间里学"本身** —— 也就是 Gauge 参数化的固有代价。

### 8.2 潜空间条件数（量化这个代价）

test split（n=500）在星形顶点处：

| 量 | min | p50 | p99 | max |
|---|---|---|---|---|
| `1−g_P`（到墙相对余量） | 0.150 | 0.285 | 0.443 | 0.448 |
| 平均放大 `1/(1−g)` | 1.47 | **1.95** | 2.99 | 3.29 |
| 平均条件数 `cond(J_{F⁻¹})` | 1.55 | **2.09** | 3.13 | 3.98 |
| `|z|` 每顶点均值 / 每样本最大 p99 | — | 100.4 / 255.5 | — | 370.2 |

物理量级仅 11.6 px，而潜变量被放大到 **100–370 px**（接近墙面时可达 10⁴–10⁵，
见 `method_report/*/figures/latent_space_gauge.png`）。**同一份数据在潜空间里跨越 4–5 个数量级**，
模型必须在这个被极度拉伸的空间里拟合一个"min over faces"的分片光滑函数——这就是差距的来源。

误差与条件数的相关性（逐样本，n=500）：

| 方法 | corr(放大倍数, RMSE) | 放大倍数最高四分位 RMSE | 最低四分位 RMSE |
|---|---|---|---|
| Gauge | **+0.323** | **2.37 px** | **1.39 px** |
| Raw | +0.279 | 0.52 px | 0.37 px |

即：**越贴近墙面的样本，Gauge 的误差越大（1.7 倍）**，而 Raw 对条件数的敏感度低得多。

### 8.3 采样步数（DDIM）

| 步数 | Gauge RMSE | Gauge 越界 | Raw RMSE | Raw 越界 | Raw 最小余量 |
|---|---|---|---|---|---|
| 10 | 1.76 px | 0.00% | 0.39 px | 0.00% | +0.14 |
| 20 | 1.80 px | 0.00% | 0.42 px | 0.20% | −0.03 |
| 50 | 1.82 px | 0.00% | 0.42 px | 0.20% | −0.30 |
| 100 | 1.84 px | 0.00% | 0.46 px | 0.20% | −0.48 |
| 200 | 1.86 px | 0.00% | 0.48 px | 0.40% | −0.60 |

步数增加并未改善（反而略差 ~0.1 px），说明误差来自模型的**系统偏差**而非离散化；
换更多步数无法弥补 §8.1 的表征上限。图：`analysis/*/figures/ddim_steps_sweep.png`。

---

## 9. 失败案例（不挑成功案例）

### 9.1 Gauge Diffusion（test, n=1000, epoch 875）

| 分位 | RMSE |
|---|---|
| p50 | 1.58 px |
| p90 | 3.42 px |
| p99 | 5.74 px |
| max | **7.66 px** |

- 13.4% 的样本 > 3 px，1.8% > 5 px；**但 100% 的样本越界量为 0**（安全性与精度解耦）。
- 最差 12 个样本的共同特征：`1−g = 0.150–0.270`（即 α 大、星形贴墙）与较大的 `1/(1−g)`（2.0–2.9），
  而不是边数（按边数分箱的 RMSE 无趋势）。图：`method_report/gauge_test_*/figures/worst_gauge_test.png`。
- 典型失败形态：某个外侧尖端被拉长/压短 5–8 px，整星形轻微偏心；**不是**形状崩塌、**不是**越界。

### 9.2 Raw DDPM

- 失败形态是**整体旋转 0.5–1.5°**（去掉旋转后残差 0.1 px），以及**越界**（OOD 0.33%、α=0.95 时 13.0%，最大越界 3.39 px）。
- 最差样例见 `eval/*/figures/worst_rmse_raw_*.png`。

### 9.3 Raw + Projection

- 越界恒为 0，但**余量恒为 0.00 px**：星形被"钉"在边界上；α=0.95 时需移动最多 3.39 px，属于真实形状扭曲。
- 图：`stress/*/figures/stress_examples_alpha0.95.png`（橙线贴边、`×` 标出被修掉的越界点）。

### 9.4 被拒的输入（不是"失败案例"而是明确拒绝）

- 非凸、自交、退化、越界、>32 边、内切圆过小、星形半径 <6 px —— 全部**明确报错并记录原因**，
  没有"静默用凸包替换"或"静默缩小 α"。

---

## 10. 与规范的偏差、修复过的问题、局限

### 10.1 训练预算：300 → 900 epoch（两种方法同步）

规范 §4.5 的表格是"初始训练配置"，允许按验证集早停。实测 300 epoch 时 Gauge RMSE 仍为 **8.6 px**
（远未收敛），继续训练到 900 epoch 且加宽网络后降到 **1.8 px**。为避免"用不足的预算给 Gauge 判死刑"，
最终预算统一设为 900 epoch（含早停），**两方法完全一致**；raw 因 val 平台化在 ~500 epoch 早停（同一停止规则）。

### 10.2 修掉了一个会让结论完全反向的数值 bug

cosine 调度在 T−1 处 `abar ≈ 2.4e-9`，DDIM 第一步要除以 `sqrt(abar) ≈ 5e-5`，直接毁掉轨迹：

| | 修复前 | 修复后（abar_min = 1e-3） |
|---|---|---|
| RMSE | **28.11 px** | **8.60 px** |
| 简单闭环比例 | 1% | 99% |
| 采样潜变量最大值 | 2.3e5（贴到墙上） | 256 |

如果不修，就会得出"Gauge Diffusion 根本学不会"的错误结论。修复方式为 Improved-DDPM 的 `abar_min` 截断，
**训练与采样一致**。

### 10.3 条件编码器：从"全局 mean/max 池化"到"按星形方向池化"

规范 §4.1 建议共享 Edge MLP + masked mean/max pooling。但全局池化在结构上**无法表达**
"某方向上哪条边是极值面"（边与方向无法配对），而目标恰好由 `min_j d_j/(n_j·u_k)` 决定。
因此默认配置改为**按 10 个星形方向分别池化**（仍复用同一套 masked mean/max），并把 `(sinθ, cosθ, α)`
作为 per-edge context 传入。

**同预算消融**（`configs/ablation_global_pool.yaml`，seed 0，其余完全相同，1000 个 test 样本）：

| 池化方式 | val MSE | 最佳 epoch | RMSE mean | RMSE median | 最小余量 |
|---|---|---|---|---|---|
| 按星形方向（默认） | 0.05149 | 788 | **1.84 px** | 1.60 px | 1.21 px |
| 全局 mean/max（规范 §4.1 原方案） | **0.04843** | 878 | 2.25 px | **1.35 px** | 0.76 px |

**结论（如实报告）**：方向池化**并没有**带来平均意义上的提升 —— 它降低了尾部（mean 1.84 vs 2.25），
但中位数反而略差（1.60 vs 1.35），验证集 MSE 也更差。也就是说这个"结构缺陷"在本任务上**不是瓶颈**：
真正的瓶颈是 §8 的潜空间条件数。这一点同时说明 §8.1 的结论（差距来自表征而非网络结构）是稳健的。

> 另：在 300 epoch 的小模型上，单加 θ-context（不改池化）也几乎没有差别（8.55 → 8.58 px）；
> 把预算从 300 提到 900 epoch、容量从 1.8 M 提到 9.6 M，才是把 RMSE 从 8.6 px 降到 1.8 px 的主因。

### 10.4 其它需要如实说明的点

1. **`user_polygons.json` 的 20 个多边形是我手写的**（整数坐标、覆盖三角形/细长/贴边/16 边形等），
   不是真人用鼠标画的；真人的入口是 Tkinter Demo。它们与训练集的最近 Chamfer 距离 min 2.44 px / 中位 3.95 px。
2. **α 压力测试属于分布外条件**（训练只见到 α≤0.85），结论应读作"外推行为"，而非分布内性能。
3. 数据集对 α 上限的限制让 Raw 天然多出 ~15% 余量，这**有利于** Raw —— 已通过 α 扫描显式补偿。
4. 网络是小型 MLP（9.6 M），未使用注意力/UNet/自注意力；扩散预算（23k–70k 步）远小于文献常规，
   因此 §8 的"表征上限"结论只对**本配置**成立，不能外推到更大模型。
5. 数据集生成对 `R < 6 px` 的样本一律拒绝，因此四个 split 都隐含"能容纳 6 px 星形"的条件（OOD 拒绝率达 24.3%），
   这是有偏的，已在生成日志中逐个记录原因。
6. 单卡 12 GB，6 个 run 并行训练（每个 ~4.7 s/epoch）；由于并行，单 run 耗时（2300–3200 s）不代表独占性能。

---

## 11. 结论（逐条回答规范 §10 的问题）

1. **Gauge 对半空间成员判断是否一致？** 一致。26 万点、0 决定性失配，`g≤1 ⟺ 全部 n_j^T x ≤ b_j`。
2. **正向映射是否对随机输入严格保持在凸区域内部？** 是。261,402 点（含远点/边界点/中心点）越界量**恰好 0.0 px**，映射后 max g = 0.9971。
3. **逆映射是否数值稳定？** 是。往返误差 2.8e-14 px；`1−g<1e-6` 的 9,953 个非法输入全部被拒，0 泄漏。
4. **Jacobian 解析结果是否与有限差分一致？** 一致。相对误差 4.5e-9，`|det J_F|=s⁻³` 误差 1.5e-14（解析）。
5. **Gauge Diffusion 是否学会五角星形状？** 学会了但有代价：IID RMSE 1.88 px、100% 简单闭环、半径比误差 0.021；
   但比同容量的 Raw 差 4.4 倍，且**已触及该表征的回归上限（1.93 px）**。
6. **相比普通 DDPM，安全性与形状质量分别如何？** 安全性：Gauge **0%** vs Raw 0–13.0%（随 α 上升），最小余量 +1.04~+3.70 px vs 可为 −1.14 px。
   形状质量：Raw 0.42 px（误差 76–80% 是整体旋转）vs Gauge 1.83 px（误差是逐顶点偏差）。
7. **相比 DDPM + Projection，是否减少形状扭曲？** 是，但方式不同：Projection 不改精度、把越界顶点压到**余量 0.00 px**
   （α=0.95 时移动最多 3.39 px，等于强制扭曲）；Gauge 不产生越界，自然保留 1.0–3.7 px 余量。
8. **对未见过的凸多边形是否泛化？** 是。OOD 1.85 px（与 IID 1.88 px 无退化）、0 越界；泛化难点是"贴墙程度"而非边数。
9. **用户手绘多边形能否正常推理？** 能。20 个训练集外多边形 1.62 px、0 越界、最小余量 3.70 px；Demo 可直接手绘。
10. **哪些多边形会失败，失败原因是什么？** 见 §9：Gauge 失败集中在 `1−g ≤ 0.27` 的贴墙样本（最大 7.66 px），
    原因是潜空间放大 `1/(1−g)` 导致的条件数恶化；Raw 失败是整体旋转 + 越界，随 α→1 迅速恶化。

**是否达到规范 §12 的最终判据**：几何安全性由数学保证并已数值验证到浮点极限；条件扩散模型**能够**在该变换下
学习并泛化五角星分布（1.88 px、无退化、0 越界），但**形状精度确实受限**——并且本报告用"回归天花板 + 条件数 +
误差分解 + α 扫描"定位了原因是**表征的固有条件数**，而不是通过修改指标掩盖问题。

---

## 12. 交付物清单与复现命令

| 交付物 | 位置 |
|---|---|
| 完整源代码（几何/数据/模型/扩散/评测/Demo） | `experiments/gauge_polygon_star/`（含 `README.md`） |
| 可复现配置 | `configs/{data,gauge_ddpm,baseline_ddpm,ablation_global_pool}.yaml` |
| 几何单元测试（72 个用例） | `tests/test_{polygon,gauge,jacobian,star}.py` |
| Phase A 数值验收 | `evaluation/geometry_tests.py` → `outputs/…/phase_a/geometry_tests_*/` |
| 数据集生成 | `data/generate_dataset.py` → `outputs/…/data/dataset_20261203_181659/` |
| 三种方法训练 + checkpoint | `diffusion/train.py` → `outputs/…/runs/*/best.pt`（6 个） |
| 推理脚本 | `infer.py`；`diffusion/sample.py` |
| IID / OOD 评价、三方法对照表 | `evaluation/evaluate.py` → `outputs/…/eval/evaluation_20261203_195315/` |
| 原始指标 CSV + 汇总 JSON | `eval/*/per_sample_metrics.csv`、`summary.csv`、`summary_table.{csv,json}`、`summary.json` |
| 失败案例 | `eval/*/failure_cases.json`、`figures/worst_rmse_*.png`、`worst_gauge_test.png` |
| α 压力测试 | `evaluation/stress_test.py` → `outputs/…/stress/alpha_sweep_*/` |
| 潜空间/条件数/天花板分析 | `evaluation/analysis.py` → `outputs/…/analysis/latent_analysis_*/` |
| 主方法图组（脚本） | `evaluation/method_report.py` → `outputs/…/method_report/*/` |
| 证据包导出（提交用） | `evaluation/export_results.py` → `results/` |
| 交互画布 Demo | `demo/app.py` |
| 20 个手绘多边形 | `data/user_polygons.json` |

```powershell
$env:PYTHONPATH="."
python -m pytest experiments/gauge_polygon_star/tests -q                    # 72 passed
python -m experiments.gauge_polygon_star.evaluation.geometry_tests           # Phase A
python -m experiments.gauge_polygon_star.data.generate_dataset               # Phase B
foreach ($s in 0,1,2) {                                                     # Phase C
  python -m experiments.gauge_polygon_star.diffusion.train --config gauge_ddpm    --method gauge --seed $s --dataset <ds>
  python -m experiments.gauge_polygon_star.diffusion.train --config baseline_ddpm --method raw   --seed $s --dataset <ds>
}
python -m experiments.gauge_polygon_star.evaluation.evaluate  --dataset <ds> --runs <runs> --splits test,ood
python -m experiments.gauge_polygon_star.evaluation.stress_test --dataset <ds> --runs <runs>
python -m experiments.gauge_polygon_star.evaluation.analysis    --dataset <ds> --runs <runs>
python -m experiments.gauge_polygon_star.evaluation.method_report --dataset <ds> --runs <runs> --method gauge
python -m experiments.gauge_polygon_star.demo.app                            # Phase E
```
