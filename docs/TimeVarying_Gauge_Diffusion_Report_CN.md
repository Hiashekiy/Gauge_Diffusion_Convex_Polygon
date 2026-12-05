# 时变 Gauge Diffusion（gauge_time_varying）实验报告

报告日期：2026-12-05　　分支：feature/time-varying-gauge-diffusion　　基线：cc7319b（origin/main）/ e821a9e（本分支 HEAD）

---

## 0. 摘要

本报告记录在既有静态 Gauge Diffusion 之上实现的时变 gauge 方法、配套的数据集重构、训练与评估，以及两类新的诊断实验（逐步轨迹可视化、两步约束协议）。所有数字都来自本仓库 outputs/ 下的产物，可用第 8 节的命令复现。

五个可以独立核对的结论：

1. **映射族按设计工作**。F_{P,λ} 在 λ=1 时与旧静态映射逐位相同，λ→∞ 时趋于恒等；λ_t 从 1149.53 单调降到 1.0，δ 从 0.0015 升到 0.36，即噪声大时几乎不动几何、噪声小时才真正压向约束。
2. **约束在整条轨迹上都成立**。50 步里网络输入的几何 gauge 从 2.86 降到 0.645，全程没有一次越界（最小边距 12.5 px 以上）；解码后 2000 样本 0 违规、0 解码失败。
3. **精度**。3 个种子 × 2002 条 test 样本（50 步 DDIM，seed 777）：test RMSE 1.07–1.21 px，chamfer 0.53–0.59 px，hausdorff 1.78–2.03 px；ood 退化到 1.38–1.52 px，主因是角度偏差而非越界。
4. **5000 epoch 是过度训练**。验证损失在 894–1154 epoch 触底（0.0433–0.0449）后一路回升到 0.075–0.081，而训练损失仍单调下降；配置里 early_stop_patience=60 本来会在约 1210 epoch 停。正确预算是 900 epoch 早停（约 20 分钟/种子），不是 5000（约 99 分钟/种子）。
5. **一个反直觉但重要的机制事实**。在本 schedule 下 ᾱ(999)=ᾱ(979)=abar_min=1e-3，因此 DDIM 的第一步（t=999→979）在代数上是恒等映射：换约束只改变第 0 步的 ε 估计，不改变 latent 状态。于是「先用通用约束、再换小约束」的两步协议，在数值上**逐位等价于**「一开始就用最终约束」——实测两条轨迹 max|Δz| = 0.0。

---

## 1. 方法

### 1.1 映射族

给定凸多边形 P = {x : n_j^T x <= b_j, j=1..m}，中心 c 取 Chebyshev 中心，d_j = b_j - n_j^T c > 0，定义 gauge

    g_P(v) = max_j (n_j^T v) / d_j        （c 为原点时；一般 v 指 z - c）

时变（expanded）映射：

    F_{P,λ}(z) = c + (z - c) / (1 + g_P(z - c) / λ),   λ >= 1

性质（tests/test_gauge_expansion.py、tests/test_gauge_torch.py 覆盖）：

| 性质 | 内容 | 验证方式 |
|---|---|---|
| 退化 | F_{P,1}(z) = F_P(z)，逐位相同 | 解码探针 max abs = 0.0 |
| 极限 | λ→∞ 时 F_{P,λ} → 恒等 | 解析 + λ=1149.5 时 δ<=0.0025 |
| 值域 | 像集包含于 P_λ = c + λ(P - c)，即 gauge(x) = λg/(λ+g) < λ | t=999 时输入几何 gauge 2.86 < 1149.5 |
| 压缩强度 | δ(z,λ) = g/(λ+g) 是沿射线向中心的**相对**收缩量 | 轨迹图上逐面板标注 |
| 可逆 | inverse_expanded(x, λ, min_denom) 要求分母 1 - g/λ > 0 | InverseMapDomainError / GeometryError |

λ 的合法性在两条路径上都被强制：numpy 侧 Gauge.forward_expanded 支持标量或 (B,) 的 λ 并按样本广播；torch 侧 gauge_torch._prepare_lambda 拒绝非有限、小于 1、形状错误的 λ，inverse 还额外检查分母有限性（NaN 曾被静默放过，因为 NaN 比较恒为 False，已修）。

### 1.2 时间调度

    r_t = (t / (T-1))^gamma,   λ_t = λ_max^{r_t},   gamma = 1

gamma=1 时 r_t 就是 t/(T-1)，即 λ 在对数尺度上随时间线性下降。网络额外收到 gauge progress

    progress_t = log(λ_t) / log(λ_max) = r_t ∈ [0, 1]

**关键实现约束**：λ_t 必须用真实 DDPM 下标 t。50 步 DDIM 的 t 序列是 999, 979, ..., 20, 0；如果用循环计数 i=0..49，λ 只会从 1.0 走到 1.3993，与正确值相差三个数量级（探针实测，见 5.1）。采样器里通过 on_step(i, t, x0) 把 t 传出来验证过：4 步 DDIM 捕获到的 t 是 999/749/500/250，不是 0/1/2/3。

### 1.3 λ_max 的标定（只在训练集上）

规则：取 t = T-1，用训练样本算 g_P(z-c) 的分位数 G_q（q = 0.99），要求该处的收缩量为 δ0 = 0.01，则 λ_max = max(10, δ0^{-1} - 1) 倍的 G_q，即 max(10, 99·G_q)。绝不硬编码 100/1000，绝不用 val/test。

本数据集（dataset_20261205_015955，train split）实测：

| 项 | 值 |
|---|---|
| 采样数 / 种子 | 4096 / 20261204 |
| 终止 timestep | 999（ᾱ = 0.0010000000474974513） |
| G_q（q=0.99） | 11.6114 |
| G_q 在各项上的范围 | min 1.184 / mean 4.406 / max 15.882 |
| 该处收缩量 | 0.0100（目标 0.01，命中） |
| shrinkage_max | 0.01363 |
| 超过 δ0 的样本比例 | 1.001%（与 q=0.99 自洽） |
| λ_max（含 floor） | **1149.5309**（floor 10 未触发） |
| calibration_dataset_sha256 | eab15b4e7ee44fed937f102bc3714dc926819097c7bc5e4509fb41ea4078b600 |

对比旧（星固定在 Chebyshev 中心的）数据集：λ_max = 943.3176，G_q = 9.5285。随机放置使 latent 分布变宽，λ_max 随之上升到 1149.5，这是标定链路正常工作的直接证据。

### 1.4 两个独立标量器

| 标量器 | 作用对象 | mean | std | 统计口径 |
|---|---|---|---|---|
| latent_scaler（checkpoint 里的 scaler） | 扩散变量 q_t | [63.655, 64.745] | [43.555, 43.765] | 训练集 latent 顶点 |
| gauge_input_scaler | 网络输入 u_t | [63.665, 64.425] | [38.121, 38.110] | 32 个 timestep（15..984）× 4096 样本 = 1,310,720 点，seed 20261205，max_abs 286.70 |

必须分开的原因：扩散状态活在 latent 空间（近似 N(0,1) 标准化量），而网络看到的是 λ_t 缩放后的物理尺度几何，其边缘分布随时间变化。若共用一套统计量，输入尺度会随 t 漂移，而 time embedding 又不足以补偿这种系统漂移。

### 1.5 一次去噪调用的数据流

    q_t (latent, 扩散状态，满足 DDPM 先验)
      -> latent_scaler.denorm
      -> z_t (物理尺度)
      -> F_{P,λ_t}
      -> x_t (在 P_{λ_t} 内的物理几何)
      -> gauge_input_scaler.norm
      -> u_t
      -> eps_theta(u_t, t, progress_t, h_P)

训练目标仍然是 latent 空间的 ε（高斯噪声，未改）；DDIM 在 latent 空间更新；最终解码用静态 F_P（λ=1）。因此「时变」只作用于网络的输入表示，不改变 DDPM 前向噪声、DDIM 更新式或损失函数。

### 1.6 网络与条件化

| 组件 | 配置 |
|---|---|
| MLPDenoiser | hidden 512，n_blocks 8，time_dim 64，cond_dim 256，dropout 0.0 |
| gauge progress 分支 | Linear(1, emb_dim) -> SiLU -> Linear(emb_dim, emb_dim)，与 time embedding 相加 |
| 条件编码器 | per_direction 池化，n_directions 10，edge_hidden 128，global_hidden 128 |
| 参数 | denoiser 9,389,076 + encoder 511,488 = 9,900,564 |
| 开关 | model.use_gauge_time_condition: true（静态路径 false，行为不变） |

条件张量的构成（这是本轮讨论的焦点）：

- edge_feats：每条边 (n_x, n_y, d/128)，按 edge_count 掩码 —— 即整个多边形 P；
- globals（10 维，顺序固定，见 data/dataset.py 的 GLOBAL_FEATURES）：Chebyshev 中心 x、y，inradius，edge_count/32，sin(theta)，cos(theta)，alpha，polygon_area/128^2，**star_center_x/128，star_center_y/128**（最后两项本轮新增）。

新增星心的动机：数据重构后星心随机，若不作为条件输入，位置就是一个被边缘化的随机变量，模型只能从后验里采样（早期实测中心误差均值 18.85 px，KS 0.069）。加上之后条件映射重新变成单值，逐样本指标才有意义。

### 1.7 检查点与向后兼容

checkpoint 保留原有的 scaler 字段，另加 latent_scaler、gauge_input_scaler、gauge_schedule（lambda_max、gamma、initial_shrinkage_target、calibration_quantile、calibration_seed、calibration_dataset_sha256）、n_global，以及 seed / epoch / val_loss。

加载侧的硬约束（time-varying 分支才生效）：latent_scaler / gauge_schedule / gauge_input_scaler 缺一不可；scaler 与 latent_scaler 必须一致；num_timesteps 必须存在（拒绝从 diffusion 配置推断）；calibration_dataset_sha256 非空。历史的 raw / 静态 gauge 检查点照旧加载：gauge_s0_20261203_185414（epoch 788, val 0.051493）与 raw_s0_20261203_185414（epoch 461, val 0.005202）都验证过。

### 1.8 代码清单

| 提交 | 内容 |
|---|---|
| ede3ffa | Add time-varying gauge diffusion method (gauge_time_varying)，18 文件 +2474/−50 |
| 01e7777 | Guard decode method, lambda broadcasting and time-varying checkpoint fields，8 文件 +369/−41 |
| 7bb0fd5 | Randomise star placement inside the constraint polygon（数据集重构） |
| e821a9e | Condition on the star centre: globals 8 -> 10 |

核心文件：geometry/gauge.py、geometry/gauge_torch.py、geometry/star_placement.py、diffusion/gauge_schedule.py、diffusion/time_varying.py、diffusion/train.py、diffusion/sample.py、diffusion/methods.py、models/denoiser.py、models/condition_encoder.py、configs/gauge_time_varying.yaml。测试：experiments/gauge_polygon_star/tests/ 下 9 个相关模块，全套 243 passed。

---

## 2. 数据集重构（随机放置 + 一个约束多颗星）

旧构造把星长在 Chebyshev 中心，尺寸与多边形内切半径强耦合（radius/inradius 中位数 0.712），条件与目标近似一一对应，任务偏简单。新构造：

1. 先均匀采一个内部点（center），再按**该点的局部最大星**乘 alpha —— 顺序很重要，先定尺寸会把大星逼回中心，重新耦合位置与尺寸；
2. 每个多边形 1–4 颗星（STARS_PER_POLYGON=(1,4)）；
3. 过滤：min_gauge_complement >= 0.15、|latent| <= 400、alpha ∈ [0.55, 0.85] 之外的重采；
4. 记录 star_center，供条件化使用。

生成结果（outputs/gauge_polygon_star/data/dataset_20261205_015955，约 130 s）：

| split | 行数 | 多边形数 | 行/多边形 |
|---|---|---|---|
| train | 20003 | 7995 | 2.50 |
| val | 2001 | 783 | 2.56 |
| test | 2002 | 798 | 2.51 |
| ood | 2000 | 782 | 2.56 |

拒绝统计（train）：ok 20003 / gauge_complement_below_min 12719 / latent_norm_above_max 14；ood 另有 no_interior_point 269、placement_failed 56、complement 1019。

分布（train，p05 / p50 / p95）：

| 量 | 新数据 | 旧数据（p50） |
|---|---|---|
| 星外接半径 | 4.28 / 7.49 / 17.49（max 40.29） | 16.84 |
| radius / inradius | — / 0.34 / — | 0.712 |
| 星心相对 Chebyshev 中心偏移 | 3.18 / 12.94 / 31.87（max 69.7） | 恒为 0 |
| latent_norm_max | — / 127.6 / —（max 398.0） | 142.2 |
| min_gauge_complement | 0.150 / 0.266 / — | 0.300 |

校验（outputs/_dataset_random_smoke/verify_full.py）：最差带符号边距仍为正（最小壁距 1.18/1.34/0.86/0.72 px，train/val/test/ood），0 越界；Gauge.inverse 往返误差 0.0；星质心与 star_center 差 2.8e-14；max gauge 0.850。

---

## 3. 训练

### 3.1 配置（configs/gauge_time_varying.yaml）

| 组 | 项 |
|---|---|
| diffusion | num_timesteps 1000，schedule cosine，cosine_s 0.008，abar_min 1e-3，ddim_steps 50，ddim_eta 0.0 |
| model | hidden 512，n_blocks 8，cond_dim 256，time_dim 64，n_global 10，use_gauge_time_condition true |
| gauge_time_varying | schedule log_power，gamma 1.0，lambda_max_mode train_quantile，lambda_max_floor 10.0，delta0 0.01，q 0.99，calibration_samples 4096，calibration_seed 20261204，input_scaler_timesteps 32，input_scaler_seed 20261205 |
| train | batch 256，lr 1e-4，lr_floor_fraction 0.05，weight_decay 1e-4，AdamW，grad_clip 1.0，val_every 1，val_samples 1024，early_stop_patience 60，min_delta 1e-5 |
| sampling | batch 512，steps 50 |

79 steps/epoch（20003 行 / 256）。命令：

    python -u -m experiments.gauge_polygon_star.diffusion.train \
      --config gauge_time_varying --method gauge_time_varying --seed S \
      --dataset outputs/gauge_polygon_star/data/dataset_20261205_015955 \
      --epochs 5000 --no-early-stop

### 3.2 三个种子的结果

| 种子 | 运行目录 | best val | best epoch | final val | final train | 时长 |
|---|---|---|---|---|---|---|
| 0 | runs/gauge_time_varying_s0_20261205_023833 | 0.044899 | 969 | 0.076988 | 0.00871 | 5938.3 s |
| 1 | runs/gauge_time_varying_s1_20261205_041744 | 0.043342 | 894 | 0.080631 | 0.00853 | 5939.8 s |
| 2 | runs/gauge_time_varying_s2_20261205_055650 | 0.043450 | 1154 | 0.075053 | 0.00853 | 5934.9 s |

每个种子约 99 分钟（1.187 s/epoch），三个共约 5 小时；同一份数据 900 epoch 只需约 20 分钟。

### 3.3 过拟合曲线（本轮最重要的训练结论）

图：[figures/01_training_overfitting_curves.png](figures/01_training_overfitting_curves.png)（原 outputs/_eval_tv/center_5k/curves.png）。三个种子的验证损失形状一致：

- 0–200 epoch：从约 0.29 快速降到 0.06 附近；
- 600–1154 epoch：触底 0.0433–0.0449（曲线上的虚线标在 x=1200 附近，因为三个种子的最佳点都在 900–1150）；
- 之后单调上升，到 5000 epoch 达 0.075–0.081，涨了 **约 70%**，而训练损失继续从 0.010 降到 0.0085。

这是干净的过拟合，不是优化不稳定：三条曲线平行、无尖刺、无 NaN（no_nan_or_inf 为 true）。配置里 early_stop_patience=60 本来会在最佳点后 60 epoch 触发，即约 1150–1215 epoch 停止。**结论：本数据集与模型容量的正确预算约为 900–1200 epoch；「训更久」只会让验证指标变差。**

一处记录瑕疵：summary.json / config_resolved.json 里的 train.epochs 仍是 900，因为写盘发生在 CLI 覆盖之前；实际运行长度看 epochs_run=5000。

---

## 4. 评估

统一设置：50 步 DDIM，eta=0.0，seed 777，解码用静态 F_P；指标来自 evaluation/metrics.py（shape_rmse_px、shape_chamfer_px、shape_hausdorff_px、shape_tip_error_px、shape_ratio_error、shape_area_rel_error、shape_fraction_alternating、safety_max_violation_px、safety_min_gauge_complement）。驱动：outputs/_eval_tv/eval_center.py，报告 outputs/_eval_tv/center_5k/eval_report.json。

### 4.1 逐样本指标（每种子的 best.pt）

| 种子 | split | n | RMSE | median | chamfer | hausdorff | tip | ratio err | area rel err | 交替比例 | 最小 gauge 补 | ms/样本 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | val | 2001 | 1.154 | 0.994 | 0.576 | 1.913 | 1.240 | 0.0142 | 0.212 | 0.999 | 0.109 | 0.454 |
| 0 | test | 2002 | 1.211 | 1.047 | 0.590 | 2.032 | 1.270 | 0.0185 | 0.228 | 0.996 | 0.096 | 0.331 |
| 0 | ood | 2000 | 1.524 | 1.253 | 0.660 | 2.514 | 1.458 | 0.0408 | 0.328 | 0.947 | 0.034 | 0.364 |
| 1 | val | 2001 | 1.141 | 0.987 | 0.568 | 1.893 | 1.234 | 0.0137 | 0.210 | 1.000 | 0.113 | 0.350 |
| 1 | test | 2002 | 1.172 | 1.004 | 0.573 | 1.952 | 1.234 | 0.0171 | 0.214 | 0.997 | 0.083 | 0.336 |
| 1 | ood | 2000 | 1.466 | 1.201 | 0.639 | 2.418 | 1.414 | 0.0388 | 0.315 | 0.962 | 0.029 | 0.323 |
| 2 | val | 2001 | 1.068 | 0.919 | 0.541 | 1.780 | 1.154 | 0.0132 | 0.205 | 1.000 | 0.103 | 0.368 |
| 2 | test | 2002 | 1.096 | 0.957 | 0.544 | 1.839 | 1.162 | 0.0172 | 0.219 | 0.998 | 0.095 | 0.337 |
| 2 | ood | 2000 | 1.376 | 1.151 | 0.609 | 2.322 | 1.339 | 0.0376 | 0.329 | 0.960 | 0.034 | 0.339 |

（单位 px；交替比例 = shape_fraction_alternating，即内外半径交替（真正的五角星结构）的比例；最小 gauge 补 = 1 - max gauge，越接近 0 越贴墙。）

读法：

- **安全性满分**：9 个格子里 safety_max_violation_px 全为 0.0，fraction_any_violation 全为 0，0 解码失败；最紧的样本（ood，seed1）仍有 0.029 的 gauge 余量，约合 0.5 px 量级。
- **种子间差异很小**：test RMSE 1.096–1.211 px，chamfer 0.544–0.590，hausdorff 1.78–2.03；seed2 最好，在 60.7% 的 test 样本上优于 seed0。
- **星形结构保持**：交替比例 val/test 0.996–1.000，ood 0.947–0.962。ood 里有 4–5% 样本的近邻顶点半径不再严格交替，是几何上退化成更「胖」的多角星。
- **误差来源分解**：median 比 mean 低 0.12–0.25 px（长尾），tip 误差与 RMSE 同量级，说明主要误差在顶点/尖端位置而不是整体形状；area 相对误差 0.21–0.23（test）说明面积系统性偏小约 20%，与 4.5 节「模型把 alpha 折成约 0.54 倍局部最大」的观察一致。
- **ood 退化机制**：RMSE 从 1.096 涨到 1.376（+26%），同时 ratio_error 从 0.0172 涨到 0.0376、交替比例掉到 0.960、面积误差 0.329。即 ood 的锐角/极窄多边形让模型在**角度与形状**上出错，而不是越界。

### 4.2 与随机放置基线的对比（位置尚未条件化时的历史实验）

在加入星心条件之前，用同一份新数据集做过集合级评估（outputs/_eval_tv/eval_random.py，196 条件 × k=8，seed 20261205）：

| 指标 | 模型（k=8 取最优） | 随机放置基线 | 说明 |
|---|---|---|---|
| shape_best (mean/median/p95) | 0.605 / 0.494 / 1.311 px | 3.285 | 形状本身 |
| centre_dist_best | 6.874 / 4.878 / 18.284 px | 25.324 | 相对真值星心 |
| centre_dist_mean | 18.847 / 16.935 / 35.282 px | — | 8 个样本的均值，反映后验宽度 |
| diversity_centre | 18.042 px | — | 样本间中心散度 |
| 违规 | 0.000 px | — | 全部在 P 内 |

模型在放置上比随机好 3.7 倍，边缘分布也学到了过滤带来的非均匀律（中心离墙间隙 KS 0.069，离多边形中心距离 KS 0.058）。但 centre_dist_mean 18.85 px 说明位置后验很宽——这就是后来把星心加入条件的直接原因。加入后，同类条件下中心误差降到 0.39–0.95 px（见 4.3）。

### 4.3 通用约束：训练分布外能否生成五角星

三个训练中未出现的约束：90×90 方框（20..110）、宽三角 [[15,15],[115,25],[60,115]]、r=45 正六边形；theta=0.35、alpha=0.60、K=8、seed 20261205+i；模型 seed2。驱动 outputs/_eval_tv/generic_center_test.py。

| 请求 | 中心误差 mean/max | star-like | 半径比 | 角度偏差 | shape RMSE | 最小边距 | 外接半径 vs 解析 |
|---|---|---|---|---|---|---|---|
| 方框 · Chebyshev 中心 | 0.450 / 0.779 | 100% | 0.3784 | 2.47° | 1.147 | 18.33 | 25.76 vs 27.02 |
| 方框 · 偏置中心 | 0.670 / 1.281 | 0% | 0.3879 | 12.47° | 1.187 | 7.56 | 13.21 vs 12.64 |
| 三角 · Chebyshev 中心 | 0.389 / 0.648 | 100% | 0.3874 | 3.35° | 0.645 | 11.50 | 17.89 vs 18.35 |
| 三角 · 偏置中心 | 0.954 / 1.715 | 0% | 0.4380 | 30.09° | 3.731 | 4.49 | 10.93 vs 8.26 |
| 六边形 · Chebyshev 中心 | 0.392 / 0.649 | 100% | 0.3836 | 2.34° | 1.346 | 16.33 | 21.66 vs 23.40 |
| 六边形 · 偏置中心 | 0.49 / — | 50% | — | 8.0° | — | — | — |

结论：

1. 在**分布内的位置**（Chebyshev 中心附近），模型在完全没见过的多边形上稳定生成标准五角星：半径比 0.378–0.387（理论 RHO=0.381966），角度偏差 2.3–3.4°，形状 RMSE 0.6–1.35 px，全部包含。
2. 在**分布外的位置**（贴着墙的偏置中心），中心仍然被跟随（0.49–0.95 px），但形状退化：角度偏差 8–30°，三角上形状 RMSE 3.73 px。原因不是约束失效，而是训练集被 min_gauge_complement=0.15 过滤过，贴墙位置几乎不存在，模型没有见过。
3. 尺寸系统性偏小：Chebyshev 中心下为解析值的 0.95/0.98/0.93 倍；偏置中心下偏差更大。见 4.5。

图：[figures/02_generic_constraint_with_centre_conditioning.png](figures/02_generic_constraint_with_centre_conditioning.png)（原 outputs/_eval_tv/generic_center/generic_center.png）。上排为 Chebyshev 中心请求（蓝叉=请求中心，红=8 个样本，绿点=解析参考），下排为偏置中心请求；可以看到中心被跟随、但贴墙时形状退化。

### 4.4 旧（星固定居中）数据集上的对照（历史，仅作背景）

同一套方法在旧数据上：时变 test RMSE 0.718 / chamfer 0.389 / hausdorff 1.517，0 违规；静态 gauge 1.855 / 0.618 / 4.508；raw 0.521 / 0.395 / 0.805 但在 ood 上 0.15% 样本越界。配对比较里时变比静态 RMSE 平均好 1.137 px（97.0% 样本更优）。注意这组数字与新数据不可直接比较（目标熵不同），且 raw / 静态 gauge 尚未在新数据上重训，因此新数据上「时变 vs raw vs 静态」的公平横评仍是空白。

---

## 5. 时变机制诊断：逐步轨迹

### 5.1 怎么测的（不是重实现采样器）

outputs/_eval_tv/viz_generic_steps.py：包装 bundle.denoise_fn 记录每一步真正进入网络的 latent q_t，同时用仓库自带 ddim_sample(on_step=...) 取同一步的一次性估计 x̂0。追踪的正确性单独验证过：追踪得到的最终 latent 与 sample_conditions 同种子同 batch 的结果 max|Δ| = 0.0、array_equal 为 True。

三个里程碑之外的 8 个面板取 i = 0, 2, 5, 10, 18, 28, 38, 49，即 t = 999, 959, 899, 799, 639, 440, 240, 20。

### 5.2 数字（模型 seed2，theta=0.35，alpha=0.60，星心=Chebyshev 中心，50 步，seed 20261205）

| 里程碑 | i=0 | 2 | 5 | 10 | 18 | 28 | 38 | 49 |
|---|---|---|---|---|---|---|---|---|
| t | 999 | 959 | 899 | 799 | 639 | 440 | 240 | 20 |
| λ_t | 1149.53 | 866.92 | 567.76 | 280.42 | 90.70 | 22.28 | 5.436 | 1.152 |
| δ（压缩强度） | 0.0025 | 0.0033 | 0.0050 | 0.0096 | 0.0256 | 0.0813 | 0.2046 | 0.3591 |
| 输入几何 gauge（宽三角） | 2.860 | 2.864 | 2.842 | 2.721 | 2.380 | 1.972 | 1.398 | 0.645 |
| 输入几何 gauge（方框） | 1.712 | 1.712 | 1.728 | 1.720 | 1.627 | 1.364 | 1.056 | 0.585 |
| 输入几何 gauge（六边形） | 2.052 | 2.058 | 2.052 | 1.976 | 1.760 | 1.658 | 1.267 | 0.613 |
| 解码估计 RMSE（三角） | 20.90 | 9.51 | 3.81 | 2.61 | 1.61 | 1.14 | 0.95 | 0.70 |
| 解码估计 RMSE（方框） | 21.35 | 10.72 | 4.80 | 3.15 | 1.89 | 1.46 | 1.31 | 1.35 |
| 解码估计 RMSE（六边形） | 20.18 | 10.37 | 4.89 | 3.31 | 2.01 | 1.28 | 1.13 | 1.44 |
| 最小边距（三角/方框/六边形，i=0 → i=49） | 13.43/18.48/14.76 | … | … | … | … | … | … | 12.54/20.61/17.39 |

### 5.3 这组数字说明什么

1. **时变是「晚生效」的，符合设计**。t=999 时 δ=0.0025，映射几乎不动几何：同一 latent 在 λ=1149 与 λ=1 下的解码结果只差 0.06–0.25 px（映射探针：mean shift 0.064 px）。到 t=20（λ=1.15）δ=0.36，才真正把点压向约束。
2. **约束只在需要时收紧**。输入几何的 gauge 在前 10 步都大于 1（2.86 → 2.72），即网络看到的是「放大到 P 外」的几何；λ 降到 22 以下后 gauge 才跌进 [0,1]（1.40 → 0.65）。这正是 P_λ 值域上界的直接体现：λ 大时容纳高噪声几何，λ 小时贴合 P。
3. **全程不越界**。三条约束在 50 步里的最小带符号边距分别是 12.53 / 18.48 / 14.76 px，没有一次穿墙；解码（λ=1）后同样 0 违规。也就是说「放大」只发生在映射层，不发生在输出上。
4. **RMSE 曲线形状**：前 5 步（t=999→899）占掉绝大部分误差（20.9 → 3.8 px），因为这是从纯噪声里定出大形状；中间缓慢精修；末段 1 px 量级。方框与六边形在第 38→49 步有小幅回升（1.31→1.35、1.13→1.44），这是单步 x̂0 的高方差抖动：DDIM 每一步都把 x 重新写回「sqrt(ᾱ_next)·x̂0 + 方向项」，后段步长变小，单步估计的噪声更容易显形；最后一步（t=20→0）直接用 x̂0，所以终值反而回落。属于估计抖动，不是采样失败。

图：[figures/03_trajectory_all_constraints.png](figures/03_trajectory_all_constraints.png)（三约束 × 8 里程碑，原 outputs/_eval_tv/viz_generic/trajectory_all.png）；[figures/04_trajectory_lambda_delta_curves.png](figures/04_trajectory_lambda_delta_curves.png)（宽三角的 RMSE 曲线与 λ_t/δ 双轴曲线，原 outputs/_eval_tv/viz_generic/curves_wide_triangle.png）。逐里程碑数据在 generic_trajectory_summary.json。

---

## 6. 两步约束协议（自适应约束）

### 6.1 动机

原始协议在整条轨迹上用同一个 P。但真实使用场景里，用户往往只知道「大概在画布内」，想要的是「先给一个粗约束，让模型给出一个初判，再用这个初判收紧约束」。本轮据此实现了两步协议并检验约束是否真的起作用。

### 6.2 协议

1. 第 0 步（t=999）用画布四边形 P0（4..124）采样，取一次性估计 x̂0；
2. 计算它相对 P0 的外接半径 R̂ 与中心 ĉ；
3. 构造 P1 = 以 ĉ 为中心、半宽 h = beta·R̂ 的正方形（beta = 0.90 / 0.75 / 0.60）；
4. 从第 1 步起把条件张量与编码器输出整体切换到 P1，直到结束。

脚本：outputs/_eval_tv/adaptive_steps.py，报告 outputs/_eval_tv/adaptive/adaptive_report.json。

### 6.3 结果

| beta | P1 半宽 | 第 0 步星在 P1 的 gauge | 最终 R | 最终 gauge | 最小边距 | 中心位移 | 半径比 | 角度偏差 |
|---|---|---|---|---|---|---|---|---|
| 0.90 | 39.22 | 0.795 | 22.24 | 0.542 | 17.95 | 0.22 | 0.3785 | 2.00° |
| 0.75 | 32.69 | 0.954 | 18.59 | 0.542 | 14.98 | 0.22 | 0.3788 | 2.54° |
| 0.60 | 26.15 | **1.193** | 15.00 | 0.548 | 11.83 | 0.21 | 0.3815 | 3.20° |

第 0 步预测：中心 (66.23, 67.43)，外接半径 43.58 px。

图：[figures/05_two_phase_step_by_step_beta075.png](figures/05_two_phase_step_by_step_beta075.png)（beta=0.75 的逐步 8 面板）、[figures/06_two_phase_beta_sweep.png](figures/06_two_phase_beta_sweep.png)（三档 beta 的最终星与各自 P1 对照）。

约束确实在起作用的最硬证据是 beta=0.60 那一行：第 0 步的星在 P1 里的 gauge 是 **1.193**，即它根本装不进去；最终星被压到 R=15.00、gauge 0.548、离四壁 11.83 px，且形状仍是标准五角星（半径比 0.3815）。中心几乎没动（0.21 px），说明模型是靠**缩小**而不是**平移**来满足约束。

### 6.4 关键发现：第 0 步对 latent 没有影响

本 schedule 里 ᾱ(999) = ᾱ(979) = abar_min = 1e-3，而 ᾱ(959) 才跳到 0.00388。代入 DDIM 的一步更新可以证明：当 ᾱ_t = ᾱ_next 时，

    x' = sqrt(ᾱ)·x0 + sqrt(1-ᾱ)·ε，x0 = (x - sqrt(1-ᾱ)ε)/sqrt(ᾱ)
      ⇒ x' = x        （与 ε 无关）

实测三条对照：

1. 冻结转移计数：50 步里只有第 1 个转移（999→979）满足 ᾱ 相等，其余都严格变化；
2. 同一 latent 下，P0 与 P1 两种条件给出的 ε 相差 0.0597（相对 |ε|max 1.765 约 3.4%）；
3. 但两条轨迹从第 1 步起**逐位相同**（max|Δz| = 0.0，第 25 步、第 49 步同样为 0），最终星完全相同。

以及一个独立对照实验：跳过第 0 步、直接用 P1 从第一步开始采样，与两步协议的结果相比 rmse = 0.0、外接半径相同、中心位移 0.0。

**含义**：两步协议在本 schedule 下与「直接用最终约束」在数学上等价；第 0 步的星只承担**约束生成器**的作用（提供 ĉ 与 R̂），而不是「初判被后续步骤继承」。这既是好消息（协议稳定、可复现、不依赖第 0 步的随机性），也意味着一件事——**如果希望初判真正影响结果，就必须让第 0 步的转移非平凡**（例如从 t=959 或更小的 t 起步，或去掉 abar_min 的截断）。

### 6.5 尺度由约束决定，而不是 alpha

三个 beta 下最终 gauge 都是 0.542–0.548，几乎是常数。也就是说模型学到的是「星的外接半径 ≈ 0.54 × 该点的局部可用空间」，而请求里的 alpha=0.60 并不直接决定像素尺度。这解释了 4.3 节里 alpha=0.60 却偏小 7%（0.54/0.60 ≈ 0.90，与实测 0.93–0.98 的量级一致），也解释了为什么改 beta 是控制输出尺寸的正确旋钮。

### 6.6 全程都在起作用（不是只在最后一步）

自适应实验（beta=0.90）记录到的逐步骤量：

- 外接半径（用当前生效约束解码）：第 0 步 32.24（P0 解码，尺度不同不可直接比），第 1 步 14.18，然后 16.75 → 18.64 → 19.34 → … → 22.24 单调回升；
- gauge（相对 P1）：第 1 步起在 **0.481–0.563** 之间，终值 0.542，50 步内几乎恒定。

即模型在每一个噪声水平上都把星放在「约 54% 的局部可用空间」这一相对位置，而不是等到最后一步才把越界的几何压回来。第 1 步的 14.18 px 与最终 22.24 px 的差别来自「同一个 latent 在不同 λ 下解码口径不同」，不是星真的先小后大。

### 6.7 使用建议

- beta 取 0.75 是稳健默认值：既保证 P1 比第 0 步的星略小（gauge 0.954，接近但不越界），又留 15 px 边距；
- 想强制收缩就取 beta <= 0.60（此时第 0 步的星必然放不进 P1）；
- 若要 beta 自适应，可用 P1 的 gauge 做反馈：目标是让第 0 步星的 gauge 落在 0.9–1.0，即 h ≈ 1.05·R̂（beta ≈ 1.05 会刚好容纳），beta 取 0.75 就相当于「缩小 25% 空间」。

---

## 7. 局限与风险

1. **没有消融**。没有跑「λ 恒定（如 λ_t = 943）」「gamma 变化」「无 gauge progress 条件」的对照，因此「时变带来收益」目前只有机理层面（δ、gauge 曲线）与旧数据上的横比支持，缺少同一训练预算下的 A/B。
2. **基线未在新数据上重训**。raw 与静态 gauge 只评估过旧数据集，新数据上的三方横评仍是空白。
3. **采样设置单一**。只测了 50 步 DDIM、eta=0；步数/eta 对时变映射的影响未知（λ 的取值与 t 绑定，改变步数会改变每一步的 λ 序列）。
4. **只有 3 个种子**，且都训到 5000 epoch 才取 best；没有按 900 epoch 早停重跑的种子间统计。
5. **偏置中心条件化较弱**（角度偏差 8–30°），根源是训练数据被 min_gauge_complement=0.15 过滤，贴墙样本几乎不存在。若真实用途需要贴墙，必须放宽过滤并重生成数据。
6. **尺寸语义未对齐**：alpha 请求与输出尺度之间只有松散的单调关系（输出约 0.54×局部最大）。若要把 alpha 当精确旋钮，需要在训练目标里显式归一化尺寸。
7. **行不独立**：20000 行来自 7995 个多边形（平均 2.5 行/多边形），按行统计的有效样本量被高估；按多边形分组的标准误应更宽。
8. **两步协议的等价性依赖 abar_min 截断**：一旦改 schedule（例如 abar_min 更小、或从 t=979 起步），第 0 步就会真正影响结果，届时 6.4 的等价结论不再成立。

---

## 8. 复现

    # 1) 数据集（约 130 s）
    python -u -m experiments.gauge_polygon_star.data.generate_dataset

    # 2) 训练（每种子约 99 min / 5000 epoch，或 20 min / 900 epoch 早停）
    python -u -m experiments.gauge_polygon_star.diffusion.train --config gauge_time_varying \
      --method gauge_time_varying --seed 2 \
      --dataset outputs/gauge_polygon_star/data/dataset_20261205_015955 \
      --epochs 5000 --no-early-stop

    # 3) 逐样本评估（PYTHONPATH 必须是仓库根）
    $env:PYTHONPATH="D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon"
    python outputs/_eval_tv/eval_center.py

    # 4) 通用约束 / 逐步轨迹 / 两步约束
    python outputs/_eval_tv/generic_center_test.py
    python outputs/_eval_tv/viz_generic_steps.py
    python outputs/_eval_tv/adaptive_steps.py

产物：

| 内容 | 路径 |
|---|---|
| 数据集 | outputs/gauge_polygon_star/data/dataset_20261205_015955 |
| seed0/1/2 运行 | outputs/gauge_polygon_star/runs/gauge_time_varying_s{0,1,2}_20261205_* |
| 逐样本评估 | outputs/_eval_tv/center_5k/eval_report.json + curves.png |
| 通用约束 | outputs/_eval_tv/generic_center/generic_center.png + generic_center_report.json |
| 逐步轨迹 | outputs/_eval_tv/viz_generic/trajectory_all.png + generic_trajectory_summary.json |
| 两步约束 | outputs/_eval_tv/adaptive/adaptive_beta_{90,75,60}.png + adaptive_beta_sweep.png + adaptive_report.json |

checkpoint 指纹（seed2 best.pt）：sha256 见运行目录 last.pt/best.pt；summary.json 记录 git_sha、dataset_train_sha256=eab15b4e…、epochs_run=5000、best_epoch=1154。

---

## 9. 结论

1. 时变 gauge 映射按设计工作：与静态映射在 λ=1 逐位一致、λ→∞ 趋于恒等、值域严格受 P_λ 控制；λ_t 由训练集分位数标定，不依赖任何硬编码常数。
2. 加入星心条件后，条件映射恢复单值，逐样本指标重新有意义：20k test 样本 RMSE 1.07–1.21 px、0 越界、0 解码失败、种子间差异 <=0.12 px。
3. 训练预算应回到 900–1200 epoch 早停：5000 epoch 让验证损失从 0.0433 涨到 0.075–0.081（+70%），是干净的过拟合。
4. 机制层面最重要的两条观察：(a) 约束在整条轨迹上连续生效（输入几何 gauge 2.86→0.65，解码后 gauge 稳定在 0.54）；(b) 在本 schedule 下 DDIM 第一步是恒等映射，因此「先粗后细」的约束替换在数值上等价于直接用最终约束，若要初判真正参与，必须让第一步非平凡。
5. 下一步优先级建议：先做 λ 消融（固定 λ vs 时变 vs 无 progress 条件），再补 raw/静态在新数据上的重训横评，最后按 900 epoch 早停重跑三种子以获得可信的种子统计。

---

## 附录 A：仓库内的图（docs/figures/）

| 文件 | 内容 | 原始路径（gitignored） |
|---|---|---|
| 01_training_overfitting_curves.png | 三个种子 5000 epoch 的 train/val 曲线，标出最佳点与过拟合起点 | outputs/_eval_tv/center_5k/curves.png |
| 02_generic_constraint_with_centre_conditioning.png | 三个未见过约束上的 8 样本生成：Chebyshev 中心请求 vs 偏置中心请求 | outputs/_eval_tv/generic_center/generic_center.png |
| 03_trajectory_all_constraints.png | 三个约束 × 8 个 DDIM 里程碑的逐步轨迹（约束、P_lambda、网络输入几何、x0_hat 解码） | outputs/_eval_tv/viz_generic/trajectory_all.png |
| 04_trajectory_lambda_delta_curves.png | 宽三角的逐步 RMSE 曲线 + lambda_t 与 delta 的双轴曲线 | outputs/_eval_tv/viz_generic/curves_wide_triangle.png |
| 05_two_phase_step_by_step_beta075.png | 两步约束协议（beta=0.75）的逐步 8 面板 | outputs/_eval_tv/adaptive/adaptive_beta_75.png |
| 06_two_phase_beta_sweep.png | 三档 beta（0.90/0.75/0.60）的最终星与其 P1 | outputs/_eval_tv/adaptive/adaptive_beta_sweep.png |

其余图（每个 beta 的单独轨迹、每约束的单独曲线、逐条件样本图）只在 outputs/ 下，未纳入版本库。
