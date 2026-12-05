# 地图条件化 · 逐点时变 Gauge 轨迹扩散：实现与验收报告

> 状态：**代码已实现、测试已通过、未训练**。本报告中的任何数值均来自合成数据与前向冒烟，
> 不代表真实地图数据上的训练效果。

## 1. 分支与基线

- 新分支：`feature/map-conditioned-pointwise-trajectory-diffusion`
- 基准 commit：`3b95eb0`（`feature/time-varying-gauge-diffusion`，当时与 `main` 同点）
- 未推送、未合并、未改动 `main`；旧五角星包、旧 checkpoint、旧报告均未修改。
- 旧 checkpoint 不能加载进新网络（结构完全不同），代码中也没有加载路径。

## 2. 改动文件清单

全部为新增，未修改既有文件（旧的 `gauge_polygon_star` 一字未动）：

```
configs/trajectory/map_conditioned_pointwise_gauge.yaml        74
scripts/smoke_trajectory_forward.py                           102
src/gauge_trajectory_diffusion/__init__.py                     23
src/gauge_trajectory_diffusion/geometry/{__init__,pointwise_gauge,corridor_constraints}.py
src/gauge_trajectory_diffusion/data/{__init__,batch,trajectory_interface,synthetic}.py
src/gauge_trajectory_diffusion/models/{__init__,embeddings,map_encoder,
        trajectory_token_encoder,trajectory_dit,model}.py
src/gauge_trajectory_diffusion/diffusion/{__init__,gauge_schedule,scalers,
        process,sample,train}.py
src/gauge_trajectory_diffusion/losses/{__init__,epsilon_loss,trajectory_loss,
        map_collision_loss}.py
src/gauge_trajectory_diffusion/evaluation/{__init__,geometry_validation,map_alignment}.py
src/gauge_trajectory_diffusion/utils/{__init__,coordinate_transform,map_sampling}.py
tests/trajectory/{conftest,test_pointwise_gauge,test_network_shapes,
        test_no_polygon_encoder,test_map_alignment,test_diffusion_scalers,
        test_losses,test_corridor_safety}.py
```

## 3. 表示、条件与网络

- 轨迹：`X_0 ∈ R^{N×2}`，N=128 默认、256 支持；按弧长等距重采样，首点=start、末点=goal；
  **无 B-spline 控制点**，输出按相邻点直线段解释。
- 约束：N-1 个凸走廊 `C_1..C_{N-1}`；`P_1=C_1`、`P_i=C_{i-1}∩C_i`、`P_N=C_{N-1}`。
  因此 `x_i ∈ P_i ⊆ C_i` 且 `x_{i+1} ∈ P_{i+1} ⊆ C_i`，由 `C_i` 凸性得线段安全。
- 每点独立 gauge：`g_{P_i}(z_i-c_i) = max_j n_ij^T(z_i-c_i)/d_ij`，
  `F_{P_i,λ}(z_i)=c_i+(z_i-c_i)/(1+g_i/λ)`；λ=1 即静态映射，λ→∞ 趋近恒等。
- **多边形只进 Gauge**：`models/` 下没有 Polygon Encoder / Edge MLP，DiT 不接受
  normals、distances、polygon mask；改变多边形只能通过 `u_t` 间接影响网络（有测试验证）。
- 逐次去噪前的链条（代码与训练、采样共用同一实现）：

  `q_t → Denorm_L → z_t → F_{P_i,λ_t} → x̃_t → Norm_G → u_t →`
  `Map Encoder + 局部查询(x̃_t) → Token Encoder → DiT → ε̂ ∈ R^{B×N×2}`

- 双路地图编码：occupancy 与 SDF 各自 Stem+ResBlock，1/8 融合后降采样到 1/16、1/32，
  各投影 256 维并附物理坐标位置编码，展平得 `H_M ∈ R^{B×1344×256}`；局部查询取
  1/8 与 1/16 两尺度，越界返回 validity mask（不 clamp），越界标记为可学习固定向量。
- Token：`f_i=[u_{t,i}, h_{M,i}, m_i(valid/first/last)]`，`h_i=MLP(f_i)+PE(i)`；
  `H_C=[H_M, e_s, e_g]` 作为 cross-attention 的 K/V。
- DiT：hidden 256、8 层、8 头（head_dim 32）、FFN 4×、GELU、LayerNorm、AdaLN-Zero；
  `c_t = MLP(PE(t)) + MLP(r_t)`；输出头 `Linear(256→2)`，零初始化。总参数 **18,956,034**
  （第二轮审查把步长卷积从 `3×3/stride 2/pad 1` 改成 `kernel=stride`、`padding=0` 后减少
  758,080，原因见 5.2）。
- 下采样卷积一律 `kernel == stride`、`padding = 0`，使 `1/s` 特征单元恰好覆盖
  `[s·j, s·j + s - 1]`，与 `feature_physical_coordinates` 的单元中心约定一致。

## 4. 前向冒烟（N=128 / N=256）

命令：`PYTHONPATH=src python scripts/smoke_trajectory_forward.py --steps 4`

| 项目 | N=128 | N=256 |
| --- | --- | --- |
| `u_t` / `x_t` / `ε̂` | (2,128,2) | (2,256,2) |
| Map tokens | (2,1344,256) | (2,1344,256) |
| 单次去噪前向 | 116.5 ms | 115.3 ms |
| 合成数据标定的 λ_max | 2810.3 | 2760.8 |
| 4 步 DDIM 输出 | (2,128,2)，有限 | (2,256,2)，有限 |

λ_max 每个 N 单独标定（`max(10, 99·Q_0.99(G))`），这里只是合成几何的结果，**不是**本项目
数据集上的数值——真实数据必须用 `calibrate_lambda_max` 重新标定，配置里保持 `null`。

## 5. 测试结果

`PYTHONPATH=src python -m pytest tests -q` → **321 passed in 25.4 s**
（既有 243 个 + 新增 46 个 + 第一轮审查回归 15 个 + 第二轮审查回归 17 个，无回归、无跳过）。

新增 46 个用例覆盖规格 16.1–16.7：

| 组 | 内容 | 结果 |
| --- | --- | --- |
| 16.1 Gauge | N=128/256 逐点独立多边形正逆往返；与 `Gauge` 参考实现逐点一致；λ 映射关系 `g_x=λg/(λ+g)`；大 λ≈恒等；padding 被忽略；越界逆映射抛错；射线随半径增大趋近边界 | 7 passed |
| 16.2 形状 | N=128/256 全链路形状；map tokens (2,1344,256)；context (2,1346,256)；`ε̂` (B,N,2) | 4 passed |
| 16.3 无 Polygon Encoder | `models/` 无 polygon 模块/命名参数/token；改多边形确实改变网络输入与输出 | 3 passed |
| 16.4 地图对齐 | 物理↔网格往返；y 轴朝上；ramp 采样误差 <1e-5；1/8、1/16、1/32 各尺度一致；越界 valid=False 且不 clamp | 6 passed |
| 16.5 扩散/缩放器 | λ_0=1、λ_{T-1}=λ_max、λ 单调；DDIM 只更新 q；两套 scaler 独立；网络输入是 Gauge 像而非潜变量；整轮采样只用一套多边形 | 8 passed |
| 16.6 损失 | mask 归一化；Huber 分段；地图损失惩罚碰撞与越界；梯度回传到轨迹点；GT 用 λ=1、地图用 λ_t；返回 loss/loss_epsilon/loss_gt/loss_map/snr_weight/lambda_t；SNR 权重公式与开关 | 9 passed |
| 16.7 凸走廊 | 相邻交集非退化；逐点多边形等于相邻走廊交集；安全样本全过；点越界/端点漂移被拒；凸走廊内任意线段在走廊内；出走廊线段被检出；空交集被拒 | 9 passed |

### 5.1 外部审查发现并已修复的问题

审查（2026-12-05）在远程分支 `00030d4` 上提出 6 个确定性问题，全部复核属实并已修复：

| # | 问题 | 修复 | 回归测试 |
| --- | --- | --- | --- |
| 1 | `training_losses` 用 CPU 默认设备抽 `t`/`ε`，CUDA 上 `q_sample` 设备不一致 | 新增 `TrajectoryDiffusionProcess.draw_noise`：按 `q0.device` 抽（generator 在 CPU 时先抽后搬） | `test_draw_noise_*`（3 个，含 2 个 CUDA 跳过用例）+ `test_training_losses_run_on_cuda` |
| 2 | `sample()` 未把多边形移到 batch 设备/精度 | 入口只在设备或精度不一致时 `.to()`（保持对象身份） | `test_sample_moves_polygons_to_the_state_dtype` |
| 3 | 冒烟脚本把未标准化的 `Z_0` 当作 `q_0` 传给 `calibrate_lambda_max` | 改为 `q0 = latent.torch_norm(z0)`（与 conftest 一致），λ_max 数值已重跑 | 冒烟重跑：λ_max 2810.3 / 2760.8 |
| 4 | Map Token 位置编码用归一化 `[0,1]` 网格且 y 方向翻转，与物理坐标声明不符 | 新增 `feature_physical_coordinates(geom, h, w)`：按 cell 中心的物理米制坐标编码，y 向上，原点/分辨率/视野无关 | `test_position_code_*`（2 个）+ `test_map_tokens_depend_on_the_map_origin` |
| 5 | 碰撞检查固定 8 个采样点，与线段长度/分辨率无关 | 默认按 `0.5×resolution` 自适应采样；新增栅格 `segment_occupancy_hit`（Amanatides-Woo 逐格遍历）检测窄障碍；`safe_clearance` 与 `robot_radius` 相加为所需净距 | `test_segment_traversal_catches_a_one_cell_obstacle`、`test_fixed_count_sampling_would_have_missed_that_cell`、`test_required_clearance_adds_the_robot_radius`、`test_validation_flags_an_occupied_segment` |
| 6 | `HalfspaceSet.gauge()` 返回逐面矩阵而非 `max_j` | 取 `.max(axis=-1)`，与 `g_P` 定义一致 | `test_halfspace_set_gauge_returns_the_max_face` |

同时补了逐样本走廊接口（`polygons_from_corridors` 接受"每样本一套走廊"，按 Jmax 补齐），
修复了第 3 项带来的 λ_max 变化，并新增 `validation:` 配置块（`robot_radius`、`safe_clearance`、
`collision_spacing_fraction`、`use_occupancy_traversal`）与 `map.pos_reference`。

### 5.2 第二轮审查发现并已修复的问题

| # | 问题 | 修法 | 位置 |
| --- | --- | --- | --- |
| 1 | Map Encoder 特征坐标与 CNN 感受野中心相差 `(s-1)/2`（1/8 偏 3.5 px、1/32 偏 15.5 px），位置编码与局部采样都建立在错误坐标上 | 下采样卷积改为 `kernel=stride`、`padding=0`（`ConvNormAct` 拒绝其它组合），使 `1/s` 单元恰为 `[s·j, s·j+s-1]` | `models/map_encoder.py` |
| 2 | 余弦退火 `T_max` 以 epoch 计，却每 batch `scheduler.step()`；1200 epoch × 500 batch 会在约 2.4 个 epoch 内退到下限 | `train_step` 不再动调度器；新增 `on_epoch_end()` / `train_epoch()`，每 epoch 步进一次；`warmup_epochs` 实现为线性预热 | `diffusion/train.py` |
| 3 | `gauge_input_scaler` 取 `q0_all[:max_samples]`，按地图排序的数据只会拟合前几张图 | 改用 `deterministic_subset` 固定种子全量抽样，索引同步到多边形；诊断记录 `split_size` / `sample_selection` / `selected_index` | `diffusion/scalers.py` |
| 4 | `validation.use_occupancy_traversal` 从未接到安全检查上，漏传 occupancy 会静默降级为 SDF 采样 | 新增 `ValidationConfig` / `validate_with_config`：要求栅格却未提供时抛 `ValidationConfigError`；`validate_trajectory(require_occupancy=True)` 同样报错 | `evaluation/validation_config.py` |
| 5 | 栅格遍历在恰好穿过格点处双轴步进存在方向不对称 | 角点接触按闭单元处理：检查该角周围 8 个单元，任一占用即碰撞，然后双轴同时步进；循环改为按参数 `t <= 1` 终止（端点在格线上时不再跑出地图） | `evaluation/geometry_validation.py` |

第二轮 17 个回归用例（`tests/trajectory/test_review_round2.py`）：下采样卷积必须
`kernel == stride`；单像素只落入一个单元（3×3 会漏成两个）；YAML `validation:` 块可加载；
要求栅格却不给时报错；`validate_with_config` 报告 `occupancy_hits` 与 `collision_spacing`；
余弦学习率按 epoch 步进且与闭式解一致；`train_step` 不触碰调度器；预热线性；scaler 抽样
覆盖整个 split 且可复现；角点接触镜像对称（地图与路径一起镜像）；角接触占用判为碰撞。

关键实现细节（容易被误判的两点）：

- `F_P` 把整平面映入 `int(P_λ)`，但**不**保证落在静态 `P` 内：`g(x)=λg_z/(λ+g_z)`，
  只有 λ=1 时才 `g<1`。测试按此断言。
- DDIM 跳步一律使用**下一采样时刻**的 `ᾱ`（沿用已修复语义，未重新引入 off-by-one）。

## 6. 明确未做的事

- **未训练**：`diffusion/train.py` 只提供 `TrajectoryTrainer`（AdamW + 余弦退火）与
  `train_step` 的实现，本次没有任何调用，没有跑 `train.py`/accelerate/torchrun。
- **未产生梯度更新**：没有执行 `optimizer.step()`。
- **未生成 checkpoint**：仓库内无新 `.pt` 文件；`configs/.../gauge.lambda_max` 保持 `null`。
- **无真实数据**：所有冒烟与测试使用 `data/synthetic.py` 的合成地图/走廊，因为本仓库没有
  真实栅格地图与轨迹数据集。

## 7. 未实现或无法验证（不得当作已完成）

1. 真实数据集 loader（栅格地图 + 连续轨迹 + 走廊生成）未实现；只有接口与合成数据。
2. `λ_t` 调度只在合成数据上标定过；真实数据上的 `λ_max`、`Q_0.99(G)`、稀疏区退化仍需实测。
3. 两种采样模式（A 通用画布多边形引导 / B 真实走廊）**只实现了接口与冒烟**，没有训练后的
   质量评估，也没有验证"通用多边形训练分布兼容性"。
4. 未做 λ 消融、未对比 raw/静态 baseline、未做去噪器参数量/层数的消融。
5. 未与旧五角星时变实验做同分布对照（数据分布不同，不能直接比指标）。
6. 地图编码只验证了坐标对齐与形状，没有验证 occupancy/SDF 两路特征是否真的被学到。
7. CUDA 用例已写好但本机无 GPU，只有 CPU 路径实测；首次真机训练前应跑一遍 GPU 冒烟。
8. 通用多边形与训练走廊的输入分布差异仍未诊断（固定噪声、对比多个 t 的 `x_t`/`u_t` 统计）。
9. 推理仍复用 `TrajectoryBatch`（要求 `trajectory_gt`），尚未拆出只含地图/起终点的条件批次。
10. `corridors_along_polyline` 是固定宽度矩形管道，不是绕障走廊；真实数据集接入前必须替换。
