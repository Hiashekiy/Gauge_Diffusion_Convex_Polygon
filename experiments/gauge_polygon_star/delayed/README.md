# `delayed/` — 延迟多边形条件 Gauge 扩散（多边形确定性构造修订版）

单条主流程，没有第二条实验分支：

```text
Null  →  Z0_hat^(m)  →  (S_m, P_m)  →  DDIM（潜空间）  →  X_out = D_{P_m}(Z0_hat)
```

* 前期（`t > t_m`）：五角星条件与多边形条件都喂 **Null Token**；
* `t_m`：用当前网络（Null 条件）预测干净五角星，**stop-gradient** 提取 `(o, sinθ, cosθ, r)`；
* 由该预测**确定性**构造一个切入五角星的凸多边形（支撑距离 + 单调切入深度二分，边数 5–10，
  碰撞比例求解到 `C* = 0.22`），此后固定；
* 触发之后每一步仍然只喂固定条件，**DDIM 完全在潜空间运行**：状态更新用原始
  `Z0_hat` 与原始 `eps`，不做 Gauge 映射、不重算 `eps_til`；
* 采样结束后**只解码一次**：`X_out = F_{P_m,1}(Z0_hat)`。无效样本不解码，输出保持 `NaN`。

`λ_m = 19 G_m` 只作为切入深度的诊断量上报，不再进入反向扩散过程；`gauge_feedback`、
`feedback_to_ddim` 等旧开关已删除。

## 文件

| 文件 | 作用 |
|---|---|
| `config.py` | YAML 的类型化视图（触发时刻、条件、构造器全为配置项；旧配置的废弃键可读入但被忽略） |
| `star_features.py` | 从 10 个顶点拟合 `(o, θ, r)`；退化预测只报告不修复（无真值兜底） |
| `polygon_generator.py` | 确定性凸多边形：分层法向量（循环角间隔 < π）→ 参考点（含折半回退）→ 支撑距离 → 让空/切入偏移 → 精确线段裁剪算 `C(τ)` → 对 `τ` 二分 → float64 恢复顶点并逐项验证 |
| `halfspace_ops.py` | 半空间/Gauge 原语 + `F_{P,λ}` 族（λ=1 与既有 `Gauge.forward` 逐位一致） |
| `gauge_schedule.py` | log-SNR 进度、smoothstep、`λ_m = 19 G_m`（**仅诊断/报告**，不参与采样） |
| `model.py` | `DelayedDenoiser` = 既有 `MLPDenoiser` 主体 + 五角星编码器 + 多边形边编码器 + 两个独立 Null Token + 融合头 |
| `sampling.py` | 推理：Null 阶段 → 触发 → 固定条件 → 纯潜空间 DDIM → **一次** λ=1 解码；记录原始 Gauge/违反量与解码后 Gauge/违反量 |
| `train.py` | 联合训练 `L = L_pre + L_post`（各自按有效样本数归一化），两段目标都是原始 `Z0`；EMA 教师生成条件 |
| `audit.py` | 实现前审计（数据维度、顶点顺序、特征提取精度、日程、checkpoint 兼容）+ 触发时刻恢复曲线 |
| `evaluate.py` | 1000 样本采样、包含性/形状指标、图、`experiment_manifest.json`（安全 / 构造可用性 / 生成质量分开报告） |
| `replay_old_failures.py` | 用旧版评测存下的触发预测重放旧失败样本，逐样本给出新标签与数值诊断 |
| `visualize.py` | 逐步可视化：原始预测 vs 解码输出、切换前后、曲线、动画 |
| `report.py` | 从产物渲染 `REPORT.md` |
| `export.py` | 把小体积可核对产物复制进 `results/delayed_polygon_gauge_diffusion/deterministic_construction/` |

## 命令

```powershell
$env:PYTHONPATH="."
python -m pytest experiments/gauge_polygon_star/tests -q

python -m experiments.gauge_polygon_star.delayed.train `
  --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659 --seed 0

python -m experiments.gauge_polygon_star.delayed.evaluate `
  --checkpoint outputs/delayed_polygon_gauge_diffusion/training/<run>/best.pt `
  --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659 --split test --n 1000 `
  --outdir outputs/delayed_polygon_gauge_diffusion/eval_test_v2

python -m experiments.gauge_polygon_star.delayed.replay_old_failures `
  --out outputs/delayed_polygon_gauge_diffusion/eval_test_v2/polygon_generation/old_failure_replay.json

python -m experiments.gauge_polygon_star.delayed.visualize `
  --checkpoint outputs/delayed_polygon_gauge_diffusion/training/<run>/best.pt `
  --outdir outputs/delayed_polygon_gauge_diffusion/eval_test_v2/visualization

python -m experiments.gauge_polygon_star.delayed.report `
  --run outputs/delayed_polygon_gauge_diffusion/training/<run> `
  --eval outputs/delayed_polygon_gauge_diffusion/eval_test_v2
```

## 不改动的东西

既有 Gauge 数学（`g_P`、参考点 `c`、半正逆映射）、既有 DDIM 索引约定、既有数据集与原
checkpoint 全部原样复用；旧版（随机拒绝式生成器）的 `training/delayed_s0` 与 `eval_test`
保留为历史对照，新结果只写新的运行目录。

## 与旧版的区别（对应修复方案 §0/§1）

| 项目 | 旧版 | 本版 |
|---|---|---|
| 训练目标 | 后期为 `F_{P,λ(t)}(X0)` | 始终为原始 `Z0` |
| 采样 | 每步 Gauge 映射 + 回写 `eps_til` | DDIM 纯潜空间；末尾解码一次（λ=1） |
| 多边形构造 | 随机提案 + 拒绝重试（`max_attempts_exceeded`） | 支撑距离构造 + 单调 `τ` 二分，无重试 |
| 失败统计 | 一个“成功率” | 触发有效率 / 构造成功率 / 碰撞达标率 / 解码安全率分开 |
| 无效样本 | 可能被排除或填充 | 明确标 `invalid`，输出 `NaN`，不进 Decoder |
