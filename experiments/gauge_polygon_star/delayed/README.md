# `delayed/` — 延迟多边形条件 Gauge 扩散（实施方案 v1.0）

单条主流程，没有第二条实验分支：

```text
Null  →  X0_hat^(m)  →  (S_m, P_m)  →  λ_m = 19 G_m  →  λ(t) ↘ 1  →  X_final ∈ P_m
```

* 前期（`t > t_m`）：五角星条件与多边形条件都喂 **Null Token**；
* `t_m`：用当前网络（Null 条件）预测干净五角星，**stop-gradient** 提取 `(o, sinθ, cosθ, r)`；
* 由该预测随机生成一个**切入**五角星的凸多边形（半空间构造，边数 5–10，碰撞比例 0.15–0.30），此后固定；
* 倍率从 `λ_m = 19 G_m` 沿 log-SNR 进度 + smoothstep，在对数空间平滑收缩到 **严格 1**；
* 每一步把 Gauge 映射后的干净预测重新写成一致的 `ε̃` 后交给原 DDIM 更新。

## 文件

| 文件 | 作用 |
|---|---|
| `config.py` | YAML 的类型化视图（触发时刻、条件、生成器、Gauge 调度全为配置项） |
| `star_features.py` | 从 10 个顶点拟合 `(o, θ, r)`；退化预测只报告不修复（无真值兜底） |
| `polygon_generator.py` | 批量随机凸多边形：法向角间隔、参考点、支撑值、切入/让空、有效性 8 项、精确裁剪算碰撞比例、自适应重采样 |
| `halfspace_ops.py` | 半空间/Gauge 原语 + `F_{P,λ}` 族（λ=1 与既有 `Gauge.forward` 逐位一致） |
| `gauge_schedule.py` | log-SNR 进度、smoothstep、对数收缩、`λ_m = 19 G_m`、切换误差 |
| `torch_ops.py` | 训练用的 float32 镜像（Gauge 值、映射、违反量、进度、λ 调度） |
| `model.py` | `DelayedDenoiser` = 既有 `MLPDenoiser` 主体 + 五角星编码器 + 多边形边编码器 + 两个独立 Null Token + 融合头；`load_backbone_from_checkpoint` 做形状兼容审计 |
| `sampling.py` | 完整推理：Null 阶段 → 触发 → 固定条件 → 逐步 Gauge 反馈 → 末步 λ=1；逐步记录 λ/Gauge/违反量/位移 |
| `train.py` | 联合训练 `L = L_pre + L_post`（各自按有效样本数归一化），EMA 教师生成条件，记录失败率与切换误差 |
| `audit.py` | 实现前审计（数据维度、顶点顺序、特征提取精度、日程、checkpoint 兼容）+ 触发时刻恢复曲线 |
| `evaluate.py` | 采样、逐步记录、包含性/形状指标、图、`experiment_manifest.json` |
| `report.py` | 从产物渲染 `REPORT.md` |

## 命令

```powershell
$env:PYTHONPATH="."
python -m pytest experiments/gauge_polygon_star/tests -q

python -m experiments.gauge_polygon_star.delayed.audit `
  --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659

python -m experiments.gauge_polygon_star.delayed.train `
  --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659 --seed 0

python -m experiments.gauge_polygon_star.delayed.audit `
  --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659 `
  --checkpoint outputs/delayed_polygon_gauge_diffusion/training/delayed_s0/best.pt

python -m experiments.gauge_polygon_star.delayed.evaluate `
  --checkpoint outputs/delayed_polygon_gauge_diffusion/training/delayed_s0/best.pt `
  --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659 --split test --n 1000

python -m experiments.gauge_polygon_star.delayed.report `
  --run outputs/delayed_polygon_gauge_diffusion/training/delayed_s0 `
  --eval outputs/delayed_polygon_gauge_diffusion/eval_test
```

## 不改动的东西

既有 Gauge 数学（`g_P`、参考点 `c`、半正逆映射）、既有 DDIM 索引约定、既有数据集、
既有 checkpoint 与既有配置全部原样复用；新增代码只在 `delayed/` 内，结果只写
`outputs/delayed_polygon_gauge_diffusion/`。
