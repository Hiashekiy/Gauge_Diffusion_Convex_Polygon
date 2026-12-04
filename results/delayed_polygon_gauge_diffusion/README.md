# results/delayed_polygon_gauge_diffusion/ — 可提交的证据包

延迟多边形条件 Gauge 扩散（实施方案 v1.0）的证据包。
完整产物（checkpoint、逐样本 npz、全部图与日志）在
`outputs/delayed_polygon_gauge_diffusion/`（已 git-ignore）。

主报告：**[`REPORT.md`](REPORT.md)**。

| 文件 | 内容 |
|---|---|
| `AUDIT.md` + `dataset_audit.json` / `schedule_audit.json` / `checkpoint_audit.json` / `trigger_audit.json` | 实现前审计：数据维度与顶点顺序、特征提取对数据集参数的精度、噪声日程与 DDIM 约定、既有 checkpoint 兼容性、触发时刻 t_m 的恢复曲线 |
| `config_resolved.yaml` / `config/delayed_polygon_gauge.yaml` | 本次实验实际解析出的配置，与新增的配置文件本身 |
| `experiment_manifest.json` / `checkpoint_info.json` | 采样清单（步数、seed、逐/步摘要）与 checkpoint 来源/审计 |
| `training/summary.json` / `loss_pre_post.json` / `switch_mismatch.json` / `polygon_generation_report.json` | 训练汇总、前后两阶段 loss、切换误差分布、训练期多边形生成统计 |
| `polygon_generation/polygon_generation_report.json` | 采样期多边形生成报告（含失败原因的结构性分析） |
| `evaluation/polygon_containment.json` / `shape_metrics.json` | 最终包含性（违反量/gauge/线段）与形状指标（含"纯几何参照"） |
| `evaluation/step_trace_sample01.json` | 单样本逐步记录：每步 `X_t`、原始/映射后顶点、`λ`、gauge、违反量 |
| `figures/*.png` | 报告里引用的图（λ 收缩、gauge 映射前后、样例、切换回放、最终步对照） |

生成方式（可重复执行）：

```powershell
$env:PYTHONPATH="."
python -m experiments.gauge_polygon_star.delayed.audit  --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659
python -m experiments.gauge_polygon_star.delayed.train  --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659 --seed 0
python -m experiments.gauge_polygon_star.delayed.audit  --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659 `
    --checkpoint outputs/delayed_polygon_gauge_diffusion/training/delayed_s0/best.pt
python -m experiments.gauge_polygon_star.delayed.evaluate --checkpoint outputs/delayed_polygon_gauge_diffusion/training/delayed_s0/best.pt `
    --dataset outputs/gauge_polygon_star/data/dataset_20261203_181659 --split test --n 1000
python -m experiments.gauge_polygon_star.delayed.visualize --checkpoint outputs/delayed_polygon_gauge_diffusion/training/delayed_s0/best.pt
python -m experiments.gauge_polygon_star.delayed.report   --run outputs/delayed_polygon_gauge_diffusion/training/delayed_s0 `
    --eval outputs/delayed_polygon_gauge_diffusion/eval_test
python -m experiments.gauge_polygon_star.delayed.export   # -> results/delayed_polygon_gauge_diffusion/
```

`index.json` 记录每个导出文件的原始相对路径、SHA256、字节数，以及导出时的 git SHA 与 Python 环境。
