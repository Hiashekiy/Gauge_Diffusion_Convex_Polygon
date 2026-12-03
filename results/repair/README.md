# results/repair/ — 修复轮证据包（不重新训练）

对 `Gauge_Diffusion_Repair_Plan_No_Retraining.md` 的逐条执行结果。
**未重新训练任何扩散模型、未修改训练定义、未覆盖任何旧结果。**

主结论见 **[`REPORT.md`](REPORT.md)**；复现命令见该文件 §9；
每条产物都记录在 `index.json`（含源路径与 SHA256）。

## 文件

| 文件 | 内容 | 对应 Phase |
|---|---|---|
| `REPORT.md` | 修复轮总报告（含 10 个问题的答案 + 重新训练决策） | 全部 |
| `checkpoint_inventory.csv` / `run_manifest.json` | 6 个 checkpoint 的路径/SHA256/seed/最佳 epoch/可加载性，数据集 hash，schedule 指纹 | 0 |
| `ddim_sweep_summary.csv` | 3 seeds × 5 种 DDIM 步数 × 2 种 ᾱ 索引约定 的汇总指标 | 1 |
| `ddim_paired_summary.json` | 旧/新约定**配对比较**（逐样本 ΔRMSE、改善比例、Wilcoxon p） | 1 |
| `ddim_sampling_sweep.csv.gz` | 18 万行逐样本结果（run/mode/steps/sample_id/RMSE/Chamfer/Hausdorff/越界…） | 1 |
| `latent_geometry_summary.json` | 径向增益 / σ_max / 条件数 的分位数，恒等式检查，A/B 分离 | 2 |
| `latent_geometry_per_sample.csv.gz` | 逐样本潜空间几何量（含 `max_k g`、`1−g`、G_rad、σ_max、κ） | 2 |
| `boundary_stress.csv` | 人造近边界探针（g = 1−δ，δ=1e-1…1e-5） | 2 |
| `regression_runs.csv` / `regression_history.csv` / `regression_summary.json` | 容量完全匹配的确定性回归三实验（raw_rep / gauge_rep / gauge_phys）× 3 seeds | 3 |
| `procrustes_summary.json` / `procrustes_per_sample.csv.gz` | raw/平移/刚体/相似 四档对齐 + 分量（质心、旋转、缩放、尖端角、主轴） | 4 |
| `noise_schedule_audit.md` / `schedule_audit.json` | 训练前向 / DDIM / DDPM posterior 三套 schedule 的一致性审计 | 5 |
| `figures/*.png` | 11 张关键图（DDIM 扫描与 ΔRMSE、增益/奇异值/条件数分布、边界探针、回归曲线与对比、对齐分解） | 全部 |

## 重新生成

```powershell
$env:PYTHONPATH="."
python -m experiments.gauge_polygon_star.repair.inventory        # Phase 0
python -m experiments.gauge_polygon_star.repair.ddim_sweep       # Phase 1  (~10 min)
python -m experiments.gauge_polygon_star.repair.latent_geometry  # Phase 2  (~1 min)
python -m experiments.gauge_polygon_star.repair.regression       # Phase 3  (~40 min)
python -m experiments.gauge_polygon_star.repair.procrustes       # Phase 4  (~2 min)
python -m experiments.gauge_polygon_star.repair.schedule_audit   # Phase 5  (<1 min)
python -m experiments.gauge_polygon_star.repair.report           # 汇总
python -m experiments.gauge_polygon_star.repair.export           # -> results/repair/
```

产物先写入 `outputs/repair_no_retrain/`（git-ignored），再由 `export.py` 压缩导出到本目录。
