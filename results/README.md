# results/ — 可提交的文本证据包

本目录只放**能核对报告每一个数字**的小体积文本/图片。
数据集（`*.npz`）、checkpoint（`*.pt`）、全部图表与日志都在 `outputs/`（已 git-ignore）。

四轮成果：

- `results/`（本目录）—— Gauge-Diffusion 主实验（Phase A–E）
- `results/repair/` —— **修复轮**（不重新训练）：DDIM 索引修复、潜空间坐标基准修正、
  容量匹配回归、四档对齐分解、噪声调度审计，见 `results/repair/REPORT.md`
- `results/ablation_unconditional/` —— **无条件消融**（网络只接收 `(z_t, t)`）：
  分组数据集（多边形互斥）、Raw/Gauge 无条件扩散 × 3 seeds、held-out 多边形上的
  分布/安全/多样性指标，见 `results/ablation_unconditional/REPORT.md`
- `results/delayed_polygon_gauge_diffusion/` —— **延迟多边形条件 Gauge 扩散**（实施方案 v1.0）：
  前期无条件的 Null 前缀 → t_m 用自身预测构造并冻结的凸多边形 → λ 从 19·G_m 收缩到 1 的
  逐步 Gauge 反馈，见 `results/delayed_polygon_gauge_diffusion/REPORT.md`
- `results/delayed_polygon_gauge_diffusion/deterministic_construction/` —— **同一实验的修订版**
  （多边形确定性构造 + 单次最终解码）：训练目标改回原始 `Z0`、DDIM 纯潜空间运行、末尾只做一次
  `D_{P_m}`（λ=1）；多边形由支撑距离 + 单调切入深度二分构造，不再随机重试，见该目录 `REPORT.md`、
  `polygon_generation/old_failure_replay.json`（旧版 148 个失败样本逐样本重放）与
  `figures/predictions_grid.png`（逐步预测观察图）

生成方式（可重复执行，不会重复生成同名目录）：

```powershell
$env:PYTHONPATH="."
python -m experiments.gauge_polygon_star.evaluation.export_results   # -> results/
python -m experiments.gauge_polygon_star.repair.export               # -> results/repair/
python -m experiments.gauge_polygon_star.uncond.export               # -> results/ablation_unconditional/
python -m experiments.gauge_polygon_star.delayed.export              # -> results/delayed_polygon_gauge_diffusion/
python -m experiments.gauge_polygon_star.delayed.export `
  --run training/<run> --eval eval_<tag>                             # -> .../deterministic_construction/
```

`index.json` 记录每个导出文件的**原始路径 + SHA256 + 字节数**，以及导出时的 git SHA 与 Python 环境，
用于溯源。

## 文件说明

| 文件 | 内容 | 对应报告章节 |
|---|---|---|
| `geometry_tests.json` | Phase A 全部数值验收（261k 点正向映射、52k 点往返、24.6k 点 Jacobian、10k 星形、多边形校验 16 用例） | §3 |
| `dataset_meta.json` | 四个 split 的样本数/种子/接受率/拒绝原因/边数直方图/分布统计 | §4 |
| `dataset_report_train.json` | train split 的分布汇总（含 `|z|` 分位数） | §4 |
| `runs_summary.csv` | 6 个训练 run：epoch、最佳 epoch、val MSE、耗时、参数量、**checkpoint SHA256** | §1, §5 |
| `eval_summary_table.csv` | **三方法 × 四子集** 主表（RMSE/旋转/去旋转残差/Hausdorff/Chamfer/半径比/面积/越界率/余量/耗时） | §6.1 |
| `eval_summary.csv` | 同上但按 **seed 展开**（3 seeds × 3 方法 × 4 子集 = 36 行，含全部指标列） | §6.1 |
| `eval_per_sample_metrics.csv.gz` | **逐样本原始指标**（约 4.3 万行），`pandas.read_csv(..., compression="gzip")` 直接可读 | §6, §9 |
| `eval_failure_cases.json` | 每个 (方法, seed, 子集) 的 RMSE 最差 10 例与越界最差 10 例索引/数值 | §9 |
| `eval_summary.json` | 评测元数据：git SHA、环境、DDIM 步数、采样种子、IID 定义、用户多边形新颖度、几何耗时基准 | §1, §6.4 |
| `stress.csv` / `stress.json` | α 压力测试（0.80/0.85/0.90/0.95）三方法越界率、RMSE、余量、投影位移 | §6.3 |
| `analysis.json` | 潜空间条件数/放大倍数、**确定性回归天花板**、误差-条件数相关性、DDIM 步数扫描 | §8 |
| `method_report_gauge_test.json` | Gauge 在 test 上的逐样本记录（1000 例，含误差/余量/放大倍数） | §8, §9 |
| `method_report_raw_test.json` | Raw 同上 | §6.2 |
| `method_report_gauge_ood.json` | Gauge 在 OOD 上同上 | §6.4 |
| `ablation_pooling_{perdirection,globalpool}.json` | 编码器池化消融（同预算同容量） | §10.3 |
| `report_data.json` | 上面所有文件的汇总快照（报告写作时读取，一次看全） | 全部 |
| `figures/*.png` | 报告中引用的 18 张图（几何、数据集、主方法图组、方法对比、α 曲线、条件数、Demo 输出） | 各处 |

## 图目录

| 文件 | 内容 |
|---|---|
| `fig_geometry_gauge_field.png` | Gauge 等值线（level 1 = 多边形边界）+ 正则格点经 `F_P` 的形变 |
| `fig_geometry_jacobian.png` | Jacobian 解析 vs 中心差分（4 个分量） |
| `fig_geometry_star_examples.png` | 12 个多边形与目标五角星 |
| `fig_dataset_500_samples.png` | 500 样本网格（多边形 + 目标星形） |
| `fig_dataset_distributions.png` | 边数/内切圆/长宽比/星半径/潜变量范数/余量等分布 |
| `fig_gauge_gallery.png` | Gauge 在 test 上 24 个预测（m=3–14） |
| `fig_gauge_error_analysis.png` | RMSE 分布 + 贴墙余量分布 + 误差 vs `1/(1−g)` |
| `fig_gauge_latent_space.png` | 多边形内部点与其潜像（symlog，展示 4–5 个数量级的拉伸） |
| `fig_gauge_worst_cases.png` | Gauge 最差 8 例（不挑成功案例） |
| `fig_raw_gallery.png` | Raw 在 test 上 24 个预测（同机位对比） |
| `fig_eval_metrics_iid.png` / `fig_eval_metrics_ood.png` | 三方法安全性/形状指标柱状图（3 seeds mean±std） |
| `fig_eval_decomposition_iid.png` | 误差 Procrustes 分解（旋转/缩放/残差） |
| `fig_stress_alpha_curves.png` | α→1 时越界率/RMSE/余量/投影位移 4 面板 |
| `fig_stress_examples_alpha095.png` | α=0.95 时最差 raw 越界案例（`×` 标出越界顶点） |
| `fig_analysis_amplification.png` | 逐样本误差 vs 潜空间放大倍数 |
| `fig_analysis_ddim_steps.png` | 10–200 步 DDIM 的质量/安全性曲线 |
| `fig_user_polygon_demo.png` | CLI 对示例用户多边形的输出（模型 + Oracle + 安全判定） |
