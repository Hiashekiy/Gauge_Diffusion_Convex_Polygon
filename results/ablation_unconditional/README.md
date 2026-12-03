# results/ablation_unconditional/ — 无条件扩散消融证据包

对应方案：`Gauge_Diffusion_Unconditional_Ablation_Plan_v2.1.md`。
**只移除网络的条件输入**；Gauge 函数、参考点 `c`、正逆映射、扩散变量与扩散过程全部沿用现有实现。

主结论见 **[`REPORT.md`](REPORT.md)**；每条产物在 `index.json` 中登记源路径与 SHA256。

## 文件

| 文件 | 内容 |
|---|---|
| `REPORT.md` | 消融报告（含 §15 的 A–F 判定） |
| `audit_record.md` | Phase 0 代码审计记录（扩散变量名称/维度、Gauge 公式、安全定理、现有条件模型清单、多边形分组可行性） |
| `current_state.json` | 同一审计的机器可读版本（含现有 6 个条件模型的配置与 SHA256） |
| `dataset_manifest.json` | 分组数据集的四个 split（样本数/多边形数/每多边形样本数/SHA256/边数直方图） |
| `polygon_split_manifest.json` | 每个 split 的 polygon_id 列表与互斥性证明 |
| `gauge_roundtrip.json` | 真实数据上的 `p → F_P^{-1} → F_P` 往返误差，以及"存储的 latent 与重算一致"检查 |
| `scaler.json` | 仅用 train 拟合的 Gauge / 物理坐标系 scaler |
| `training_runs.csv` | 6 个 run（gauge/raw × seed 0,1,2）的 epoch、best epoch、val MSE、参数量、耗时、checkpoint SHA256 |
| `distribution_metrics.json` | 分布级指标：Gauge 空间 energy distance / MMD / 矩差、形状特征能量距离、安全性（含按 polygon_id 聚类的 bootstrap CI）、多样性 |
| `per_polygon.csv.gz` | 逐 held-out 多边形的原始指标（面积、半径、内外比、越界率、与真实分布的距离） |
| `figures/` | 训练曲线、特征分布（生成 vs 真实）、两个方法的 12 个 held-out 多边形示例 |

## 关键约定

1. **网络输入只有 `(z_t, t)`**：`tests/test_uncond_audit.py` 用签名检查、第三个参数必报错、
   子模块命名扫描、FiLM 输入维度检查、外部元数据不变性、纯 `z_t,t` 反向传播、
   训练源码静态审计等手段机械地证明。
2. **无泄漏**：polygon_id 跨 split 互斥；每个多边形至少 2 个 (θ,α) 样本；scaler 仅用 train。
3. **无后处理**：不做投影、不裁剪；越界率是模型输出的真实统计。

## 重新生成

```powershell
$env:PYTHONPATH="."
python -m experiments.gauge_polygon_star.uncond.make_dataset                 # Phase 0+1
python -m experiments.gauge_polygon_star.uncond.launch --epochs 400          # Phase 3（6 并行，约 9 分钟）
python -m experiments.gauge_polygon_star.uncond.evaluate                     # Phase 4
python -m experiments.gauge_polygon_star.uncond.report                       # Phase 5
python -m experiments.gauge_polygon_star.uncond.export                      # -> 本目录
```
