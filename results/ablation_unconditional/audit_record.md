# Phase 0 代码审计记录（无条件消融）

- git SHA：`42a21d42b932be093bcea1e9ed95cd533f524dd4`
- 扩散变量：`latent_vertices (dataset field) / z in geometry.gauge.Gauge`，`z = F_P^{-1}(p) = c + (p - c) / (1 - g_P(p - c))`
- 每样本形状 `[10, 2]` → 展平维度 **20**
- 坐标系：canvas pixels (absolute coordinates, NOT centre-relative)
- 参考点：c = Chebyshev centre of the polygon (unchanged)
- Gauge：`g_P(v) = max_j (n_j . v) / d_j, d_j = b_j - n_j^T c`
- 正向：`F_P(z) = c + (z - c) / (1 + g_P(z - c))`
- 逆向：`F_P^{-1}(p) = c + (p - c) / (1 - g_P(p - c))`
- 安全定理：g_P(F_P(z) - c) = g/(1+g) < 1 for every finite z
- scaler 协议：global CoordScaler fitted on the train split only (per experiment)

## 现有条件模型（C 组参考，不重训、不覆盖）

| run | method | seed | 参数 | val MSE | data_dim | hidden | blocks | cond_dim | pool |
|---|---|---|---|---|---|---|---|---|---|
| `gauge_s0_20261203_185414` | gauge | 0 | 9.64 M | 0.05149 | 20 | 512 | 8 | 256 | per_direction |
| `gauge_s1_20261203_185414` | gauge | 1 | 9.64 M | 0.05127 | 20 | 512 | 8 | 256 | per_direction |
| `gauge_s2_20261203_185414` | gauge | 2 | 9.64 M | 0.05210 | 20 | 512 | 8 | 256 | per_direction |
| `raw_s0_20261203_185414` | raw | 0 | 9.64 M | 0.00520 | 20 | 512 | 8 | 256 | per_direction |
| `raw_s1_20261203_185414` | raw | 1 | 9.64 M | 0.00527 | 20 | 512 | 8 | 256 | per_direction |
| `raw_s2_20261203_185414` | raw | 2 | 9.64 M | 0.00403 | 20 | 512 | 8 | 256 | per_direction |

## 多边形分组可行性

- 结论：the existing dataset has exactly one (theta, alpha) per polygon, so polygon-disjoint splits are vacuous there
- 处理：a new dataset is generated with several (theta, alpha) per polygon

## 新数据集

| split | 样本 | 多边形 | 每多边形 | profile | 文件 | SHA256 |
|---|---|---|---|---|---|---|
| train | 12000 | 3000 | 4 | train | `train.npz` | `448e94774874…` |
| val | 1200 | 300 | 4 | train | `val.npz` | `0f228ba6e69f…` |
| test | 1200 | 300 | 4 | train | `test.npz` | `f53cef23f78e…` |
| test_ood | 800 | 200 | 4 | ood | `test_ood.npz` | `7cacfcf6521d…` |

- **多边形互斥**：True（重叠：无）
- Gauge 往返：最大绝对误差 **1.42e-14 px**（2000 个真实样本，容差 1e-09 px）
- scaler（仅 train 拟合）：gauge mean [np.float64(63.911), np.float64(63.652)] / std [np.float64(35.442), np.float64(35.48)]；raw mean [np.float64(63.893), np.float64(63.673)] / std [np.float64(20.994), np.float64(21.112)]
