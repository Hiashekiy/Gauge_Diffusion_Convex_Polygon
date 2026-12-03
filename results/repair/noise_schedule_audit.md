# 噪声调度一致性审计 (Phase 5)

本轮**不改变训练定义、不重新训练、不复用不同的 schedule 评估旧权重**。

## 1. 旧 checkpoint 训练时实际使用的 schedule

| 参数 | 值 |
|---|---|
| num_timesteps | 1000 |
| schedule | cosine (s = 0.008) |
| abar_min (clamp) | 0.001 |
| ᾱ[0] / ᾱ[T-1] | 0.999958694 / 1.000e-03 |
| clamp 生效步数 / 起始 t | 21 / 979 |
| ᾱ 数组 SHA256 | `315ea40b5d5af8f937ae511a923def3be555c6dd924a1bed70d8e862e6060ee9` |
| 数组落盘 | `outputs\repair_no_retrain\schedule\abar_315ea40b5d5a.npy` |
| 使用该 schedule 的 run | gauge_s0_20261203_185414, gauge_s1_20261203_185414, gauge_s2_20261203_185414, raw_s0_20261203_185414, raw_s1_20261203_185414, raw_s2_20261203_185414 |

### 三套 schedule 的一致性（同一 schedule 下逐 t 检查）

| 量 | 未截断区最大相对偏差 | 截断区最大绝对偏差 | 截断区最大相对偏差 |
|---|---|---|---|
| `betas` 累乘能否复原 ᾱ | 3.280e-07 | 1.000e-03 | — |
| 有效 β̃_t 与 code `betas` | 7.919e-04 | — | 9.990e+29 |
| posterior coef1 | 7.918e-04 | 3.162e-02 | 3.162e+28 |
| posterior coef2 | 1.614e-07 | 9.684e-01 | 9.684e-01 |
| posterior variance | 7.919e-04 | 9.990e-01 | 9.990e+29 |

截断区内 code 使用的 `betas` 最大 9.990e-01，而该 ᾱ 数组自身蕴含的有效 β̃ 最大仅 6.604e-02（截断后 ᾱ 恒定，β̃ 应为 0）。因此截断区的**相对**偏差会因参考值≈0 而失去意义，应以**绝对**偏差解读。

### DDIM 是否依赖 posterior 系数

把 `posterior_*` 全部替换为 NaN 后，DDIM 采样结果与正常情况**逐位相同**：`True`。 说明本轮所有 DDIM 结果只依赖 ᾱ（与训练前向一致），posterior 的不一致**不影响**本轮结论。

## 2. 结论

1. **训练前向过程**（`q_sample`）与 **DDIM 推理** 使用同一个 ᾱ 数组（含 `abar_min` 截断），二者内部一致；`abar_*.npy` 已落盘并可校验 SHA256。
2. **DDPM posterior 系数** 由未截断的 `betas` 推导，而 ᾱ 被截断，因此在截断区（本实验为 t ≥ 979，共 21 步）不再等于由 ᾱ 反推的精确高斯后验。见上表右侧列。
3. 本轮**只使用 DDIM**，而 DDIM 不读取 posterior（上文的 NaN 替换实验已证明逐位相同），所以该不一致**不影响**本轮的 RMSE/越界率等结论，也**不构成重新训练的理由**。
4. 若将来要使用 ancestral DDPM 采样，必须先建立内部一致的 schedule（或同时截断 `betas` 再推导 posterior），届时应视为一次新的训练配置。

## 3. 复现

```powershell
python -m experiments.gauge_polygon_star.repair.schedule_audit
```
