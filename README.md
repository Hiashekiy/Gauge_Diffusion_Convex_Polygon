# Gauge-Diffusion：任意凸多边形内五角星生成

在固定 128×128 画布上，给定**任意有界满维凸多边形** `P`（3–32 边）与星形参数 `(θ, α)`，
用 Gauge 映射 `F_P` 把平面压进 `int(P)`，在**逆映射潜空间**训练条件 DDPM 生成 10 顶点五角星，
并与 Raw DDPM、Raw DDPM + Projection 在完全相同的预算下对比。

> 独立理论验证实验。**不接入、不修改 GeoPath-Diffuser 主干**；不引入 CPCG / ALM / QP / 终端投影；
> 第一版固定 λ=1。

## 结论摘要

| | 结果 |
|---|---|
| 几何 | 261k 点正向映射越界量**恰好 0**；26 万点成员判断 0 失配；往返误差 2.8e-14 px；Jacobian 4.5e-9；1 万星形全部在内部 |
| 学没学会五角星 | 学会了：IID RMSE **1.88 px**、100% 简单闭环、OOD 1.85 px、手绘 1.62 px |
| 安全性 | Gauge **0% 越界 / 余量 +1.0~+3.7 px**；Raw 0–13.0% 越界（α 越大越糟）；Projection 余量**恒为 0**（贴墙） |
| 代价 | Gauge 形状精度比 Raw 差 **4.4 倍**，且两者**都已吃满各自的表征上限**（1.93 / 0.46 px）→ 差距源于**逆映射潜空间的条件数**，不是训练不足 |

完整推理、图表与诚实清单见 **[`experiments/gauge_polygon_star/REPORT.md`](experiments/gauge_polygon_star/REPORT.md)**。

## 目录结构

```text
.
├── docs/                       实验规范（原始需求）
├── experiments/gauge_polygon_star/   全部源代码（见其 README）
│   ├── geometry/               多边形校验、半空间、Gauge、星形、随机多边形
│   ├── data/                   数据集生成与加载、20 个手绘多边形
│   ├── models/                 条件编码器、MLP denoiser、坐标标准化
│   ├── diffusion/              cosine 调度、DDIM、三种方法、训练、采样
│   ├── evaluation/             Phase A 验收、指标、I/OOD 评测、α 压力测试、
│   │                           主方法图组、条件数与天花板分析、结果导出
│   ├── demo/app.py             Tkinter 交互画布（模型 + Oracle + 安全检查）
│   ├── infer.py                用户多边形 CLI
│   ├── tests/                  72 个 pytest 用例
│   ├── configs/                data / gauge_ddpm / baseline_ddpm / ablation
│   ├── README.md               代码结构与复现命令
│   └── REPORT.md               实验报告（交付主体）
├── results/                    可提交的文本证据包（JSON/CSV/关键图，见其 README）
├── outputs/                    工作产物：数据集、checkpoint、全部图表与日志（git-ignore）
└── requirements.txt
```

## 快速开始

```powershell
$env:PYTHONPATH="."                       # 仓库根目录下执行
E:\CondaEnvData\envs\GGMPC\python.exe -m pytest experiments/gauge_polygon_star/tests -q
```

复现完整实验（几何验收 → 数据集 → 训练 → 评测 → Demo）见
[`experiments/gauge_polygon_star/README.md`](experiments/gauge_polygon_star/README.md) §3。

已有产物直接可用：

```powershell
# 用示例多边形跑一次推理（自动挑选最好的 gauge checkpoint）
python -m experiments.gauge_polygon_star.infer `
  --polygon-json experiments/gauge_polygon_star/data/user_polygon_example.json `
  --checkpoint auto --theta-deg 90 --alpha 0.80 --seed 123 `
  --output outputs/gauge_polygon_star/user_polygon_demo

# 交互画布：左键加点，双击/右键闭合，Generate 调模型，Oracle 出解析对照
python -m experiments.gauge_polygon_star.demo.app --checkpoint auto
```

## 环境

`requirements.txt` 记录实际使用的版本（Python 3.10.19、torch 2.9.1+cu126、RTX 4070）。
Demo 只用标准库 `tkinter`，无需额外安装。

## 延迟多边形条件 Gauge 扩散（`experiments/gauge_polygon_star/delayed/`）

第二条实验线，独立于上面的主实验：扩散在**未受约束的潜空间**运行，`t_m` 时刻由 Null 条件的
预测**确定性构造**一个切入五角星的凸多边形并冻结，DDIM 结束后**只解码一次**
`X_out = D_{P_m}(Z0_hat)`（λ=1），没有投影 / 裁剪 / QP / ALM。

* 代码与命令：[`experiments/gauge_polygon_star/delayed/README.md`](experiments/gauge_polygon_star/delayed/README.md)
* 最新实验报告（安全性 / 构造可用性 / 生成质量分开统计）：
  [`outputs/delayed_polygon_gauge_diffusion/eval_test_v2/REPORT.md`](outputs/delayed_polygon_gauge_diffusion/eval_test_v2/REPORT.md)
* 可核对证据包：`results/delayed_polygon_gauge_diffusion/deterministic_construction/`

## 约定（阅读代码前必看）

1. 几何计算全部在**画布像素坐标** `[0,128]²`、`float64`；"归一化越界 ≤1e-6" 在代码里显式写成 `px/128`。
2. 逆映射分母 `1−g < 1e-6` **一律抛异常**，从不裁剪；非法输入不漏过（9,953/9,953 全部拒绝）。
3. Gauge 方法**逐顶点**解码，绝不把 20 维向量当成一个 2D 点。
4. Raw 与 Raw+Projection **共用同一个 checkpoint**（投影只是后处理），Gauge **从不使用投影**。
5. 非凸 / 自交 / 退化 / 越界输入**明确报错**，绝不静默用凸包替换。
6. 输出目录一律带时间戳、永不覆盖（`utils.make_run_dir`）。
