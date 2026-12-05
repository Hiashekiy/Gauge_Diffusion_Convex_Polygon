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

完整推理、图表与诚实清单见 **[`src/gauge_polygon_star/REPORT.md`](src/gauge_polygon_star/REPORT.md)**。

## 目录结构

```text
.
├── src/gauge_polygon_star/      核心包（可 pip install -e .）
│   ├── geometry/                多边形校验、半空间、Gauge、星形、随机采样
│   ├── data/                    数据集生成与加载
│   ├── models/                  条件编码器、MLP denoiser、坐标标准化
│   ├── diffusion/               cosine 调度、DDIM、方法定义、训练、采样
│   ├── evaluation/              验收、指标、评测、压测、报告、结果导出
│   ├── repair/                  旧 checkpoint 的修复与分析管线
│   ├── demo/app.py              Tkinter 交互画布
│   ├── infer.py                 单多边形推理
│   ├── utils.py                 路径常量、种子、运行目录、provenance
│   ├── README.md                代码结构与复现命令
│   └── REPORT.md                实验报告（交付主体）
├── scripts/                     命令行入口（每项一个薄壳，见 scripts 列表）
│   └── repair/                  修复管线入口
├── tests/                       pytest 用例（含 synthetic fixture）
├── configs/                     data / gauge_ddpm / baseline_ddpm / ablation / gauge_time_varying
├── data/                        数据集（git-ignore，可用 scripts/generate_dataset.py 重建）+ 手绘多边形
├── outputs/                     运行产物：runs / eval / demo（git-ignore）
├── results/                     可提交的文本证据包（JSON/CSV/关键图，见其 README）
├── docs/                        实验规范与中文报告
├── conftest.py                  pytest 的 sys.path 引导
├── pyproject.toml               包元数据（src 布局）
└── requirements.txt
```

## 快速开始

```powershell
# 所有命令都在仓库根目录执行；scripts/ 自带 sys.path 引导，无需 PYTHONPATH
E:\CondaEnvData\envs\GGMPC\python.exe scripts\generate_dataset.py      # 生成 data/dataset_<时间戳>
E:\CondaEnvData\envs\GGMPC\python.exe scripts\train.py --config gauge_time_varying `
  --method gauge_time_varying --seed 0 --dataset data/dataset_20261205_015955
E:\CondaEnvData\envs\GGMPC\python.exe scripts\evaluate.py --dataset data/dataset_20261205_015955 `
  --runs outputs/runs --splits test,ood

E:\CondaEnvData\envs\GGMPC\python.exe -m pytest tests -q                 # 243 个用例
```

复现完整实验（几何验收 → 数据集 → 训练 → 评测 → Demo）见
[`src/gauge_polygon_star/README.md`](src/gauge_polygon_star/README.md) §3。

已有产物直接可用：

```powershell
# 用示例多边形跑一次推理（自动挑选最好的 checkpoint）
python scripts/infer.py `
  --polygon-json data/user_polygon_example.json `
  --checkpoint auto --theta-deg 90 --alpha 0.80 --seed 123 `
  --output outputs/user_polygon_demo

# 交互画布：左键加点，双击/右键闭合，Generate 调模型，Oracle 出解析对照
python scripts/demo.py --checkpoint auto
```

## 环境

`requirements.txt` 记录实际使用的版本（Python 3.10.19、torch 2.9.1+cu126、RTX 4070）。
Demo 只用标准库 `tkinter`，无需额外安装。

## 约定（阅读代码前必看）

1. 几何计算全部在**画布像素坐标** `[0,128]²`、`float64`；"归一化越界 ≤1e-6" 在代码里显式写成 `px/128`。
2. 逆映射分母 `1−g < 1e-6` **一律抛异常**，从不裁剪；非法输入不漏过（9,953/9,953 全部拒绝）。
3. Gauge 方法**逐顶点**解码，绝不把 20 维向量当成一个 2D 点。
4. Raw 与 Raw+Projection **共用同一个 checkpoint**（投影只是后处理），Gauge **从不使用投影**。
5. 非凸 / 自交 / 退化 / 越界输入**明确报错**，绝不静默用凸包替换。
6. 输出目录一律带时间戳、永不覆盖（`utils.make_run_dir`）。
