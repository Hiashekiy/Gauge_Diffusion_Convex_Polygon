# Gauge-Diffusion：任意凸多边形内五角星生成（独立实验）

本目录实现 `docs/Gauge_Diffusion_Convex_Polygon_Star_Experiment.md` 描述的实验：
在固定 128×128 画布上，给定任意有界满维凸多边形 `P`（3–32 条边）与星形参数
`(θ, α)`，用条件 DDPM 在 **Gauge 逆映射潜空间** 中生成 10 顶点五角星，并与
Raw DDPM、Raw DDPM + Projection 两种基线在相同预算下对比。

**不修改 GeoPath-Diffuser 主干**，不实现时变 λ、CPCG、ALM、QP 或终端投影。
所有结论以 `REPORT.md` 为准。

---

## 1. 环境

```powershell
E:\CondaEnvData\envs\GGMPC\python.exe    # Python 3.10.19, torch 2.9.1+cu126, RTX 4070
```

依赖（该环境已具备）：`numpy scipy torch matplotlib pandas shapely pyyaml pytest`，
交互 Demo 只用标准库 `tkinter`，无需额外安装。

所有命令都在仓库根目录 `D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon` 下执行。
`scripts/` 下的入口自带 `sys.path` 引导，无需设置 `PYTHONPATH`；也可 `pip install -e .` 后直接导入本包。

## 2. 目录结构

```text
仓库根目录
├── src/gauge_polygon_star/    本包（下面的树）
├── scripts/                   命令行入口（train / sample / evaluate / generate_dataset / repair/…）
├── tests/                     pytest 用例 + synthetic fixture
├── configs/                   data / gauge_ddpm / baseline_ddpm / ablation / gauge_time_varying
├── data/                      数据集（git-ignore）+ user_polygons.json
├── outputs/                   运行产物 runs/ eval/ demo/（git-ignore）
├── results/                   可提交的文本证据包
├── docs/                      实验规范与中文报告
├── conftest.py                pytest 的 sys.path 引导
└── pyproject.toml             src 布局包元数据

src/gauge_polygon_star/
├── README.md                  本文件
├── REPORT.md                  实验报告
├── utils.py                   路径常量（CONFIG_DIR / DATA_DIR / OUTPUT_DIR / RESULTS_DIR）、种子、运行目录
├── geometry/
│   ├── polygon.py             多边形校验、规范化、投影、指标（aspect/irregularity）
│   ├── halfspace.py           半空间表示 + Chebyshev center（scipy.linprog）
│   ├── gauge.py               Gauge 函数、正/逆映射、Jacobian、条件数
│   ├── star_generator.py      目标五角星（ρ = sin18°/sin54°）
│   ├── random_polygon.py      随机凸多边形采样（随机点集 + ConvexHull）
│   ├── validation.py          数值校验工具（成员性、往返、Jacobian、星形包含性）
│   └── gauge_torch.py         torch 版 Gauge 正/逆映射（可微、带 λ 合法性检查）
├── data/
│   ├── generate_dataset.py    数据集生成（train/val/test/ood）
│   └── dataset.py             数据集加载、条件张量编码
├── models/
│   ├── condition_encoder.py   边 MLP + masked mean/max pooling + 全局特征
│   ├── denoiser.py            MLP Denoiser（时间 embedding + FiLM 残差块）
│   └── normalization.py       扩散变量的全局仿射标准化
├── diffusion/
│   ├── gaussian_diffusion.py  cosine 噪声调度、q_sample、后验量
│   ├── ddim.py                DDIM 采样
│   ├── methods.py             三种方法的变量/解码（含精确投影）
│   ├── train.py               训练（单方法 × 单种子）
│   ├── sample.py              checkpoint 加载与批量/单多边形推理
│   ├── gauge_schedule.py      时变 λ_t 调度、λ_max 标定、输入标量器拟合
│   └── time_varying.py        时变 Gauge 的逐步输入构造（q_t → u_t）
├── evaluation/
│   ├── geometry_tests.py      Phase A 数值验收（10 万点、1 万星形）
│   ├── dataset_report.py      数据集统计 + 500 样本可视化
│   ├── metrics.py             安全性 / 形状质量指标（含 Procrustes 误差分解）
│   ├── evaluate.py            IID / OOD / 用户多边形对比，CSV/JSON/图
│   ├── stress_test.py         α 压力测试（星形推向墙面）+ 三方法叠加图
│   ├── method_report.py       单方法图组（画廊/误差结构/潜空间/最差案例/训练曲线）
│   ├── analysis.py            潜空间条件数、确定性回归天花板、DDIM 步数扫描
│   ├── rerender_bars.py       由 summary.csv 重绘柱状图 / 误差分解图
│   ├── export_results.py      把各阶段 JSON/CSV/关键图导出到 results/（可提交）
│   └── visualize.py           全部绘图
├── demo/app.py                Tkinter 交互画布 Demo（模型 + Oracle）
├── infer.py                   用户多边形单条推理
└── repair/                    旧 checkpoint 的修复与分析管线
```

## 3. 复现流程

```powershell
$env:PYTHONPATH="."

# 0) 几何单元测试（72 个用例）
python -m pytest tests -q

# 1) Phase A：几何数值验收（10 万点正向映射、1 万星形、Jacobian…）
python scripts/geometry_tests.py

# 2) Phase B：数据集（20000 / 2000 / 2000 / 2000）
python scripts/generate_dataset.py
python scripts/dataset_report.py `
    --dataset data/<dataset_dir> --split train

# 3) Phase C：训练（2 种可训练方法 × 3 个种子；Raw+Projection 复用 raw checkpoint）
foreach ($s in 0,1,2) {
  python scripts/train.py --config gauge_ddpm `
      --method gauge --seed $s --dataset data/<dataset_dir>
  python scripts/train.py --config baseline_ddpm `
      --method raw --seed $s --dataset data/<dataset_dir>
}

# 4) Phase D：评价（IID / OOD / 用户多边形）
python scripts/evaluate.py `
    --dataset data/<dataset_dir> `
    --runs outputs/runs

# 5) Phase E：交互 Demo 与 CLI
python scripts/demo.py --checkpoint auto
python scripts/infer.py `
    --polygon-json data/user_polygon_example.json `
    --checkpoint auto --theta-deg 90 --alpha 0.80 --seed 123 `
    --output outputs/user_polygon_demo
```

输出统一写入 `outputs/<阶段>/<tag>_<时间戳>/`，
**永不覆盖**已有目录（`utils.make_run_dir`）。`outputs/` 不入 git；
可提交的文本证据（各阶段 JSON/CSV + 18 张关键图，含源路径与 SHA256）由

```powershell
python scripts/export_results.py   # -> results/
```

导出，目录说明见仓库根的 `results/README.md` 与 `outputs/README.md`。

## 4. 关键约定（务必与 `REPORT.md` 一起阅读）

1. **坐标约定**：几何计算全部在画布像素坐标 `[0,128]²`、`float64` 下完成。
   "归一化坐标下的 1e-6" 判据在代码里显式写成 `pixel_quantity / 128`。
   训练张量可为 `float32`；进入网络前对扩散变量做一次**全局仿射标准化**
   （均值/标准差由训练集拟合，写入 checkpoint），三种方法完全相同。
2. **映射中心**：Chebyshev center（`scipy.optimize.linprog`），`d_j = b_j − n_jᵀc > 0`。
3. **固定 λ=1**：`F_P(z)=c+(z−c)/(1+g_P)`，`F_P^{-1}(x)=c+(x−c)/(1−g_P)`；
   逆映射分母 `1−g < 1e-6` 一律**报错**，不裁剪。
4. **逐顶点解码**：Gauge 方法对 10 个二维顶点分别调用同一个 `F_P`，
   绝不把 20 维向量当成一个点。
5. **Raw 与 Raw+Projection 共用一个 checkpoint**：投影只是采样后处理，
   因此两者训练预算逐比特一致；投影绝不混入 Gauge 方法。
6. **条件**：`(n_x, n_y, d/128)` 按外法向角度排序 + padding mask；
   全局特征 `c/128, r_in/128, m/32, sinθ, cosθ, α, area/128²`。
   padding 行不参与 pooling。
7. **不做凸包替换**：非凸/自交/退化/越界输入一律抛 `PolygonValidationError`，
   并在 Demo 与 CLI 中显式提示"当前版本只支持凸多边形"。
8. **诚实性**：Oracle 与模型结果在 Demo/图/JSON 中始终分别标注；
   评价包含最差案例（`failure_cases.json`），不只展示成功样本。
