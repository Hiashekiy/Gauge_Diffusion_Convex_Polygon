# Gauge-Diffusion：任意凸多边形内五角星生成实验

**交付对象：** DSH\
**建议目录：** `experiments/gauge_polygon_star/`\
**实验性质：** 独立理论验证，不接入或修改 GeoPath-Diffuser 主干。

## 0. 目标与范围

在固定的 (128`\times128`{=tex})
画布上，用户可以指定一个任意位置、任意尺度、任意旋转、任意形状的**有界满维凸多边形**，模型根据该多边形生成一个位于其内部的五角星。

输入：

\[ P`\subset[0,128]`{=tex}\^2 \]

输出：

\[
S=(s_0,`\ldots`{=tex},s_9),`\qquad `{=tex}s_k`\in`{=tex}`\mathbb `{=tex}R\^2
\]

五角星由 10 个按轮廓顺序排列的顶点组成，外尖端与内凹点交替。

本实验需要验证：

1.  任意凸多边形能否转换成正确的半空间表示和 Gauge 函数；
2.  Gauge 映射能否将无约束空间中的任意点映射到指定凸多边形内部；
3.  在逆映射空间训练的条件 DDPM，能否学习不同多边形对应的五角星；
4.  安全性成立时，五角星形状是否仍然准确；
5.  模型能否泛化到训练时未见过的多边形，以及用户手动绘制的多边形。

**第一版只实现固定映射
(`\lambda=1`{=tex})。不实现时变扩张/收缩、中间激活、CPCG、ALM、QP，也不修改
GeoPath-Diffuser 现有代码。**

### 多边形支持范围

-   3--32 条边；
-   任意画布内位置、旋转、尺度和长宽比例；
-   不规则凸多边形；
-   顶点数量可变。

第一版**只接受凸多边形**。对非凸、自交、退化或超出画布的输入，必须明确报错，不能静默地用凸包替换用户输入。顺时针顶点可自动反转为逆时针；重复点和冗余共线点可清理。

------------------------------------------------------------------------

## 1. 半空间表示与 Gauge 函数

输入顶点按逆时针排列：

\[ P=(p_1,`\ldots`{=tex},p_m) \]

将每条边转换为单位外法向半空间：

\[ P={x:n_j\^Tx`\le `{=tex}b_j, j=1,`\ldots`{=tex},m} \]

对于边向量 (e_j=p\_{j+1}-p_j=(e_x,e_y))，逆时针顶点对应的单位外法向为：

\[ n_j=`\frac{1}{\|e_j\|_2}`{=tex}
```{=tex}
\begin{bmatrix}e_y\\-e_x\end{bmatrix}
```
, `\qquad `{=tex}b_j=n_j\^Tp_j \]

首尾边循环连接。

### 1.1 映射中心

使用 Chebyshev center（最大内接圆圆心）：

\[ (c,r\_{`\rm in`{=tex}})= `\arg`{=tex}`\max`{=tex}\_{c,r}r
`\quad`{=tex} `\text{s.t.}`{=tex}`\quad`{=tex}
n_j\^Tc+r`\le `{=tex}b_j, `\forall `{=tex}j \]

法向已归一化，因此 (r) 是最大内接圆半径。可用 `scipy.optimize.linprog`
求解。若内接半径太小，拒绝该多边形并记录原因。

定义：

\[ d_j=b_j-n_j\^Tc\>0 \]

### 1.2 Gauge

令 (v=x-c)，定义：

\[ `\boxed{g_P(v)=\max_j\frac{n_j^Tv}{d_j}}`{=tex} \]

因此：

\[ x`\in `{=tex}P`\iff `{=tex}g_P(x-c)`\le1`{=tex} \]

严格内部为
(g_P(x-c)\<1)。活动面是取得最大值的边；活动面区域由中心点向该边两个端点作射线形成。活动面切换处
Gauge 连续但通常不可微。

### 1.3 正向与逆向映射

第一版固定 (`\lambda=1`{=tex})：

\[ `\boxed{F_P(z)=c+\frac{z-c}{1+g_P(z-c)}}`{=tex} \]

\[ `\boxed{F_P^{-1}(x)=c+\frac{x-c}{1-g_P(x-c)}}`{=tex} \]

逆映射只允许用于严格内部点 (g_P(x-c)\<1)。不得对边界点或外部点直接求逆。

数值要求：

-   几何计算使用 `float64`；
-   训练张量可用 `float32`；
-   逆映射分母必须检查；
-   当 (1-g_P(x-c)\<10\^{-6}) 时拒绝样本或给出警告；
-   不允许通过随意裁剪分母掩盖无效数据；
-   记录潜变量最大范数和最小边界余量。

------------------------------------------------------------------------

## 2. 根据任意凸多边形生成目标五角星

训练数据生成和用户推理必须共用同一份几何实现。

### 2.1 星形参数

固定内外半径比：

\[
`\rho`{=tex}=`\frac{\sin18^\circ}{\sin54^\circ}`{=tex}`\approx0.381966`{=tex}
\]

用户可指定旋转角 (`\theta`{=tex}) 和尺寸系数 (`\alpha`{=tex})。默认：

\[ `\theta`{=tex}````\in[0,2\pi),\qquad \alpha=0.8
\]

训练数据中建议 \(\theta\sim U(0,2\pi)\)，\(\alpha\sim U(0.55,0.85)\)。**必须把 \(\theta,\alpha\) 作为模型条件输入**，避免同一多边形对应多个目标却没有条件区分。

### 2.2 十个顶点方向

\[
\phi_k=\theta+\frac{k\pi}{5},\qquad
u_k=(\cos\phi_k,\sin\phi_k)^T
\]

\[
w_k=
\begin{cases}
1,&k\text{ 为偶数}\\
\rho,&k\text{ 为奇数}
\end{cases}
\]

### 2.3 射线与多边形边界的交点距离

从 Chebyshev center \(c\) 沿 \(u_k\) 发射射线：

\[
x(r)=c+ru_k
\]

由 \(n_j^Tx\le b_j\) 得：

\[
\boxed{
r_P(\phi_k)=
\min_{j:n_j^Tu_k>0}
\frac{d_j}{n_j^Tu_k}
}
\]

实现时使用阈值 \(n_j^Tu_k>10^{-10}\)。有界凸多边形的每个方向都应找到有效边界。

### 2.4 五角星半径与顶点

为保证十个顶点都在多边形内，定义：

\[
\boxed{
R=\alpha\min_{k=0,\ldots,9}\frac{r_P(\phi_k)}{w_k}
}
\]

\[
\boxed{s_k=c+Rw_ku_k}
\]

于是所有顶点严格位于 \(P\) 内部。由于 \(P\) 是凸集，任意相邻顶点之间的线段也在 \(P\) 内；五角星填充区域包含于这些顶点的凸包，因此也在 \(P\) 内。

若 \(R<6\) 像素，样本太小，不适合第一版视觉训练，应重新生成或拒绝，并记录原因。

---

## 3. 数据集

### 3.1 随机凸多边形生成

使用“随机点集 + Convex Hull”，不要使用“角度排序后随机设置半径”并假设结果必然凸。

建议流程：

1. 在局部坐标系随机生成 20–80 个点；
2. 使用随机椭圆分布、各向异性缩放和轻微剪切，避免多边形都接近圆形；
3. 使用 `scipy.spatial.ConvexHull` 取得凸包；
4. 随机旋转、缩放和平移到画布内；
5. 过滤边数、面积、最小内接圆半径和五角星最小外半径；
6. 转换为半空间并执行几何校验。

训练集主要覆盖 4–12 条边；测试集覆盖 3–16 条边；模型输入最多支持 32 条边。必须覆盖不同位置、尺度、旋转、长宽比例和不规则程度，也要包含靠近画布边缘但仍在画布内的多边形。

### 3.2 数据量与拆分

| split | 样本数 |
|---|---:|
| Train | 20,000 |
| Validation | 2,000 |
| Test | 2,000 |

使用独立随机种子生成三个 split，不能从同一批多边形复制不同星形后再随机拆分，造成几何条件泄漏。

每个样本保存：

```text
polygon_vertices       [M, 2]````{=tex}halfspace_normals \[M, 2\]
halfspace_offsets \[M\] gauge_center \[2\] inradius scalar star_controls
\[theta, alpha, rho\] star_vertices \[10, 2\] latent_vertices \[10, 2\]
sample_id / seed min_boundary_margin max_latent_norm


    其中：

    \[
    \text{latent\_vertices}_k=F_P^{-1}(\text{star\_vertices}_k)
    \]

    数据坐标可归一化到 \([0,1]^2\)，但画布展示使用 128×128。几何公式、训练数据和推理必须使用一致的坐标变换。

    ---

    ## 4. 条件扩散模型

    ### 4.1 条件编码

    多边形最多 32 条边，每条边编码为：

    \[
    E_j=(n_{j,x},n_{j,y},d_j)
    \]

    按外法向角度排序，使用 padding mask。条件还包括：

    - Chebyshev center；
    - 内接圆半径；
    - 多边形边数；
    - \(\sin\theta,\cos\theta\)；
    - \(\alpha\)。

    建议用共享 Edge MLP + masked mean/max pooling 得到 polygon embedding。不得把 padding 行作为真实边参与 Gauge 最大值计算。

    ### 4.2 输出

    五角星 10 个二维顶点，展平为 20 维扩散变量。网络预测：

    \[
    \epsilon_\vartheta(Z_t,t,\operatorname{cond}(P,\theta,\alpha))
    \]

    第一版使用小型 MLP Denoiser 即可：20 维 noisy latent、时间步 embedding、条件 embedding、4–6 个残差 MLP Block、20 维噪声输出。隐藏维度写入配置，不得写死。

    ### 4.3 Gauge Diffusion（主要方法）

    对每个目标顶点做逆映射：

    \[
    z_{0,k}=F_P^{-1}(s_k)
    \]

    组成 \(Z_0\)，在潜空间使用标准 DDPM：

    \[
    Z_t=\sqrt{\bar\alpha_t}Z_0+
    \sqrt{1-\bar\alpha_t}\epsilon
    \]

    训练：

    \[
    \boxed{
    \mathcal L_{\rm Gauge}
    =
    \mathbb E\left[
    \|\epsilon-\epsilon_\vartheta(Z_t,t,\operatorname{cond}(P,\theta,\alpha))\|_2^2
    \right]
    }
    \]

    采样得到 \(\hat Z_0\)，对每个顶点分别执行：

    \[
    \hat s_k=F_P(\hat z_k)
    \]

    注意：这里是**每个二维顶点分别使用同一个多边形 Gauge 映射**，不是将 20 维整体向量误当作一个二维点。

    ### 4.4 Baselines

    必须实现三种方法：

    1. **Raw Conditional DDPM：**直接在物理坐标 \(Q\) 空间训练和生成，不做安全处理。
    2. **Raw DDPM + Projection：**普通 DDPM 输出后，对每个顶点做精确欧氏投影到 \(P\)。
    3. **Gauge Diffusion：**在逆映射后的潜空间训练，生成后通过 \(F_P\) 映射回物理空间。

    三者使用相同数据拆分、条件输入、网络规模、训练预算、随机种子和采样步数。Projection 只能用于对应 baseline，不能混入 Gauge 方法。

    ### 4.5 初始训练配置

    | 参数 | 设置 |
    |---|---:|
    | Diffusion steps | 1000 |
    | Sampling | DDIM |
    | DDIM steps | 50 |
    | Batch size | 256 |
    | Optimizer | AdamW |
    | Learning rate | 1e-4 |
    | Weight decay | 1e-4 |
    | Noise schedule | Cosine |
    | Max epochs | 300 |
    | Random seeds | 至少 3 |

    允许根据验证集提前停止，但保存最佳 checkpoint、完整配置和训练日志。

    ---

    ## 5. 必须先通过的几何测试

    训练模型前，先完成以下单元测试。

    ### 5.1 多边形与半空间

    - 顺时针输入能正确反转；
    - 重复点和冗余共线点能清理；
    - 非凸、自交、退化、超出画布的多边形能拒绝；
    - Chebyshev center 严格位于内部；
    - 所有 \(d_j>0\)。

    ### 5.2 Gauge

    验证：

    \[
    x\in P\iff g_P(x-c)\le1
    \]

    与直接半空间判断结果一致；验证：

    \[
    g_P(kv)=kg_P(v),\qquad k\ge0
    \]

    ### 5.3 正向映射

    随机生成至少 100,000 个二维输入点，验证：

    \[
    F_P(z)\in\operatorname{int}(P)
    \]

    所有半空间约束必须满足，允许的数值违反量不超过 \(10^{-6}\)（归一化坐标下）。

    ### 5.4 正逆映射

    随机生成满足 \(g_P(x-c)\le0.85\) 的内部点，验证：

    \[
    F_P(F_P^{-1}(x))\approx x
    \]

    以及：

    \[
    F_P^{-1}(F_P(z))\approx z
    \]

    记录最大绝对误差和相对误差。

    ### 5.5 Jacobian

    在活动面唯一、远离切换边界的位置，用中心有限差分计算 Jacobian，与解析公式比较：

    \[
    J_F=\frac1sI-\frac{vq^T}{s^2},
    \qquad s=1+g_P(v)
    \]

    并验证二维行列式：

    \[
    |\det J_F|=s^{-3}
    \]

    逆映射 Jacobian 也要测试。不要要求活动面切换处的经典 Jacobian 有限差分一致；应单独检查映射值连续。

    ### 5.6 五角星

    随机生成至少 10,000 个有效凸多边形和目标五角星，验证：

    - 十个顶点全部满足半空间约束；
    - 每条轮廓线段的密集插值点均满足半空间约束；
    - 星形内部采样点均满足半空间约束；
    - 顶点顺序正确；
    - 外半径和内半径比例正确。

    ---

    ## 6. 评价指标

    ### 安全性

    \[
    V(\hat S)=
    \max_{k,j}(n_j^T\hat s_k-b_j)_+
    \]

    统计越界样本比例、越界顶点比例、最大/平均越界量和最小边界余量：

    \[
    m_{\min}=\min_k(1-g_P(\hat s_k-c))
    \]

    Gauge 方法理论上应严格位于内部，实际只允许浮点误差。

    ### 形状质量

    - 10 顶点 RMSE；
    - Chamfer Distance；
    - Hausdorff Distance；
    - 外尖端位置误差；
    - 内外半径比例误差；
    - 星形面积误差；
    - 轮廓是否简单闭合。

    ### 泛化

    分别报告：

    - IID：独立随机种子生成的同分布多边形；
    - OOD：较少见的边数、更高长宽比、更强不规则性、靠近画布边缘的位置；
    - User Polygon：用户手绘、训练中未出现的凸多边形。

    ### 运行成本

    记录模型参数量、训练时间、推理时间、Gauge 映射耗时、逆映射预处理耗时和几何验证耗时。

    ---

    ## 7. 用户指定多边形的交互画布 Demo（必须交付）

    不能只交付随机数据集和离线图片。必须提供一个本地交互 Demo：

    1. 128×128 画布；
    2. 鼠标点击添加多边形顶点；
    3. 闭合多边形；
    4. 清空重画；
    5. 显示多边形边界；
    6. 输入五角星角度 \(\theta\)；
    7. 输入尺寸系数 \(\alpha\)；
    8. 点击 Generate；
    9. 显示模型生成的五角星；
    10. 显示半空间安全检查结果；
    11. 保存输入和输出 JSON / PNG。

    非凸输入必须明确提示“当前版本只支持凸多边形”，不得自动替换成凸包。

    Demo 必须调用训练好的 Gauge Diffusion checkpoint，不能只用解析公式直接生成五角星。另提供 Oracle / Geometry Generator 按钮，用解析公式生成目标星形以检查模型误差；Oracle 与模型结果必须明确区分。

    同时提供 CLI：

    ```bash
    python -m experiments.gauge_polygon_star.infer \
      --polygon-json path/to/polygon.json \
      --checkpoint path/to/checkpoint.pt \
      --theta-deg 90 \
      --alpha 0.80 \
      --seed 123 \
      --output outputs/user_polygon_demo/

JSON 示例：

``` json
{
  "canvas_size": [128, 128],
  "vertices": [
    [20, 24],
    [78, 12],
    [112, 42],
    [102, 98],
    [62, 116],
    [18, 88]
  ]
}
```

CLI 输出模型预测顶点、Oracle 顶点、越界检查、形状误差和 PNG 可视化。

------------------------------------------------------------------------

## 8. 建议代码结构

``` text
experiments/
└── gauge_polygon_star/
    ├── README.md
    ├── configs/
    │   ├── data.yaml
    │   ├── gauge_ddpm.yaml
    │   └── baseline_ddpm.yaml
    ├── geometry/
    │   ├── polygon.py
    │   ├── halfspace.py
    │   ├── gauge.py
    │   ├── star_generator.py
    │   └── validation.py
    ├── data/
    │   ├── generate_dataset.py
    │   └── dataset.py
    ├── models/
    │   ├── condition_encoder.py
    │   └── denoiser.py
    ├── diffusion/
    │   ├── gaussian_diffusion.py
    │   ├── train.py
    │   ├── sample.py
    │   └── ddim.py
    ├── evaluation/
    │   ├── geometry_tests.py
    │   ├── evaluate.py
    │   ├── metrics.py
    │   └── visualize.py
    ├── demo/
    │   └── app.py
    ├── infer.py
    └── tests/
        ├── test_polygon.py
        ├── test_gauge.py
        ├── test_jacobian.py
        └── test_star.py
```

可遵循仓库现有代码规范调整结构，但几何、数据、模型、扩散和评价必须模块化。

------------------------------------------------------------------------

## 9. 执行顺序与验收

### Phase A：几何基础

实现多边形校验、半空间表示、Chebyshev
center、Gauge、正逆映射、Jacobian、五角星生成和单元测试。

**验收：** 100,000
个随机点经过正向映射后全部满足半空间约束；正逆映射误差满足数值精度要求。

### Phase B：数据集

生成 20,000 / 2,000 / 2,000
个样本，保存多边形、半空间、星形参数、目标顶点和潜变量。随机可视化至少
500 个样本。

**验收：** 覆盖不同边数、位置、尺度、方向和不规则程度；无无效标签。

### Phase C：扩散模型

实现并训练 Raw DDPM、Raw DDPM + Projection、Gauge
Diffusion。三者预算一致。

**验收：** 训练稳定，无 NaN/Inf；保存 checkpoint、配置和日志。

### Phase D：评价

完成 IID、OOD、用户指定多边形测试，输出安全性、形状质量和耗时对照。

**验收：** 原始 CSV、汇总
JSON、失败案例和可视化齐全，不得只展示成功案例。

### Phase E：交互 Demo

完成手绘凸多边形、参数输入、模型推理、Oracle 对照和安全检查。

**验收：** 至少用 20 个训练集以外的手绘凸多边形测试。

------------------------------------------------------------------------

## 10. 最终交付物

必须交付：

1.  完整源代码；
2.  可复现配置；
3.  几何单元测试；
4.  数据集生成脚本；
5.  三种方法的训练脚本和 checkpoint；
6.  推理脚本；
7.  IID / OOD 评价报告；
8.  三种方法对照表；
9.  原始指标 CSV 和汇总 JSON；
10. 代表性可视化；
11. 可交互画布 Demo；
12. `REPORT.md`。

报告必须回答：

-   Gauge 对半空间成员判断是否一致？
-   正向映射是否对随机输入严格保持在凸区域内部？
-   逆映射是否数值稳定？
-   Jacobian 解析结果是否与有限差分一致？
-   Gauge Diffusion 是否学会五角星形状？
-   相比普通 DDPM，安全性和形状质量分别如何？
-   相比 DDPM + Projection，是否减少形状扭曲？
-   对未见过的凸多边形是否泛化？
-   用户手绘多边形能否正常推理？
-   哪些多边形会失败，失败原因是什么？

## 11. 实施约束

1.  所有代码放在独立实验目录，不修改 GeoPath-Diffuser 主干。
2.  不引入 CPCG、ALM、QP、终端投影或其他梯度修正。
3.  第一版不实现时变 (`\lambda`{=tex}\_t) 和中间激活。
4.  不允许用 Oracle 结果冒充模型结果。
5.  不允许只展示随机挑选的成功案例。
6.  不允许将非凸输入自动替换为凸包后宣称支持该输入。
7.  数值异常、无效多边形、逆映射失败必须记录。
8.  记录 Git SHA、配置、随机种子和 checkpoint SHA256。
9.  不覆盖已有实验输出，统一写入独立目录。
10. 未经用户要求，不推送远端或修改其他分支。

## 12. 最终判断原则

本实验不是只要"零越界"就算成功。

Gauge 映射本身的几何安全性由数学构造保证；真正需要实验验证的是：

**条件扩散模型能否在这种变换下学习并泛化五角星形状分布，同时避免明显的形状退化。**

如果几何保证成立但模型形状学习失败，应如实报告，并进一步分析潜空间分布、逆映射条件数和模型表达能力，不能通过修改评价指标掩盖问题。
