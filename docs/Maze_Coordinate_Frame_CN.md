# 迷宫数据与网络的坐标系约定

## 结论

轨迹网络使用 **物理坐标系**：$y$ 向上，栅格中心位于像素中心。数据生成器内部仍使用 **图像坐标系**：行号向下，栅格中心位于整数倍分辨率。两者之间只在导出和加载时转换，不再混用。

## 两个坐标系

设栅格分辨率为 $r$，高度为 $H$，单元 $(row, col)$。

图像坐标用于 PSE 适配器、精确栅格碰撞检测、QP 与连续性检查：

$$
u = col \cdot r, \qquad v = row \cdot r
$$

物理坐标用于网络输入、轨迹监督和凸区域半空间：

$$
x = (col + 0.5) r, \qquad y = (H - row - 0.5) r
$$

这正好是 `MapGeometry(origin_x=0, origin_y=0)` 的像元中心约定。

## 点、半空间与椭圆

点从图像坐标到物理坐标：

$$
x = u + 0.5 r, \qquad y = (H - 0.5) r - v
$$

反变换：

$$
u = x - 0.5 r, \qquad v = (H - 0.5) r - y
$$

半空间 $A x \le b$ 的坐标变换不能只翻转法向，还要平移偏移量。令

$$
t = \left(0.5 r,\ (H - 0.5) r\right), \qquad n' = (A_x, -A_y)
$$

则物理坐标为：

$$
A' = n', \qquad b' = b + n' \cdot t
$$

椭圆中心按点变换，长轴方向角取反：$\theta' = -\theta$。

## 数据集标记与兼容

新数据集在 `sample.npz` 与 `metadata.json` 写入：

```text
coordinate_frame = "physical_y_up_pixel_centre"
```

`intersection.npz` 也写入同一字段。加载器遇到没有标记的样本时，按旧图像坐标转换轨迹、起终点、凸区域和中心。任何显式标记为非物理坐标的 `intersection.npz` 都会被拒绝，避免新旧文件混用。

## 训练目标的来源

导出的是 QP 的逐站点输出 `opt.trajectory`，不是弧长重采样后的 `gt`。逐点凸区域本来就按 QP 站点建立，二者索引必须一致。导出前对同一数组做精确栅格碰撞检查与全部半空间检查。

## 评估时的两个开关

旧 checkpoint 没有保存 `target_mode`。评估脚本默认按静态模式加载，因此时变 checkpoint 必须显式传入：

```text
--target-mode time_varying
```

调度参数从 checkpoint 的 `scalers.schedule` 读取 $\lambda_{\max}$ 与 $\gamma$，不能再使用 `build_schedule` 的默认 $\gamma=1$。

## 旧结果的处理

坐标系、调度恢复和时变标准化统计量都会改变输入分布。旧的 2.9% RMSE 对比不能当作新实现的证据。需要用重新导出的数据重新训练所有对比方法，再在相同测试样本上做配对评估。
