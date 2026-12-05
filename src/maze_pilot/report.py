"""Aggregate report for the pilot run."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Sequence


def _median(values: Sequence[float]) -> Optional[float]:
    vals = [v for v in values if v == v]
    return statistics.median(vals) if vals else None


def write_report(
    out_dir: Path,
    summary: Dict[str, object],
    config_path: str,
    adapter_info: Dict[str, object],
) -> Path:
    """Write ``PILOT_REPORT.md`` summarising the run."""

    records: List[Dict[str, object]] = list(summary.get("records", []))  # type: ignore[arg-type]
    accepted = [r for r in records if r.get("status") == "accepted"]
    rejected = [r for r in records if r.get("status") == "rejected"]

    lines: List[str] = []
    add = lines.append
    add("# 正交迷宫 Pilot 样本采集报告")
    add("")
    add("本报告由 `scripts/run_maze_pilot.py` 自动生成，数据来自本次运行写出的文件。")
    add("")
    add("## 1. 结果概览")
    add("")
    add(f"- 尝试样本：{len(records)}")
    add(f"- 通过全部终检：{len(accepted)}")
    add(f"- 淘汰：{len(rejected)}")
    add(f"- 端到端耗时：{float(summary.get('elapsed_s', 0.0)):.1f} s")
    add(f"- 配置：`{config_path}`")
    add("")
    add("## 2. PathSafe-Ellipse 资产")
    add("")
    add(f"- 包版本：{adapter_info.get('package')} {adapter_info.get('package_version')}")
    add(f"- checkpoint：`{adapter_info.get('checkpoint_path')}`")
    add(f"- sha256：`{adapter_info.get('checkpoint_sha256')}`")
    add(f"- 参数量：{adapter_info.get('num_parameters'):,}")
    add(f"- 尺度：{adapter_info.get('resolution_m')} m/格；LiDAR {adapter_info.get('lidar_rays')} 线，量程 {adapter_info.get('lidar_max_range_m')} m")
    add("")
    add("## 3. 逐样本结果")
    add("")
    if accepted:
        add("| sample | stratum | raw m | opt m | ellipses | continuity fails | repairs | QP | max violation m | validation |")
        add("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |")
        for r in accepted:
            add(
                f"| {r['sample_id']} | {r['stratum']} | {float(r['raw_length_m']):.1f} | "
                f"{float(r['optimized_length_m']):.1f} | {r['n_ellipses']} | "
                f"{r['continuity_failures']} | {r['repairs']} | {r['opt_status']} | "
                f"{float(r['max_violation_m']):.2e} | PASS |"
            )
    else:
        add("没有样本通过全部终检。")
    add("")
    add("## 4. 淘汰样本")
    add("")
    if rejected:
        for r in rejected:
            add(f"- `{r['sample_id']}`：{r['reason']}")
    else:
        add("无。")
    add("")
    add("## 5. 关键数值")
    add("")
    if accepted:
        add(f"- 椭圆有效率（全部通过 obstacle-free 精确检查）：100%（{len(accepted)} 条样本）")
        add(f"- 相邻凸区域连续性：修复 {sum(int(r['repairs']) for r in accepted)} 次后全部通过")
        add(f"- QP 求解中位耗时：{_median([float(r['opt_time_s']) for r in accepted]):.2f} s")
        add(f"- 最大半空间违反量：{max(float(r['max_violation_m']) for r in accepted):.2e} m")
    add("")
    add("## 6. 未实现或未验证")
    add("")
    add("以下项目按计划限制**未做**，不能把接口测试当成结论：")
    add("")
    add("- 没有训练或重训任何扩散网络，没有使用随机权重。")
    add("- 没有启动 1000 张地图的全量生成。")
    add("- 局部修复采用「两椭圆中心互拉 + 只重建受影响区域」，没有使用区间加密重推理；两者都在计划允许的修复范围内，但本条只验证了前者。")
    add("- 数据集的多边形 CSV 没有参与几何检查：栅格才是唯一几何真值，多边形不与栅格精确对应。")
    add("- 512 档的窄通道地图被保留为压力样本，预期会出现椭圆碰撞，结果按淘汰记录。")
    add("")
    add("## 7. 复现")
    add("")
    add("```bash")
    add("PYTHONPATH=src E:/CondaEnvData/envs/GGMPC/python.exe scripts/run_maze_pilot.py --config configs/pilot/maze_pilot.yaml")
    add("```")
    add("")

    path = Path(out_dir) / "PILOT_REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
