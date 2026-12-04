"""禁止投影/裁剪/QP/ALM，且 v3 只允许一次 Gauge 解码（方案 §1.1、§4.2、§7.3）。

安全性的唯一出口是解码 ``X_out = D_{P_m}(F_{P_m,1}(X0_hat))``：它作用在原始预测上、
只调用一次、且 DDIM 循环内部不允许出现任何映射。
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

DELAYED = Path(__file__).resolve().parents[1] / "delayed"

#: 出现即视为“引入了外部求解器”
SOLVER_TOKENS = (
    "project_onto",
    "project_to_polygon",
    "clip_by_norm",
    "slsqp",
    "linprog",
    "cvxpy",
    "qp_solve",
)


def _source(name: str) -> str:
    return (DELAYED / name).read_text(encoding="utf-8")


def _python_sources() -> list[Path]:
    return sorted(p for p in DELAYED.glob("*.py") if p.name != "__init__.py")


def test_no_projection_solver_in_delayed_package():
    offenders = []
    for path in _python_sources():
        text = path.read_text(encoding="utf-8")
        for token in SOLVER_TOKENS:
            if token in text:
                offenders.append(f"{path.name}: {token}")
    assert not offenders, offenders


@pytest.mark.parametrize("name", ["sampling.py", "evaluate.py", "gauge_map.py"])
def test_output_is_never_clipped(name):
    """输出变量（``x_final`` / ``z_final`` / ``out``）上不得出现裁剪。"""
    for line in _source(name).splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if re.search(r"(x_final|z_final|out)\s*=\s*.*(clamp|clip\()", stripped):
            pytest.fail(f"{name}: output clipped -> {stripped}")


def test_decoder_is_called_exactly_once_with_lambda_one():
    source = _source("sampling.py")
    tree = ast.parse(source)
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "forward_map"
    ]
    decode = [
        c for c in calls
        if len(c.args) >= 3 and isinstance(c.args[2], ast.Name) and c.args[2].id == "DECODER_LAMBDA"
    ]
    assert len(decode) == 1, f"解码必须只出现一次，实际 {len(decode)} 次（共 {len(calls)} 次）"


def test_the_ddim_loop_has_no_mapping_at_all():
    """循环体内不得出现解码、逆映射或条件重算（方案 §4.2）。"""
    source = _source("sampling.py")
    loop = source.index("for i in range(n_trans)")
    after = source.index("final prediction")
    body = source[loop:after]
    for token in ("forward_map(", "inverse_map(", "gauge_map_lambda(", "handoff", "heun"):
        assert token not in body, f"DDIM 循环内出现 {token}"


def test_the_bridge_is_gone_from_training_and_sampling():
    for name in ("train.py", "sampling.py"):
        source = _source(name)
        for token in ("from .bridge", "heun_integrate", "handoff_torch", "lambda_schedule"):
            assert token not in source, f"{name} 仍然依赖已废弃的桥/λ 组件：{token}"


def test_training_target_is_the_raw_star():
    """§7.3：训练目标必须是原始 ``X_0``，不是 Gauge 像。"""
    source = _source("train.py")
    for token in ("inverse_map(", "map_torch(", "F_{P_m,1}", "z0g", "gt_gauge"):
        assert token not in source, f"train.py 仍在使用 Gauge 目标：{token}"
    assert "q_sample" in source, "后期目标应当用 q_sample 加噪原始 X_0"


def test_invalid_samples_never_reach_the_decoder():
    """§7.4：无效样本不进解码，且输出保持 NaN（不得伪造全零结果）。"""
    source = _source("sampling.py")
    assert "if valid.any():" in source
    assert "np.flatnonzero(valid)" in source
    assert "np.full((n_samples, n_vertices, 2), np.nan)" in source


def test_v3_modules_exist():
    for name in ("gauge_map.py", "sampling.py", "train.py", "polygon_generator.py"):
        assert (DELAYED / name).is_file()
