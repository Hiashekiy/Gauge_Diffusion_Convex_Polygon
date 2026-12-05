"""Shared helpers: seeding, config loading, run directories, provenance."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent  # src/gauge_polygon_star
EXPERIMENT_ROOT = PACKAGE_ROOT.parent.parent  # repository root
CONFIG_DIR = EXPERIMENT_ROOT / "configs"
DATA_DIR = EXPERIMENT_ROOT / "data"
OUTPUT_DIR = EXPERIMENT_ROOT / "outputs"
RESULTS_DIR = EXPERIMENT_ROOT / "results"


def set_seed(seed: int) -> None:
    """Seed every RNG we use (python, numpy, torch if available)."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is a hard dep in practice
        pass


def load_yaml(name_or_path: str | Path) -> dict[str, Any]:
    import yaml

    path = Path(name_or_path)
    if not path.is_absolute() and not path.exists():
        candidate = CONFIG_DIR / f"{path.with_suffix('')}.yaml"
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"config not found: {name_or_path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data["_config_path"] = str(path)
    return data


def dump_json(obj: Any, path: str | Path, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(value: Any) -> Any:
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"not JSON serialisable: {type(value)}")

    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=indent, ensure_ascii=False, default=_default)
    return path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(EXPERIMENT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        sha = out.stdout.strip()
        if out.returncode == 0 and sha:
            return sha
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(EXPERIMENT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        return "<no-commit>" if status.returncode == 0 else "<no-git>"
    except FileNotFoundError:
        return "<no-git>"


def make_run_dir(parent: str | Path, tag: str) -> Path:
    """Create a fresh, never-overwriting run directory ``<parent>/<tag>_<n>``."""
    import datetime as _dt

    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = parent / f"{tag}_{stamp}"
    candidate = base
    counter = 1
    while candidate.exists():
        candidate = parent / f"{base.name}_{counter:02d}"
        counter += 1
    candidate.mkdir(parents=True)
    return candidate


def numpy_summary(array: np.ndarray) -> dict[str, float]:
    arr = np.asarray(array, dtype=np.float64).ravel()
    if arr.size == 0:
        return {}
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p50": float(np.percentile(arr, 50)),
        "p99": float(np.percentile(arr, 99)),
    }


def python_environment() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": sys.platform,
    }
    for mod in ("numpy", "scipy", "torch", "matplotlib", "pandas"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # pragma: no cover
            info[mod] = "missing"
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["torch_cuda"] = torch.version.cuda
    except Exception:  # pragma: no cover
        info["cuda_available"] = False
    return info
