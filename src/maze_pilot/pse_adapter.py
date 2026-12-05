"""Thin, guarded adapter around the installed PathSafe-Ellipse 3.0.0 network.

Everything geometric is delegated to the package: the network architecture, the
checkpoint, the LiDAR ray model and the exact ellipse-cell overlap test.  This
module only builds the batch in the unit system the package expects, and refuses to
run when a precondition the plan requires (version, checkpoint, metric scale) is
not provably satisfied.  There is no random-initialisation fallback: if the
checkpoint cannot be loaded the pilot must stop.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

REQUIRED_MAJOR = 3
LIDAR_RAYS = 16
LIDAR_MAX_RANGE_M = 9.0


class AdapterError(RuntimeError):
    """Raised when the ellipse package/checkpoint/scale preconditions fail."""


def _package():
    try:
        import ellipsenet  # noqa: F401
        from ellipsenet.assets import default_checkpoint
        from ellipsenet.data.rays import cast_rays
        from ellipsenet.data.sdf import signed_distance_m
        from ellipsenet.geometry.exact import exact_clearance
        from ellipsenet.models.psenet import PSENet
    except Exception as exc:  # pragma: no cover - import guard
        raise AdapterError(
            f"ellipsenet (pathsafe-ellipse) is not importable: {exc!r}"
        ) from exc
    version = str(getattr(ellipsenet, "__version__", "0"))
    try:
        major = int(version.split(".")[0])
    except ValueError as exc:
        raise AdapterError(f"unparseable ellipsenet version {version!r}") from exc
    if major != REQUIRED_MAJOR:
        raise AdapterError(
            f"ellipsenet {version} is installed but the pilot was audited against "
            f"{REQUIRED_MAJOR}.x; refusing to run"
        )
    return {
        "version": version,
        "default_checkpoint": default_checkpoint,
        "cast_rays": cast_rays,
        "signed_distance_m": signed_distance_m,
        "exact_clearance": exact_clearance,
        "PSENet": PSENet,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class EllipseChain:
    """One ellipse per trajectory station, in metres."""

    centres: np.ndarray  # (N, 2)
    a: np.ndarray  # (N,) major semi-axis, metres
    b: np.ndarray  # (N,) minor semi-axis, metres
    theta: np.ndarray  # (N,) major-axis angle, radians
    start_xy: np.ndarray
    goal_xy: np.ndarray

    def __post_init__(self) -> None:
        n = self.centres.shape[0]
        for name in ("a", "b", "theta"):
            if getattr(self, name).shape != (n,):
                raise AdapterError(f"ellipse {name} must have shape ({n},)")
        if not np.all(np.isfinite(self.centres)):
            raise AdapterError("ellipse centres contain non-finite values")
        if np.any(self.a < 0) or np.any(self.b < 0):
            raise AdapterError("ellipse semi-axes must be non-negative")

    def __len__(self) -> int:
        return int(self.centres.shape[0])

    def matrix(self, index: int) -> np.ndarray:
        c, s = math.cos(float(self.theta[index])), math.sin(float(self.theta[index]))
        rot = np.array([[c, -s], [s, c]])
        return rot @ np.diag([float(self.a[index]) ** 2, float(self.b[index]) ** 2]) @ rot.T

    def area(self, index: int) -> float:
        return float(math.pi * self.a[index] * self.b[index])

    def contains(self, index: int, points: np.ndarray, tol: float = 0.0) -> np.ndarray:
        d = np.asarray(points, dtype=np.float64) - self.centres[index]
        quad = np.einsum("...i,ij,...j->...", d, np.linalg.inv(self.matrix(index)), d)
        return quad <= 1.0 + tol

    def to_dict(self) -> Dict[str, object]:
        return {
            "centres": self.centres.tolist(),
            "a": self.a.tolist(),
            "b": self.b.tolist(),
            "theta": self.theta.tolist(),
            "start_xy": [float(v) for v in self.start_xy],
            "goal_xy": [float(v) for v in self.goal_xy],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "EllipseChain":
        return cls(
            centres=np.asarray(data["centres"], dtype=np.float64),
            a=np.asarray(data["a"], dtype=np.float64),
            b=np.asarray(data["b"], dtype=np.float64),
            theta=np.asarray(data["theta"], dtype=np.float64),
            start_xy=np.asarray(data["start_xy"], dtype=np.float64),
            goal_xy=np.asarray(data["goal_xy"], dtype=np.float64),
        )


class PSEAdapter:
    """Loads the audited checkpoint once and runs inference on one path at a time."""

    def __init__(
        self,
        resolution_m: float,
        checkpoint: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        if resolution_m is None or not math.isfinite(float(resolution_m)) or resolution_m <= 0:
            raise AdapterError(
                "metric scale (metres per pixel) is required and must be positive; "
                "the checkpoint does not carry a single scale so it cannot be inferred"
            )
        self._pkg = _package()
        self.resolution_m = float(resolution_m)
        self.device = device
        ckpt = Path(checkpoint) if checkpoint and checkpoint not in ("auto", "") else None
        if ckpt is None:
            ckpt = Path(self._pkg["default_checkpoint"]())
        if not ckpt.is_file():
            raise AdapterError(f"PathSafe-Ellipse checkpoint not found: {ckpt}")
        self.checkpoint_path = ckpt
        self.checkpoint_sha256 = _sha256(ckpt)

        import torch

        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if not isinstance(state, dict) or "model" not in state or "cfg" not in state:
            raise AdapterError(f"{ckpt} is not a v3 checkpoint (missing model/cfg)")
        cfg = state["cfg"]
        data_cfg = cfg.get("data", cfg) if isinstance(cfg, dict) else {}
        for key in ("d_clip", "lidar_rays", "max_points"):
            if key not in data_cfg:
                raise AdapterError(
                    f"checkpoint cfg is missing data.{key}; cannot trust the checkpoint"
                )
        if int(data_cfg["lidar_rays"]) != LIDAR_RAYS:
            raise AdapterError(
                f"checkpoint expects {data_cfg['lidar_rays']} LiDAR rays, adapter uses {LIDAR_RAYS}"
            )
        self.cfg = cfg
        self.data_cfg = data_cfg
        self.model = self._pkg["PSENet"](cfg).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.num_parameters = int(sum(p.numel() for p in self.model.parameters()))

    # -- inference -------------------------------------------------------
    def infer(self, blocked: np.ndarray, path_xy: np.ndarray) -> EllipseChain:
        """Run the network on one station chain and return the ellipse parameters."""

        import torch

        blocked = np.asarray(blocked, dtype=np.uint8)
        path_xy = np.asarray(path_xy, dtype=np.float64)
        if blocked.ndim != 2:
            raise AdapterError(f"blocked must be (H, W), got {blocked.shape}")
        if path_xy.ndim != 2 or path_xy.shape[1] != 2:
            raise AdapterError(f"path_xy must be (N, 2), got {path_xy.shape}")
        if not np.all(np.isfinite(path_xy)):
            raise AdapterError("path_xy contains non-finite values")

        res = self.resolution_m
        sdf = self._pkg["signed_distance_m"](blocked.astype(np.float32), res)
        lidar = self._pkg["cast_rays"](blocked, path_xy, res, LIDAR_RAYS, LIDAR_MAX_RANGE_M)
        lidar = np.asarray(lidar, dtype=np.float32)
        ray_valid = lidar < (LIDAR_MAX_RANGE_M - 1e-3)
        angles = 2.0 * np.pi * np.arange(LIDAR_RAYS) / LIDAR_RAYS
        ray_dir = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
        n = path_xy.shape[0]

        batch = {
            "occupancy": torch.from_numpy(blocked[None, None].astype(np.float32)),
            "sdf": torch.from_numpy(np.asarray(sdf, dtype=np.float32)[None, None]),
            "path_xy": torch.from_numpy(path_xy[None].astype(np.float32)),
            "lidar": torch.from_numpy(lidar[None]),
            "ray_valid": torch.from_numpy(ray_valid[None]),
            "ray_dir": torch.from_numpy(ray_dir[None]),
            "mask": torch.ones(1, n, dtype=torch.bool),
            "r_scene": torch.tensor([res], dtype=torch.float32),
        }
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with torch.no_grad():
            out = self.model(batch)
            dec = self.model.decode_argmax(out)
        return EllipseChain(
            centres=dec["center"][0].detach().cpu().numpy().astype(np.float64),
            a=dec["a"][0].detach().cpu().numpy().astype(np.float64),
            b=dec["b"][0].detach().cpu().numpy().astype(np.float64),
            theta=dec["theta"][0].detach().cpu().numpy().astype(np.float64),
            start_xy=path_xy[0].copy(),
            goal_xy=path_xy[-1].copy(),
        )

    # -- verification ----------------------------------------------------
    def exact_clearance(self, chain: EllipseChain, index: int, blocked: np.ndarray) -> bool:
        """Exact (not sampled) test that ellipse ``index`` avoids every occupied cell."""

        clear, _min_quad, _centres, _idx = self._pkg["exact_clearance"](
            chain.matrix(index),
            chain.centres[index],
            np.asarray(blocked, dtype=bool),
            self.resolution_m,
        )
        return bool(clear)

    def clearance_ratio(self, chain: EllipseChain, index: int, blocked: np.ndarray):
        _clear, min_quad, _centres, _idx = self._pkg["exact_clearance"](
            chain.matrix(index),
            chain.centres[index],
            np.asarray(blocked, dtype=bool),
            self.resolution_m,
        )
        return float(min_quad)

    def describe(self) -> Dict[str, object]:
        return {
            "package": "pathsafe-ellipse",
            "package_version": self._pkg["version"],
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "num_parameters": self.num_parameters,
            "lidar_rays": LIDAR_RAYS,
            "lidar_max_range_m": LIDAR_MAX_RANGE_M,
            "resolution_m": self.resolution_m,
            "device": self.device,
            "cfg_d_clip": float(self.data_cfg["d_clip"]),
        }
