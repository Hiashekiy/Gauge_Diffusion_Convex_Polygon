"""Global affine standardisation of a 2-D coordinate variable.

The diffusion variable (physical star coordinates for the raw baselines, latent
coordinates for Gauge Diffusion) is standardised with a *global* mean/std fitted
on the training split.  It is one fixed affine map shared by all three methods
and all samples — it is a numerical conditioning aid, not a geometric device,
and it is stored inside every checkpoint so inference is exactly reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CoordScaler:
    mean: np.ndarray  # (2,)
    std: np.ndarray  # (2,)
    eps: float = 1e-8

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float64).reshape(2)
        self.std = np.maximum(np.asarray(self.std, dtype=np.float64).reshape(2), self.eps)

    @classmethod
    def from_data(cls, array: np.ndarray) -> "CoordScaler":
        """Fit on an array of shape (N, K, 2) (or (N, 2))."""
        flat = np.asarray(array, dtype=np.float64).reshape(-1, 2)
        return cls(mean=flat.mean(axis=0), std=flat.std(axis=0))

    def norm(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std

    def denorm(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float64) * self.std + self.mean

    def torch_norm(self, x):
        import torch

        mean = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
        std = torch.as_tensor(self.std, dtype=x.dtype, device=x.device)
        return (x - mean) / std

    def torch_denorm(self, z):
        import torch

        mean = torch.as_tensor(self.mean, dtype=z.dtype, device=z.device)
        std = torch.as_tensor(self.std, dtype=z.dtype, device=z.device)
        return z * std + mean

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "CoordScaler":
        return cls(mean=np.asarray(data["mean"]), std=np.asarray(data["std"]))
