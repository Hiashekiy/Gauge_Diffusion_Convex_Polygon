"""Training loop scaffolding.

**This round does not train.**  The optimiser, the cosine schedule and :meth:`train_step`
exist so the next round is a configuration change, not a rewrite, but nothing in the test
suite calls ``train_step``: no ``optimizer.step()`` runs, no checkpoint is written and no
loss curve is produced here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


class TrainingError(ValueError):
    """Raised when the trainer cannot be built from the given settings."""


@dataclass
class TrainingConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 1200
    batch_size: int = 32
    grad_clip: float = 1.0
    lr_floor_fraction: float = 0.05
    warmup_epochs: int = 0
    seed: int = 20261206

    def validate(self) -> None:
        if self.lr <= 0.0:
            raise TrainingError(f"lr must be > 0, got {self.lr}")
        if self.epochs < 1:
            raise TrainingError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise TrainingError(f"batch_size must be >= 1, got {self.batch_size}")
        if not 0.0 <= self.lr_floor_fraction < 1.0:
            raise TrainingError("lr_floor_fraction must be in [0, 1)")
        if self.grad_clip <= 0.0:
            raise TrainingError(f"grad_clip must be > 0, got {self.grad_clip}")

    @classmethod
    def from_dict(cls, block: dict | None) -> "TrainingConfig":
        block = dict(block or {})
        return cls(
            lr=float(block.get("lr", 1e-4)),
            weight_decay=float(block.get("weight_decay", 1e-4)),
            epochs=int(block.get("epochs", 1200)),
            batch_size=int(block.get("batch_size", 32)),
            grad_clip=float(block.get("grad_clip", 1.0)),
            lr_floor_fraction=float(block.get("lr_floor_fraction", 0.05)),
            warmup_epochs=int(block.get("warmup_epochs", 0)),
            seed=int(block.get("seed", 20261206)),
        )


class TrajectoryTrainer:
    """Optimiser + scheduler + one-step loss.  Construction does not start training."""

    def __init__(self, model, process, config: TrainingConfig | None = None, device="cpu") -> None:
        self.config = config or TrainingConfig()
        self.config.validate()
        self.model = model.to(device)
        self.process = process
        self.device = torch.device(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.eta_min = self.config.lr * self.config.lr_floor_fraction
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, self.config.epochs), eta_min=self.eta_min
        )
        self.generator = torch.Generator(device="cpu").manual_seed(self.config.seed)
        self.steps = 0

    # --------------------------------------------------------------- losses
    def loss(self, batch) -> dict:
        """Loss dictionary without touching the optimiser (safe under ``no_grad``)."""
        return self.process.training_losses(self.model, batch.to(self.device), self.generator)

    @torch.no_grad()
    def evaluate(self, batch) -> dict:
        """Loss values only, for validation logging."""
        out = self.loss(batch)
        return {k: (float(v) if torch.is_tensor(v) else v) for k, v in out.items()}

    def train_step(self, batch) -> dict:
        """One optimisation step.

        Deliberately not called this round.  It is written now so the next round only has
        to add a data loader.
        """
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        out = self.loss(batch)
        out["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        self.steps += 1
        record = {
            k: (float(v) if torch.is_tensor(v) else v)
            for k, v in out.items()
        }
        record["grad_norm"] = float(norm)
        record["lr"] = float(self.optimizer.param_groups[0]["lr"])
        record["step"] = self.steps
        return record

    # ------------------------------------------------------------ bookkeeping
    def schedule_summary(self) -> dict:
        return {
            "lr": self.config.lr,
            "eta_min": self.eta_min,
            "epochs": self.config.epochs,
            "batch_size": self.config.batch_size,
            "grad_clip": self.config.grad_clip,
            "parameter_groups": len(self.optimizer.param_groups),
        }

    def cosine_lr_at(self, epoch: int) -> float:
        """Closed form of the scheduler, for tests that must not step it."""
        eta_min = self.eta_min
        t_max = max(1, self.config.epochs)
        return eta_min + 0.5 * (self.config.lr - eta_min) * (
            1.0 + math.cos(math.pi * min(epoch, t_max) / t_max)
        )


def build_trainer(model, process, config: dict | None = None, device="cpu") -> TrajectoryTrainer:
    """Construct (but never start) a trainer from a config block."""
    return TrajectoryTrainer(model, process, TrainingConfig.from_dict(config), device=device)
