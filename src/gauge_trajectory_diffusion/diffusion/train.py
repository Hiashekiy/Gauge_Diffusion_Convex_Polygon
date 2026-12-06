"""Training loop scaffolding.

**This round does not train.**  The optimiser, the cosine schedule and :meth:`train_step`
exist so the next round is a configuration change, not a rewrite, but nothing in the test
suite calls ``train_step``: no ``optimizer.step()`` runs, no checkpoint is written and no
loss curve is produced here.

Scheduler units: ``CosineAnnealingLR`` is stepped **once per epoch** (:meth:`on_epoch_end`),
because ``T_max`` is expressed in epochs.  Stepping it per batch would finish the whole
cosine in ``epochs`` *updates* -- a 1200-epoch run with 500 batches per epoch would decay
the learning rate to its floor after 2.4 epochs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


class TrainingError(ValueError):
    """Raised when the trainer cannot be built from the given settings."""


class GradientNotFinite(ArithmeticError):
    """Raised when a backward pass produced a non-finite gradient.

    clip_grad_norm_ turns a NaN gradient into NaN weights, so one bad batch would make
    every later loss meaningless while the run keeps logging.  The step is discarded
    instead, and the offending parameters are named.
    """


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
        self.epoch = 0

    # --------------------------------------------------------------- losses
    def loss(self, batch) -> dict:
        """Loss dictionary without touching the optimiser (safe under ``no_grad``)."""
        return self.process.training_losses(self.model, batch.to(self.device), self.generator)

    @torch.no_grad()
    def evaluate(self, batch) -> dict:
        """Loss values only, for validation logging."""
        out = self.loss(batch)
        return {k: (float(v.detach()) if torch.is_tensor(v) else v)
                for k, v in out.items()}

    TERM_KEYS = ("loss_epsilon", "loss_gt", "loss_map", "loss_smooth")

    def _term_gradients(self, terms: dict) -> str:
        """Per-term gradient state, so a bad step names the loss that caused it."""

        params = [p for p in self.model.parameters() if p.requires_grad]
        parts = []
        for key in self.TERM_KEYS:
            term = terms.get(key)
            if not torch.is_tensor(term) or not term.requires_grad:
                continue
            grads = torch.autograd.grad(
                term, params, retain_graph=True, allow_unused=True
            )
            kept = [g for g in grads if g is not None]
            if not kept:
                parts.append(f"{key}: no gradient")
                continue
            flat = torch.cat([g.reshape(-1) for g in kept])
            parts.append(
                f"{key}: finite={bool(torch.isfinite(flat).all())} "
                f"max={float(flat.abs().max()):.3g}"
            )
        return ", ".join(parts) if parts else "no term tensors were returned"

    def check_gradients(self) -> None:
        """Raise GradientNotFinite naming every parameter with a bad gradient."""
        bad = [
            name
            for name, param in self.model.named_parameters()
            if param.grad is not None and not torch.isfinite(param.grad).all()
        ]
        if bad:
            raise GradientNotFinite(
                "non-finite gradient in " + ", ".join(bad)
                + "; the update was discarded instead of writing NaN into every weight"
            )

    def train_step(self, batch) -> dict:
        """One optimisation step.

        Deliberately not called this round.  It is written now so the next round only has
        to add a data loader.  The scheduler is *not* stepped here -- see
        :meth:`on_epoch_end`, which owns the epoch-unit cosine.
        """
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        out = self.loss(batch)
        # retain_graph keeps the term tensors differentiable just long enough to name the
        # term responsible if a gradient turns out to be non-finite.
        out["loss"].backward(retain_graph=True)
        try:
            self.check_gradients()
        except GradientNotFinite as exc:
            report = self._term_gradients(out)
            self.optimizer.zero_grad(set_to_none=True)
            raise GradientNotFinite(
                f"{exc}; per-term gradient state: {report}"
            ) from None
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.steps += 1
        record = {
            k: (float(v.detach()) if torch.is_tensor(v) else v)
            for k, v in out.items()
        }
        record["grad_norm"] = float(norm)
        record["lr"] = float(self.optimizer.param_groups[0]["lr"])
        record["step"] = self.steps
        return record

    def train_epoch(self, batches) -> dict:
        """One epoch over ``batches``: per-batch updates, then one scheduler step."""
        records = [self.train_step(batch) for batch in batches]
        lr = self.on_epoch_end()
        return {
            "epoch": self.epoch,
            "steps": len(records),
            "lr": lr,
            "records": records,
        }

    def on_epoch_end(self) -> float:
        """Advance the epoch counter and the learning rate, once per epoch.

        Warm-up, when configured, is a linear ramp over the first
        ``warmup_epochs`` epochs; the cosine then takes over from the base rate.
        """
        self.epoch += 1
        warmup = max(0, int(self.config.warmup_epochs))
        if warmup > 0 and self.epoch <= warmup:
            lr = self.config.lr * float(self.epoch) / float(warmup)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            return lr
        self.scheduler.step()
        return float(self.optimizer.param_groups[0]["lr"])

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
        """Closed form of the epoch-unit schedule, for tests that must not step it."""
        eta_min = self.eta_min
        t_max = max(1, self.config.epochs)
        warmup = max(0, int(self.config.warmup_epochs))
        if warmup > 0 and epoch <= warmup:
            return self.config.lr * float(epoch) / float(warmup)
        return eta_min + 0.5 * (self.config.lr - eta_min) * (
            1.0 + math.cos(math.pi * min(epoch, t_max) / t_max)
        )


def build_trainer(model, process, config: dict | None = None, device="cpu") -> TrajectoryTrainer:
    """Construct (but never start) a trainer from a config block."""
    return TrajectoryTrainer(model, process, TrainingConfig.from_dict(config), device=device)
