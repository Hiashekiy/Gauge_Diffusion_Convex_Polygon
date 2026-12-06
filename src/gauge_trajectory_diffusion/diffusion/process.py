"""The diffusion chain: target encoding, denoiser input, losses, decode.

The state that DDPM / DDIM propagate is ``q_t``, a standardised latent trajectory.  The
network never sees it directly:

    q_t --denorm--> z_t --F_{P_i, lambda_t}--> x_t --norm--> u_t

and the prediction target stays the latent ``eps``.  Nothing about the Gaussian process
changes between the pentagram experiment and this one; only the per-point polygon and
the map conditioning are new.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from gauge_polygon_star.diffusion.gauge_schedule import GaugeSchedule
from gauge_polygon_star.models.normalization import CoordScaler

from ..geometry.pointwise_gauge import PointwisePolygons, forward, inverse
from ..losses.epsilon_loss import epsilon_mse
from ..losses.map_collision_loss import DEFAULT_SAMPLES_PER_SEGMENT, map_collision_loss
from ..losses.trajectory_loss import predict_q0, trajectory_huber


class ProcessError(ValueError):
    """Raised when the diffusion chain is asked to run with inconsistent settings."""


@dataclass
class LossConfig:
    epsilon_weight: float = 1.0
    gt_weight: float = 0.1
    map_weight: float = 0.1
    snr_weighting: bool = True
    snr_reference: float = 1.0
    safe_clearance: float = 0.1
    target_mode: str = "static"
    map_samples_per_segment: int = DEFAULT_SAMPLES_PER_SEGMENT
    huber_delta: float = 1.0
    smoothness_weight: float = 0.0

    @classmethod
    def from_dict(cls, block: dict | None) -> "LossConfig":
        block = dict(block or {})
        return cls(
            epsilon_weight=float(block.get("epsilon_weight", 1.0)),
            gt_weight=float(block.get("gt_weight", 0.1)),
            map_weight=float(block.get("map_weight", 0.1)),
            snr_weighting=bool(block.get("snr_weighting", True)),
            snr_reference=float(block.get("snr_reference", 1.0)),
            safe_clearance=float(block.get("safe_clearance", 0.1)),
            map_samples_per_segment=int(
                block.get("map_samples_per_segment", DEFAULT_SAMPLES_PER_SEGMENT)
            ),
            huber_delta=float(block.get("huber_delta", 1.0)),
            target_mode=str(block.get("target_mode", "static")),
            smoothness_weight=float(block.get("smoothness_weight", 0.0)),
        )

    def validate(self) -> None:
        for name in ("epsilon_weight", "gt_weight", "map_weight", "smoothness_weight"):
            if getattr(self, name) < 0.0:
                raise ProcessError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.snr_reference <= 0.0:
            raise ProcessError(f"snr_reference must be > 0, got {self.snr_reference}")
        if self.safe_clearance < 0.0:
            raise ProcessError(f"safe_clearance must be >= 0, got {self.safe_clearance}")
        if self.target_mode not in ("static", "time_varying"):
            raise ProcessError(f"target_mode must be 'static' or 'time_varying', got {self.target_mode!r}")
        if self.map_samples_per_segment < 0:
            raise ProcessError("map_samples_per_segment must be >= 0")


def _second_difference_loss(x: torch.Tensor, mask: torch.Tensor | None,
                            weight: torch.Tensor | None = None,
                            delta: float = 1.0) -> torch.Tensor:
    """Weighted mean Huber second difference of the decoded trajectory, in metres.

    This is a stability penalty, not geometric curvature (which would be ``1/m``).
    The Huber cap matters in the time-varying frame: the clean estimate is only
    defined up to ``1/sqrt(abar_t)``, so a raw squared second difference at high
    noise would explode.  Normalising by ``sum(weight)`` matches the other terms, so
    changing the overall SNR scale no longer rescales this penalty relative to them.
    """

    if x.shape[1] < 3:
        return x.new_zeros(())
    second = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    valid = (
        mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
        if mask is not None
        else torch.ones(second.shape[:2], dtype=torch.bool, device=x.device)
    )
    norm = torch.sqrt((second * second).sum(dim=-1) + 1e-12)
    values = torch.where(norm < delta, 0.5 * norm * norm, delta * (norm - 0.5 * delta))
    if not bool(valid.any()):
        return x.new_zeros(())
    w = (
        weight[:, None].expand_as(values)
        if weight is not None and weight.dim() == 1
        else weight if weight is not None else torch.ones_like(values)
    )
    numerator = (values * w * valid).sum()
    denominator = (w * valid).sum().clamp_min(1e-12)
    return numerator / denominator


@dataclass
class TrajectoryDiffusionProcess:
    diffusion: object
    schedule: GaugeSchedule
    latent_scaler: CoordScaler
    gauge_input_scaler: CoordScaler
    losses: LossConfig = field(default_factory=LossConfig)

    def __post_init__(self) -> None:
        if self.schedule.lambda_max is None:
            raise ProcessError("the schedule has no calibrated lambda_max")
        if self.schedule.num_timesteps is None:
            raise ProcessError("the schedule does not record the total number of timesteps")
        if int(self.schedule.num_timesteps) != int(self.diffusion.num_timesteps):
            raise ProcessError(
                f"schedule is built for T={self.schedule.num_timesteps} but diffusion has "
                f"T={self.diffusion.num_timesteps}"
            )
        self.losses.validate()

    # ------------------------------------------------------------- properties
    @property
    def num_timesteps(self) -> int:
        return int(self.diffusion.num_timesteps)

    @property
    def lambda_max(self) -> float:
        return float(self.schedule.lambda_max)

    # --------------------------------------------------------------- encoding
    @torch.no_grad()
    def encode_target(self, batch) -> torch.Tensor:
        """``Z_0 = F_{P_i}^{-1}(x_i^GT)``, shape ``(B, N, 2)``; raises on an illegal GT."""
        return inverse(batch.trajectory_gt, batch.polys(), lam=1.0)

    def standardise(self, z0: torch.Tensor) -> torch.Tensor:
        """``q_0 = Norm_L(Z_0)``; the only entry point into the diffusion state."""
        return self.latent_scaler.torch_norm(z0)

    def unstandardise(self, q: torch.Tensor) -> torch.Tensor:
        """``Z = Denorm_L(q)``."""
        return self.latent_scaler.torch_denorm(q)

    # ------------------------------------------------------------ denoiser in
    def lambda_and_progress(
        self, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(lambda_t, r_t)`` for real DDPM timesteps ``t (B,)``."""
        t = t.to(torch.long)
        lam = torch.as_tensor(
            self.schedule.lambda_at(t, self.num_timesteps), dtype=torch.float32, device=t.device
        ).reshape(-1)
        progress = torch.log(lam.double()) / math.log(self.lambda_max)
        return lam, progress.to(torch.float32)

    def denoise_input(
        self, q_t: torch.Tensor, t: torch.Tensor, polys: PointwisePolygons
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The exact per-call preprocessing chain.

        Returns ``(u_t, x_t, lambda_t, progress)``: the standardised network input, the
        physical pre-image used for the map query, and the two conditionings.
        """
        if q_t.dim() != 3 or q_t.shape[-1] != 2:
            raise ProcessError(f"q_t must be (B, N, 2), got {tuple(q_t.shape)}")
        if t.dim() != 1 or t.shape[0] != q_t.shape[0]:
            raise ProcessError(f"t must be ({q_t.shape[0]},), got {tuple(t.shape)}")
        lam, progress = self.lambda_and_progress(t)
        lam = lam.to(q_t.dtype)
        z_t = self.latent_scaler.torch_denorm(q_t)
        x_t = forward(z_t, polys, lam)
        u_t = self.gauge_input_scaler.torch_norm(x_t)
        return u_t, x_t, lam, progress.to(q_t.dtype)

    # ----------------------------------------------------------------- decode
    def decode(self, q0: torch.Tensor, polys: PointwisePolygons) -> torch.Tensor:
        """Final decode with the static map ``F_P`` (``lambda = 1``)."""
        return forward(self.latent_scaler.torch_denorm(q0), polys, lam=1.0)

    # ------------------------------------------------------------------ snr
    def snr(self, t: torch.Tensor) -> torch.Tensor:
        abar = self.diffusion.alphas_cumprod.to(t.device).to(torch.float64)[t.to(torch.long)]
        return abar / torch.clamp(1.0 - abar, min=1e-20)

    def snr_weight(self, t: torch.Tensor) -> torch.Tensor:
        """``w(t) = min(1, SNR(t) / SNR_ref)``, or 1 when weighting is disabled."""
        if not self.losses.snr_weighting:
            return torch.ones_like(t, dtype=torch.float32)
        return torch.clamp(self.snr(t) / float(self.losses.snr_reference), max=1.0).to(torch.float32)

    # --------------------------------------------------------------- sampling
    def draw_noise(
        self,
        batch_size: int,
        num_points: int,
        reference: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Timesteps and noise drawn on ``reference``'s device.

        A generator only feeds draws on its own device, so a CPU generator with a CUDA
        state would raise in ``torch.randint``.  Draw where the generator lives and move
        the result afterwards instead of failing on a device mismatch.
        """
        device = reference.device
        draw_device = generator.device if generator is not None else device
        t = torch.randint(
            0, self.num_timesteps, (batch_size,), device=draw_device, generator=generator
        )
        eps = torch.randn(
            (batch_size, num_points, 2), device=draw_device, generator=generator,
            dtype=reference.dtype,
        )
        if draw_device != device:
            t = t.to(device)
            eps = eps.to(device)
        return t, eps

    # ----------------------------------------------------------------- losses
    def training_losses(self, model, batch, generator: torch.Generator | None = None) -> dict:
        """One training step's losses.  Computes no gradient step — the caller decides."""
        polys = batch.polys()
        mask = batch.sample_mask
        b, n = batch.batch, batch.num_points

        z0_static = self.encode_target(batch)
        t, eps = self.draw_noise(b, n, z0_static, generator)
        tv_target = self.losses.target_mode == "time_varying"
        if tv_target:
            # The clean target lives in the frame of the current step: F_{P, lambda_t}^{-1}.
            lam_target, _ = self.lambda_and_progress(t)
            z0 = inverse(batch.trajectory_gt, polys, lam=lam_target.to(z0_static.dtype).reshape(-1))
        else:
            z0 = z0_static
        q0 = self.standardise(z0)
        q_t = self.diffusion.q_sample(q0, t, eps)

        u_t, x_t, lam, progress = self.denoise_input(q_t, t, polys)
        eps_hat = model(
            u_t,
            x_t,
            t,
            progress,
            batch.map_occ,
            batch.map_sdf,
            batch.start_goal,
            batch.map_meta,
            mask,
        )

        loss_eps = epsilon_mse(eps_hat, eps, mask)
        q0_hat = predict_q0(self.diffusion, q_t, t, eps_hat)
        z0_hat = self.unstandardise(q0_hat)
        # Every step is supervised in real space, decoded through the frame that
        # produced it: the time-varying frame when the target is time varying, the
        # static frame otherwise.  SNR weighting plus the Huber caps keep the
        # 1/sqrt(abar_t) amplification at high noise from dominating the sum.
        x_at_t = forward(z0_hat, polys, lam) if tv_target else forward(z0_hat, polys, lam=1.0)
        x_static = forward(z0_hat, polys, lam=1.0)
        weight = self.snr_weight(t) if self.losses.snr_weighting else None
        loss_gt = trajectory_huber(
            x_at_t, batch.trajectory_gt, mask, weight=weight, delta=self.losses.huber_delta
        )
        loss_smooth = _second_difference_loss(
            x_at_t, mask, weight, delta=self.losses.huber_delta
        )
        loss_map = map_collision_loss(
            x_at_t,
            batch.map_sdf,
            batch.map_meta,
            self.losses.safe_clearance,
            mask,
            weight=weight,
            samples_per_segment=self.losses.map_samples_per_segment,
        )
        total = (
            self.losses.epsilon_weight * loss_eps
            + self.losses.gt_weight * loss_gt
            + self.losses.map_weight * loss_map
            + self.losses.smoothness_weight * loss_smooth
        )
        return {
            "loss": total,
            "loss_epsilon": loss_eps,
            "loss_gt": loss_gt,
            "loss_map": loss_map,
            "loss_smooth": loss_smooth,
            "snr_weight": float(weight.mean()) if weight is not None else 1.0,
            "target_mode": self.losses.target_mode,
            "lambda_t": float(lam.mean()),
            "t_mean": float(t.to(torch.float32).mean()),
        }

    # ------------------------------------------------------------ bookkeeping
    def describe(self) -> dict:
        return {
            "num_timesteps": self.num_timesteps,
            "lambda_max": self.lambda_max,
            "gamma": float(self.schedule.gamma),
            "latent_scaler": self.latent_scaler.to_dict(),
            "gauge_input_scaler": self.gauge_input_scaler.to_dict(),
            "losses": {
                "epsilon_weight": self.losses.epsilon_weight,
                "gt_weight": self.losses.gt_weight,
                "map_weight": self.losses.map_weight,
                "snr_weighting": self.losses.snr_weighting,
                "snr_reference": self.losses.snr_reference,
                "safe_clearance": self.losses.safe_clearance,
            },
        }
