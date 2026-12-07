"""The diffusion chain: target encoding, denoiser input, losses, decode.

The state that DDPM / DDIM propagate is ``q_t``, a standardised latent trajectory.  The
network never sees it directly:

    q_t --denorm--> z_t --F_{P_i, lambda_t}--> x_t --norm--> u_t

and the network predicts the clean state of the NEXT sampling step in that step's own
frame, ``q0_next = Norm_L(F^{-1}_{P, lambda_{t'}}(X_GT))``.  The noise is what the estimate
implies about ``q_t``, so the sampler re-noises without a second call and the frame change
happens inside the network rather than in the inverse map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from gauge_polygon_star.diffusion.ddim import ddim_timesteps
from gauge_polygon_star.diffusion.gauge_schedule import GaugeSchedule
from gauge_polygon_star.models.normalization import CoordScaler

from ..geometry.pointwise_gauge import PointwisePolygons, forward, inverse
from ..losses.epsilon_loss import epsilon_mse
from ..losses.map_collision_loss import DEFAULT_SAMPLES_PER_SEGMENT, map_collision_loss
from ..losses.trajectory_loss import predict_q0, trajectory_huber


class LossNotFinite(ArithmeticError):
    """A batch produced a non-finite loss; the message carries the offending state."""


class ProcessError(ValueError):
    """Raised when the diffusion chain is asked to run with inconsistent settings."""


def ddim_schedule(num_timesteps: int, steps: int) -> torch.Tensor:
    """The sampling times a run of ``steps`` DDIM steps visits, strictly decreasing.

    Training supervises consecutive entries of this schedule, so a label the trainer
    builds is exactly one the sampler will ask for.
    """
    return ddim_timesteps(int(num_timesteps), int(steps))


@dataclass
class LossConfig:
    epsilon_weight: float = 1.0
    gt_weight: float = 0.1
    map_weight: float = 0.1
    snr_weighting: bool = True
    snr_reference: float = 1.0
    robot_radius: float = 0.25
    safe_clearance: float = 0.1
    target_mode: str = "time_varying"
    map_samples_per_segment: int = DEFAULT_SAMPLES_PER_SEGMENT
    huber_delta: float = 1.0
    smoothness_weight: float = 0.0
    smoothness_beta: float = 1.0
    train_steps: int = 50

    @property
    def required_clearance(self) -> float:
        """``d_required = robot_radius + safe_clearance``.

        One net-distance definition feeds the map loss, the GT clearance audit and the
        final acceptance check, so a trajectory that passes one of them passes all three.
        """
        return float(self.robot_radius) + float(self.safe_clearance)

    @classmethod
    def from_dict(cls, block: dict | None) -> "LossConfig":
        block = dict(block or {})
        return cls(
            epsilon_weight=float(block.get("epsilon_weight", 1.0)),
            gt_weight=float(block.get("gt_weight", 0.1)),
            map_weight=float(block.get("map_weight", 0.1)),
            snr_weighting=bool(block.get("snr_weighting", True)),
            snr_reference=float(block.get("snr_reference", 1.0)),
            robot_radius=float(block.get("robot_radius", 0.25)),
            safe_clearance=float(block.get("safe_clearance", 0.1)),
            map_samples_per_segment=int(
                block.get("map_samples_per_segment", DEFAULT_SAMPLES_PER_SEGMENT)
            ),
            huber_delta=float(block.get("huber_delta", 1.0)),
            target_mode=str(block.get("target_mode", "time_varying")),
            smoothness_weight=float(block.get("smoothness_weight", 0.0)),
            smoothness_beta=float(block.get("smoothness_beta", 1.0)),
            train_steps=int(block.get("train_steps", 50)),
        )

    def validate(self) -> None:
        for name in ("epsilon_weight", "gt_weight", "map_weight", "smoothness_weight"):
            if getattr(self, name) < 0.0:
                raise ProcessError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.snr_reference <= 0.0:
            raise ProcessError(f"snr_reference must be > 0, got {self.snr_reference}")
        if self.robot_radius < 0.0:
            raise ProcessError(f"robot_radius must be >= 0, got {self.robot_radius}")
        if self.safe_clearance < 0.0:
            raise ProcessError(f"safe_clearance must be >= 0, got {self.safe_clearance}")
        if self.smoothness_beta <= 0.0:
            raise ProcessError(f"smoothness_beta must be > 0, got {self.smoothness_beta}")
        if self.target_mode not in ("static", "time_varying"):
            raise ProcessError(f"target_mode must be 'static' or 'time_varying', got {self.target_mode!r}")
        if self.map_samples_per_segment < 0:
            raise ProcessError("map_samples_per_segment must be >= 0")


def _gt_second_difference_loss(
    x: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor | None = None,
    beta: float = 1.0,
) -> torch.Tensor:
    """``sum m * SmoothL1_beta(D^2 x - D^2 x_GT) / (2 * sum m)`` in metres.

    The penalty is the mismatch against the GT second difference, not the magnitude of
    ``D^2 x``.  A curve the GT also draws costs nothing there; a zig-zag or a
    straightened corner is charged for the difference.  The two coordinate components are
    scored separately, because collapsing them into a norm would make the cost depend on
    the heading.  Endpoints are pinned to the GT start and goal before differencing, so
    the interior differences see hard endpoints rather than free ones.
    """

    if x.shape != gt.shape:
        raise ProcessError(
            f"x and gt must share a shape, got {tuple(x.shape)} and {tuple(gt.shape)}"
        )
    if x.shape[1] < 3:
        return x.new_zeros(())
    hard = x.clone()
    hard[:, 0] = gt[:, 0]
    hard[:, -1] = gt[:, -1]
    second = hard[:, 2:] - 2.0 * hard[:, 1:-1] + hard[:, :-2]
    second_gt = gt[:, 2:] - 2.0 * gt[:, 1:-1] + gt[:, :-2]
    residual = second - second_gt
    valid = mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]
    if not bool(valid.any()):
        return x.new_zeros(())
    magnitude = residual.abs()
    if beta > 0.0:
        values = torch.where(
            magnitude < beta, 0.5 * magnitude * magnitude / beta, magnitude - 0.5 * beta
        )
    else:
        values = magnitude
    counts = valid.to(values.dtype)
    scale = counts if weight is None else counts * weight.reshape(-1, 1).to(values.dtype)
    # Each internal point carries two components, hence the factor of two.
    return (values * scale.unsqueeze(-1)).sum() / (2.0 * scale.sum()).clamp_min(1e-12)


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

    def draw_step_pair(
        self,
        like: torch.Tensor,
        *,
        steps: int | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(t, t_next)``: a sampling time and the one that follows it.

        Both entries come from ``ddim_schedule``, so ``t_next`` is a time the sampler really
        visits after ``t``.  The last entry is never a start, because it has no successor.
        """
        count = int(steps if steps is not None else self.losses.train_steps)
        schedule = ddim_schedule(self.num_timesteps, count)
        pairs = torch.stack([schedule[:-1], schedule[1:]], dim=-1)
        index = torch.randint(pairs.shape[0], (like.shape[0],), generator=generator)
        chosen = pairs[index.to(pairs.device)]
        return chosen[:, 0].to(like.device), chosen[:, 1].to(like.device)

    # ----------------------------------------------------------------- losses
    def training_losses(self, model, batch, generator: torch.Generator | None = None) -> dict:
        """One training step's losses.  Computes no gradient step — the caller decides."""
        polys = batch.polys()
        mask = batch.sample_mask
        b, n = batch.batch, batch.num_points

        z0_static = self.encode_target(batch)
        t, eps = self.draw_noise(b, n, z0_static, generator)
        tv_target = self.losses.target_mode == "time_varying"
        t_next = None
        progress_next = None
        if tv_target:
            # The label is the clean state of the next sampling step, in that step's frame.
            # The network therefore learns the frame change itself and the sampler never
            # has to call the inverse map.
            t, t_next = self.draw_step_pair(t, generator=generator)
            lam_next, progress_next = self.lambda_and_progress(t_next)
            z0 = inverse(
                batch.trajectory_gt, polys, lam=lam_next.to(z0_static.dtype).reshape(-1)
            )
        else:
            z0 = z0_static
        q0 = self.standardise(z0)
        q_t = self.diffusion.q_sample(q0, t, eps)

        u_t, x_t, lam, progress = self.denoise_input(q_t, t, polys)
        if not torch.isfinite(u_t).all() or not torch.isfinite(x_t).all():
            raise LossNotFinite(self._explain_non_finite(
                batch, mask, lam, t, "network input",
                {"q_t": q_t, "z_t": self.unstandardise(q_t), "x_t": x_t, "u_t": u_t},
            ))
        out = model(
            u_t,
            x_t,
            t,
            progress,
            batch.map_occ,
            batch.map_sdf,
            batch.start_goal,
            batch.map_meta,
            mask,
            t_next=t_next,
            progress_next=progress_next,
        )
        if not torch.isfinite(out).all():
            raise LossNotFinite(self._explain_non_finite(
                batch, mask, lam, t, "network output (inputs were finite)",
                {"q_t": q_t, "x_t": x_t, "u_t": u_t, "out": out},
            ))

        if tv_target:
            # The head predicts the next frame's clean latent state; the noise is whatever
            # that estimate implies about q_t.  The real-space terms decode the prediction
            # in the label's frame, so all three supervise one geometry.
            q0_hat = out
            a_t = self.diffusion.alphas_cumprod.to(device=q_t.device, dtype=q_t.dtype)[t]
            a_t = a_t.view(-1, 1, 1)
            eps_hat = (q_t - a_t.sqrt() * q0_hat) / torch.clamp(1.0 - a_t, min=1e-8).sqrt()
            z0_hat = self.unstandardise(q0_hat)
            x_at_t = forward(z0_hat, polys, lam_next)
        else:
            eps_hat = out
            q0_hat = predict_q0(self.diffusion, q_t, t, eps_hat)
            z0_hat = self.unstandardise(q0_hat)
            x_at_t = forward(z0_hat, polys, lam=1.0)
        loss_eps = epsilon_mse(eps_hat, eps, mask)
        weight = self.snr_weight(t) if self.losses.snr_weighting else None
        loss_gt = trajectory_huber(
            x_at_t, batch.trajectory_gt, mask, weight=weight, delta=self.losses.huber_delta
        )
        loss_smooth = _gt_second_difference_loss(
            x_at_t, batch.trajectory_gt, mask, weight=weight, beta=self.losses.smoothness_beta
        )
        loss_map = map_collision_loss(
            x_at_t,
            batch.map_sdf,
            batch.map_meta,
            self.losses.required_clearance,
            mask,
            weight=weight,
            samples_per_segment=self.losses.map_samples_per_segment,
        )
        weighted = {
            "loss_epsilon_weighted": self.losses.epsilon_weight * loss_eps,
            "loss_gt_weighted": self.losses.gt_weight * loss_gt,
            "loss_map_weighted": self.losses.map_weight * loss_map,
            "loss_smooth_weighted": self.losses.smoothness_weight * loss_smooth,
        }
        total = sum(weighted.values())
        if not torch.isfinite(total):
            raise LossNotFinite(self._explain_non_finite(
                batch, mask, lam, t, "loss",
                {"q_t": q_t, "z0_hat": z0_hat, "x0|t": x_at_t, "eps_hat": eps_hat},
                {"loss_epsilon": loss_eps, "loss_gt": loss_gt,
                 "loss_map": loss_map, "loss_smooth": loss_smooth},
            ))
        return {
            "loss": total,
            "loss_epsilon": loss_eps,
            "loss_gt": loss_gt,
            "loss_map": loss_map,
            "loss_smooth": loss_smooth,
            "loss_epsilon_weighted": weighted["loss_epsilon_weighted"],
            "loss_gt_weighted": weighted["loss_gt_weighted"],
            "loss_map_weighted": weighted["loss_map_weighted"],
            "loss_smooth_weighted": weighted["loss_smooth_weighted"],
            "snr_weight": float(weight.mean()) if weight is not None else 1.0,
            "target_mode": self.losses.target_mode,
            "lambda_t": float(lam.mean()),
            "t_mean": float(t.to(torch.float32).mean()),
            "required_clearance": self.losses.required_clearance,
        }

    @torch.no_grad()
    def _explain_non_finite(self, batch, mask, lam, t, stage: str, tensors: dict,
                            terms: dict | None = None) -> str:
        """Describe the batch that produced a non-finite value so a run never dies mute.

        ``stage`` says where the value was caught (network input, network output, loss),
        which separates a geometry blow-up from corrupted weights: a NaN output with
        finite inputs can only come from the network itself.
        """

        def finite_max(tensor) -> str:
            good = tensor[torch.isfinite(tensor)]
            return f"{float(good.abs().max()):.4g}" if good.numel() else "none"

        measured = ", ".join(
            f"max |{name}|={finite_max(value)}" for name, value in tensors.items()
        )
        terms_text = ", ".join(
            f"{name}={float(value) if torch.is_tensor(value) else value}"
            for name, value in (terms or {}).items()
        )
        if "map_sdf" not in tensors:
            measured += f", max |sdf|={float(batch.map_sdf.abs().max()):.4g}"
        detail = f"; {terms_text}" if terms_text else ""
        return (
            f"non-finite {stage} at t in [{int(t.min())}, {int(t.max())}], "
            f"lambda in [{float(lam.min()):.4g}, {float(lam.max()):.4g}]; "
            f"{measured}{detail}"
        )

    @torch.no_grad()
    def target_diagnostics(self, batch, timesteps: tuple[int, ...] | None = None) -> dict:
        """Per-timestep statistics of ``q_0^{(t)}``; the latent scaler stays shared.

        ``q_0^{(t)} = Norm_L(F_{P,\lambda_t}^{-1}(X_GT))`` changes distribution with
        ``t`` even though one affine latent frame is used everywhere.  Reporting the
        spread per timestep makes a badly shaped schedule visible before training rather
        than as an unexplained loss plateau.
        """
        steps = timesteps or (0, self.num_timesteps // 2, self.num_timesteps - 1)
        polys = batch.polys()
        rows = []
        for index in sorted({int(min(max(s, 0), self.num_timesteps - 1)) for s in steps}):
            t = torch.full(
                (batch.batch,), index, dtype=torch.long, device=batch.trajectory_gt.device
            )
            lam, _ = self.lambda_and_progress(t)
            z0 = inverse(batch.trajectory_gt, polys, lam=lam.to(batch.trajectory_gt.dtype))
            q0 = self.standardise(z0)
            rows.append(
                {
                    "t": index,
                    "lambda_t": float(lam[0]),
                    "q0_mean": float(q0.mean()),
                    "q0_std": float(q0.std()),
                    "q0_abs_max": float(q0.abs().max()),
                }
            )
        return {"steps": rows}

    # ------------------------------------------------------------ bookkeeping
    def describe(self) -> dict:
        return {
            "num_timesteps": self.num_timesteps,
            "lambda_max": self.lambda_max,
            "gamma": float(self.schedule.gamma),
            "latent_scaler": self.latent_scaler.to_dict(),
            "gauge_input_scaler": self.gauge_input_scaler.to_dict(),
            "losses": {
                "target_mode": self.losses.target_mode,
                "epsilon_weight": self.losses.epsilon_weight,
                "gt_weight": self.losses.gt_weight,
                "map_weight": self.losses.map_weight,
                "smoothness_weight": self.losses.smoothness_weight,
                "smoothness_beta": self.losses.smoothness_beta,
                "huber_delta": self.losses.huber_delta,
                "snr_weighting": self.losses.snr_weighting,
                "snr_reference": self.losses.snr_reference,
                "robot_radius": self.losses.robot_radius,
                "safe_clearance": self.losses.safe_clearance,
                "required_clearance": self.losses.required_clearance,
                "map_samples_per_segment": self.losses.map_samples_per_segment,
            },
        }
