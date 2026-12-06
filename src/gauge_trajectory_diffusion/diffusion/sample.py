"""DDIM sampling with one fixed polygon set per call.

Two entry points, matching the two deployment modes:

* :func:`sample_guided` — every point uses the same generic canvas polygon, so the model
  can draw a path with only the map and the start/goal as conditions;
* :func:`sample_with_corridors` — every point uses the polygon built from the searched
  convex corridor, with the *same* trained network.

The polygon set is captured once and never swapped inside the DDIM loop: a sampler that
changes constraints halfway would be optimising an objective that does not exist.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from gauge_polygon_star.diffusion.ddim import ddim_sample

from ..geometry.corridor_constraints import (
    HalfspaceSet,
    broadcast_polygon,
    build_pointwise_polygons,
)
from ..geometry.pointwise_gauge import (
    INVERSE_ERRORS,
    PointwisePolygons,
    forward,
    gauge_values,
    inverse,
)
from ..utils.coordinate_transform import MapGeometry

DEFAULT_STEPS = 50
ENDPOINT_TOLERANCE = 1e-5


class SamplingError(ValueError):
    """Raised when sampling is asked for an inconsistent shape or an illegal endpoint."""


class RewrapError(SamplingError):
    """A clean estimate left the domain of the next frame's inverse map.

    Sampling stops here.  Projecting the estimate back into the domain would change the
    trajectory while still reporting success, so there is no repair path.
    """


def generic_polygon(
    geom: MapGeometry,
    num_points: int,
    batch: int = 1,
    margin: float = 0.05,
) -> PointwisePolygons:
    """A rectangle inset from the map border, shared by every trajectory point."""
    if not 0.0 <= margin < 0.5:
        raise SamplingError(f"margin must be in [0, 0.5), got {margin}")
    xmin, ymin, xmax, ymax = geom.extent
    inset = margin * geom.span
    spec = HalfspaceSet.rectangle(xmin + inset, ymin + inset, xmax - inset, ymax - inset)
    return broadcast_polygon(spec, num_points, batch=batch)


def polygons_from_corridors(
    corridors,
    batch: int = 1,
    min_inradius: float = 1e-3,
) -> PointwisePolygons:
    """``P_1 = C_1``, ``P_i = C_{i-1} ∩ C_i``, ``P_N = C_{N-1}``.

    ``corridors`` is either one corridor list shared by the whole batch, or one list per
    sample.  Per-sample corridors must match the batch size exactly.
    """
    if len(corridors) and not isinstance(corridors[0], HalfspaceSet):
        return _per_sample_polygons(corridors, min_inradius)
    return build_pointwise_polygons(corridors, min_inradius=min_inradius).as_torch(batch=batch)


def _per_sample_polygons(corridor_sets, min_inradius: float) -> PointwisePolygons:
    """One polygon set per sample, padded to the widest face count in the batch."""
    import numpy as np

    arrays = [build_pointwise_polygons(list(sets), min_inradius=min_inradius) for sets in corridor_sets]
    if not arrays:
        raise SamplingError("per-sample corridors need at least one sample")
    jmax = max(arr.normals.shape[1] for arr in arrays)
    padded = []
    for arr in arrays:
        pad = jmax - arr.normals.shape[1]
        if pad == 0:
            padded.append(
                (arr.centers, arr.normals, arr.distances, arr.mask)
            )
            continue
        normals = np.concatenate([arr.normals, np.zeros((arr.normals.shape[0], pad, 2))], axis=1)
        distances = np.concatenate([arr.distances, np.ones((arr.distances.shape[0], pad))], axis=1)
        mask = np.concatenate([arr.mask, np.zeros((arr.mask.shape[0], pad), dtype=bool)], axis=1)
        padded.append((arr.centers, normals, distances, mask))
    return PointwisePolygons(
        centers=torch.as_tensor(np.stack([p[0] for p in padded], axis=0), dtype=torch.float32),
        normals=torch.as_tensor(np.stack([p[1] for p in padded], axis=0), dtype=torch.float32),
        distances=torch.as_tensor(np.stack([p[2] for p in padded], axis=0), dtype=torch.float32),
        mask=torch.as_tensor(np.stack([p[3] for p in padded], axis=0), dtype=torch.bool),
    )


@dataclass
class SampleResult:
    trajectory: torch.Tensor          # (B, N, 2) physical
    q0: torch.Tensor                  # (B, N, 2) standardised latent, before decode
    raw_trajectory: torch.Tensor      # decode before endpoint restoration
    polygons: PointwisePolygons       # the single set used for the whole loop
    steps: int


@torch.no_grad()
def sample(
    model,
    process,
    batch,
    polygons: PointwisePolygons,
    *,
    steps: int = DEFAULT_STEPS,
    eta: float = 0.0,
    generator: torch.Generator | None = None,
    restore_endpoints: bool = True,
) -> SampleResult:
    """Entry point: the process owns the mode, the caller never picks the chain.

    A checkpoint trained with ``target_mode = time_varying`` must be sampled with the
    time-varying chain.  Routing every caller (including the guided and corridor
    helpers) through here keeps a stale import from quietly sampling the static chain.
    """
    mode = str(getattr(getattr(process, "losses", None), "target_mode", "static"))
    if mode == "time_varying":
        if float(eta) != 0.0:
            raise SamplingError("the time-varying chain is deterministic DDIM; eta must be 0")
        return sample_time_varying(
            model,
            process,
            batch,
            polygons,
            steps=steps,
            generator=generator,
            restore_endpoints=restore_endpoints,
        )
    return sample_static(
        model,
        process,
        batch,
        polygons,
        steps=steps,
        eta=eta,
        generator=generator,
        restore_endpoints=restore_endpoints,
    )


@torch.no_grad()
def sample_static(
    model,
    process,
    batch,
    polygons: PointwisePolygons,
    *,
    steps: int = DEFAULT_STEPS,
    eta: float = 0.0,
    generator: torch.Generator | None = None,
    restore_endpoints: bool = True,
) -> SampleResult:
    """Run DDIM from noise to a physical trajectory under one fixed polygon set."""
    if polygons.batch not in (1, batch.batch):
        raise SamplingError(
            f"polygon batch must be 1 or {batch.batch}, got {polygons.batch}"
        )
    if polygons.points != batch.num_points:
        raise SamplingError(
            f"polygons have {polygons.points} points but the batch has {batch.num_points}"
        )
    polys = polygons.expand(batch.batch)
    device, dtype = batch.trajectory_gt.device, batch.trajectory_gt.dtype
    if polys.centers.device != device or polys.centers.dtype != dtype:
        polys = polys.to(device=device, dtype=dtype)
    mask = batch.sample_mask

    def denoise_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        u_t, x_t, _lam, progress = process.denoise_input(x, t, polys)
        return model(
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

    if generator is not None and generator.device.type != torch.device(device).type:
        # torch.randn rejects a CPU generator on a CUDA tensor, so derive a device-local
        # generator with a seed drawn from the caller's one.
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=generator))
        generator = torch.Generator(device=torch.device(device).type).manual_seed(seed)

    q0 = ddim_sample(
        denoise_fn,
        (batch.batch, batch.num_points, 2),
        process.diffusion,
        steps=int(steps),
        eta=float(eta),
        generator=generator,
        dtype=batch.trajectory_gt.dtype,
        device=batch.trajectory_gt.device,
    )
    raw = process.decode(q0, polys)
    trajectory = raw
    if restore_endpoints:
        trajectory = restore_start_goal(raw, batch.start_goal, polys)
    return SampleResult(
        trajectory=trajectory, q0=q0, raw_trajectory=raw, polygons=polys, steps=int(steps)
    )


def _failing_samples(x: torch.Tensor, polys: PointwisePolygons, lam) -> list[int]:
    """Indices whose points escaped ``Dom(F_{P,lam}^{-1})``; diagnostics only, no repair."""
    values = torch.as_tensor(lam, dtype=x.dtype).reshape(-1)
    failed: list[int] = []
    for index in range(x.shape[0]):
        value = values[index] if values.numel() > 1 else values[0]
        try:
            inverse(
                x[index:index + 1],
                polys.subset(index),
                lam=torch.full((1,), float(value), device=x.device, dtype=x.dtype),
            )
        except INVERSE_ERRORS:
            failed.append(index)
    return failed


def _rewrap_error(exc, x, polys, lam, lam_next, t, t_next, stage="re-encode"):
    """Build the ``RewrapError`` that reports why the next frame rejected the estimate."""
    lam_t = torch.as_tensor(lam, dtype=x.dtype).reshape(-1)
    lam_n = torch.as_tensor(lam_next, dtype=x.dtype).reshape(-1)
    failed = _failing_samples(x, polys, lam_next)
    with torch.no_grad():
        gauge = gauge_values(x, polys)
        finite_gauge = gauge[torch.isfinite(gauge)]
        g_max = float(finite_gauge.max()) if finite_gauge.numel() else float("nan")
        denom = 1.0 - gauge / lam_n.reshape(-1, 1)
        finite_denom = denom[torch.isfinite(denom)]
        denom_min = float(finite_denom.min()) if finite_denom.numel() else float("nan")
    return RewrapError(
        f"{stage} failed at t={t}->{t_next}: lambda {float(lam_t[0]):.6g}->{float(lam_n[0]):.6g}, "
        f"max gauge value {g_max:.6g}, minimum inverse denominator {denom_min:.3e}, "
        f"failing samples {failed}: {exc}"
    )


def _terminal_decode(x0_hat, polys, t, t_next, lam) -> torch.Tensor:
    """``lambda_0 = 1`` is a change of frame, never a change of trajectory."""
    try:
        z_final = inverse(x0_hat, polys, lam=1.0)
    except INVERSE_ERRORS as exc:
        raise _rewrap_error(
            exc, x0_hat, polys, lam, torch.ones_like(torch.as_tensor(lam, dtype=x0_hat.dtype)),
            int(t[0]), int(t_next), stage="terminal lambda=1 re-encode",
        ) from exc
    final = forward(z_final, polys, lam=1.0)
    drift = float((final - x0_hat).abs().max())
    if drift > ENDPOINT_TOLERANCE:
        raise RewrapError(
            f"the lambda=1 round trip moved the trajectory at t={int(t[0])}: "
            f"max |X_0 - X_0|t| = {drift:.3e} m > {ENDPOINT_TOLERANCE:g} m"
        )
    return final


def sample_time_varying(
    model,
    process,
    batch,
    polygons: PointwisePolygons,
    *,
    steps: int = DEFAULT_STEPS,
    generator: torch.Generator | None = None,
    restore_endpoints: bool = True,
) -> SampleResult:
    """DDIM whose decode *and* clean target live in the frame of the current step.

    At every step the estimate is decoded with ``F_{P, lambda_t}`` (time-varying output),
    then re-encoded with ``F_{P, lambda_t'}^-1`` for the next step.  At ``t = 0`` the
    frame is the static one, so the final trajectory is the same object the caller gets
    from :func:`sample`.
    """
    if polygons.batch not in (1, batch.batch):
        raise SamplingError(f"polygon batch must be 1 or {batch.batch}, got {polygons.batch}")
    if polygons.points != batch.num_points:
        raise SamplingError(
            f"polygons have {polygons.points} points but the batch has {batch.num_points}"
        )
    polys = polygons.expand(batch.batch)
    device, dtype = batch.trajectory_gt.device, batch.trajectory_gt.dtype
    if polys.centers.device != device or polys.centers.dtype != dtype:
        polys = polys.to(device=device, dtype=dtype)
    mask = batch.sample_mask.to(device)
    occupancy = batch.map_occ.to(device)
    sdf = batch.map_sdf.to(device)
    start_goal = batch.start_goal.to(device)
    diffusion = process.diffusion
    b, n = batch.batch, batch.num_points

    if generator is not None and generator.device.type != torch.device(device).type:
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=generator))
        generator = torch.Generator(device=torch.device(device).type).manual_seed(seed)

    q = torch.randn(b, n, 2, generator=generator, device=device, dtype=dtype)
    seq = torch.linspace(0, diffusion.num_timesteps - 1, int(steps) + 1).round().long().flip(0)
    abar = diffusion.alphas_cumprod.to(device=device, dtype=dtype)
    final = None
    last_q0 = None

    for i in range(len(seq) - 1):
        t = seq[i].expand(b).to(device)
        t_next = seq[i + 1].to(device)
        u_t, x_t, lam, progress = process.denoise_input(q, t, polys)
        eps_hat = model(
            u_t, x_t, t, progress, occupancy, sdf, start_goal, batch.map_meta, mask,
        )
        a_t = abar[int(t[0])].view(1, 1, 1)
        q0_hat = (q - (1.0 - a_t).sqrt() * eps_hat) / a_t.sqrt()
        z0_hat = process.unstandardise(q0_hat)
        x0_hat = forward(z0_hat, polys, lam)
        last_q0 = q0_hat
        if int(t_next) <= 0:
            # ``lambda_0 = 1``: re-encode and decode again, then refuse to accept the step
            # if the round trip moved the curve.
            final = _terminal_decode(x0_hat, polys, t, t_next, lam)
            break
        lam_next, _ = process.lambda_and_progress(t_next.expand(b))
        lam_next = lam_next.to(dtype).reshape(-1)
        # A failed re-encode has no fallback: projecting the estimate back into the domain
        # would change the trajectory while the caller still reads it as the model output.
        try:
            z_next = inverse(x0_hat, polys, lam=lam_next)
        except INVERSE_ERRORS as exc:
            raise _rewrap_error(
                exc, x0_hat, polys, lam, lam_next, int(t[0]), int(t_next)
            ) from exc
        q0_next = process.standardise(z_next)
        a_next = abar[int(t_next)].view(1, 1, 1)
        q = a_next.sqrt() * q0_next + (1.0 - a_next).sqrt() * eps_hat

    if final is None:
        raise SamplingError("sampling produced no step")
    trajectory = final
    if restore_endpoints:
        trajectory = restore_start_goal(final, batch.start_goal, polys)
    return SampleResult(
        trajectory=trajectory, q0=last_q0, raw_trajectory=final, polygons=polys, steps=int(steps)
    )


def sample_guided(
    model, process, batch, *, steps: int = DEFAULT_STEPS, margin: float = 0.05, **kwargs
) -> SampleResult:
    """Mode A: one generic canvas polygon for every point."""
    polygons = generic_polygon(batch.map_meta, batch.num_points, batch.batch, margin)
    return sample(model, process, batch, polygons, steps=steps, **kwargs)


def sample_with_corridors(
    model, process, batch, corridors, *, steps: int = DEFAULT_STEPS, **kwargs
) -> SampleResult:
    """Mode B: the real per-point corridor polygons, sampled independently."""
    polygons = polygons_from_corridors(corridors, batch=batch.batch)
    return sample(model, process, batch, polygons, steps=steps, **kwargs)


def restore_start_goal(
    trajectory: torch.Tensor,
    start_goal: torch.Tensor,
    polygons: PointwisePolygons,
    tolerance: float = ENDPOINT_TOLERANCE,
) -> torch.Tensor:
    """Write the exact endpoints, then verify — never clip.

    Restoring the endpoint is not a geometric repair: a point is copied from the task
    condition and then checked against its own polygon.  If the result is outside, the
    sample is rejected; silently clamping it would hide exactly the failure the corridor
    construction is supposed to prevent.
    """
    out = trajectory.clone()
    out[:, 0] = start_goal[:, 0]
    out[:, -1] = start_goal[:, 1]
    g = gauge_values(out, polygons)
    first = g[:, 0]
    last = g[:, -1]
    bad = (first > 1.0 + tolerance) | (last > 1.0 + tolerance)
    if bool(bad.any()):
        index = int(bad.nonzero()[0])
        raise SamplingError(
            f"sample {index}: restored start/goal is outside its polygon "
            f"(g_start = {float(first[index]):.6f}, g_goal = {float(last[index]):.6f}); "
            "the corridor does not contain the task endpoint"
        )
    return out
