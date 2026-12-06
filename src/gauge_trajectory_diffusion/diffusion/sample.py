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
# Radial projection used only to re-enter the *next* inverse-map domain.  It is a
# numerical repair of the re-encode, not a change to the current prediction.
REWRAP_SAFETY = 1e-3
REWRAP_MIN_SCALE = 1e-3


class SamplingError(ValueError):
    """Raised when sampling is asked for an inconsistent shape or an illegal endpoint."""


class RewrapError(SamplingError):
    """Raised when a clean estimate cannot be re-encoded into the next Gauge frame."""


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
    rewrap_failures: torch.Tensor | None = None   # (B,) per-sample repairs, time-varying only
    rewrap_recoveries: torch.Tensor | None = None  # (B,) repairs that needed projection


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
    rewrap_failures = torch.zeros(b, dtype=torch.long, device=device)
    rewrap_recoveries = torch.zeros(b, dtype=torch.long, device=device)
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
        final = x0_hat
        last_q0 = q0_hat
        if int(t_next) <= 0:
            # The last frame is the static one: re-decode q_0 rather than keeping the
            # estimate decoded at lambda_t, which may still sit outside the polygons.
            final = forward(z0_hat, polys, lam=1.0)
            break
        lam_next, _ = process.lambda_and_progress(t_next.expand(b))
        lam_next = lam_next.to(dtype).reshape(-1)
        # A failed re-encode used to fall back to ``z0_hat``.  That changes the physical
        # prediction: F_{P,lam_next}(z0_hat) != F_{P,lam}(z0_hat).  Repair the offending
        # samples with an explicit radial projection toward their polygon centre and
        # reject the sample if that still cannot enter the next inverse domain.
        try:
            z_next = inverse(x0_hat, polys, lam=lam_next)
        except INVERSE_ERRORS:
            z_next = torch.empty_like(x0_hat)
            for sample in range(b):
                sample_polys = polys.subset(sample)
                sample_lam = lam_next[sample] if lam_next.ndim == 1 else lam_next[sample].min()
                lam_i = torch.full((1,), float(sample_lam), device=device, dtype=dtype)
                try:
                    # The whole-batch call failed, but another sample may be the cause.
                    z_next[sample] = inverse(
                        x0_hat[sample:sample + 1], sample_polys, lam=lam_i
                    )[0]
                    continue
                except INVERSE_ERRORS:
                    pass
                rewrap_failures[sample] += 1
                target = float(sample_lam) * (1.0 - REWRAP_SAFETY)
                centre = polys.centers[sample]
                with torch.no_grad():
                    g = gauge_values(x0_hat[sample:sample + 1], sample_polys)[0]
                    finite = torch.isfinite(g)
                    worst = float(g[finite].max()) if bool(finite.any()) else float("-inf")
                scale = 1.0 if worst <= target else max(target / worst, REWRAP_MIN_SCALE)
                candidate = centre + scale * (x0_hat[sample] - centre)
                try:
                    z_next[sample] = inverse(candidate[None], sample_polys, lam=lam_i)[0]
                except INVERSE_ERRORS as inner:
                    raise RewrapError(
                        f"sample {sample}, step t={int(t[0])}->{int(t_next)}: re-encode failed "
                        f"even after projection (g={worst:.4f}, lambda_next="
                        f"{float(sample_lam):.4f}): {inner}"
                    ) from inner
                if scale < 1.0:
                    rewrap_recoveries[sample] += 1
        q0_next = process.standardise(z_next)
        a_next = abar[int(t_next)].view(1, 1, 1)
        q = a_next.sqrt() * q0_next + (1.0 - a_next).sqrt() * eps_hat

    if final is None:
        raise SamplingError("sampling produced no step")
    if int(rewrap_failures.sum()):
        print(
            f"[sample_time_varying] {int(rewrap_failures.sum())} re-wrap domain "
            f"failures; {int(rewrap_recoveries.sum())} recovered by projection; "
            f"sample counts {rewrap_failures.tolist()}"
        )
    trajectory = final
    if restore_endpoints:
        trajectory = restore_start_goal(final, batch.start_goal, polys)
    return SampleResult(
        trajectory=trajectory,
        q0=last_q0,
        raw_trajectory=final,
        polygons=polys,
        steps=int(steps),
        rewrap_failures=rewrap_failures,
        rewrap_recoveries=rewrap_recoveries,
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
