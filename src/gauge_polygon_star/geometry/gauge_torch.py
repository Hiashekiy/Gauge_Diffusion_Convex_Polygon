"""Differentiable, batched PyTorch Gauge maps for the time-varying method.

    g_i,k  = max_{j valid(i)}  n_i,j^T (z_i,k - c_i) / d_i,j
    x_i,k  = c_i + (z_i,k - c_i) / (1 + g_i,k / lambda_i)

Conditions come straight from the encoded condition tensors, so the map is driven
by exactly the same numbers the encoder sees:

    edge_feats   (B, M, 3)  first two channels unit outward normals, third d / canvas
    edge_mask    (B, M)     True for real edges, False for right padding
    globals      (B, G)     first two channels centre / canvas (G = 8 here)

The whole batch is processed in one vectorised pass: every sample keeps its own
polygon and its own ``lambda_i``.  Padding never enters the max and never divides
(its ``d`` slot is replaced by 1 before the division and then masked out of the max).

No NumPy and no SciPy are used.  The only host synchronisation on the hot path is the
boolean check that validates the expansion factor, which rejects a non-finite or
sub-normal lambda instead of letting NaN reach the batch.  Callers that need to reject
a broken batch (non-positive ``d`` on a valid edge, a sample with no edges) call
:func:`validate_geometry` explicitly, since that check synchronises on every call.
"""

from __future__ import annotations

import torch

from .polygon import CANVAS_SIZE


class GeometryError(ValueError):
    """Raised when the polygon conditions cannot define a Gauge map."""


class InverseMapDomainError(GeometryError):
    """Raised when a point lies outside the expanded inverse-map domain.

    Separate from the generic condition errors so a caller that recovers from an
    out-of-domain point (projection back into the polygon) does not also swallow a
    malformed-geometry bug.
    """


def _validate_shapes(
    z: torch.Tensor,
    edge_feats: torch.Tensor,
    edge_mask: torch.Tensor,
    globals_: torch.Tensor,
) -> None:
    if z.dim() != 3 or z.shape[-1] != 2:
        raise GeometryError(f"z must be (B, K, 2), got {tuple(z.shape)}")
    b = z.shape[0]
    if edge_feats.dim() != 3 or edge_feats.shape[-1] != 3:
        raise GeometryError(f"edge_feats must be (B, M, 3), got {tuple(edge_feats.shape)}")
    if edge_feats.shape[0] != b:
        raise GeometryError(
            f"batch mismatch: z has {b} samples, edge_feats has {edge_feats.shape[0]}"
        )
    if edge_mask.shape != edge_feats.shape[:2]:
        raise GeometryError(
            f"edge_mask must be {tuple(edge_feats.shape[:2])}, got {tuple(edge_mask.shape)}"
        )
    if globals_.dim() != 2 or globals_.shape[0] != b or globals_.shape[1] < 2:
        raise GeometryError(f"globals must be (B, G>=2) with B={b}, got {tuple(globals_.shape)}")
    if not z.is_floating_point():
        raise GeometryError(f"z must be a floating point tensor, got {z.dtype}")


def _geometry(
    z: torch.Tensor,
    edge_feats: torch.Tensor,
    edge_mask: torch.Tensor,
    globals_: torch.Tensor,
    canvas_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (normals (B,M,2), d (B,M), centre (B,2), mask (B,M) bool) on z's device."""
    _validate_shapes(z, edge_feats, edge_mask, globals_)
    dtype, device = z.dtype, z.device
    feats = edge_feats.to(device=device, dtype=dtype)
    glob = globals_.to(device=device, dtype=dtype)
    normals = feats[..., :2]
    d = feats[..., 2] * float(canvas_size)
    centre = glob[:, :2] * float(canvas_size)
    mask = edge_mask.to(device=device, dtype=torch.bool)
    return normals, d, centre, mask


def _gauge_from(
    rel: torch.Tensor,
    normals: torch.Tensor,
    d: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """max over valid edges of n_j^T rel / d_j, shape (B, K)."""
    num = torch.einsum("bkd,bmd->bkm", rel, normals)
    denom = torch.where(mask, d, torch.ones_like(d))
    vals = num / denom[:, None, :]
    floor = torch.finfo(vals.dtype).min
    vals = torch.where(mask[:, None, :], vals, torch.full_like(vals, floor))
    return vals.max(dim=-1).values


def gauge_values(
    z: torch.Tensor,
    edge_feats: torch.Tensor,
    edge_mask: torch.Tensor,
    globals_: torch.Tensor,
    canvas_size: float = CANVAS_SIZE,
) -> torch.Tensor:
    """``g_P(z - c)`` per vertex, shape (B, K).  Differentiable in ``z``."""
    normals, d, centre, mask = _geometry(z, edge_feats, edge_mask, globals_, canvas_size)
    return _gauge_from(z - centre[:, None, :], normals, d, mask)


def _prepare_lambda(lam, z: torch.Tensor) -> torch.Tensor:
    """One expansion factor per sample, validated: finite, >= 1, scalar or shape (B,).

    The two checks are boolean reductions, so they cost one host synchronisation per call;
    a non-finite or sub-normal factor would otherwise turn the whole batch into NaN.
    """
    lam_t = torch.as_tensor(lam, dtype=z.dtype, device=z.device)
    if lam_t.dim() == 0:
        lam_t = lam_t.reshape(1)
    elif lam_t.dim() != 1:
        raise GeometryError(
            f"lambda must be a scalar or have shape (B,), got {tuple(lam_t.shape)}"
        )
    if lam_t.numel() == 1:
        lam_t = lam_t.expand(z.shape[0])
    elif lam_t.numel() != z.shape[0]:
        raise GeometryError(
            f"lambda must have one value per sample ({z.shape[0]}), got {lam_t.numel()}"
        )
    non_finite = ~torch.isfinite(lam_t)
    if bool(non_finite.any()):
        raise GeometryError(
            f"lambda must be finite, got {int(non_finite.sum())} non-finite value(s)"
        )
    below = lam_t < 1.0
    if bool(below.any()):
        raise GeometryError(
            f"lambda must be >= 1, got {int(below.sum())} value(s) below 1 "
            f"(min {float(lam_t.min()):.6g})"
        )
    return lam_t


def expanded_forward(
    z: torch.Tensor,
    edge_feats: torch.Tensor,
    edge_mask: torch.Tensor,
    globals_: torch.Tensor,
    lam: torch.Tensor,
    canvas_size: float = CANVAS_SIZE,
    *,
    return_gauge: bool = False,
):
    """``F_{P,lambda}(z) = c + (z - c) / (1 + g_P(z - c) / lambda)``, shape (B, K, 2).

    ``lam`` is one expansion factor per sample (shape ``(B,)``, a scalar is broadcast).
    Output keeps the dtype and device of ``z``.
    """
    normals, d, centre, mask = _geometry(z, edge_feats, edge_mask, globals_, canvas_size)
    lam_t = _prepare_lambda(lam, z)
    rel = z - centre[:, None, :]
    g = _gauge_from(rel, normals, d, mask)
    scale = 1.0 + g / lam_t[:, None]
    x = centre[:, None, :] + rel / scale[..., None]
    return (x, g) if return_gauge else x


def expanded_inverse(
    x: torch.Tensor,
    edge_feats: torch.Tensor,
    edge_mask: torch.Tensor,
    globals_: torch.Tensor,
    lam: torch.Tensor,
    canvas_size: float = CANVAS_SIZE,
    min_denom: float = 1e-6,
) -> torch.Tensor:
    """``F_{P,lambda}^{-1}(x)``, shape (B, K, 2); raises if any point is outside ``P_lambda``."""
    normals, d, centre, mask = _geometry(x, edge_feats, edge_mask, globals_, canvas_size)
    lam_t = _prepare_lambda(lam, x)
    u = x - centre[:, None, :]
    g = _gauge_from(u, normals, d, mask)
    denom = 1.0 - g / lam_t[:, None]
    bad = ~torch.isfinite(denom) | (denom < min_denom)
    if bool(bad.any()):
        finite = denom[torch.isfinite(denom)]
        worst = float(finite.min()) if finite.numel() else float("nan")
        raise InverseMapDomainError(
            f"{int(bad.sum())} point(s) outside the expanded inverse-map domain "
            f"(min 1 - g/lambda = {worst:.3e} < {min_denom}, or non-finite)"
        )
    return centre[:, None, :] + u / denom[..., None]


def validate_geometry(
    edge_feats: torch.Tensor,
    edge_mask: torch.Tensor,
    canvas_size: float = CANVAS_SIZE,
) -> None:
    """Reject conditions that cannot define a Gauge map (host synchronisation)."""
    if edge_feats.dim() != 3 or edge_feats.shape[-1] != 3:
        raise GeometryError(f"edge_feats must be (B, M, 3), got {tuple(edge_feats.shape)}")
    if edge_mask.shape != edge_feats.shape[:2]:
        raise GeometryError(
            f"edge_mask must be {tuple(edge_feats.shape[:2])}, got {tuple(edge_mask.shape)}"
        )
    mask = edge_mask.to(device=edge_feats.device, dtype=torch.bool)
    if bool((~mask.any(dim=1)).any()):
        raise GeometryError("every sample needs at least one valid edge")
    d = edge_feats[..., 2].double() * float(canvas_size)
    bad = mask & ~(d > 0.0)
    if bool(bad.any()):
        first = bad.nonzero()[0]
        i, j = int(first[0]), int(first[1])
        raise GeometryError(
            f"{int(bad.sum())} valid edge(s) have d <= 0; first at sample {i} edge {j} "
            f"(d = {float(d[i, j]):.3e})"
        )
    normals = edge_feats[..., :2].double()
    zero = mask & (normals.pow(2).sum(dim=-1) <= 0.0)
    if bool(zero.any()):
        first = zero.nonzero()[0]
        i, j = int(first[0]), int(first[1])
        raise GeometryError(f"valid edge {j} of sample {i} has a zero normal")
