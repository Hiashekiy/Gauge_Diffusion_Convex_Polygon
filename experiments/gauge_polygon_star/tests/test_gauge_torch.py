"""Differentiable batched torch Gauge (plan section 6)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.diffusion.methods import DecodeContext
from experiments.gauge_polygon_star.geometry import gauge_torch
from experiments.gauge_polygon_star.geometry.gauge import Gauge
from experiments.gauge_polygon_star.tests.synthetic import make_split


@pytest.fixture(scope="module")
def split():
    return make_split(4, seed=7)


@pytest.fixture(scope="module")
def gauge_env(split):
    ctx = DecodeContext.from_split(split)
    z = split.latent().double()
    # move the latent points away from the polygon so g > 1 for some vertices
    z = z + 0.35 * (z - torch.from_numpy(np.stack([hs.center for hs in ctx.halfspaces])).double()[:, None, :])
    lams = torch.tensor([1.0, 1.7, 6.0, 25.0], dtype=torch.float64)
    return ctx, z, lams


def test_gauge_values_match_numpy(split, gauge_env):
    ctx, z, _ = gauge_env
    values = gauge_torch.gauge_values(z, split.edge_feats, split.edge_mask, split.globals)
    assert values.shape == (split.n, z.shape[1])
    for i in range(split.n):
        expected = Gauge(ctx.halfspaces[i]).gauge_points(z[i].numpy())
        np.testing.assert_allclose(values[i].numpy(), expected, rtol=1e-5, atol=1e-5)


def test_expanded_forward_matches_numpy(split, gauge_env):
    ctx, z, lams = gauge_env
    mixed = gauge_torch.expanded_forward(
        z, split.edge_feats, split.edge_mask, split.globals, lams
    )
    for i in range(split.n):
        gauge = Gauge(ctx.halfspaces[i])
        expected = gauge.forward_expanded(z[i].numpy(), float(lams[i]))
        np.testing.assert_allclose(mixed[i].numpy(), expected, rtol=1e-5, atol=1e-5)


def test_lambda_one_equals_static_forward(split, gauge_env):
    ctx, z, _ = gauge_env
    out = gauge_torch.expanded_forward(
        z, split.edge_feats, split.edge_mask, split.globals, torch.ones(split.n, dtype=torch.float64)
    )
    for i in range(split.n):
        expected = Gauge(ctx.halfspaces[i]).forward(z[i].numpy())
        np.testing.assert_allclose(out[i].numpy(), expected, rtol=0.0, atol=1e-4)


def test_padding_never_enters_the_max(split, gauge_env):
    _, z, lams = gauge_env
    feats = split.edge_feats.clone()
    mask = split.edge_mask
    padded = ~mask
    feats[..., :2][padded] = 3.0
    feats[..., 2][padded] = -1.0e3
    base = gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, lams)
    perturbed = gauge_torch.expanded_forward(z, feats, mask, split.globals, lams)
    assert torch.equal(base, perturbed)
    assert bool(torch.isfinite(perturbed).all())


def test_return_gauge_matches_expansion():
    split = make_split(2, seed=11)
    z = split.latent().double()
    lam = torch.full((split.n,), 3.0, dtype=torch.float64)
    out, g = gauge_torch.expanded_forward(
        z, split.edge_feats, split.edge_mask, split.globals, lam, return_gauge=True
    )
    direct = gauge_torch.gauge_values(z, split.edge_feats, split.edge_mask, split.globals)
    assert torch.allclose(g, direct)
    assert torch.all(torch.isfinite(out))


def test_gradient_flows_to_latent():
    split = make_split(2, seed=11)
    z = split.latent().double().requires_grad_(True)
    lam = torch.tensor([2.0, 9.0], dtype=torch.float64)
    out = gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, lam)
    out.pow(2).sum().backward()
    assert z.grad is not None
    assert bool(torch.isfinite(z.grad).all())
    assert float(z.grad.abs().sum()) > 0.0


def test_dtype_and_device_are_preserved():
    split = make_split(2, seed=11)
    z = split.latent().float()
    lam = torch.tensor([2.0, 9.0], dtype=torch.float32)
    out = gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, lam)
    assert out.dtype == torch.float32
    assert out.device == z.device


def test_scalar_lambda_is_broadcast():
    split = make_split(2, seed=11)
    z = split.latent().double()
    out = gauge_torch.expanded_forward(
        z, split.edge_feats, split.edge_mask, split.globals, torch.tensor(4.0, dtype=torch.float64)
    )
    rows = gauge_torch.expanded_forward(
        z, split.edge_feats, split.edge_mask, split.globals,
        torch.full((split.n,), 4.0, dtype=torch.float64),
    )
    assert torch.allclose(out, rows)


def test_expanded_inverse_roundtrip(split, gauge_env):
    _, z, lams = gauge_env
    out = gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, lams)
    back = gauge_torch.expanded_inverse(out, split.edge_feats, split.edge_mask, split.globals, lams)
    assert torch.allclose(back, z, atol=1e-5)


def test_expanded_inverse_rejects_outside_points(split):
    z = split.latent().double() + 500.0
    lam = torch.full((split.n,), 2.0, dtype=torch.float64)
    with pytest.raises(gauge_torch.GeometryError):
        gauge_torch.expanded_inverse(z, split.edge_feats, split.edge_mask, split.globals, lam)


def test_validate_geometry_rejects_bad_conditions(split):
    feats = split.edge_feats.clone()
    mask = split.edge_mask.clone()
    gauge_torch.validate_geometry(feats, mask)

    bad_d = feats.clone()
    bad_d[0, 0, 2] = -0.5
    with pytest.raises(gauge_torch.GeometryError, match="d <= 0"):
        gauge_torch.validate_geometry(bad_d, mask)

    bad_normal = feats.clone()
    bad_normal[0, 0, :2] = 0.0
    with pytest.raises(gauge_torch.GeometryError, match="zero normal"):
        gauge_torch.validate_geometry(bad_normal, mask)

    empty = mask.clone()
    empty[0] = False
    with pytest.raises(gauge_torch.GeometryError, match="at least one valid edge"):
        gauge_torch.validate_geometry(feats, empty)


def test_shape_validation(split):
    z = split.latent().double()
    lam = torch.ones(split.n, dtype=torch.float64)
    with pytest.raises(gauge_torch.GeometryError):
        gauge_torch.expanded_forward(z[..., :1], split.edge_feats, split.edge_mask, split.globals, lam)
    with pytest.raises(gauge_torch.GeometryError):
        gauge_torch.expanded_forward(z, split.edge_feats[:, :10, :2], split.edge_mask, split.globals, lam)
    with pytest.raises(gauge_torch.GeometryError):
        gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals,
                                     torch.ones(split.n + 1, dtype=torch.float64))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_lambda_is_rejected(split, bad):
    z = split.latent().double()
    lam = torch.full((split.n,), bad, dtype=torch.float64)
    with pytest.raises(gauge_torch.GeometryError, match="must be finite"):
        gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, lam)
    with pytest.raises(gauge_torch.GeometryError, match="must be finite"):
        gauge_torch.expanded_inverse(z, split.edge_feats, split.edge_mask, split.globals, lam)


@pytest.mark.parametrize("bad", [0.0, 0.5, 0.999])
def test_lambda_below_one_is_rejected(split, bad):
    z = split.latent().double()
    lam = torch.tensor([1.0, bad, 1.0, 1.0], dtype=torch.float64)
    with pytest.raises(gauge_torch.GeometryError, match="must be >= 1"):
        gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, lam)
    with pytest.raises(gauge_torch.GeometryError, match="must be >= 1"):
        gauge_torch.expanded_inverse(z, split.edge_feats, split.edge_mask, split.globals, lam)


def test_lambda_with_wrong_rank_or_length_is_rejected(split, gauge_env):
    _, z, _ = gauge_env
    per_vertex = torch.ones((split.n, 2), dtype=torch.float64)
    with pytest.raises(gauge_torch.GeometryError, match="scalar or have shape"):
        gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, per_vertex)
    short = torch.ones(split.n - 2, dtype=torch.float64)
    with pytest.raises(gauge_torch.GeometryError, match="one value per sample"):
        gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, short)


def test_inverse_rejects_non_finite_denominator(split):
    z = split.latent().double()
    lam = torch.full((split.n,), 2.0, dtype=torch.float64)
    for value in (float("inf"), float("nan")):
        broken = z.clone()
        broken[0, 0, 0] = value
        with pytest.raises(gauge_torch.GeometryError, match="outside the expanded inverse-map domain"):
            gauge_torch.expanded_inverse(broken, split.edge_feats, split.edge_mask, split.globals, lam)


def test_inverse_rejects_a_denominator_below_min_denom(split):
    z = split.latent().double()
    lam = torch.full((split.n,), 2.0, dtype=torch.float64)
    with pytest.raises(gauge_torch.GeometryError, match="outside the expanded inverse-map domain"):
        gauge_torch.expanded_inverse(z, split.edge_feats, split.edge_mask, split.globals, lam, 2.0)


def test_lambda_validation_keeps_the_gradient_path(split):
    z = split.latent().double().requires_grad_(True)
    lam = torch.tensor([1.0, 2.0, 5.0, 30.0], dtype=torch.float64)
    out = gauge_torch.expanded_inverse(
        gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, lam),
        split.edge_feats, split.edge_mask, split.globals, lam,
    )
    out.sum().backward()
    assert z.grad is not None
    assert bool(torch.isfinite(z.grad).all())


def test_numpy_lambda_keeps_dtype_and_device(split):
    z = split.latent().float()
    lam = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    out = gauge_torch.expanded_forward(z, split.edge_feats, split.edge_mask, split.globals, lam)
    assert out.dtype == torch.float32
    assert out.device == z.device
    assert bool(torch.isfinite(out).all())

