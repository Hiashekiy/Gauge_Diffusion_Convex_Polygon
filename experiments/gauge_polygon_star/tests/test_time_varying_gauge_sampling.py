"""Sampling path of the time-varying method (plan sections 10-11)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.gauge_polygon_star.data.dataset import CANVAS_SIZE
from experiments.gauge_polygon_star.diffusion.ddim import ddim_sample
from experiments.gauge_polygon_star.diffusion.methods import (
    DecodeContext,
    check_decode_method,
    decode,
)
from experiments.gauge_polygon_star.diffusion.sample import (
    Bundle,
    predict_polygon,
    predict_split,
    sample_conditions,
)
from experiments.gauge_polygon_star.tests.synthetic import (
    make_diffusion,
    make_polygons,
    make_schedule,
    make_scalers,
    make_split,
    tiny_config,
    tiny_models,
)

NUM_TIMESTEPS = 20


def _bundle(method: str, time_varying: bool) -> tuple[Bundle, object]:
    split = make_split(4, seed=7)
    latent_scaler, input_scaler = make_scalers(split)
    schedule = make_schedule(lambda_max=40.0, num_timesteps=NUM_TIMESTEPS)
    encoder, model = tiny_models(use_gauge_time_condition=time_varying)
    bundle = Bundle(
        model=model,
        encoder=encoder,
        diffusion=make_diffusion(NUM_TIMESTEPS),
        scaler=latent_scaler,
        method=method,
        config=tiny_config(use_gauge_time_condition=time_varying, num_timesteps=NUM_TIMESTEPS),
        seed=0,
        epoch=0,
        val_loss=0.0,
        device=torch.device("cpu"),
        path="synthetic",
        gauge_schedule=schedule if time_varying else None,
        gauge_input_scaler=input_scaler if time_varying else None,
        canvas_size=float(CANVAS_SIZE),
    )
    return bundle, split


def test_static_bundle_denoise_fn_takes_one_argument():
    bundle, split = _bundle("gauge", time_varying=False)
    assert bundle.is_time_varying is False
    fn = bundle.denoise_fn(bundle.encoder(split.edge_feats, split.edge_mask, split.globals))
    cond = bundle.encoder(split.edge_feats, split.edge_mask, split.globals)
    x = torch.zeros(split.n, 20)
    t = torch.arange(split.n)
    out = fn(x, t)
    assert torch.equal(out, bundle.model(x, t, cond))


def test_static_bundle_has_no_prepare_fn():
    bundle, _ = _bundle("gauge", time_varying=False)
    with pytest.raises(ValueError, match="no time-varying gauge preprocessing"):
        bundle.prepare_fn()


def test_time_varying_denoise_fn_requires_conditions():
    bundle, split = _bundle("gauge_time_varying", time_varying=True)
    assert bundle.is_time_varying is True
    cond = bundle.encoder(split.edge_feats, split.edge_mask, split.globals)
    with pytest.raises(ValueError, match="needs edge_feats"):
        bundle.denoise_fn(cond)


def test_time_varying_denoise_fn_consumes_latent_state():
    bundle, split = _bundle("gauge_time_varying", time_varying=True)
    cond = bundle.encoder(split.edge_feats, split.edge_mask, split.globals)
    fn = bundle.denoise_fn(cond, split.edge_feats, split.edge_mask, split.globals)
    x = torch.zeros(split.n, 20)
    out = fn(x, torch.arange(split.n))
    assert out.shape == (split.n, 20)


def test_short_ddim_run_stays_finite():
    bundle, split = _bundle("gauge_time_varying", time_varying=True)
    cond = bundle.encoder(split.edge_feats, split.edge_mask, split.globals)
    fn = bundle.denoise_fn(cond, split.edge_feats, split.edge_mask, split.globals)
    gen = torch.Generator(device="cpu").manual_seed(0)
    z = ddim_sample(
        fn, (split.n, 20), bundle.diffusion, steps=3, eta=0.0,
        generator=gen, device=torch.device("cpu"),
    )
    assert z.shape == (split.n, 20)
    assert bool(torch.isfinite(z).all())


def test_sampling_is_reproducible_for_a_fixed_seed():
    bundle, split = _bundle("gauge_time_varying", time_varying=True)
    a = sample_conditions(
        bundle, split.edge_feats, split.edge_mask, split.globals, steps=3, seed=11
    )
    b = sample_conditions(
        bundle, split.edge_feats, split.edge_mask, split.globals, steps=3, seed=11
    )
    np.testing.assert_array_equal(a, b)
    c = sample_conditions(
        bundle, split.edge_feats, split.edge_mask, split.globals, steps=3, seed=12
    )
    assert not np.array_equal(a, c)


def test_sample_conditions_returns_physical_shape():
    bundle, split = _bundle("gauge_time_varying", time_varying=True)
    z = sample_conditions(
        bundle, split.edge_feats, split.edge_mask, split.globals, steps=3, seed=0
    )
    assert z.shape == (split.n, 10, 2)
    assert np.isfinite(z).all()


def test_decode_matches_the_static_gauge_decode():
    split = make_split(4, seed=7)
    latent_scaler, _ = make_scalers(split)
    ctx = DecodeContext.from_split(split)
    z = latent_scaler.norm(split.latent().numpy())
    tv_stars, tv_report = decode("gauge_time_varying", z, latent_scaler, ctx)
    st_stars, st_report = decode("gauge", z, latent_scaler, ctx)
    np.testing.assert_array_equal(tv_stars, st_stars)
    assert tv_report["method"] == "gauge_time_varying"
    assert tv_report["n_decode_failures"] == st_report["n_decode_failures"]
    assert tv_report["max_gauge_after_decode"] < 1.0


def test_decode_is_inside_the_polygon():
    split = make_split(4, seed=7)
    latent_scaler, _ = make_scalers(split)
    ctx = DecodeContext.from_split(split)
    stars, report = decode(
        "gauge_time_varying", latent_scaler.norm(split.latent().numpy()), latent_scaler, ctx
    )
    assert report["max_gauge_after_decode"] <= 1.0 + 1e-9
    assert np.isfinite(stars).all()


def test_check_decode_method_resolves_aliases_and_rejects_families():
    assert check_decode_method("raw", None) == "raw"
    assert check_decode_method("raw", "raw") == "raw"
    assert check_decode_method("raw", "raw_projection") == "raw_projection"
    assert check_decode_method("gauge", "gauge") == "gauge"
    assert check_decode_method("gauge_time_varying", "gauge_time_varying") == "gauge_time_varying"
    with pytest.raises(ValueError, match="cannot decode"):
        check_decode_method("gauge", "gauge_time_varying")
    with pytest.raises(ValueError, match="cannot decode"):
        check_decode_method("gauge_time_varying", "gauge")
    with pytest.raises(ValueError, match="unknown method"):
        check_decode_method("gauge", "nope")


@pytest.mark.parametrize("method,time_varying", [
    ("raw", False),
    ("gauge", False),
    ("gauge_time_varying", True),
])
def test_predict_split_decodes_with_the_checkpoint_method_by_default(method, time_varying):
    bundle, split = _bundle(method, time_varying)
    stars, report = predict_split(bundle, split, steps=3, seed=0)
    assert report["method"] == method
    assert stars.shape == (split.n, 10, 2)
    assert np.isfinite(stars).all()


@pytest.mark.parametrize("method", ["raw", "gauge", "gauge_time_varying"])
def test_predict_split_rejects_a_foreign_decode_method(method):
    bundle, split = _bundle("gauge", time_varying=False)
    if method == "gauge":
        stars, report = predict_split(bundle, split, steps=3, seed=0, method=method)
        assert report["method"] == "gauge"
        return
    with pytest.raises(ValueError, match="cannot decode"):
        predict_split(bundle, split, steps=3, seed=0, method=method)


def test_predict_split_rejects_a_static_decode_of_a_time_varying_bundle():
    bundle, split = _bundle("gauge_time_varying", time_varying=True)
    with pytest.raises(ValueError, match="cannot decode"):
        predict_split(bundle, split, steps=3, seed=0, method="gauge")
    with pytest.raises(ValueError, match="cannot decode"):
        predict_split(bundle, split, steps=3, seed=0, method="raw")


def test_predict_split_accepts_the_raw_projection_alias():
    bundle, split = _bundle("raw", time_varying=False)
    stars, report = predict_split(bundle, split, steps=3, seed=0, method="raw_projection")
    assert report["method"] == "raw_projection"
    assert "n_vertices_projected" in report
    assert np.isfinite(stars).all()


def test_predict_split_is_reproducible_with_an_explicit_matching_method():
    bundle, split = _bundle("gauge", time_varying=False)
    a, _ = predict_split(bundle, split, steps=3, seed=5)
    b, _ = predict_split(bundle, split, steps=3, seed=5, method="gauge")
    np.testing.assert_array_equal(a, b)


def test_predict_polygon_checks_the_decode_method():
    bundle, _ = _bundle("gauge_time_varying", time_varying=True)
    poly = make_polygons(1, seed=3)[0]
    with pytest.raises(ValueError, match="cannot decode"):
        predict_polygon(bundle, poly, theta=0.0, alpha=1.0, steps=2, method="gauge")
    stars, report = predict_polygon(bundle, poly, theta=0.0, alpha=1.0, steps=2)
    assert report["method"] == "gauge_time_varying"
    assert np.isfinite(stars).all()
