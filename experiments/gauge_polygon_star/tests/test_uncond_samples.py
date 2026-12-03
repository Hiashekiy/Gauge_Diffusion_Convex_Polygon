"""Regression tests for the saved unconditional samples (pairing + safety).

A first version of the example figure paired 1200 generated stars with 300 stored
polygon ids one-to-one, which made safe samples look as if they were outside their
polygon.  These tests pin the contract: ``polygon_ids`` has **one entry per
sample**, and with that pairing the Gauge model has zero violations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.gauge_polygon_star.data.dataset import load_split
from experiments.gauge_polygon_star.uncond.evaluate import halfspaces_of

ABLATION = Path("outputs/unconditional_gauge_ablation")
GEN = ABLATION / "evaluation" / "generated_samples"

pytestmark = pytest.mark.skipif(not (ABLATION / "dataset" / "test.npz").exists()
                                or not GEN.exists(), reason="ablation artefacts not built")


def _split():
    return load_split(ABLATION / "dataset" / "test.npz")


@pytest.mark.parametrize("method", ["gauge", "raw"])
def test_saved_polygon_ids_are_per_sample(method):
    f = GEN / f"{method}_seed0_test.npz"
    if not f.exists():
        pytest.skip("sample file missing")
    d = np.load(f)
    assert d["stars"].shape[0] == d["polygon_ids"].shape[0], (
        "polygon_ids must have one entry per generated sample, otherwise any consumer "
        "pairing them one-to-one silently misaligns the whole figure")
    assert "unique_polygon_ids" in d.files


@pytest.mark.parametrize("method", ["gauge", "raw"])
def test_pairing_is_consistent_with_the_dataset(method):
    f = GEN / f"{method}_seed0_test.npz"
    if not f.exists():
        pytest.skip("sample file missing")
    d = np.load(f)
    split = _split()
    dataset_ids = set(np.asarray(split.arrays["polygon_id"]).tolist())
    assert set(d["polygon_ids"].tolist()) <= dataset_ids
    # every polygon id appears the same number of times as in the held-out split
    uniq, counts = np.unique(d["polygon_ids"], return_counts=True)
    assert counts.min() == counts.max()


def test_gauge_samples_are_inside_their_own_polygon():
    f = GEN / "gauge_seed0_test.npz"
    if not f.exists():
        pytest.skip("sample file missing")
    d = np.load(f)
    split = _split()
    pids = np.asarray(split.arrays["polygon_id"])
    cache: dict[str, object] = {}
    worst = 0.0
    for star, pid in zip(d["stars"], d["polygon_ids"]):
        pid = str(pid)
        if pid not in cache:
            idx = int(np.where(pids == pid)[0][0])
            cache[pid] = halfspaces_of(split, idx)
        hs = cache[pid]
        worst = max(worst, -float(np.asarray(hs.signed_margins(star)).min()))
    assert worst <= 1e-9, f"Gauge decode left its polygon by {worst:.4f} px"


def test_raw_samples_do_violate_the_polygons():
    """The ablation's point: raw has no polygon knowledge, so it must violate."""
    f = GEN / "raw_seed0_test.npz"
    if not f.exists():
        pytest.skip("sample file missing")
    d = np.load(f)
    split = _split()
    pids = np.asarray(split.arrays["polygon_id"])
    cache: dict[str, object] = {}
    worst = 0.0
    n_bad = 0
    for star, pid in zip(d["stars"], d["polygon_ids"]):
        pid = str(pid)
        if pid not in cache:
            idx = int(np.where(pids == pid)[0][0])
            cache[pid] = halfspaces_of(split, idx)
        hs = cache[pid]
        m = -float(np.asarray(hs.signed_margins(star)).min())
        worst = max(worst, m)
        n_bad += int(m > 1e-9)
    assert n_bad > 0.5 * len(d["stars"]), f"expected most raw samples outside, got {n_bad}"
    assert worst > 10.0
