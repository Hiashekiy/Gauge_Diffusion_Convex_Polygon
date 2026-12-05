"""Tests for the per-step trace helpers (condition delay schedule)."""

import numpy as np
import torch

from gauge_polygon_star.evaluation.step_trace import condition_schedule, key_steps_for


def _cond() -> torch.Tensor:
    return torch.arange(1.0, 9.0).reshape(1, 8)


def test_zero_delay_never_drops_the_condition():
    cond = _cond()
    get = condition_schedule(cond, 0)
    for _ in range(5):
        assert torch.equal(get(), cond)


def test_delay_returns_blank_then_the_real_condition():
    cond = _cond()
    get = condition_schedule(cond, 3)
    first = [get() for _ in range(3)]
    assert all(torch.equal(c, torch.zeros_like(cond)) for c in first)
    assert torch.equal(get(), cond)
    assert torch.equal(get(), cond)


def test_delay_is_not_mutated_by_the_returned_tensor():
    cond = _cond()
    get = condition_schedule(cond, 1)
    blank = get()
    blank += 5.0
    assert torch.equal(get(), cond)


def test_key_steps_marks_the_first_conditioned_step():
    keys = key_steps_for(50, 10)
    assert keys[0] == 0
    assert 9 in keys and 10 in keys
    assert keys[-1] == 49
    assert len(keys) <= 7
    assert np.all(np.diff(keys) > 0)


def test_key_steps_without_delay_stays_sparse():
    keys = key_steps_for(50, 0)
    assert keys[0] == 0 and keys[-1] == 49
    assert len(keys) <= 6
