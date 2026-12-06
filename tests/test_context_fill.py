"""Week-only (no look-ahead) context fills in ``densiffusion.chronos_probe``."""

import numpy as np
import pytest

from densiffusion.chronos_probe import (
    context_fill,
    context_linear_fill,
    fill_context_draws,
    window_owners,
)


class PositionSampler:
    """Fills each hidden cell with ``position in window + 1000 * draw index``.

    The filled value reveals which window (start = t - position) and which draw
    supplied a cell, so tests can check ownership and that draws are never
    averaged across windows.
    """

    def __init__(self):
        self.calls = []

    def sample(self, conditioning, *, factor, n_samples, dt, rng, mask):
        batch, length, channels = conditioning.shape
        self.calls.append(conditioning.copy())
        position = np.arange(length, dtype=float)[None, None, :, None]
        draw = 1000.0 * np.arange(n_samples, dtype=float)[None, :, None, None]
        filled = np.broadcast_to(position + draw, (batch, n_samples, length, channels))
        return np.where(mask[:, None], filled, conditioning[:, None]).copy()


def test_linear_fill_interpolates_inside_and_holds_last_value_at_the_end():
    segment = np.array([[1.0], [0.0], [3.0], [4.0], [0.0], [0.0]])
    hidden = np.array([[False], [True], [False], [False], [True], [True]])
    filled = context_linear_fill(segment, hidden)
    np.testing.assert_allclose(filled[:, 0], [1.0, 2.0, 3.0, 4.0, 4.0, 4.0])


def test_linear_fill_holds_first_value_at_the_start_and_zero_for_empty_channels():
    segment = np.array([[0.0, 0.0], [0.0, 0.0], [5.0, 0.0]])
    hidden = np.array([[True, True], [True, True], [False, True]])
    filled = context_linear_fill(segment, hidden)
    np.testing.assert_allclose(filled[:, 0], [5.0, 5.0, 5.0])
    np.testing.assert_allclose(filled[:, 1], [0.0, 0.0, 0.0])


def test_window_owner_is_the_covering_window_with_the_nearest_centre():
    starts, owner = window_owners(12, 8)
    assert starts == [0, 4]
    # Centres at 4 and 8: hours 0-5 belong to the first window, 6-11 to the second.
    np.testing.assert_array_equal(owner, [0] * 6 + [1] * 6)


def test_fill_draws_take_each_hidden_cell_from_one_window_without_averaging():
    segment = np.arange(12, dtype=float)[:, None]
    hidden = np.zeros((12, 1), dtype=bool)
    hidden[[2, 5, 6, 10], 0] = True
    draws = fill_context_draws(
        PositionSampler(), segment, hidden, window=8, n_samples=2, seed=0
    )
    assert draws.shape == (2, 12, 1)
    # Hours 2 and 5 come from the window starting at 0; 6 and 10 from the one at 4.
    expected = {2: 2.0, 5: 5.0, 6: 2.0, 10: 6.0}
    for draw in range(2):
        for hour, position in expected.items():
            assert draws[draw, hour, 0] == pytest.approx(position + 1000.0 * draw)
        np.testing.assert_array_equal(draws[draw][~hidden], segment[~hidden])


def test_fill_draws_never_see_values_outside_the_context():
    sampler = PositionSampler()
    segment = np.arange(12, dtype=float)[:, None]
    hidden = np.zeros((12, 1), dtype=bool)
    hidden[-3:, 0] = True
    fill_context_draws(sampler, segment, hidden, window=8, n_samples=1, seed=0)
    seen = np.concatenate([call.ravel() for call in sampler.calls])
    # Only recorded context values (or zeros at holes) are ever shown to CSDI.
    assert set(seen.tolist()) <= set(segment[~hidden].tolist()) | {0.0}


def test_fully_hidden_window_is_skipped_and_its_cells_filled_by_the_other_or_linear():
    segment = np.arange(12, dtype=float)[:, None]
    hidden = np.zeros((12, 1), dtype=bool)
    hidden[:8, 0] = True  # the first window has nothing to condition on
    draws = fill_context_draws(
        PositionSampler(), segment, hidden, window=8, n_samples=1, seed=0
    )
    # Hours 4-7 are covered by the second window (start 4); hours 0-3 only by the
    # skipped first window, so they fall back to the straight-line fill (held 8.0).
    np.testing.assert_allclose(draws[0, 4:8, 0], [0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(draws[0, :4, 0], [8.0] * 4)


def test_context_fill_is_the_median_of_the_draws():
    segment = np.arange(12, dtype=float)[:, None]
    hidden = np.zeros((12, 1), dtype=bool)
    hidden[5, 0] = True
    filled = context_fill(
        PositionSampler(), segment, hidden, window=8, n_samples=3, seed=0
    )
    # Draw values 5, 1005, 2005 at hour 5: the median is 1005.
    assert filled[5, 0] == pytest.approx(1005.0)
    np.testing.assert_array_equal(filled[~hidden], segment[~hidden])
