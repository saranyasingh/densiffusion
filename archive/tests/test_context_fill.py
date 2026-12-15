"""Week-only (no look-ahead) context fills in ``densiffusion.chronos_probe``."""

import numpy as np
import pytest

from densiffusion.chronos_probe import (
    context_fill,
    context_linear_fill,
    fill_context_draws,
    grid_window_starts,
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
        self.masks = []

    def sample(self, conditioning, *, factor, n_samples, dt, rng, mask):
        batch, length, channels = conditioning.shape
        self.calls.append(conditioning.copy())
        self.masks.append(np.asarray(mask, dtype=bool).copy())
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


def test_grid_windows_sit_on_the_training_clock_and_cover_the_context():
    # Context = absolute hours [37, 49); windows of 10 hours on an 8-hour grid.
    starts = grid_window_starts(offset=37, length=12, window=10, grid=8)
    assert [start + 37 for start in starts] == [32, 40, 48]


def test_grid_fill_keeps_each_hours_clock_phase():
    # CSDI learns the time of day from an hour's position in its window, so a
    # filled hour must sit at the same position (mod the training stride) as
    # it would in a training window.
    segment = np.arange(12, dtype=float)[:, None]
    hidden = np.zeros((12, 1), dtype=bool)
    hidden[[0, 3, 6, 11], 0] = True
    draws = fill_context_draws(
        PositionSampler(),
        segment,
        hidden,
        window=10,
        n_samples=1,
        seed=0,
        offset=37,
        grid=8,
    )
    hours = 37 + np.flatnonzero(hidden[:, 0])
    np.testing.assert_array_equal(draws[0, hidden[:, 0], 0] % 8, hours % 8)
    np.testing.assert_array_equal(draws[0][~hidden], segment[~hidden])


def test_grid_fill_shows_csdi_only_the_recorded_hours_of_the_context():
    sampler = PositionSampler()
    # Each recorded value is its absolute hour, so a shown cell reveals where
    # its window started.
    segment = (37.0 + np.arange(12, dtype=float))[:, None]
    hidden = np.zeros((12, 1), dtype=bool)
    hidden[[2, 9], 0] = True
    fill_context_draws(
        sampler, segment, hidden, window=10, n_samples=1, seed=0, offset=37, grid=8
    )
    recorded = set(segment[~hidden].tolist())
    for values, mask in zip(sampler.calls, sampler.masks, strict=True):
        for row in range(values.shape[0]):
            shown = np.flatnonzero(~mask[row, :, 0])
            for position in shown:
                value = values[row, position, 0]
                assert value in recorded
                assert (value - position) % 8 == 0  # window starts on the grid
            # Everything outside the context (before it or after the origin)
            # is hidden from CSDI and blank.
            np.testing.assert_array_equal(values[row][mask[row]], 0.0)


def test_windows_that_own_no_hidden_hour_are_not_imputed():
    sampler = PositionSampler()
    segment = np.arange(12, dtype=float)[:, None]
    hidden = np.zeros((12, 1), dtype=bool)
    # Absolute hour 41 is covered by the windows at 32 and 40; the one at 40
    # has the nearer centre, so the window at 32 has nothing to fill.
    hidden[4, 0] = True
    fill_context_draws(
        sampler, segment, hidden, window=10, n_samples=1, seed=0, offset=37, grid=8
    )
    assert sum(call.shape[0] for call in sampler.calls) == 1
