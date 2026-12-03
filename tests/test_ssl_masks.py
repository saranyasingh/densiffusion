import numpy as np
import pytest

from densiffusion.ssl_masks import STRATEGIES, SSLMaskSampler, gap_lengths


def test_gap_lengths_counts_runs_per_channel_and_caps():
    hidden = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0, 1], dtype=bool)
    np.testing.assert_array_equal(gap_lengths(hidden), [2, 4, 1])
    np.testing.assert_array_equal(gap_lengths(hidden, max_length=3), [2, 3, 1])
    stacked = np.zeros((1, 6, 2), dtype=bool)
    stacked[0, 1:3, 0] = True
    stacked[0, 5, 0] = True
    stacked[0, :4, 1] = True
    assert sorted(gap_lengths(stacked).tolist()) == [1, 2, 4]
    assert gap_lengths(np.zeros(5, dtype=bool)).size == 0


def _availability(windows=40, length=48, channels=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((windows, length, channels)) < 0.7


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_targets_stay_available_and_leave_conditioning(strategy):
    available = _availability()
    sampler = SSLMaskSampler(
        available, rate=0.3, strategy=strategy, lengths=np.array([4, 8])
    )
    rng = np.random.default_rng(1)
    for _ in range(5):
        indices = rng.choice(len(available), size=8, replace=False)
        targets = sampler(indices, rng)
        assert targets.shape == (8, 48, 3)
        assert not (targets & ~available[indices]).any()
        assert targets.any(axis=(1, 2)).all()
        assert (available[indices] & ~targets).any(axis=(1, 2)).all()


def test_masks_are_redrawn_each_call():
    available = np.ones((4, 64, 2), dtype=bool)
    sampler = SSLMaskSampler(available, rate=0.25, strategy="gap", lengths=[6])
    rng = np.random.default_rng(0)
    first = sampler(np.arange(4), rng)
    second = sampler(np.arange(4), rng)
    assert not np.array_equal(first, second)


def test_gap_strategy_hits_rate_with_contiguous_runs():
    available = np.ones((400, 96, 1), dtype=bool)
    sampler = SSLMaskSampler(available, rate=0.25, strategy="gap", lengths=[12])
    targets = sampler(np.arange(400), np.random.default_rng(3))
    assert targets.mean() == pytest.approx(0.25, abs=0.03)
    interior = gap_lengths(targets[:, 12:-12])
    assert np.median(interior) >= 12


def test_shared_channels_hides_whole_time_steps():
    available = np.ones((10, 32, 4), dtype=bool)
    for strategy in ("random", "gap"):
        sampler = SSLMaskSampler(
            available, rate=0.3, strategy=strategy, lengths=[3], shared_channels=True
        )
        targets = sampler(np.arange(10), np.random.default_rng(2))
        assert (targets == targets[..., :1]).all()


def test_historical_borrows_shifted_missingness():
    length = 24
    available = np.ones((6, length, 1), dtype=bool)
    available[:, 8:16] = False  # every window has the same 8-step gap
    available[:, 0] = True
    sampler = SSLMaskSampler(available, rate=0.25, strategy="historical")
    targets = sampler(np.arange(6), np.random.default_rng(5))
    # Borrowed gaps are one circular 8-run, clipped to the available steps.
    for window in targets[..., 0]:
        assert 1 <= window.sum() <= 8
        assert not window[8:16].any()


def test_rejects_windows_without_room_for_target_and_conditioning():
    available = np.zeros((2, 10, 1), dtype=bool)
    available[0, :5] = True
    available[1, 3] = True
    with pytest.raises(ValueError, match="two available"):
        SSLMaskSampler(available, rate=0.2)
    with pytest.raises(ValueError, match="strategy"):
        SSLMaskSampler(np.ones((1, 4, 1), dtype=bool), rate=0.2, strategy="nope")
