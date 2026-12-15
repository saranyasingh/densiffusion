import numpy as np
import pytest

pytest.importorskip("torch")

from divide_and_impute.joint_scores import (  # noqa: E402
    QUANTILE_LEVELS,
    compare_scores,
    joint_scores,
    paper_scores,
    quantile_crps,
    same_side_gap,
    score_draws,
    shuffle_groups,
)


def _two_cells():
    """Two cells that are both high or both low, each with probability one half.

    Two windows (truth both high, truth both low), four draws, one time step,
    two channels. ``together`` moves the two cells as the truth does;
    ``apart`` gives each cell the same two highs and two lows, unrelated.
    """
    together = np.array([[1.0, 1.0], [1.0, 1.0], [-1.0, -1.0], [-1.0, -1.0]])
    apart = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    target = np.array([[[1.0, 1.0]], [[-1.0, -1.0]]])
    cells = np.ones_like(target, dtype=bool)
    labels = np.broadcast_to(np.array([0, 1]), target.shape)

    def windows(draws):
        return np.stack([draws, draws])[:, :, None, :]

    return windows(together), windows(apart), target, cells, labels


def test_cell_scores_cannot_tell_unrelated_draws_and_joint_scores_can():
    together, apart, target, cells, labels = _two_cells()
    # Both highs in half of the draws, against a quarter: the case to detect.
    assert np.mean((together > 0).all(axis=-1)) == 0.5
    assert np.mean((apart > 0).all(axis=-1)) == 0.25
    good = score_draws(together, target, cells, labels)
    bad = score_draws(apart, target, cells, labels)
    # Every cell has the same draws in both, so every cell score is the same.
    for name in ("crps", "mae", "rmse", "mse"):
        assert good[name] == pytest.approx(bad[name])
    # The scores of sums, of the whole window and of the pair are worse.
    for name in ("crps_sum", "crps_window_sum", "energy", "variogram_cross"):
        assert good[name] < bad[name] - 0.05
    assert good["variogram_cross"] == pytest.approx(0.0)
    assert bad["variogram_cross"] == pytest.approx(0.5)
    # The truth is on one side of both medians every time. Unrelated draws say half.
    assert good["same_side_realised_cross"] == bad["same_side_realised_cross"] == 1.0
    assert good["same_side_predicted_cross"] == 1.0
    assert bad["same_side_predicted_cross"] == 0.5
    assert good["correlation_cross"] == pytest.approx(1.0)
    assert bad["correlation_cross"] == pytest.approx(0.0)
    # The two cells share a time step and lie in two groups.
    assert good["pairs_cross"] == good["pairs_same_time_cross"] == 2
    assert good["pairs_within"] == 0

    change = compare_scores(good, bad)
    assert "crps" in change and abs(change["crps"]["change"]) < 1e-12
    assert change["crps_sum"]["change"] > 0.05
    assert change["energy"]["change"] > 0.05


def test_quantile_crps_is_the_formula_of_the_paper():
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(100, 7))
    target = rng.normal(size=7)
    expected = np.zeros(7)
    for level in QUANTILE_LEVELS:
        quantile = np.quantile(draws, level, axis=0)
        # Eq. 16 and 17: twice (a - 1[x < q]) (x - q), averaged over 19 levels.
        expected += 2 * (level - (target < quantile)) * (target - quantile) / 19
    np.testing.assert_allclose(quantile_crps(draws, target, axis=0), expected)
    # The same in the form of the paper's code.
    code = np.zeros(7)
    for level in QUANTILE_LEVELS:
        quantile = np.quantile(draws, level, axis=0)
        code += 2 * np.abs((quantile - target) * ((target <= quantile) - level)) / 19
    np.testing.assert_allclose(quantile_crps(draws, target, axis=0), code)
    assert len(QUANTILE_LEVELS) == 19
    assert QUANTILE_LEVELS[0] == pytest.approx(0.05)
    assert QUANTILE_LEVELS[-1] == pytest.approx(0.95)
    # A sharper ensemble around the truth scores lower.
    assert quantile_crps(0.1 * draws, np.zeros(7), axis=0).sum() < (
        quantile_crps(draws, np.zeros(7), axis=0).sum()
    )


def _random_problem(seed=0, windows=6, draws=10, length=9, channels=4):
    rng = np.random.default_rng(seed)
    samples = rng.normal(size=(windows, draws, length, channels))
    target = rng.normal(size=(windows, length, channels))
    cells = rng.random((windows, length, channels)) < 0.5
    cells[:, 0, 0] = True
    labels = rng.integers(0, 3, size=cells.shape)
    return samples, target, cells, labels


def test_paper_scores_are_the_normalised_sums_of_the_paper():
    samples, target, cells, _ = _random_problem()
    scores = paper_scores(samples, target, cells)
    cell = quantile_crps(samples, target, axis=1)
    assert scores["crps"] == pytest.approx(
        cell[cells].sum() / np.abs(target[cells]).sum()
    )
    # Eq. 19: at each time step, the sum of the targets over the channels.
    summed_draws = np.where(cells[:, None], samples, 0.0).sum(axis=-1)
    summed_truth = np.where(cells, target, 0.0).sum(axis=-1)
    any_cell = cells.any(axis=-1)
    numerator = quantile_crps(summed_draws, summed_truth, axis=1)[any_cell].sum()
    assert scores["crps_sum"] == pytest.approx(
        numerator / np.abs(summed_truth[any_cell]).sum()
    )
    error = (np.median(samples, axis=1) - target)[cells]
    assert scores["mae"] == pytest.approx(np.abs(error).mean())
    assert scores["mse"] == pytest.approx((error**2).mean())
    assert scores["rmse"] == pytest.approx(np.sqrt((error**2).mean()))
    assert scores["n_cells"] == int(cells.sum())
    assert np.sum(scores["totals"]["crps"]) == pytest.approx(cell[cells].sum())
    assert np.sum(scores["totals"]["abs_error"]) == pytest.approx(np.abs(error).sum())

    # With one channel the sum over channels is the cell itself.
    one = paper_scores(samples[..., :1], target[..., :1], cells[..., :1])
    assert one["crps_sum"] == pytest.approx(one["crps"])
    # With one time step the sum over time is the cell itself.
    step = paper_scores(samples[:, :, :1], target[:, :1], cells[:, :1])
    assert step["crps_time_sum"] == pytest.approx(step["crps"])


def test_paper_scores_go_back_to_the_units_of_the_data():
    samples, target, cells, _ = _random_problem(seed=1)
    scale = np.array([2.0, 0.5, 30.0, 1.0])
    shift = np.array([10.0, -3.0, 100.0, 0.0])
    scored = paper_scores(samples, target, cells, scale=scale, shift=shift)
    direct = paper_scores(samples * scale + shift, target * scale + shift, cells)
    for name in ("crps", "crps_sum", "crps_time_sum", "crps_window_sum", "mae", "rmse"):
        assert scored[name] == pytest.approx(direct[name])
    plain = paper_scores(samples, target, cells)
    assert scored["mae"] != pytest.approx(plain["mae"])


def test_scores_read_the_target_at_the_scored_cells_only():
    samples, target, cells, labels = _random_problem(seed=2)
    poisoned = np.where(cells, target, np.nan)
    clean = score_draws(samples, target, cells, labels)
    marked = score_draws(samples, poisoned, cells, labels)
    for name in ("crps", "crps_sum", "mae", "energy", "variogram_cross"):
        assert np.isfinite(marked[name])
        assert marked[name] == pytest.approx(clean[name])


def test_shuffle_groups_keeps_cells_and_groups_and_breaks_the_link_between_groups():
    rng = np.random.default_rng(3)
    windows, draws, length, channels = 4, 200, 5, 3
    # Every cell of a draw shares one large common term: all cells move together.
    common = rng.normal(size=(windows, draws, 1, 1))
    samples = common + 0.1 * rng.normal(size=(windows, draws, length, channels))
    target = rng.normal(size=(windows, length, channels))
    cells = np.ones((windows, length, channels), dtype=bool)
    labels = np.broadcast_to(np.arange(channels) % 2, cells.shape)
    shuffled = shuffle_groups(samples, labels, np.random.default_rng(4))

    # Every cell keeps its values, so cell scores do not move at all.
    np.testing.assert_allclose(np.sort(shuffled, axis=1), np.sort(samples, axis=1))
    before = score_draws(samples, target, cells, labels)
    after = score_draws(shuffled, target, cells, labels)
    for name in ("crps", "mae", "rmse"):
        assert after[name] == pytest.approx(before[name])
    # A group moves as one piece: its cells stay as related as they were.
    assert after["correlation_within"] == pytest.approx(before["correlation_within"])
    assert before["correlation_within"] > 0.95
    # Across groups the relation is gone.
    assert before["correlation_cross"] > 0.95
    assert abs(after["correlation_cross"]) < 0.1
    assert before["same_side_predicted_cross"] > 0.9
    assert after["same_side_predicted_cross"] == pytest.approx(0.5, abs=0.05)
    # Shuffling a second time changes nothing more.
    again = shuffle_groups(shuffled, labels, np.random.default_rng(5))
    assert abs(score_draws(again, target, cells, labels)["correlation_cross"]) < 0.1


def test_same_side_reads_one_half_when_nothing_is_related():
    rng = np.random.default_rng(6)
    samples = rng.normal(size=(40, 16, 6, 4))
    target = rng.normal(size=(40, 6, 4))
    cells = np.ones(target.shape, dtype=bool)
    labels = rng.integers(0, 3, size=target.shape)
    scores = joint_scores(samples, target, cells, labels)
    for kind in ("cross", "within", "same_time"):
        assert scores[f"same_side_predicted_{kind}"] == pytest.approx(0.5, abs=0.02)
        assert scores[f"same_side_realised_{kind}"] == pytest.approx(0.5, abs=0.02)
        assert abs(scores[f"correlation_{kind}"]) < 0.02
    assert scores["pairs_cross"] + scores["pairs_within"] == 40 * (24 * 23 // 2)
    assert scores["pairs_same_time"] == 40 * 6 * (4 * 3 // 2)


def test_same_side_gap_is_the_excess_of_the_truth_over_the_draws():
    together, apart, target, cells, labels = _two_cells()
    good = score_draws(together, target, cells, labels)
    bad = score_draws(apart, target, cells, labels)
    # Unrelated draws say one half where the truth is on one side every time.
    assert same_side_gap(good, "cross") == {
        "gap": 0.0,
        "standard_error": 0.0,
        "n_windows": 2,
        "n_pairs": 2,
    }
    assert same_side_gap(bad, "cross")["gap"] == pytest.approx(0.5)
    assert same_side_gap(bad, "same_time_cross")["gap"] == pytest.approx(0.5)
    between = same_side_gap(good, "cross", bad)
    assert between["gap"] == pytest.approx(0.5) and between["n_pairs"] == 2
    with pytest.raises(ValueError, match="no pair of kind within"):
        same_side_gap(good, "within")

    # The pooled gap and the error of a ratio of two sums over windows.
    samples, target, cells, labels = _random_problem(seed=8, windows=30)
    scores = joint_scores(samples, target, cells, labels)
    for kind in ("cross", "within", "same_time", "same_time_cross"):
        result = same_side_gap(scores, kind)
        assert result["gap"] == pytest.approx(
            scores[f"same_side_realised_{kind}"] - scores[f"same_side_predicted_{kind}"]
        )
        assert result["n_pairs"] == scores[f"pairs_{kind}"]
        count = np.array(scores["totals"][f"pairs_{kind}"], dtype=float)
        excess = np.array(scores["totals"][f"same_side_realised_{kind}"]) - np.array(
            scores["totals"][f"same_side_predicted_{kind}"]
        )
        used = count > 0
        spread = np.sum((excess - result["gap"] * count)[used] ** 2)
        expected = np.sqrt(used.sum() / (used.sum() - 1) * spread) / count.sum()
        assert result["standard_error"] == pytest.approx(expected)
        # Nothing is related here, so the gap is within its error of zero.
        assert abs(result["gap"]) < 4 * result["standard_error"]

    # A sampler against itself has no difference; other pairs are refused.
    assert same_side_gap(scores, "cross", scores)["gap"] == 0.0
    other = joint_scores(samples, target, cells, np.roll(labels, 1, axis=1))
    with pytest.raises(ValueError, match="not on the same pairs"):
        same_side_gap(scores, "cross", other)


def test_compare_scores_gives_the_change_of_each_score():
    samples, target, cells, labels = _random_problem(seed=7, windows=12)
    first = score_draws(samples, target, cells, labels)
    second = score_draws(0.5 * samples, target, cells, labels)
    change = compare_scores(first, second)
    for name in ("crps", "crps_sum", "crps_time_sum", "crps_window_sum"):
        assert change[name]["change"] == pytest.approx(second[name] / first[name] - 1)
        assert change[name]["standard_error"] > 0
    assert change["abs_error"]["change"] == pytest.approx(
        second["mae"] / first["mae"] - 1
    )
    assert change["rmse"]["change"] == pytest.approx(second["rmse"] / first["rmse"] - 1)
    assert change["energy"]["change"] == pytest.approx(
        second["energy"] / first["energy"] - 1
    )
    same = compare_scores(first, first)
    assert all(abs(entry["change"]) < 1e-12 for entry in same.values())


def test_scores_reject_what_they_cannot_score():
    samples, target, cells, labels = _random_problem()
    with pytest.raises(ValueError, match="windows, draws, time, channels"):
        paper_scores(samples[0], target, cells)
    with pytest.raises(ValueError, match="two or more draws"):
        paper_scores(samples[:, :1], target, cells)
    with pytest.raises(ValueError, match="no scored cell"):
        paper_scores(samples, target, np.zeros_like(cells))
    with pytest.raises(ValueError, match="labels"):
        joint_scores(samples, target, cells, labels[:, :2])
    with pytest.raises(ValueError, match="windows, draws, time, channels"):
        shuffle_groups(samples, labels[:2], np.random.default_rng(0))
