"""Splitting, baselines, and leak checks for scripts/run_dense_history.py."""

import importlib.util
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from densiffusion.baselines import GPPosteriorSampler  # noqa: E402
from densiffusion.gp.posterior import gp_posterior  # noqa: E402

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "run_dense_history", SCRIPTS / "run_dense_history.py"
)
experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(experiment)

CONTEXT, LENGTH = experiment.CONTEXT, experiment.LENGTH
SUNDAY = 6  # 2012-01-01, where the electricity data starts


def tools_for(scaled, history_end):
    profiles = experiment.daily_profiles(scaled, history_end, SUNDAY)
    return experiment.Tools(profiles, SUNDAY)


def profile_series(clients, hours, rng):
    """Series that repeat a per-client weekday and weekend daily shape exactly."""
    shape = rng.normal(size=(clients, 2, 24))
    steps = np.arange(hours)
    weekend = experiment.is_weekend(steps, SUNDAY).astype(int)
    return shape, shape[:, weekend, steps % 24]


def test_periods_are_split_by_date_and_windows_start_at_midnight():
    history_end, test_start = experiment.period_hours("2012-01-01T00:00:00")
    assert (history_end, test_start) == (24 * 731, 24 * 974)
    hours = np.tile(np.arange(24 * 1096, dtype=float), (3, 1))  # value = hour
    rng = np.random.default_rng(0)
    for first, last in (
        (0, history_end),
        (history_end, test_start),
        (test_start, 24 * 1096),
    ):
        windows = experiment.sample_windows(hours, first, last, 50, rng)
        assert (windows.starts % 24 == 0).all()
        assert windows.values.min() >= first and windows.values.max() < last
        np.testing.assert_array_equal(windows.values[:, 0, 0], windows.starts)


def test_windows_skip_unrecorded_hours_and_scaling_ignores_them():
    values = np.tile(np.arange(24 * 30, dtype=float), (2, 1))
    values[0, 24 * 3 + 5] = np.nan  # spoils every client-0 window over day 3
    rng = np.random.default_rng(0)
    windows = experiment.sample_windows(values, 0, 24 * 30, 40, rng)
    assert not np.isnan(windows.values).any()
    spoiled = (windows.clients == 0) & (windows.starts <= 24 * 3 + 5)
    assert not (spoiled & (windows.starts + LENGTH > 24 * 3 + 5)).any()
    scaled = experiment.scale(values, 24 * 10)
    assert np.isfinite(scaled[1]).all() and np.isnan(scaled[0]).sum() == 1


def test_scaling_uses_the_dense_history_only():
    loads = np.random.default_rng(0).normal(5, 2, size=(2, 300))
    loads[:, 200:] += 50  # a later jump must not change the scale
    scaled = experiment.scale(loads, 200)
    np.testing.assert_allclose(scaled[:, :200].mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(scaled[:, :200].std(axis=1), 1)


def test_profile_fill_and_forecast_are_exact_for_a_shifted_profile():
    rng = np.random.default_rng(0)
    shape, scaled = profile_series(2, 24 * 70, rng)
    tools = tools_for(scaled, 24 * 35)
    np.testing.assert_allclose(tools.profiles, shape)
    windows = experiment.sample_windows(scaled, 24 * 35, 24 * 70, 10, rng)
    windows.values += 3.0  # a level shift the profile does not know about
    missing = experiment.missing_mask(windows.values.shape, "random", 0.5, rng)
    missing[:, CONTEXT:] = True
    fills = experiment.fill_pasts("profile", windows, missing, tools, copies=1, seed=0)
    np.testing.assert_allclose(fills[:, 0], windows.values[:, :CONTEXT])
    forecast = experiment.profile_forecast(windows, missing, tools)
    np.testing.assert_allclose(forecast[:, 0], windows.values[:, CONTEXT:])


class RecordingSampler:
    """Fill hidden entries with -1 and check that hidden inputs are zero."""

    def sample(self, observed, *, factor, n_samples, dt, rng, mask=None, times=None):
        assert (observed[mask] == 0).all()
        draws = np.where(mask, -1.0, observed)
        return np.repeat(draws[:, None], n_samples, axis=1)


@pytest.mark.parametrize(
    "arm", ["linear", "profile", "gp", "sssd_dense", "sssd_profile", "grud"]
)
def test_fills_never_use_hidden_or_future_values(arm):
    rng = np.random.default_rng(1)
    scaled = rng.normal(size=(3, 24 * 40))
    tools = tools_for(scaled, 24 * 20)
    kernel = experiment.daily_kernel(
        variance=1.0, lengthscale=1.0, decay=48.0, noise=0.1
    )
    tools.gp = GPPosteriorSampler(partial(gp_posterior, kernel=kernel))
    tools.samplers = {
        "sssd_dense": RecordingSampler(),
        "sssd_profile": RecordingSampler(),
    }
    windows = experiment.sample_windows(scaled, 24 * 20, 24 * 40, 4, rng)
    missing = experiment.missing_mask(windows.values.shape, "random", 0.5, rng)
    missing[:, CONTEXT:] = True
    windows.values[missing] = 100.0
    fills = experiment.fill_pasts(arm, windows, missing, tools, copies=3, seed=0)
    copies = 3 if arm in ("gp", "sssd_dense", "sssd_profile") else 1
    assert fills.shape == (4, copies, CONTEXT, 1)
    seen = np.broadcast_to(~missing[:, None, :CONTEXT], fills.shape)
    truth = np.broadcast_to(windows.values[:, None, :CONTEXT], fills.shape)
    np.testing.assert_allclose(fills[seen], truth[seen])
    assert (np.abs(fills[~seen]) < 50).all()


def test_pattern_targets_hide_the_test_pattern_in_about_half_of_the_windows():
    available = np.ones((400, LENGTH, 1), dtype=bool)
    extra = experiment.pattern_targets("stride", 0.5)(
        available, np.random.default_rng(0)
    )
    stride = experiment.missing_mask((1, LENGTH, 1), "stride", 0.5, None)[0]
    shaped = (extra == stride).all(axis=(1, 2))
    assert 0.4 < shaped.mean() < 0.6
    assert extra.any(axis=(1, 2)).all() and (~extra).any(axis=(1, 2)).all()


def hidden_runs(row):
    """(start, length) of each run of hidden hours in a 1-D mask."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(int), [0]))))
    return list(zip(edges[::2], edges[1::2] - edges[::2], strict=True))


def test_block_training_masks_hide_whole_runs_of_observed_hours():
    rng = np.random.default_rng(0)
    available = np.ones((500, LENGTH, 1), dtype=bool)
    extra = experiment.hide_blocks(available, rng, block_hours=12)
    for row in extra[..., 0]:
        for start, length in hidden_runs(row):
            if start > 0 and start + length < LENGTH:  # runs cut by an edge are short
                assert length >= 12
    share = extra.mean(axis=(1, 2))
    assert share.min() >= 0.1 - 1e-9 and share.max() <= 0.999
    assert 0.45 < share.mean() < 0.65  # 10-90% goals, plus some overshoot

    gappy = rng.random((300, LENGTH, 1)) < 0.6
    gappy[:3] = False
    gappy[:3, 5:7] = True  # windows with only two observed hours
    extra = experiment.hide_blocks(gappy, rng, block_hours=12)
    assert not (extra & ~gappy).any()
    assert extra.any(axis=(1, 2)).all() and (gappy & ~extra).any(axis=(1, 2)).all()


def test_training_masks():
    available = np.ones((400, LENGTH, 1), dtype=bool)
    targets = partial(experiment.training_targets, pattern="stride", rate=0.5)
    assert targets("random") is experiment.hide_some
    old = experiment.pattern_targets("stride", 0.5)(available, np.random.default_rng(3))
    new = targets("test_mix")(available, np.random.default_rng(3))
    np.testing.assert_array_equal(old, new)
    mixed = targets("mix", train_block_hours=24)(available, np.random.default_rng(4))
    blocky = [
        max(length for _, length in hidden_runs(row)) >= 24 for row in mixed[..., 0]
    ]
    assert 0.35 < np.mean(blocky) < 0.65
    with pytest.raises(ValueError):
        targets("adversarial")


def test_test_mask_copies_the_test_pattern_and_uniform_picks_every_mask():
    available = np.ones((600, LENGTH, 1), dtype=bool)
    daily = experiment.pattern_mask(available.shape, "daily_block", 0.5, None)
    targets = partial(experiment.training_targets, pattern="daily_block", rate=0.5)
    exact = targets("test")(available, np.random.default_rng(0))
    np.testing.assert_array_equal(exact, daily)

    gappy = available.copy()
    gappy[:5] = ~daily[:5]  # the test pattern would hide nothing here
    extra = targets("test")(gappy, np.random.default_rng(0))
    assert not (extra & ~gappy).any()
    assert extra.any(axis=(1, 2)).all() and (gappy & ~extra).any(axis=(1, 2)).all()

    mixed = targets("uniform")(available, np.random.default_rng(1))
    is_test = (mixed == daily).all(axis=(1, 2))
    longest = np.array(
        [max([n for _, n in hidden_runs(r)] or [0]) for r in mixed[..., 0]]
    )
    assert 0.12 < is_test.mean() < 0.28  # one of five masks
    assert (longest[~is_test] >= 24).mean() > 0.15  # 24-hour blocks appear
    assert (longest[~is_test] <= 3).mean() > 0.05  # and so do short runs


def test_block_patterns_hide_the_hours_before_the_forecast():
    shape = (2, LENGTH, 1)
    daily = experiment.pattern_mask(shape, "daily_block", 0.5, None)
    hours = np.flatnonzero(daily[0, :, 0])
    assert set(hours % 24) == set(range(12, 24))
    assert daily[:, CONTEXT - 12 : CONTEXT].all() and not daily[:, CONTEXT - 13].any()
    outage = experiment.pattern_mask(shape, "outage", 0.5, None, block_hours=6)
    np.testing.assert_array_equal(
        np.flatnonzero(outage[0, :, 0]), np.arange(CONTEXT - 6, CONTEXT)
    )
    past_only = experiment.pattern_mask((2, CONTEXT, 1), "daily_block", 0.5, None)
    np.testing.assert_array_equal(past_only, daily[:, :CONTEXT])


def test_profile_forecast_survives_a_day_with_nothing_observed():
    rng = np.random.default_rng(0)
    _, scaled = profile_series(2, 24 * 70, rng)
    tools = tools_for(scaled, 24 * 35)
    windows = experiment.sample_windows(scaled, 24 * 35, 24 * 70, 5, rng)
    windows.values += 2.0
    missing = experiment.pattern_mask(
        windows.values.shape, "outage", 0.5, None, block_hours=30
    )
    missing[:, CONTEXT:] = True
    forecast = experiment.profile_forecast(windows, missing, tools)
    np.testing.assert_allclose(forecast[:, 0], windows.values[:, CONTEXT:])


def test_arms_are_validated():
    assert experiment.parse_arms("gp, sssd_dense") == ["gp", "sssd_dense"]
    with pytest.raises(ValueError, match="brits"):
        experiment.parse_arms("linear,brits")


def gappy_series(seed=0):
    """Two series: the first day of every three is half unrecorded."""
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(2, 24 * 60))
    hours = np.arange(24 * 60)
    values[:, (hours // 24 % 3 == 0) & (hours % 24 < 12)] = np.nan
    return values


def test_gappy_windows_keep_real_gaps_within_the_limits():
    values = gappy_series()
    windows = experiment.gappy_windows(values, 0, 24 * 60, 30, np.random.default_rng(0))
    assert len(windows) == 30 and (windows.starts % 24 == 0).all()
    recorded = ~np.isnan(windows.values[..., 0])
    low, high = experiment.NATURAL_PAST
    past = recorded[:, :CONTEXT].mean(axis=1)
    assert ((past >= low) & (past <= high)).all()
    assert (recorded[:, CONTEXT:].mean(axis=1) >= experiment.NATURAL_FUTURE).all()
    for row in range(len(windows)):
        c, s = windows.clients[row], windows.starts[row]
        np.testing.assert_array_equal(
            windows.values[row, :, 0], values[c, s : s + LENGTH]
        )
    many = experiment.gappy_windows(
        values, 0, 24 * 60, 10_000, np.random.default_rng(0)
    )
    assert len(many) < 10_000  # every qualifying window, no more


def test_natural_pattern_copies_rows_of_the_bank():
    bank = np.random.default_rng(0).random((5, LENGTH, 1)) < 0.3
    mask = experiment.pattern_mask(
        (40, CONTEXT, 1), "natural", 0.0, np.random.default_rng(1), bank=bank
    )
    assert mask.shape == (40, CONTEXT, 1)
    for row in mask:
        assert any((row == gaps[:CONTEXT]).all() for gaps in bank)


def test_check_gaps_hide_only_recorded_past_hours_and_keep_one():
    rng = np.random.default_rng(0)
    missing = rng.random((6, LENGTH, 1)) < 0.4
    missing[:, CONTEXT:] = True
    missing[3, :CONTEXT] = False
    missing[3, CONTEXT - 1] = False
    missing[2, :CONTEXT] = True  # window 2's gaps would cover all of window 1
    missing[2, 0] = False
    extra = experiment.check_gaps(missing)
    assert not (extra & missing).any() and not extra[:, CONTEXT:].any()
    np.testing.assert_array_equal(
        extra[0, :CONTEXT], missing[1, :CONTEXT] & ~missing[0, :CONTEXT]
    )
    assert not extra[1].any()  # it would have lost every recorded hour
    assert ((~missing & ~extra)[:, :CONTEXT].any(axis=(1, 2))).all()


def test_forecast_scores_ignore_unrecorded_future_hours():
    future = np.zeros((3, experiment.HORIZON, 1))
    samples = np.zeros((3, 4, experiment.HORIZON, 1))
    samples[:, :, :12] = 5.0  # wrong only where the future was not recorded
    seen = np.ones_like(future, dtype=bool)
    seen[:, :12] = False
    assert experiment.forecast_scores(samples, future, seen) == {
        "crps": 0.0,
        "mae": 0.0,
    }
    assert experiment.forecast_scores(samples, future)["mae"] == pytest.approx(2.5)


def test_only_real_gaps_leave_future_hours_unscored():
    missing = experiment.pattern_mask(
        (4, LENGTH, 1), "random", 0.9, np.random.default_rng(0)
    )
    assert experiment.scored_future(missing, real_gaps=False) is None
    np.testing.assert_array_equal(
        experiment.scored_future(missing, real_gaps=True), ~missing[:, CONTEXT:]
    )


def test_gappy_windows_can_ask_for_heavier_gaps():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(2, 24 * 60))
    hours = np.arange(24 * 60)
    sparse_day = hours // 24 % 4 != 3  # three days in four keep one hour in four
    values[:, sparse_day & (hours % 4 != 0)] = np.nan
    windows = experiment.gappy_windows(
        values, 0, 24 * 60, 200, np.random.default_rng(0), past=(0.2, 0.5)
    )
    past = (~np.isnan(windows.values[:, :CONTEXT, 0])).mean(axis=1)
    assert len(windows) > 0 and ((past >= 0.2) & (past <= 0.5)).all()
    with pytest.raises(ValueError, match="No window"):  # every window has 0.44
        experiment.gappy_windows(
            values, 0, 24 * 60, 200, np.random.default_rng(0), past=(0.5, 0.95)
        )


def one_arm(index, calls):
    """A training mask that hides hour `index` of every window and logs its use."""

    def targets(available, rng):
        calls.append(index)
        extra = np.zeros_like(available)
        extra[:, index] = True
        return extra

    return targets


def test_bandit_favours_the_arm_that_helps_and_keeps_exploring():
    calls = []
    arms = {f"arm{i}": one_arm(i, calls) for i in range(5)}
    probe = np.zeros((4, LENGTH, 1))
    bandit = experiment.MaskBandit(arms, probe, diffusion_steps=50, seed=0, interval=2)
    # one fixed probe mask per arm, built once
    assert calls == list(range(5))
    assert [batch[2][0, :, 0].argmax() for batch in bandit.probe] == list(range(5))

    noise = np.random.default_rng(1)
    loss, probes = [10.0], []

    def evaluate(values, missing, extra, draws, levels):
        probes.append((extra, draws, levels))
        return loss[0]

    bandit.after(0, evaluate)
    for step in range(1, 401):
        used = bandit(np.ones((3, LENGTH, 1), dtype=bool), noise)
        assert used[:, bandit.current].all()  # the current arm hides the batch
        # arm 2 makes the held-out loss fall ten times as fast as the others
        loss[0] -= (0.05 if bandit.current == 2 else 0.005) * noise.uniform(0.8, 1.2)
        bandit.after(step, evaluate)
    chances = bandit.chances()
    assert chances.argmax() == 2 and chances[2] > 0.6
    assert (chances >= 0.2 / 5 - 1e-9).all()  # never below the exploration floor
    assert len(bandit.trace) == 200
    summary = bandit.summary()
    assert summary["intervals_used"]["arm2"] > 100
    # the probe never changes: the same masks, noise and levels every time
    for i, (extra, draws, levels) in enumerate(probes):
        first = probes[i % 5]
        assert extra is first[0] and draws is first[1] and levels is first[2]


def test_bandit_chooses_among_the_uniform_masks():
    arms = experiment.mask_arms("daily_block", 0.5)
    assert list(arms) == ["random", "block3", "block12", "block24", "test"]
    with pytest.raises(ValueError):  # built in run(), around held-out windows
        experiment.training_targets("bandit", "daily_block", 0.5)


def test_forecasters_can_train_on_history_windows_the_imputers_never_see():
    hours = np.tile(np.arange(24 * 200, dtype=float), (3, 1))  # value = hour
    history = experiment.sample_windows(
        hours, 0, 24 * 200, 200, np.random.default_rng(0)
    )
    gaps = np.zeros(history.values.shape, dtype=bool)
    imputer, same = experiment.history_split(
        history, gaps, 32, separate_forecaster=False
    )
    assert same is imputer
    assert [len(part[0]) for part in imputer] == [26, 6]
    np.testing.assert_array_equal(imputer[1][0].starts, history.starts[:6])

    again, other = experiment.history_split(history, gaps, 32, separate_forecaster=True)
    np.testing.assert_array_equal(again[0][0].values, imputer[0][0].values)
    assert [len(part[0]) for part in other] == [26, 6]

    def hours_used(sets):
        return {
            (client, int(hour))
            for part, _ in sets
            for client, row in zip(part.clients, part.values[..., 0], strict=True)
            for hour in row
        }

    assert not hours_used(imputer) & hours_used(other)  # no shared hour at all
    # with 3 clients some of the next windows clash and are skipped
    later = history.take(slice(32, 64))
    assert hours_used([(later, None)]) & hours_used(imputer)

    tiny = experiment.sample_windows(
        hours[:1, : 24 * 20], 0, 24 * 20, 16, np.random.default_rng(0)
    )
    with pytest.raises(ValueError, match="share no hour"):
        experiment.history_split(
            tiny, np.zeros(tiny.values.shape, dtype=bool), 8, separate_forecaster=True
        )


def test_train_imputer_reports_every_step_and_can_validate_on_other_masks():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(8, LENGTH, 1)).astype(np.float32)
    data = (values, np.zeros(values.shape, dtype=bool))
    probe = (
        values[:2],
        data[1][:2],
        np.ones((2, LENGTH, 1), dtype=bool),
        rng.standard_normal((2, LENGTH, 1)),
        np.zeros(2, dtype=int),
    )
    steps, validated = [], []

    def on_step(step, evaluate):
        steps.append((step, evaluate(*probe)))

    def validation_targets(available, rng):
        validated.append(len(available))
        return experiment.hide_some(available, rng)

    config = experiment.TrainingConfig(
        diffusion_steps=5, beta_start=1e-4, beta_end=0.2, device="cpu"
    )
    experiment.train_imputer(
        data,
        data,
        config=config,
        steps=3,
        seed=0,
        on_step=on_step,
        validation_targets=validation_targets,
    )
    assert [step for step, _ in steps] == [0, 1, 2, 3]
    assert all(np.isfinite(value) for _, value in steps)
    assert validated == [8]  # the held-out windows, once


def test_rate_training_mask_hides_a_fixed_share_of_observed_hours():
    rng = np.random.default_rng(0)
    available = rng.random((400, LENGTH, 1)) < 0.7
    available[0] = False
    available[0, :2] = True  # two observed hours: hide one, keep one
    for rate in (0.1, 0.9):
        targets = experiment.training_targets(
            "rate", "daily_block", 0.5, train_rate=rate
        )
        extra = targets(available, rng)
        assert not (extra & ~available).any()
        assert extra.sum() / available.sum() == pytest.approx(rate, abs=0.02)
        assert extra.any(axis=(1, 2)).all()
        assert (available & ~extra).any(axis=(1, 2)).all()


def test_ssl_gaps_shift_the_windows_gaps_onto_recorded_past_hours():
    shape = (60, LENGTH, 1)
    for pattern in ("daily_block", "outage"):
        missing = experiment.pattern_mask(shape, pattern, 0.5, None)
        missing[:, CONTEXT:] = True
        ssl = experiment.ssl_gaps(missing, np.random.default_rng(1))
        assert not (ssl & missing).any()  # recorded past hours only
        assert ssl.any(axis=(1, 2)).all()  # every window gets some
        assert (~missing & ~ssl)[:, :CONTEXT].any(axis=(1, 2)).all()  # keeps some
        for hidden, gaps in zip(
            ssl[:, :CONTEXT, 0], missing[:, :CONTEXT, 0], strict=True
        ):
            shifts = [np.roll(gaps, k) & ~gaps for k in range(1, CONTEXT)]
            assert any((shifted == hidden).all() for shifted in shifts)
        again = experiment.ssl_gaps(missing, np.random.default_rng(1))
        np.testing.assert_array_equal(again, ssl)
    complete = np.zeros(shape, dtype=bool)
    complete[:, CONTEXT:] = True
    assert not experiment.ssl_gaps(complete, np.random.default_rng(1)).any()


def test_bandit_can_probe_with_other_masks_than_it_trains_with():
    calls, probe_calls = [], []
    arms = {f"arm{i}": one_arm(i, calls) for i in range(5)}
    bandit = experiment.MaskBandit(
        arms,
        np.zeros((4, LENGTH, 1)),
        diffusion_steps=50,
        seed=0,
        probes=[one_arm(7, probe_calls)] * 5,
    )
    assert calls == [] and probe_calls == [7] * 5
    assert all(batch[2][0, :, 0].argmax() == 7 for batch in bandit.probe)
    assert len({id(batch[3]) for batch in bandit.probe}) == 5  # 5 noise draws
    with pytest.raises(ValueError):  # built in run(), like the plain bandit
        experiment.training_targets("bandit_target", "daily_block", 0.5)


def test_blocks_can_hide_a_fixed_share_of_observed_hours():
    rng = np.random.default_rng(0)
    available = rng.random((300, LENGTH, 1)) < 0.8
    available[0] = False
    available[0, 5:7] = True  # two observed hours: hide one, keep one
    recorded = available.any(axis=2).sum(axis=1)
    for share in (0.1, 0.5, 0.9):
        extra = experiment.hide_blocks(available, rng, block_hours=12, share=share)
        assert not (extra & ~available).any()
        assert extra.any(axis=(1, 2)).all()
        assert (available & ~extra).any(axis=(1, 2)).all()
        hidden = extra.any(axis=2).sum(axis=1)[1:] / recorded[1:]
        # The goal, bar a rare shortfall when overlapping blocks use up the
        # tries (about 1% of windows at 90% with 12-hour blocks).
        assert (hidden < share - 1e-9).mean() < 0.05
        assert share < hidden.mean() < share + 0.1  # overshoot under one block


def test_large_menu_crosses_mask_shapes_with_hide_shares():
    small = experiment.mask_arms("daily_block", 0.5)
    assert list(small) == ["random", "block3", "block12", "block24", "test"]
    arms = experiment.mask_arms("daily_block", 0.5, menu="large")
    assert len(arms) == 21 and list(arms)[-1] == "test"
    assert {"points10", "points90", "block3_50", "block24_75"} <= set(arms)
    available = np.ones((300, LENGTH, 1), dtype=bool)
    rng = np.random.default_rng(0)
    assert arms["points25"](available, rng).mean() == pytest.approx(0.25, abs=0.02)
    assert 0.75 < arms["block12_75"](available, rng).mean() < 0.85
    with pytest.raises(ValueError):
        experiment.mask_arms("daily_block", 0.5, menu="huge")

    daily = experiment.pattern_mask(available.shape, "daily_block", 0.5, None)
    mixed = experiment.training_targets("uniform", "daily_block", 0.5, menu="large")(
        np.ones((1200, LENGTH, 1), dtype=bool), np.random.default_rng(1)
    )
    is_test = (mixed == daily[:1]).all(axis=(1, 2))
    assert 0.02 < is_test.mean() < 0.09  # one of 21 masks


def test_exp3_rate_follows_auer_for_the_arms_and_picks():
    assert experiment.exp3_rate(5, 60) == pytest.approx(0.28, abs=0.01)
    assert experiment.exp3_rate(21, 180) == pytest.approx(0.45, abs=0.01)
    assert experiment.exp3_rate(100, 2) == 1.0


def interior_runs(hidden):
    """Lengths of the runs in (windows, hours) that touch neither end."""
    out = []
    for row in hidden.astype(int):
        edges = np.diff(np.concatenate([[0], row, [0]]))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        for first, end in zip(starts, ends, strict=True):
            if first > 0 and end < len(row):
                out.append(end - first)
    return np.array(out)


def test_heavy_pattern_hides_half_to_most_of_each_past_in_long_runs():
    rng = np.random.default_rng(0)
    hidden = experiment.pattern_mask((400, LENGTH, 1), "heavy", 0.5, rng)[..., 0]
    share = hidden[:, :CONTEXT].mean(axis=1)
    assert share.min() >= 0.5 and share.max() <= 0.8
    assert 0.6 < share.mean() < 0.75
    assert (hidden[:, CONTEXT:].mean(axis=1) <= 0.8).all()
    assert np.mean(interior_runs(hidden[:, :CONTEXT]) >= 6) > 0.95


def test_run_lengths_counts_each_run_of_missing_hours():
    missing = np.array([[0, 1, 1, 0, 1, 0, 0, 1, 1, 1]], dtype=bool)[..., None]
    assert sorted(experiment.run_lengths(missing).tolist()) == [1, 2, 3]


def test_csdi_random_hides_a_uniform_share_of_observed_points_only():
    rng = np.random.default_rng(1)
    available = rng.random((2000, LENGTH, 1)) < 0.4
    extra = experiment.hide_csdi(available, rng)
    assert not (extra & ~available).any()
    hidden, counts = extra.sum(axis=(1, 2)), available.sum(axis=(1, 2))
    assert (hidden >= 1).all() and (hidden <= counts - 1).all()
    assert abs((hidden / counts).mean() - 0.5) < 0.03
    assert (hidden / counts).min() < 0.05 and (hidden / counts).max() > 0.95


def test_historical_hides_observed_hours_that_another_window_misses():
    rng = np.random.default_rng(2)
    bank = experiment.pattern_mask((50, LENGTH, 1), "heavy", 0.5, rng)
    available = ~experiment.pattern_mask((300, LENGTH, 1), "heavy", 0.5, rng)
    extra = experiment.hide_historical(available, rng, bank=bank)
    assert not (extra & ~available).any()
    assert extra.any(axis=(1, 2)).all() and (available & ~extra).any(axis=(1, 2)).all()
    # Most hidden hours sit where some bank window has a gap, in long runs.
    assert np.mean(experiment.run_lengths(extra[:, 1:-1]) >= 3) > 0.5


def test_runs_follow_the_given_lengths_and_can_hide_a_fixed_share():
    rng = np.random.default_rng(3)
    available = np.ones((500, LENGTH, 1), dtype=bool)
    extra = experiment.hide_runs(available, rng, lengths=np.array([10]), share=0.5)
    share = extra.mean(axis=(1, 2))
    assert 0.5 <= share.mean() < 0.6
    sparse = experiment.hide_runs(available, rng, lengths=np.array([10]), share=0.15)
    inner = interior_runs(sparse[..., 0])
    assert inner.min() >= 10 and np.mean(inner == 10) > 0.6


def test_sparse_menu_and_masks():
    rng = np.random.default_rng(4)
    bank = experiment.pattern_mask((50, LENGTH, 1), "heavy", 0.5, rng)
    arms = experiment.sparse_arms(bank)
    assert len(arms) == 11 and list(arms)[-1] == "historical"
    assert {"points50", "runs90"} <= set(arms)
    available = ~experiment.pattern_mask((200, LENGTH, 1), "heavy", 0.5, rng)
    for kind in ("default", "csdi_random", "historical", "csdi_mix", "runs", "even"):
        extra = experiment.sparse_targets(kind, bank)(available, rng)
        assert not (extra & ~available).any(), kind
        assert extra.any(axis=(1, 2)).all(), kind
    with pytest.raises(ValueError):
        experiment.sparse_targets("bandit", bank)


def test_high_menu_keeps_only_the_high_shares():
    arms = experiment.mask_arms("daily_block", 0.5, menu="high")
    assert len(arms) == 13 and list(arms)[-1] == "test"
    assert not any(name.endswith(("10", "25")) for name in arms)


def test_bandit_probes_only_observed_points_of_gappy_windows():
    rng = np.random.default_rng(5)
    probe_missing = experiment.pattern_mask((20, LENGTH, 1), "heavy", 0.5, rng)
    bandit = experiment.MaskBandit(
        {"a": experiment.hide_csdi, "b": experiment.hide_csdi},
        rng.normal(size=(20, LENGTH, 1)),
        diffusion_steps=10,
        seed=0,
        probe_missing=probe_missing,
    )
    for _, missing, extra, *_ in bandit.probe:
        assert (missing == probe_missing).all()
        assert not (extra & probe_missing).any()


def test_imputer_networks_include_pristi_and_train():
    values = np.random.default_rng(6).normal(size=(8, 24, 1))
    missing = np.zeros_like(values, dtype=bool)
    config = experiment.TrainingConfig(diffusion_steps=5, device="cpu", batch_size=4)
    for name in ("sssd", "csdi", "pristi"):
        model = experiment.train_imputer(
            (values, missing),
            (values, missing),
            config=config,
            steps=2,
            seed=0,
            denoiser=experiment.NETWORKS[name],
        )
        assert isinstance(model, experiment.ImputationModel), name


def test_gappy_profiles_average_only_the_recorded_hours():
    rng = np.random.default_rng(0)
    shape, scaled = profile_series(3, 24 * 70, rng)
    windows = experiment.sample_windows(scaled, 24 * 35, 24 * 70, 80, rng)
    missing = experiment.heavy_mask(windows.values.shape, rng)
    windows.values[missing] = 1e6  # hidden values must never count
    profiles = experiment.gappy_profiles(
        windows, missing, clients=3, first_weekday=SUNDAY
    )
    np.testing.assert_allclose(profiles, shape)


def test_gappy_profiles_fall_back_to_the_clients_recorded_mean():
    hours = np.arange(LENGTH)
    windows = experiment.Windows(
        (hours % 24).astype(float)[None, :, None], np.array([0]), np.array([0])
    )
    missing = (hours % 24 == 5)[None, :, None]  # hour 5 is never recorded
    profiles = experiment.gappy_profiles(
        windows, missing, clients=2, first_weekday=SUNDAY
    )
    expected = np.arange(24.0)
    expected[5] = (expected.sum() - 5) / 23  # the client's mean recorded value
    np.testing.assert_allclose(profiles[0], [expected, expected])
    np.testing.assert_allclose(profiles[1], 0)  # a client with no windows


def test_sparse_arms_can_fill_the_difference_from_the_profile():
    rng = np.random.default_rng(0)
    _, scaled = profile_series(2, 24 * 70, rng)
    tools = tools_for(scaled, 24 * 35)
    tools.samplers = {"csdi_sparse": RecordingSampler()}
    windows = experiment.sample_windows(scaled, 24 * 35, 24 * 70, 4, rng)
    missing = experiment.missing_mask(windows.values.shape, "random", 0.5, rng)
    missing[:, CONTEXT:] = True
    windows.values[missing] = 100.0
    plain = experiment.fill_pasts(
        "csdi_sparse", windows, missing, tools, copies=2, seed=0
    )
    tools.residual = ("csdi_sparse",)
    fills = experiment.fill_pasts(
        "csdi_sparse", windows, missing, tools, copies=2, seed=0
    )
    hidden = np.broadcast_to(missing[:, None, :CONTEXT], fills.shape)
    profile = experiment.window_profiles(tools, windows)[:, None, :CONTEXT]
    # The recording sampler fills hidden entries with -1: a raw value of -1
    # without the profile, and 1 below the profile with it.
    np.testing.assert_allclose(plain[hidden], -1)
    np.testing.assert_allclose(
        fills[hidden], (np.broadcast_to(profile, fills.shape) - 1)[hidden]
    )
    truth = np.broadcast_to(windows.values[:, None, :CONTEXT], fills.shape)
    np.testing.assert_allclose(fills[~hidden], truth[~hidden])


def test_tiled_windows_cover_each_clients_period_from_midnight_without_overlap():
    hours = np.tile(np.arange(24 * 40, dtype=float), (2, 1))  # value = hour
    windows = experiment.tiled_windows(hours, 24 * 3 + 7, 24 * 30)
    assert (windows.starts % 24 == 0).all() and windows.starts.min() == 24 * 4
    assert windows.values.max() < 24 * 30
    for client in (0, 1):
        mine = windows.values[windows.clients == client, :, 0].ravel()
        assert len(np.unique(mine)) == len(mine)  # no hour twice
    np.testing.assert_array_equal(windows.values[:, 0, 0], windows.starts)


class ProfileChannelSampler:
    """Check that the profile arrives as a recorded second channel; fill -1."""

    def __init__(self, profile):
        self.profile = profile

    def sample(self, observed, *, factor, n_samples, dt, rng, mask=None, times=None):
        assert observed.shape[-1] == 2 and mask.shape == observed.shape
        assert not mask[..., 1].any()
        np.testing.assert_allclose(observed[..., 1], self.profile)
        assert (observed[..., 0][mask[..., 0]] == 0).all()
        draws = np.where(mask, -1.0, observed)
        return np.repeat(draws[:, None], n_samples, axis=1)


def test_profile_input_arms_see_the_profile_as_a_recorded_second_channel():
    rng = np.random.default_rng(0)
    _, scaled = profile_series(2, 24 * 70, rng)
    tools = tools_for(scaled, 24 * 35)
    windows = experiment.sample_windows(scaled, 24 * 35, 24 * 70, 4, rng)
    missing = experiment.missing_mask(windows.values.shape, "random", 0.5, rng)
    missing[:, CONTEXT:] = True
    truth = windows.values.copy()
    windows.values[missing] = 100.0
    profile = experiment.window_profiles(tools, windows)
    tools.samplers = {"csdi_profin": ProfileChannelSampler(profile[:, :CONTEXT, 0])}

    fills = experiment.fill_pasts(
        "csdi_profin", windows, missing, tools, copies=2, seed=0
    )

    assert fills.shape == (4, 2, CONTEXT, 1)
    hidden = np.broadcast_to(missing[:, None, :CONTEXT], fills.shape)
    np.testing.assert_allclose(fills[hidden], -1)
    recorded = np.broadcast_to(truth[:, None, :CONTEXT], fills.shape)
    np.testing.assert_allclose(fills[~hidden], recorded[~hidden])


def test_profile_input_training_masks_never_hide_the_profile_channel():
    available = np.ones((6, 48, 2), dtype=bool)
    targets = experiment.profile_channel_targets(experiment.hide_some)

    hidden = targets(available, np.random.default_rng(3))
    expected = experiment.hide_some(available[..., :1], np.random.default_rng(3))

    assert hidden.shape == (6, 48, 2)
    assert not hidden[..., 1].any()
    np.testing.assert_array_equal(hidden[..., :1], expected)
