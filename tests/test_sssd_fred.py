"""Window and baseline checks for scripts/run_sssd_fred.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))  # the script imports its sibling helpers
_spec = importlib.util.spec_from_file_location(
    "run_sssd_fred", SCRIPTS / "run_sssd_fred.py"
)
experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(experiment)


def random_walks(n_series=2, length=1500, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(size=(n_series, length)) * 0.01, axis=1)


def test_model_sees_every_second_day_and_test_windows_do_not_overlap():
    windows = experiment.fred_windows(random_walks(), train_stride=5)
    coarse = experiment.CONTEXT + experiment.HORIZON
    for name in ("train", "validation", "test"):
        assert windows[name].shape[1:] == (coarse, 1)
        np.testing.assert_array_equal(windows[name][:, 0], 0)
    daily = windows["test_daily"]
    assert daily.shape[1:] == ((coarse - 1) * 2 + 1, 1)
    np.testing.assert_array_equal(windows["test"], daily[:, ::2])
    for series in np.unique(windows["test_series"]):
        starts = windows["test_times"][windows["test_series"] == series, 0]
        assert (np.diff(starts) >= daily.shape[1]).all()


def test_limit_caps_every_split():
    windows = experiment.fred_windows(random_walks(), train_stride=5, limit=7)
    for name in ("train", "validation", "test", "test_daily"):
        assert len(windows[name]) <= 7
    assert len(windows["test_series"]) == len(windows["test"])


def test_last_value_forecast_repeats_the_last_past_point():
    past = np.arange(12.0).reshape(2, 6, 1)
    forecast = experiment.last_value_forecast(past, horizon=3)
    assert forecast.shape == (2, 1, 3, 1)
    np.testing.assert_array_equal(forecast[:, 0, :, 0], [[5, 5, 5], [11, 11, 11]])


def test_linear_fills_put_midpoints_between_observations():
    coarse = np.array([[0.0, 2.0, 6.0]])[..., None]
    fills = experiment.linear_fills(coarse)
    assert fills.shape == (1, 1, 5, 1)
    np.testing.assert_array_equal(fills[0, 0, :, 0], [0, 1, 2, 4, 6])


class RecordingSampler:
    """Fill hidden entries with their position index; record every call."""

    def __init__(self):
        self.calls = []

    def sample(self, observed, *, factor, n_samples, dt, rng, mask=None, times=None):
        self.calls.append({"observed": observed.copy(), "mask": mask})
        batch, steps, channels = observed.shape
        length = (steps - 1) * factor + 1
        index = np.arange(length, dtype=float)[None, None, :, None]
        draws = np.broadcast_to(index, (batch, n_samples, length, channels)).copy()
        if mask is None:
            draws[:, :, ::factor] = observed[:, None]
        else:
            draws = np.where(mask[:, None], draws, observed[:, None])
        return draws


@pytest.mark.parametrize("levels", [1, 2])
def test_past_only_windows_densify_the_past_and_keep_the_real_future(levels):
    context, horizon = experiment.CONTEXT, experiment.HORIZON
    values = np.random.default_rng(0).normal(size=(3, context + horizon, 1))
    sampler = RecordingSampler()
    windows = experiment.past_only_windows(
        values, sampler, levels=levels, dt=2.0, seed=0
    )
    fine_past = (context - 1) * 2**levels + 1
    assert windows.shape == (3, fine_past + horizon, 1)
    np.testing.assert_array_equal(
        windows[:, : fine_past : 2**levels], values[:, :context]
    )
    np.testing.assert_array_equal(windows[:, fine_past:], values[:, context:])
    assert sampler.calls[0]["observed"].shape[1] == context  # the past only


@pytest.mark.parametrize("levels", [1, 2])
def test_past_only_forecasts_cover_only_the_observed_future(levels):
    context, horizon = experiment.CONTEXT, experiment.HORIZON
    past = np.random.default_rng(1).normal(size=(2, context, 1)) + 10
    densifier, forecaster = RecordingSampler(), RecordingSampler()
    samples = experiment.forecast_past_only(
        past,
        densifier,
        forecaster,
        levels=levels,
        n_histories=3,
        n_futures=4,
        dt=2.0,
        seed=0,
    )
    assert samples.shape == (2, 12, horizon, 1)
    for call in densifier.calls:
        assert call["observed"].shape[1] <= (context - 1) * 2 ** (levels - 1) + 1
    (call,) = forecaster.calls
    fine_past = (context - 1) * 2**levels + 1
    assert call["observed"].shape == (6, fine_past + horizon, 1)
    mask = call["mask"][0, :, 0]
    assert not mask[:fine_past].any() and mask[fine_past:].all()
    assert (call["observed"][:, fine_past:] == 0).all()
    expected = np.arange(fine_past, fine_past + horizon, dtype=float)
    np.testing.assert_array_equal(samples[0, 0, :, 0], expected)


def test_arms_are_validated():
    assert experiment.parse_arms("direct, past_only_x2") == ["direct", "past_only_x2"]
    with pytest.raises(ValueError, match="past_only_x8"):
        experiment.parse_arms("direct,past_only_x8")
