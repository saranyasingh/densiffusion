"""Windows, outages, the neighbour fill, and leak checks for run_station_outage.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_spec = importlib.util.spec_from_file_location(
    "run_station_outage", SCRIPTS / "run_station_outage.py"
)
experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(experiment)

CONTEXT, LENGTH, HORIZON = experiment.CONTEXT, experiment.LENGTH, experiment.HORIZON
SUNDAY = 6


def make_windows(count=6, sites=4, seed=0):
    rng = np.random.default_rng(seed)
    scaled = rng.normal(size=(sites, 24 * 30))
    scaled[1, 24 * 5 : 24 * 25] = np.nan  # site 1 is unrecorded for most days
    windows = experiment.station_windows(scaled, 0, 24 * 30, count, rng)
    return scaled, windows


def test_windows_hold_every_site_and_a_fully_recorded_target():
    scaled, windows = make_windows(count=40)
    assert windows.values.shape == (40, LENGTH, 4)
    assert not np.isnan(windows.target()).any()
    assert (windows.starts % 24 == 0).all()
    for row in range(len(windows)):
        start = windows.starts[row]
        np.testing.assert_array_equal(
            windows.values[row], scaled[:, start : start + LENGTH].T
        )


def test_outage_hides_only_the_target_before_the_forecast():
    _, windows = make_windows()
    hidden = experiment.outage_mask(windows, 6, hide_future=False)
    target = windows.target(hidden)[..., 0]
    np.testing.assert_array_equal(
        np.flatnonzero(target[0]), np.arange(CONTEXT - 6, CONTEXT)
    )
    others = np.ones(4, dtype=bool)
    others[windows.targets[0]] = False
    np.testing.assert_array_equal(
        hidden[0][:, others], np.isnan(windows.values[0][:, others])
    )
    assert experiment.outage_mask(windows, 6, hide_future=True)[:, CONTEXT:].all()


def test_neighbor_fill_is_exact_when_the_target_tracks_the_others():
    rng = np.random.default_rng(1)
    shared = rng.normal(size=(5, LENGTH))
    values = np.repeat(shared[:, :, None], 3, axis=2)
    values[:, :, 0] += 2.5  # site 0 sits 2.5 above the others
    windows = experiment.Windows(values, np.zeros(5, dtype=int), np.zeros(5, int))
    hidden = experiment.outage_mask(windows, 12, hide_future=True)
    fill = experiment.neighbor_fill(windows, hidden)
    np.testing.assert_allclose(fill[:, 0, :, 0], values[:, :CONTEXT, 0])


class RecordingSampler:
    """Fill hidden entries with -1 and check that hidden inputs are zero."""

    def sample(self, observed, *, factor, n_samples, dt, rng, mask=None, times=None):
        assert (observed[mask] == 0).all()
        return np.repeat(np.where(mask, -1.0, observed)[:, None], n_samples, axis=1)


@pytest.mark.parametrize(
    "arm", ["linear", "profile", "neighbors", "sssd_single", "sssd_multi", "grud"]
)
def test_fills_never_use_the_hidden_target_hours(arm):
    scaled, windows = make_windows(count=8)
    profiles = experiment.daily_profiles(scaled, 24 * 30, SUNDAY)
    tools = experiment.Tools(np.nan_to_num(profiles), SUNDAY)
    tools.samplers = {
        "sssd_single": RecordingSampler(),
        "sssd_multi": RecordingSampler(),
    }
    hidden = experiment.outage_mask(windows, 24, hide_future=True)
    truth = windows.target()[:, :CONTEXT].copy()
    rows = np.arange(len(windows))[:, None]
    windows.values[rows, :, windows.targets[:, None]] = np.where(
        windows.target(hidden)[..., 0][:, None, :],
        100.0,
        windows.values[rows, :, windows.targets[:, None]],
    )
    fills = experiment.fill_target(arm, windows, hidden, tools, copies=3, seed=0)
    copies = 3 if arm.startswith("sssd") else 1
    assert fills.shape == (8, copies, CONTEXT, 1)
    seen = np.broadcast_to(~windows.target(hidden)[:, None, :CONTEXT], fills.shape)
    np.testing.assert_allclose(
        fills[seen], np.broadcast_to(truth[:, None], fills.shape)[seen]
    )
    assert (np.abs(fills[~seen]) < 50).all()


def test_outage_targets_hide_one_site_block_in_about_half_the_windows():
    available = np.ones((400, CONTEXT, 5), dtype=bool)
    available[:, :, 4] = False  # an unrecorded site can never be a target
    extra = experiment.outage_targets(12)(available, np.random.default_rng(0))
    assert not (extra & ~available).any()
    block = extra[:, CONTEXT - 12 :].all(axis=1).sum(axis=1) == 1
    only_block = extra.sum(axis=(1, 2)) == 12
    assert 0.3 < (block & only_block).mean() < 0.6
    assert extra.any(axis=(1, 2)).all()


def test_multi_gru_draws_have_the_forecast_shape():
    _, windows = make_windows(count=5)
    hidden = experiment.outage_mask(windows, 24, hide_future=True)
    inputs = experiment.multi_inputs(windows, hidden)
    assert inputs.shape == (5, CONTEXT, 8) and np.isfinite(inputs).all()
    model = experiment.MultiGRU(4, hidden=8, layers=1)
    samples = experiment.draws(model, inputs[:, None], n_draws=3, seed=0)
    assert samples.shape == (5, 3, HORIZON, 1)
