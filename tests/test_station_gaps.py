"""Group windows, real gap shapes, and leak checks for run_station_gaps.py."""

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
    "run_station_gaps", SCRIPTS / "run_station_gaps.py"
)
experiment = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(experiment)

CONTEXT, LENGTH = experiment.CONTEXT, experiment.LENGTH
MONDAY = 0


def make_data(seed=0, groups=3, sites=3, days=40):
    """Rows grouped in threes; each group's first station loses most mornings."""
    rng = np.random.default_rng(seed)
    flat = rng.normal(size=(groups * sites, 24 * days))
    hours = np.arange(24 * days)
    flat[::sites, (hours % 24 < 9) & (hours // 24 % 2 == 0)] = np.nan
    flat[1, 24 * 3 : 24 * 4] = np.nan  # a neighbour misses one day
    return flat, np.arange(groups * sites).reshape(groups, sites)


def test_dense_windows_pick_any_fully_recorded_station_as_target():
    flat, groups = make_data()
    windows = experiment.group_windows(
        flat, groups, 0, flat.shape[1], 60, np.random.default_rng(0)
    )
    assert windows.values.shape == (60, LENGTH, 3)
    assert not np.isnan(windows.target()).any()
    assert len(set(windows.targets)) > 1
    for row in range(len(windows)):
        members, start = windows.rows[row], windows.starts[row]
        np.testing.assert_array_equal(
            windows.values[row], flat[members, start : start + LENGTH].T
        )
    view = windows.view()
    np.testing.assert_array_equal(
        view.clients, windows.rows[np.arange(60), windows.targets]
    )


def test_gappy_windows_target_the_sparse_station_within_the_limits():
    flat, groups = make_data()
    windows = experiment.group_windows(
        flat, groups, 0, flat.shape[1], 20, np.random.default_rng(0), gappy=True
    )
    assert (windows.targets == 0).all()
    recorded = ~np.isnan(windows.target()[..., 0])
    low, high = experiment.NATURAL_PAST
    past = recorded[:, :CONTEXT].mean(axis=1)
    assert ((past >= low) & (past <= high)).all()
    assert (recorded[:, CONTEXT:].mean(axis=1) >= experiment.NATURAL_FUTURE).all()


def test_real_gaps_go_on_the_target_past_only():
    flat, groups = make_data()
    windows = experiment.group_windows(
        flat, groups, 0, flat.shape[1], 30, np.random.default_rng(1)
    )
    bank = np.zeros((2, LENGTH, 1), dtype=bool)
    bank[:, 10:20] = True
    bank[:, CONTEXT + 2] = True  # a future gap is never copied
    hidden = experiment.with_real_gaps(windows, bank, np.random.default_rng(0))
    target = windows.target(hidden)[..., 0]
    assert target[:, 10:20].all() and not target[:, CONTEXT:].any()
    assert target.sum() == 30 * 10
    others = np.ones_like(hidden, dtype=bool)
    others[np.arange(30), :, windows.targets] = False
    np.testing.assert_array_equal(hidden[others], np.isnan(windows.values)[others])


def test_real_gap_targets_hide_a_shape_at_one_station_in_about_half():
    bank = np.zeros((3, CONTEXT, 1), dtype=bool)
    bank[:, -12:] = True
    available = np.ones((400, CONTEXT, 4), dtype=bool)
    available[:, :, 3] = False  # an unrecorded station never gets a target
    extra = experiment.real_gap_targets(bank)(available, np.random.default_rng(0))
    assert not (extra & ~available).any()
    shaped = (extra.sum(axis=(1, 2)) == 12) & extra[:, -12:].all(axis=1).any(axis=1)
    assert 0.25 < shaped.mean() < 0.6
    assert extra.any(axis=(1, 2)).all()


class RecordingSampler:
    """Fill hidden entries with -1 and check that hidden inputs are zero."""

    def sample(self, observed, *, factor, n_samples, dt, rng, mask=None, times=None):
        assert (observed[mask] == 0).all()
        return np.repeat(np.where(mask, -1.0, observed)[:, None], n_samples, axis=1)


@pytest.mark.parametrize(
    "arm", ["linear", "profile", "neighbors", "sssd_single", "sssd_multi", "grud"]
)
def test_fills_never_use_hidden_target_hours(arm):
    flat, groups = make_data()
    windows = experiment.group_windows(
        flat, groups, 0, flat.shape[1], 8, np.random.default_rng(2), gappy=True
    )
    profiles = np.nan_to_num(experiment.daily_profiles(flat, flat.shape[1], MONDAY))
    tools = experiment.Tools(profiles, MONDAY)
    tools.samplers = {
        "sssd_single": RecordingSampler(),
        "sssd_multi": RecordingSampler(),
    }
    hidden = np.isnan(windows.values)
    hidden[:, CONTEXT:] = True
    windows.values = np.nan_to_num(windows.values)
    check = experiment.check_gaps(windows.target(hidden))
    hidden = experiment.put_on_target(hidden, windows, check[..., 0])
    truth = windows.target()[:, :CONTEXT].copy()
    target_hidden = windows.target(hidden)[..., 0]
    rows = np.arange(len(windows))[:, None]
    column = windows.values[rows, :, windows.targets[:, None]]
    windows.values[rows, :, windows.targets[:, None]] = np.where(
        target_hidden[:, None, :], 100.0, column
    )
    fills = experiment.fill_target(arm, windows, hidden, tools, copies=3, seed=0)
    seen = np.broadcast_to(~target_hidden[:, None, :CONTEXT, None], fills.shape)
    np.testing.assert_allclose(
        fills[seen], np.broadcast_to(truth[:, None], fills.shape)[seen]
    )
    assert (np.abs(fills[~seen]) < 50).all()
