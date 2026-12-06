"""Choosing Building Data Genome 2 meters in scripts/prepare_bdg2_buildings.py."""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).parents[1] / "scripts"
_spec = importlib.util.spec_from_file_location(
    "prepare_bdg2_buildings", SCRIPTS / "prepare_bdg2_buildings.py"
)
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)


def write_csv(path, hours, columns):
    stamps = [
        f"2016-01-01 {h:02d}:00:00" if h < 24 else f"2016-01-02 {h - 24:02d}:00:00"
        for h in range(hours)
    ]
    lines = ["timestamp," + ",".join(columns)]
    for row, stamp in enumerate(stamps):
        cells = [columns[name][row] for name in columns]
        lines.append(
            stamp + "," + ",".join("" if np.isnan(v) else str(v) for v in cells)
        )
    path.write_text("\n".join(lines) + "\n")


def test_keeps_only_meters_recorded_enough_in_both_periods(tmp_path):
    hours = 48
    full = np.arange(hours, dtype=float) + 1
    gappy_history = full.copy()
    gappy_history[:10] = np.nan  # 10 of the first 24 hours missing
    gappy_test = full.copy()
    gappy_test[30:40] = np.nan  # 10 of the last 24 hours missing
    path = tmp_path / "meters.csv"
    write_csv(path, hours, {"a": full, "b": gappy_history, "c": gappy_test})

    values, names, start = prepare.choose_meters(
        path, history=(0, 24), test=(24, 48), least_recorded=0.9
    )

    assert names == ["a"]
    assert start == "2016-01-01T00:00:00"
    np.testing.assert_array_equal(values[0], full)


def test_unrecorded_hours_stay_nan_in_kept_meters(tmp_path):
    hours = 48
    one_gap = np.arange(hours, dtype=float) + 1
    one_gap[5] = np.nan
    path = tmp_path / "meters.csv"
    write_csv(path, hours, {"a": one_gap})

    values, names, _ = prepare.choose_meters(
        path, history=(0, 24), test=(24, 48), least_recorded=0.9
    )

    assert names == ["a"]
    assert np.isnan(values[0, 5]) and np.isfinite(np.delete(values[0], 5)).all()


def test_drops_stuck_meters_whose_most_common_reading_dominates_the_history(tmp_path):
    hours = 48
    varied = np.arange(hours, dtype=float) + 1
    stuck = varied.copy()
    stuck[:12] = 7.0  # half the history hours read exactly 7
    path = tmp_path / "meters.csv"
    write_csv(path, hours, {"a": varied, "b": stuck})

    values, names, _ = prepare.choose_meters(
        path, history=(0, 24), test=(24, 48), least_recorded=0.9, most_common=0.2
    )

    assert names == ["a"]
