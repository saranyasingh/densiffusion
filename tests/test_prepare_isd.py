"""Reading NOAA ISD-Lite station-years in scripts/prepare_isd_temperature.py."""

import gzip
import importlib.util
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).parents[1] / "scripts"
_spec = importlib.util.spec_from_file_location(
    "prepare_isd_temperature", SCRIPTS / "prepare_isd_temperature.py"
)
prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare)


def write(path, lines):
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join(lines) + "\n")


def test_read_year_places_hours_drops_leap_day_and_missing(tmp_path):
    path = tmp_path / "station-2004.gz"
    write(
        path,
        [
            "2004 01 01 00   125   -11 10110     0     0     7 -9999 -9999",
            "2004 01 01 05 -9999   -11 10110     0     0     7 -9999 -9999",
            "2004 02 29 12    50   -11 10110     0     0     7 -9999 -9999",
            "2004 03 01 00   -33   -11 10110     0     0     7 -9999 -9999",
            "2004 12 31 23   210   -11 10110     0     0     7 -9999 -9999",
        ],
    )
    values = prepare.read_year(path, 2004)
    assert values.shape == (365 * 24,)
    assert values[0] == 12.5
    assert values[24 * 59] == -3.3  # 1 March is day 60 once 29 February is dropped
    assert values[-1] == 21.0
    assert np.isfinite(values).sum() == 3  # missing reading and 29 February skipped
