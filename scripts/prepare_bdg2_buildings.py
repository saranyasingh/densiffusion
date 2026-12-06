"""Save Building Data Genome 2 whole-building electricity meters as hourly series.

Run from the repository root:

    uv run python scripts/prepare_bdg2_buildings.py [--source <electricity_cleaned.csv>]

Source: the Building Data Genome Project 2, v1.0 (Miller, C. et al. (2020), "The
Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy
Predictor III competition", Scientific Data 7, 368; MIT licence in
github.com/buds-lab/building-data-genome-project-2). The cleaned electricity
file already turns zeros and screened outliers into blanks. Without --source it
is downloaded (177 MB) into data/raw/bdg2/.

Hourly meters from 2016-01-01 to 2017-12-31 (17,544 hours). The periods match
run_dense_history.py's "buildings" dataset: dense history 2016-01-01 to
2017-03-01, sparse recent March to August 2017, test September to December
2017. Only meters recorded in at least --least-recorded of the dense-history
hours and of the test hours are kept, and only if their most common
dense-history reading covers at most --most-common of those hours (this drops
flat, stuck and very coarse meters).

Saves data/bdg2_buildings_hourly.npz with:

- values: (meters, hours) float32 meter readings (kWh); NaN where unrecorded
- start: ISO time at which the first hour begins (2016-01-01T00:00:00)
- meters: each row's building id (site_type_name)
- config: JSON with the source, licence, periods and recorded shares
"""

import argparse
import csv
import json
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

URL = (
    "https://media.githubusercontent.com/media/buds-lab/"
    "building-data-genome-project-2/v1.0/data/meters/cleaned/electricity_cleaned.csv"
)
CITATION = (
    "Miller, C. et al. (2020). The Building Data Genome Project 2, energy meter "
    "data from the ASHRAE Great Energy Predictor III competition. Scientific "
    "Data 7, 368. https://doi.org/10.5281/zenodo.3887306"
)
START = datetime(2016, 1, 1)
HISTORY_END = datetime(2017, 3, 1)
TEST_START = datetime(2017, 9, 1)
END = datetime(2018, 1, 1)


def hour(when: datetime) -> int:
    return int((when - START).total_seconds() // 3600)


def choose_meters(
    path: Path,
    *,
    history: tuple[int, int],
    test: tuple[int, int],
    least_recorded: float,
    most_common: float = 1.0,
) -> tuple[np.ndarray, list[str], str]:
    """(meters, hours) values, names and ISO start of the meters recorded in at
    least least_recorded of the history hours and of the test hours, whose most
    common history reading covers at most most_common of their recorded history
    hours (dropping stuck, flat or very coarse meters)."""
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        names = next(reader)[1:]
        stamps, rows = [], []
        for line in reader:
            stamps.append(line[0])
            rows.append([float(cell) if cell else np.nan for cell in line[1:]])
    values = np.array(rows, dtype=float).T
    recorded = ~np.isnan(values)
    keep = (recorded[:, slice(*history)].mean(axis=1) >= least_recorded) & (
        recorded[:, slice(*test)].mean(axis=1) >= least_recorded
    )
    for row, past in enumerate(values[:, slice(*history)]):
        readings = past[~np.isnan(past)]
        if keep[row] and np.unique(readings, return_counts=True)[1].max() > (
            most_common * len(readings)
        ):
            keep[row] = False
    start = datetime.fromisoformat(stamps[0]).isoformat()
    kept = [name for name, chosen in zip(names, keep, strict=True) if chosen]
    return values[keep], kept, start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, help="electricity_cleaned.csv")
    parser.add_argument(
        "--output", type=Path, default=Path("data/bdg2_buildings_hourly.npz")
    )
    parser.add_argument("--least-recorded", type=float, default=0.98)
    parser.add_argument(
        "--most-common",
        type=float,
        default=0.2,
        help="drop meters whose most common history reading covers more than this",
    )
    args = parser.parse_args()
    source = args.source or Path("data/raw/bdg2/electricity_cleaned.csv")
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, source)
    history, test = (0, hour(HISTORY_END)), (hour(TEST_START), hour(END))
    values, meters, start = choose_meters(
        source,
        history=history,
        test=test,
        least_recorded=args.least_recorded,
        most_common=args.most_common,
    )
    if values.shape[1] != hour(END) or start != START.isoformat():
        raise SystemExit(f"Unexpected hours: {values.shape[1]} from {start}")
    recorded = ~np.isnan(values)
    config = {
        "source": URL,
        "citation": CITATION,
        "license": "MIT (repository licence)",
        "units": "kWh per hour",
        "history_end": HISTORY_END.isoformat(),
        "test_start": TEST_START.isoformat(),
        "least_recorded": args.least_recorded,
        "most_common": args.most_common,
        "recorded_share": {
            "history": float(recorded[:, slice(*history)].mean()),
            "recent": float(recorded[:, history[1] : test[0]].mean()),
            "test": float(recorded[:, slice(*test)].mean()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        values=values.astype(np.float32),
        start=start,
        meters=np.array(meters),
        config=json.dumps(config),
    )
    print(
        f"saved {args.output}: {len(meters)} meters x {values.shape[1]} hours; {config}"
    )


if __name__ == "__main__":
    main()
