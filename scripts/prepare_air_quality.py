"""Download UCI Beijing Multi-Site Air Quality and save one hourly series per station.

Run from the repository root:

    uv run python scripts/prepare_air_quality.py

Downloads the archive (CC BY 4.0; Chen, S. (2017), Beijing Multi-Site Air
Quality, UCI Machine Learning Repository, https://doi.org/10.24432/C5RK5G) into
data/raw/air_quality/ and saves data/air_quality_hourly.npz with:

- values: (stations, hours) hourly --variable (default PM2.5, ug/m^3); NaN
  where the source has no reading
- start: ISO time at which the first hour begins (2013-03-01T00:00:00)
- stations: name of each row's monitoring site
- config: JSON with the source, license, units, and missing share per station

The 12 sites report every hour from 2013-03-01 to 2017-02-28 (35,064 hours).
"""

import argparse
import csv
import io
import json
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

URL = (
    "https://archive.ics.uci.edu/static/public/501/"
    "beijing+multi+site+air+quality+data.zip"
)
CITATION = (
    "Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine "
    "Learning Repository. https://doi.org/10.24432/C5RK5G"
)
START = datetime(2013, 3, 1)


def read_station_files(archive: bytes) -> dict[str, list[dict]]:
    """Rows of every station CSV inside the archive's inner zip, by station."""
    outer = zipfile.ZipFile(io.BytesIO(archive))
    inner_name = next(n for n in outer.namelist() if n.endswith(".zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    stations = {}
    for name in sorted(inner.namelist()):
        if not name.endswith(".csv") or "__MACOSX" in name:
            continue
        rows = list(csv.DictReader(io.StringIO(inner.read(name).decode())))
        stations[rows[0]["station"]] = rows
    return stations


def hourly(rows: list[dict], variable: str, hours: int) -> np.ndarray:
    """(hours,) values at each hour since START; NaN where missing."""
    values = np.full(hours, np.nan)
    for row in rows:
        moment = datetime(
            int(row["year"]), int(row["month"]), int(row["day"]), int(row["hour"])
        )
        index = int((moment - START).total_seconds() // 3600)
        if 0 <= index < hours and row[variable] not in ("", "NA"):
            values[index] = float(row[variable])
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variable", default="PM2.5")
    parser.add_argument("--raw", type=Path, default=Path("data/raw/air_quality"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/air_quality_hourly.npz")
    )
    args = parser.parse_args()
    archive_path = args.raw / "beijing_air_quality.zip"
    if not archive_path.exists():
        args.raw.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as response:
            archive_path.write_bytes(response.read())
    stations = read_station_files(archive_path.read_bytes())
    hours = int((datetime(2017, 3, 1) - START).total_seconds() // 3600)
    values = np.stack(
        [hourly(rows, args.variable, hours) for rows in stations.values()]
    )
    missing = {
        name: float(np.isnan(row).mean())
        for name, row in zip(stations, values, strict=True)
    }
    config = {
        "source": CITATION,
        "license": "CC BY 4.0",
        "url": URL,
        "variable": args.variable,
        "units": "ug/m^3" if args.variable in ("PM2.5", "PM10") else "see source",
        "missing_share": missing,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        values=values,
        start=START.isoformat(),
        stations=np.array(list(stations)),
        config=json.dumps(config),
    )
    print(f"saved {args.output}: {values.shape}, missing {np.isnan(values).mean():.2%}")


if __name__ == "__main__":
    main()
