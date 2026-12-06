"""Hourly air temperature at US weather stations that went from dense to sparse.

Run from the repository root:

    uv run python scripts/prepare_isd_temperature.py

Source: NOAA NCEI Integrated Surface Database, ISD-Lite format, from the NOAA
Open Data Dissemination bucket on AWS (s3://noaa-isd-pds). NOAA data there "are
open to the public and can be used as desired" with attribution requested; the
stations here are all in the US.

Each station had two years of near-complete hourly readings (95-100% of hours)
and, one to two years later, two years with real gaps (51-92% of hours, no
hiding by us). The gaps are the station's own: missing reports, part-time
operation, outages. Stations were found by scanning NOAA's monthly inventory
for drops in report counts and checking the hourly files.

To put the stations on one time axis, each row is a relative calendar of four
365-day years (29 February dropped): [dense 1, dense 2, sparse 1, sparse 2],
labelled 2001-2004. The real years of each row are in config. Saves
data/isd_temperature_hourly.npz with:

- values: (stations, 4 * 8760) hourly air temperature (deg C); NaN where the
  station has no reading
- start: "2001-01-01T00:00:00", the start of the relative calendar (UTC hours)
- stations: "USAF-WBAN NAME, STATE" of each row
- config: JSON with the source, the real years and the observed share per year

With --set neighbors it saves data/isd_neighbors_hourly.npz: values of shape
(11, 4, 4 * 8760), each dense-to-sparse station (row 0) with its three nearest
US stations (within 150 km) that recorded at least 90% of hours in each of the
same four years, on the same relative calendar; stations is (11, 4).

With --set part_time it saves data/isd_parttime_hourly.npz instead: three
Naval Air Stations that only report part of each day (nights are mostly
missing), 50-61% of hours recorded in 2003-2005, on the real calendar from
2003-01-01 (365-day years, 29 February 2004 dropped). Data that are sparse
throughout, with no dense period.
"""

import argparse
import gzip
import json
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

URL = "https://noaa-isd-pds.s3.amazonaws.com/isd-lite/data/{year}/{station}-{year}.gz"
CITATION = (
    "NOAA National Centers for Environmental Information, Integrated Surface "
    "Database (ISD), ISD-Lite hourly data, via NOAA Open Data Dissemination "
    "(s3://noaa-isd-pds)"
)
HOURS = 365 * 24
# station: (name, [dense year 1, dense year 2, sparse year 1, sparse year 2])
STATIONS = {
    "722312-03908": ("HAMMOND MUNICIPAL AIRPORT, LA", [2018, 2019, 2021, 2022]),
    "722178-53953": ("ROBERT S KERR AIRPORT, OK", [2006, 2007, 2008, 2009]),
    "725348-04831": ("LEWIS UNIVERSITY AIRPORT, IL", [2019, 2020, 2022, 2023]),
    "720671-00248": ("JESUP WAYNE COUNTY AIRPORT, GA", [2015, 2016, 2017, 2018]),
    "720258-04997": ("ISEDOR IVERSON AIRPORT, MN", [2017, 2018, 2020, 2021]),
    "720522-00443": ("DUBOIS MUNICIPAL AIRPORT, WY", [2019, 2020, 2022, 2023]),
    "726547-04931": ("GLENWOOD MUNICIPAL AIRPORT, MN", [2018, 2019, 2020, 2021]),
    "722895-23243": ("LOMPOC AIRPORT, CA", [2013, 2014, 2016, 2017]),
    "722093-04878": ("GRAYLING ARMY AIRFIELD, MI", [2015, 2016, 2018, 2019]),
    "726487-94896": (
        "MENOMINEE-MARINETTE TWIN CO AIRPORT, MI",
        [2013, 2014, 2016, 2017],
    ),
    "724459-53931": ("LEE C FINE MEMORIAL AIRPORT, MO", [2013, 2014, 2016, 2017]),
}
# dense-to-sparse station: its three nearest stations with >= 90% of hours
# recorded in each of its four years (nearest first; 11-107 km away)
NEIGHBORS = {
    "722312-03908": ["722310-12916", "722330-53865", "721046-00460"],
    "722178-53953": ["723440-13964", "723556-93953", "722199-53956"],
    "725348-04831": ["725345-14834", "725340-14819", "725305-94892"],
    "720671-00248": ["722090-03875", "722136-53883", "723160-13870"],
    "720258-04997": ["727449-04954", "726558-04914", "726555-94938"],
    "720522-00443": ["999999-04131", "720345-94086", "725776-24166"],
    "726547-04931": ["726557-14910", "720386-00125", "726553-04951"],
    "722895-23243": ["723930-93214", "723940-23273", "999999-53152"],
    "722093-04878": ["999999-54854", "726380-94814", "725407-04854"],
    "726487-94896": ["726458-04824", "726480-94853", "720589-00185"],
    "724459-53931": ["724457-03938", "724458-03963", "724420-13997"],
}
PART_TIME = {
    "724885-93102": ("FALLON NAS, NV", [2003, 2004, 2005]),
    "747020-23110": ("LEMOORE NAS, CA", [2003, 2004, 2005]),
    "722345-03866": ("MERIDIAN NAS/MCCAIN FIELD, MS", [2003, 2004, 2005]),
}
SETS = {
    "dense_to_sparse": (
        STATIONS,
        "2001-01-01T00:00:00",
        "relative: 2001-2004 = dense 1, dense 2, sparse 1, sparse 2",
        Path("data/isd_temperature_hourly.npz"),
    ),
    "neighbors": (
        STATIONS,
        "2001-01-01T00:00:00",
        "relative: 2001-2004 = dense 1, dense 2, sparse 1, sparse 2",
        Path("data/isd_neighbors_hourly.npz"),
    ),
    "part_time": (
        PART_TIME,
        "2003-01-01T00:00:00",
        "real: 2003-2005, 365-day years (29 February 2004 dropped)",
        Path("data/isd_parttime_hourly.npz"),
    ),
}


def read_year(path: Path, year: int) -> np.ndarray:
    """(8760,) temperatures at each UTC hour of year; NaN where unreported.

    ISD-Lite lines are "year month day hour temperature*10 ...", -9999 missing.
    29 February is dropped so every year has 365 days.
    """
    values = np.full(HOURS, np.nan)
    start = datetime(year, 1, 1)
    with gzip.open(path, "rt") as handle:
        for line in handle:
            fields = line.split()
            y, m, d, h, temperature = (int(field) for field in fields[:5])
            if temperature == -9999 or (m == 2 and d == 29) or y != year:
                continue
            index = int((datetime(y, m, d, h) - start).total_seconds() // 3600)
            if year % 4 == 0 and m > 2:
                index -= 24
            values[index] = temperature / 10
    return values


def fetch(raw: Path, station: str, year: int) -> np.ndarray:
    """One station-year from raw/, downloading it from NOAA first if missing."""
    path = raw / f"{station}-{year}.gz"
    if not path.exists():
        url = URL.format(year=year, station=station)
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    return read_year(path, year)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=Path("data/raw/isd/lite"))
    parser.add_argument("--set", choices=tuple(SETS), default="dense_to_sparse")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stations, start, calendar, default_output = SETS[args.set]
    args.output = args.output or default_output
    args.raw.mkdir(parents=True, exist_ok=True)
    rows, names, years, observed = [], [], {}, {}
    for station, (name, station_years) in stations.items():
        group = [station] + (NEIGHBORS[station] if args.set == "neighbors" else [])
        series = []
        for member in group:
            parts = [fetch(args.raw, member, year) for year in station_years]
            series.append(np.concatenate(parts))
            observed[member] = [round(float(np.mean(~np.isnan(p))), 3) for p in parts]
            print(member, station_years, "observed share", observed[member])
        rows.append(series[0] if args.set != "neighbors" else np.stack(series))
        names.append(f"{station} {name}" if args.set != "neighbors" else group)
        years[station] = station_years
    config = {
        "source": CITATION,
        "license": "NOAA open data (NODD): open to the public, attribution requested",
        "units": "deg C, hourly (UTC), ISD-Lite air temperature",
        "calendar": calendar,
        "years": years,
        "observed_share_by_year": observed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        values=np.stack(rows),
        start=np.array(start),
        stations=np.array(names),
        config=np.array(json.dumps(config)),
    )
    print(f"saved {args.output}: values {np.stack(rows).shape}")


if __name__ == "__main__":
    main()
