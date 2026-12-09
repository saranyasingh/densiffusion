"""Download Beijing multi-site air quality and save PM2.5 NPZ (natural missing).

Source (UCI): https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
Chen (2017); Zhang et al., Proc. Royal Soc. A 2017. Hourly readings from 12
national monitoring sites, Mar 2013 – Feb 2017. Missing values are NA in the
CSVs (no synthetic masking).

Default: one channel per site for **PM2.5**, regular hourly grid, zeros + an
``observed`` mask for the self-sup Chronos pipeline.

    uv run python scripts/prepare_beijing_air.py --output data/beijing_air.npz
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

BEIJING_ZIP_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00501/"
    "PRSA2017_Data_20130301-20170228.zip"
)
# Fallbacks if the legacy UCI path moves.
BEIJING_ZIP_URLS = (
    BEIJING_ZIP_URL,
    "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
)
POLLUTANTS = ("PM2.5", "PM10", "SO2", "NO2", "CO", "O3")
STATION_FILE_RE = re.compile(
    r"PRSA_Data_([A-Za-z]+)_20130301-20170228\.csv$", re.IGNORECASE
)


def download_zip(urls: tuple[str, ...] = BEIJING_ZIP_URLS) -> bytes:
    last_error: Exception | None = None
    for url in urls:
        try:
            print(f"Downloading {url} ...")
            with urllib.request.urlopen(url, timeout=180) as response:
                return response.read()
        except Exception as error:  # noqa: BLE001 — try next mirror
            last_error = error
            print(f"  failed: {error}")
    raise RuntimeError(f"could not download Beijing air-quality zip: {last_error}")


def _parse_float(raw: str) -> float:
    text = (raw or "").strip()
    if not text or text.upper() == "NA":
        return np.nan
    return float(text)


def load_station_tables(
    raw_zip: bytes,
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    """Return (station -> pollutant arrays, hourly datetime grid)."""
    stations: dict[str, list[tuple[np.datetime64, dict[str, float]]]] = {}
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as outer:
        # One UCI mirror wraps the station files in a second zip.
        inner = [n for n in outer.namelist() if n.lower().endswith(".zip")]
        if inner and not any(STATION_FILE_RE.search(n) for n in outer.namelist()):
            raw_zip = outer.read(inner[0])
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not members:
            raise ValueError("zip contains no CSV files")
        for name in sorted(members):
            base = Path(name).name
            match = STATION_FILE_RE.search(base)
            if match is None:
                # Outer UCI bundles sometimes ship unrelated CSVs; skip them.
                continue
            station = match.group(1)
            with archive.open(name) as handle:
                text = io.TextIOWrapper(handle, encoding="utf-8", newline="")
                reader = csv.DictReader(text)
                rows: list[tuple[np.datetime64, dict[str, float]]] = []
                for row in reader:
                    try:
                        stamp = np.datetime64(
                            f"{int(row['year']):04d}-{int(row['month']):02d}-"
                            f"{int(row['day']):02d}T{int(row['hour']):02d}"
                        )
                    except (KeyError, ValueError, TypeError):
                        continue
                    values = {
                        poll: _parse_float(row.get(poll, "NA")) for poll in POLLUTANTS
                    }
                    rows.append((stamp, values))
            if not rows:
                raise ValueError(f"no rows parsed from {base}")
            stations[station] = rows

    if not stations:
        raise ValueError("no PRSA station CSVs found in zip")

    all_times = sorted({stamp for rows in stations.values() for stamp, _ in rows})
    time_index = {stamp: i for i, stamp in enumerate(all_times)}
    n_steps = len(all_times)
    tables: dict[str, dict[str, np.ndarray]] = {}
    for station, rows in stations.items():
        arrays = {
            poll: np.full(n_steps, np.nan, dtype=np.float64) for poll in POLLUTANTS
        }
        for stamp, values in rows:
            index = time_index[stamp]
            for poll, value in values.items():
                arrays[poll][index] = value
        tables[station] = arrays
    return tables, np.asarray(all_times)


def build_site_tensor(
    tables: dict[str, dict[str, np.ndarray]],
    times: np.ndarray,
    *,
    pollutant: str,
    n_channels: int | None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Stack site channels for one pollutant → values/observed (1,T,C)."""
    if pollutant not in POLLUTANTS:
        raise ValueError(f"pollutant must be one of {POLLUTANTS}")
    stations = sorted(tables)
    if n_channels is not None:
        ranked = sorted(
            stations,
            key=lambda s: (-np.isfinite(tables[s][pollutant]).sum(), s),
        )
        if n_channels > len(ranked):
            raise ValueError(f"only {len(ranked)} stations; asked for {n_channels}")
        stations = sorted(ranked[:n_channels])
    n_steps = len(times)
    values = np.zeros((n_steps, len(stations)), dtype=np.float64)
    observed = np.zeros((n_steps, len(stations)), dtype=bool)
    for col, station in enumerate(stations):
        series = tables[station][pollutant]
        known = np.isfinite(series) & (series >= 0.0)
        if pollutant in {"PM2.5", "PM10"}:
            known &= series <= 1000.0
        observed[:, col] = known
        values[known, col] = series[known]
        known_idx = np.flatnonzero(known)
        if known_idx.size == 0:
            raise ValueError(f"station {station} has no finite {pollutant}")
        if not observed[0, col]:
            values[0, col] = values[known_idx[0], col]
            observed[0, col] = True
        if not observed[-1, col]:
            values[-1, col] = values[known_idx[-1], col]
            observed[-1, col] = True
    channels = [f"{station}_{pollutant.replace('.', '')}" for station in stations]
    return values[None], observed[None], channels, stations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/beijing_air.npz"))
    parser.add_argument(
        "--pollutant",
        default="PM2.5",
        choices=POLLUTANTS,
        help="Pollutant used as the multivariate series (one channel per site)",
    )
    parser.add_argument(
        "--n-channels",
        type=int,
        default=None,
        help="Keep the densest N sites (default: all 12)",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Read the zip from this file if it exists, else download and keep it",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists; pass --force to overwrite")

    if args.cache is not None and args.cache.exists():
        print(f"Using cached {args.cache}")
        raw = args.cache.read_bytes()
    else:
        raw = download_zip()
        if args.cache is not None:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            args.cache.write_bytes(raw)
    tables, times_dt = load_station_tables(raw)
    values, observed, channels, stations = build_site_tensor(
        tables,
        times_dt,
        pollutant=args.pollutant,
        n_channels=args.n_channels,
    )
    observed_fraction = float(observed.mean())
    print(
        f"{args.pollutant}: T={values.shape[1]} C={values.shape[2]} "
        f"stations={stations}; observed_fraction={observed_fraction:.3f}"
    )
    # Fully-missing timesteps (all sites NA) — useful diagnostic vs Intel Lab.
    any_obs = observed[0].any(axis=-1)
    print(
        f"timesteps with ≥1 site observed: {any_obs.mean():.3f} "
        f"({int((~any_obs).sum())} fully empty hours)"
    )
    times = np.arange(values.shape[1], dtype=np.float64)
    config = {
        "source": BEIJING_ZIP_URL,
        "dataset": "beijing_air_quality",
        "pollutant": args.pollutant,
        "start": str(times_dt[0]),
        "freq": "h",
        "dt": 1.0,
        "n_series": 1,
        "n_steps": int(values.shape[1]),
        "n_channels": int(values.shape[2]),
        "channels": channels,
        "stations": stations,
        "item_id": "beijing_air",
        "natural_missing": True,
        "observed_fraction": observed_fraction,
        "fully_empty_hour_fraction": float((~any_obs).mean()),
        "citation": (
            "Chen, S. (2017). Beijing Multi-Site Air Quality. UCI ML Repository. "
            "https://doi.org/10.24432/C5RK5G"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.parent / f".{args.output.stem}.tmp.npz"
    tmp.unlink(missing_ok=True)
    np.savez_compressed(
        tmp,
        values=values,
        observed=observed,
        times=times,
        channels=np.asarray(channels),
        config=json.dumps(config),
    )
    tmp.replace(args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
