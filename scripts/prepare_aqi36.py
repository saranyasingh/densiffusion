"""Download AQI-36 (Beijing PM2.5, 36 stations) and save NPZ with CSDI's eval mask.

Source: Microsoft Research STMVL release (Yi et al., IJCAI 2016), built from the
Urban Air data of Zheng et al. (KDD 2015). Hourly PM2.5 at 36 Beijing stations,
May 2014 – Apr 2015 — the AQI-36 benchmark used by BRITS, GRIN and CSDI.

``pm25_ground.txt`` carries the natural gaps; ``pm25_missing.txt`` additionally
hides the simulated-failure cells used as imputation targets. By default the
saved ``observed`` mask follows ``pm25_missing.txt`` (what models may train on)
and ``eval_mask`` marks cells hidden there but present in ``pm25_ground.txt``,
so imputation can be scored against real ground truth.

    uv run python scripts/prepare_aqi36.py --output data/aqi36.npz
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

STMVL_ZIP_URL = (
    "https://www.microsoft.com/en-us/research/uploads/prod/2016/06/STMVL-Release.zip"
)
GROUND_MEMBER = "Code/STMVL/SampleData/pm25_ground.txt"
MISSING_MEMBER = "Code/STMVL/SampleData/pm25_missing.txt"
LATLNG_MEMBER = "Code/STMVL/SampleData/pm25_latlng.txt"


def load_zip(cache: Path | None) -> bytes:
    if cache is not None and cache.exists():
        print(f"Using cached {cache}")
        return cache.read_bytes()
    print(f"Downloading {STMVL_ZIP_URL} ...")
    with urllib.request.urlopen(STMVL_ZIP_URL, timeout=180) as response:
        raw = response.read()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
    return raw


def read_table(archive: zipfile.ZipFile, member: str) -> tuple[list[str], list[str], np.ndarray]:
    """Return (timestamps, station ids, values (T, C) with NaN for blanks)."""
    with archive.open(member) as handle:
        reader = csv.reader(io.TextIOWrapper(handle, encoding="utf-8", newline=""))
        header = next(reader)
        if header[0] != "datetime":
            raise ValueError(f"{member}: unexpected header {header[:3]}")
        stamps: list[str] = []
        rows: list[list[float]] = []
        for row in reader:
            if not row:
                continue
            stamps.append(row[0])
            rows.append(
                [float(cell) if cell.strip() else np.nan for cell in row[1:]]
            )
    stations = header[1:]
    values = np.asarray(rows, dtype=np.float64)
    if values.shape[1] != len(stations):
        raise ValueError(f"{member}: ragged rows")
    return stamps, stations, values


def parse_stamp(text: str) -> np.datetime64:
    date, clock = text.strip().split(" ")
    year, month, day = (int(part) for part in date.split("/"))
    hour = int(clock.split(":")[0])
    return np.datetime64(f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/aqi36.npz"))
    parser.add_argument(
        "--cache", type=Path, default=Path("data/raw/STMVL-Release.zip")
    )
    parser.add_argument(
        "--no-holdout",
        action="store_true",
        help="Train on pm25_ground.txt gaps only (no CSDI eval mask)",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists; pass --force to overwrite")

    with zipfile.ZipFile(io.BytesIO(load_zip(args.cache))) as archive:
        stamps, stations, ground = read_table(archive, GROUND_MEMBER)
        stamps_m, stations_m, missing = read_table(archive, MISSING_MEMBER)
        latlng = archive.read(LATLNG_MEMBER).decode("utf-8")
    if stamps != stamps_m or stations != stations_m:
        raise ValueError("pm25_ground and pm25_missing are misaligned")

    times_dt = np.asarray([parse_stamp(text) for text in stamps])
    steps = np.diff(times_dt).astype("timedelta64[h]").astype(int)
    if not (steps == 1).all():
        raise ValueError("AQI-36 timestamps are not a regular hourly grid")

    ground_known = np.isfinite(ground)
    missing_known = np.isfinite(missing)
    if (missing_known & ~ground_known).any():
        raise ValueError("pm25_missing observes cells absent from pm25_ground")
    if not np.allclose(ground[missing_known], missing[missing_known]):
        raise ValueError("pm25_missing values disagree with pm25_ground")

    observed = ground_known if args.no_holdout else missing_known
    eval_mask = ground_known & ~observed
    values = np.where(ground_known, ground, 0.0)
    for col, station in enumerate(stations):
        if not observed[:, col].any():
            raise ValueError(f"station {station} has no observed PM2.5")

    print(
        f"AQI-36: T={values.shape[0]} C={values.shape[1]}; "
        f"ground_observed={ground_known.mean():.3f} "
        f"observed={observed.mean():.3f} eval_cells={int(eval_mask.sum())}"
    )

    channels = [f"{station}_PM25" for station in stations]
    config = {
        "source": STMVL_ZIP_URL,
        "dataset": "aqi36",
        "pollutant": "PM2.5",
        "start": str(times_dt[0]),
        "freq": "h",
        "dt": 1.0,
        "n_series": 1,
        "n_steps": int(values.shape[0]),
        "n_channels": int(values.shape[1]),
        "channels": channels,
        "stations": stations,
        "station_latlng_csv": latlng,
        "item_id": "aqi36",
        "natural_missing": True,
        "holdout": not args.no_holdout,
        "ground_observed_fraction": float(ground_known.mean()),
        "observed_fraction": float(observed.mean()),
        "eval_cells": int(eval_mask.sum()),
        "citation": (
            "Zheng et al. (2015) Forecasting fine-grained air quality based on big "
            "data, KDD; Yi et al. (2016) ST-MVL, IJCAI."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.parent / f".{args.output.stem}.tmp.npz"
    tmp.unlink(missing_ok=True)
    np.savez_compressed(
        tmp,
        values=values[None],
        observed=observed[None],
        eval_mask=eval_mask[None],
        times=np.arange(values.shape[0], dtype=np.float64),
        channels=np.asarray(channels),
        config=json.dumps(config),
    )
    tmp.replace(args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
