"""Convert PEMS-BAY Bay Area traffic speed to the lab's file format.

Source: the DCRNN release (Li et al., ICLR 2018, arXiv:1707.01926), file
``pems-bay.h5``: 325 loop detectors, 5-minute average speed (mph), Jan 1 to
Jun 30 2017 (52,116 rows; one hour is left out, so the 5-minute grid has
52,128 steps and the hour is put back as missing). Missing readings are stored
as ``0`` mph (very few); they are kept as gaps in an ``observed`` mask.

This script does not download: put ``pems-bay.h5`` from the DCRNN release
(linked from https://github.com/liyaguang/DCRNN) in ``data/pems_bay_cache/``,
or give its path with ``--h5``. It is a pandas ``HDFStore`` (fixed format),
read here with ``h5py``:

    uv run --with h5py python scripts/prepare_pems_bay.py \\
        --h5 data/pems_bay_cache/pems-bay.h5 --output data/pems_bay_5min.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_metr_la as metr  # noqa: E402

CITATION = metr.METR_LA_CITATION


def text(name) -> str:
    return name.decode() if isinstance(name, bytes) else str(name)


def load_h5(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return speeds (T, C), sensor ids and the 5-minute time grid."""
    try:
        import h5py
    except ImportError as error:
        raise SystemExit(
            "h5py is required: uv run --with h5py python scripts/prepare_pems_bay.py"
        ) from error
    with h5py.File(path, "r") as handle:
        keys = list(handle)
        if len(keys) != 1:
            raise ValueError(f"expected one table in {path}, found {keys}")
        frame = handle[keys[0]]  # "speed" in the DCRNN release
        values = np.asarray(frame["block0_values"], dtype=np.float64)
        sensors = [text(name) for name in frame["block0_items"][:]]
        index_ns = np.asarray(frame["axis1"], dtype=np.int64)
    times = index_ns.astype("datetime64[ns]")
    gaps = np.diff(times).astype("timedelta64[m]").astype(np.int64)
    if (
        values.shape != (len(times), len(sensors))
        or np.any(gaps <= 0)
        or np.any(gaps % 5)
    ):
        raise ValueError("PEMS-BAY must be a (T, C) table on a 5-minute grid")
    if np.any(gaps != 5):
        # The DCRNN file leaves out one hour (the change to summer time,
        # 12 March 2017): 52,116 rows on a grid of 52,128. The rows go back in
        # as missing readings (0 mph), as GRIN and PriSTI reindex the table.
        rows = np.concatenate(([0], np.cumsum(gaps // 5)))
        full = np.zeros((rows[-1] + 1, values.shape[1]), dtype=np.float64)
        full[rows] = values
        values = full
        times = times[0] + np.arange(len(full)) * np.timedelta64(5, "m")
    return values, sensors, times.astype("datetime64[m]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/pems_bay_5min.npz"))
    parser.add_argument(
        "--h5",
        type=Path,
        default=Path("data/pems_bay_cache/pems-bay.h5"),
        help="pems-bay.h5 of the DCRNN release",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists; pass --force to overwrite")
    if not args.h5.exists():
        raise SystemExit(
            f"{args.h5} not found. Download pems-bay.h5 from the DCRNN release "
            "(https://github.com/liyaguang/DCRNN) and put it there, or pass --h5."
        )
    values, sensors, times_dt = load_h5(args.h5)
    print(f"Loaded {values.shape[0]} steps × {values.shape[1]} sensors")
    values_out, observed = metr.finalize(values, channels=sensors)
    config = {
        "source": "DCRNN release, pems-bay.h5",
        "sha256": metr.sha256(args.h5),
        "dataset": "pems_bay",
        "variable": "speed_mph",
        "start": str(times_dt[0]),
        "freq": "5min",
        "dt": 1.0,
        "n_series": 1,
        "n_steps": int(values_out.shape[1]),
        "n_channels": int(values_out.shape[2]),
        "channels": sensors,
        "item_id": "pems_bay",
        "natural_missing": True,
        "missing_encoding": "speed == 0",
        "observed_fraction": float(observed.mean()),
        "citation": CITATION,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.parent / f".{args.output.stem}.tmp.npz"
    tmp.unlink(missing_ok=True)
    np.savez_compressed(
        tmp,
        values=values_out,
        observed=observed,
        times=np.arange(values_out.shape[1], dtype=np.float64),
        channels=np.asarray(sensors),
        config=json.dumps(config),
    )
    tmp.replace(args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
