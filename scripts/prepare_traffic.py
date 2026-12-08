"""Download LSTNet hourly traffic and save a densiffusion dataset.

    uv run python scripts/prepare_traffic.py --output data/traffic.npz

Source: https://github.com/laiguokun/multivariate-time-series-data
(Lai et al., LSTNet): road occupancy of 862 sensors, hourly, 17,544 steps.
Keeps the ``--n-channels`` highest-variance sensors, as
``prepare_electricity.py`` does for clients. ``--source`` also accepts a local
copy of ``traffic.txt.gz``. Used by docs/optimal_masking.md, section 2.7.
"""

from __future__ import annotations

import argparse
import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np

TRAFFIC_URL = (
    "https://github.com/laiguokun/multivariate-time-series-data/raw/master/"
    "traffic/traffic.txt.gz"
)
TRAFFIC_START = "2015-01-01T00"
TRAFFIC_N_SENSORS = 862


def read_traffic(source: str) -> np.ndarray:
    """Return float array shaped (n_steps, n_sensors) from a URL or a local file."""
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source) as response:
            raw = response.read()
    else:
        raw = Path(source).read_bytes()
    text = gzip.decompress(raw).decode("utf-8")
    values = np.asarray(
        [
            [float(part) for part in line.split(",")]
            for line in text.splitlines()
            if line.strip()
        ],
        dtype=np.float64,
    )
    if values.ndim != 2 or values.shape[1] != TRAFFIC_N_SENSORS:
        raise ValueError(
            f"expected (*, {TRAFFIC_N_SENSORS}) traffic matrix, got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("traffic file contains non-finite values")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/traffic.npz"))
    parser.add_argument("--source", default=TRAFFIC_URL)
    parser.add_argument(
        "--n-channels",
        type=int,
        default=20,
        help="Number of sensors to keep (highest variance).",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists; pass --force to overwrite")
    values = read_traffic(args.source)
    if not 1 <= args.n_channels <= values.shape[1]:
        raise SystemExit(f"--n-channels must be in [1, {values.shape[1]}]")
    order = np.argsort(-values.var(axis=0), kind="stable")
    chosen = np.sort(order[: args.n_channels])
    values = values[:, chosen]
    channels = [f"sensor_{int(index):03d}" for index in chosen]
    config = {
        "source": args.source if args.source.startswith("http") else TRAFFIC_URL,
        "dataset": "lstnet_traffic",
        "start": TRAFFIC_START,
        "freq": "h",
        "dt": 1.0,
        "n_series": 1,
        "n_steps": int(values.shape[0]),
        "n_channels": int(values.shape[1]),
        "channels": channels,
        "sensor_ids": [int(index) for index in chosen],
        "item_id": "traffic",
        "selection": "highest_variance",
        "citation": (
            "Lai et al., Modeling Long- and Short-Term Temporal Patterns with "
            "Deep Neural Networks (LSTNet), 2018; traffic subset (California "
            "road occupancy, hourly)."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.parent / f".{args.output.stem}.tmp.npz"
    tmp.unlink(missing_ok=True)
    np.savez_compressed(
        tmp,
        values=values[None, :, :],
        times=np.arange(values.shape[0], dtype=np.float64),
        channels=np.asarray(channels),
        config=json.dumps(config, sort_keys=True),
    )
    tmp.replace(args.output)
    print(json.dumps({"output": str(args.output), "shape": [1, *values.shape]}))


if __name__ == "__main__":
    main()
