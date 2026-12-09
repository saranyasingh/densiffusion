"""Download PhysioNet Challenge 2012 (set A) and save the NPZ of CSDI's healthcare test.

Source: https://physionet.org/content/challenge-2012/1.0.0/ (open access).
4,000 intensive-care stays, 35 variables, the first 48 hours binned by the
hour. This follows ``dataset_physio.py`` of CSDI's official code: the same 35
variables, and for an hour with several readings of a variable the last one.
About 80% of the cells have no reading.

The stays are shuffled once with a fixed seed and written one after another
as one series of 4,000 x 48 hours, so that a window of 48 steps taken every
48 steps is one stay, and a split by time is a split by patient.

    uv run python scripts/prepare_physionet.py --output data/physionet.npz
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

SET_A_URL = "https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz"
HOURS = 48
# The 35 variables of CSDI's dataset_physio.py, in its order.
ATTRIBUTES = (
    "DiasABP", "HR", "Na", "Lactate", "NIDiasABP", "PaO2", "WBC", "pH", "Albumin",
    "ALT", "Glucose", "SaO2", "Temp", "AST", "Bilirubin", "HCO3", "BUN", "RespRate",
    "Mg", "HCT", "SysABP", "FiO2", "K", "GCS", "Cholesterol", "NISysABP", "TroponinT",
    "MAP", "TroponinI", "PaCO2", "Platelets", "Urine", "NIMAP", "Creatinine", "ALP",
)  # fmt: skip


def load_archive(cache: Path | None) -> bytes:
    if cache is not None and cache.exists():
        print(f"Using cached {cache}")
        return cache.read_bytes()
    print(f"Downloading {SET_A_URL} ...")
    with urllib.request.urlopen(SET_A_URL, timeout=600) as response:
        raw = response.read()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
    return raw


def parse_stay(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Values and recorded mask, (48, 35); the last reading of each hour wins."""
    column = {name: i for i, name in enumerate(ATTRIBUTES)}
    values = np.zeros((HOURS, len(ATTRIBUTES)), dtype=np.float64)
    recorded = np.zeros(values.shape, dtype=bool)
    for line in text.splitlines()[1:]:
        parts = line.strip().split(",")
        if len(parts) != 3 or parts[1] not in column:
            continue
        hour = int(parts[0].split(":")[0])
        try:
            value = float(parts[2])
        except ValueError:
            continue
        if not 0 <= hour < HOURS or not np.isfinite(value):
            continue
        values[hour, column[parts[1]]] = value
        recorded[hour, column[parts[1]]] = True
    return values, recorded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/physionet.npz"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/set-a.tar.gz"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists; pass --force to overwrite")

    stays = {}
    with tarfile.open(fileobj=io.BytesIO(load_archive(args.cache)), mode="r:gz") as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if not member.isfile() or not name.endswith(".txt"):
                continue
            stays[name[:-4]] = parse_stay(tar.extractfile(member).read().decode())
    ids = sorted(stays)
    order = np.random.default_rng(0).permutation(len(ids))
    ids = [ids[i] for i in order]
    values = np.concatenate([stays[i][0] for i in ids])
    recorded = np.concatenate([stays[i][1] for i in ids])
    print(
        f"stays={len(ids)} steps={len(values)} variables={values.shape[1]} "
        f"recorded={recorded.mean():.3f}"
    )
    config = {
        "source": SET_A_URL,
        "dataset": "physionet2012_set_a",
        "freq": "h",
        "start": "2000-01-01",
        "item_id": "physionet",
        "series_length": HOURS,
        "n_series": len(ids),
        "record_ids": ids,
        "recorded_fraction": float(recorded.mean()),
        "license": "Open Data Commons Attribution License v1.0 (PhysioNet)",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        values=values[None].astype(np.float32),
        observed=recorded[None],
        times=np.arange(len(values), dtype=np.float64),
        channels=np.asarray(ATTRIBUTES),
        config=json.dumps(config),
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
