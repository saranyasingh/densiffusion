"""Build a dataset for this package from a GluonTS multivariate forecasting set.

    uv run python scripts/prepare_gluonts.py --dataset solar --output data/solar.npz

The five sets are the ones of the CSDI forecasting experiments (Tashiro et
al., 2021, Table 6): solar, electricity, traffic, taxi and wiki, as
preprocessed by Salinas et al. (2019) and distributed with GluonTS
(``solar_nips``, ``electricity_nips``, ``traffic_nips``, ``taxi_30min``,
``wiki-rolling_nips``). Each archive holds a training file and rolling test
files with one series per line. This script puts the pieces of every series
back on one time axis, checks that they agree where they overlap, and keeps
the ``--n-channels`` highest-variance series, as ``prepare_electricity.py``
does for clients. For wiki use ``--selection iqr``: there the variance rule
keeps pages whose variance is one day's spike (97% to 100% of it for 6 of the
first 8), and the interquartile range keeps pages that vary on ordinary days.

``--source`` accepts a URL, a local ``.tar.gz`` or a folder it was extracted
to. Used by archive/docs/optimal_masking.md, section 2.10.
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = "https://raw.githubusercontent.com/mbohlkeschneider/gluon-ts/mv_release/datasets"
# The wiki archive is a Git LFS object; this address serves its content.
LFS_ROOT = (
    "https://media.githubusercontent.com/media/mbohlkeschneider/gluon-ts/"
    "mv_release/datasets"
)
DATASETS = {
    # name: (archive, steps per hour, series used by CSDI, what the series are)
    "solar": ("solar_nips", 1.0, 137, "hourly solar power of 137 stations"),
    "electricity": ("electricity_nips", 1.0, 370, "hourly load of 370 customers"),
    "traffic": ("traffic_nips", 1.0, 963, "hourly occupancy of 963 car lanes"),
    "taxi": ("taxi_30min", 2.0, 1214, "half-hourly taxi rides at 1214 locations"),
    "wiki": ("wiki-rolling_nips", 1.0 / 24.0, 2000, "daily views of 2000 pages"),
}


def archive_url(dataset: str) -> str:
    name = DATASETS[dataset][0]
    root = LFS_ROOT if dataset == "wiki" else ROOT
    return f"{root}/{name}.tar.gz"


def read_parts(source: str) -> dict[str, list[dict]]:
    """Rows of the ``train`` and ``test`` files of an archive, folder or URL."""
    parts: dict[str, list[dict]] = {"train": [], "test": []}

    def take(name: str, lines) -> None:
        path = Path(name)
        if path.suffix != ".json" or path.name.startswith("._"):
            return
        if path.parent.name not in parts:
            return
        rows = parts[path.parent.name]
        for line in lines:
            if line.strip():
                row = json.loads(line)
                rows.append(
                    {
                        "start": str(row["start"]),
                        "feat_static_cat": row.get("feat_static_cat"),
                        "target": np.asarray(row["target"], dtype=np.float64),
                    }
                )

    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source) as response:
            handle = io.BytesIO(response.read())
        source_path = None
    else:
        source_path, handle = Path(source), None
    if source_path is not None and source_path.is_dir():
        for path in sorted(source_path.rglob("*.json")):
            with path.open() as lines:
                take(str(path), lines)
    else:
        opened = tarfile.open(fileobj=handle) if handle else tarfile.open(source_path)
        with opened as tar:
            for member in tar:
                if member.isfile():
                    take(member.name, io.TextIOWrapper(tar.extractfile(member)))
    if not parts["train"] or not parts["test"]:
        raise ValueError(f"no train/test json files found in {source}")
    return parts


def series_key(row: dict, index: int, n_series: int) -> int:
    """Which series a row belongs to: its category, else its place in the file."""
    category = row.get("feat_static_cat")
    if category:
        return int(category[0])
    return index % n_series


def assemble(parts: dict[str, list[dict]], steps_per_hour: float) -> np.ndarray:
    """One ``(steps, series)`` matrix; NaN where a series has no value.

    Every row is placed by its start time. Rows of one series overlap, and the
    overlap has to agree, which checks both the placement and the row order.
    Where training and test lie in different periods (taxi: January 2015 and
    January 2016) the longer continuous period is kept.
    """
    n_series = len(parts["train"])
    rows = []
    for part in ("train", "test"):
        for index, row in enumerate(parts[part]):
            start = datetime.fromisoformat(str(row["start"]))
            rows.append((series_key(row, index, n_series), start, row["target"]))
    origin = min(start for _, start, _ in rows)

    def offset(start: datetime) -> int:
        steps = (start - origin).total_seconds() / 3600.0 * steps_per_hour
        if abs(steps - round(steps)) > 1e-6:
            raise ValueError(f"start {start} is not on the time grid")
        return int(round(steps))

    length = max(offset(start) + len(target) for _, start, target in rows)
    values = np.full((length, n_series), np.nan)
    for key, start, target in rows:
        lo = offset(start)
        seen = values[lo : lo + len(target), key]
        both = np.isfinite(seen) & np.isfinite(target)
        if not np.allclose(seen[both], target[both], rtol=1e-6, atol=1e-6):
            raise ValueError(f"series {key}: overlapping rows disagree")
        values[lo : lo + len(target), key] = np.where(np.isfinite(seen), seen, target)
    # Keep the longest stretch of time steps in which some series has a value.
    covered = np.isfinite(values).any(axis=1)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], covered.astype(int), [0]))))
    starts, stops = edges[::2], edges[1::2]
    longest = int(np.argmax(stops - starts))
    return values[starts[longest] : stops[longest]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--source", default=None, help="URL, .tar.gz or folder")
    parser.add_argument(
        "--n-channels",
        type=int,
        default=20,
        help="Number of series to keep (highest variance); 0 keeps all of them.",
    )
    parser.add_argument(
        "--selection",
        choices=("variance", "iqr"),
        default="variance",
        help="Rank series by variance or by interquartile range.",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.output or Path(f"data/{args.dataset}.npz")
    if output.exists() and not args.force:
        raise SystemExit(f"{output} already exists; pass --force to overwrite")
    archive, steps_per_hour, n_used, what = DATASETS[args.dataset]
    source = args.source or archive_url(args.dataset)
    values = assemble(read_parts(source), steps_per_hour)
    n_steps, n_all = values.shape
    # CSDI and Salinas et al. use the first 2000 wiki pages; the other sets whole.
    usable = np.flatnonzero(np.isfinite(values[:, :n_used]).all(axis=0))
    if len(usable) == 0:
        raise SystemExit("no series covers the whole period")
    keep = len(usable) if args.n_channels == 0 else args.n_channels
    if not 1 <= keep <= len(usable):
        raise SystemExit(f"--n-channels must be in [1, {len(usable)}] or 0")
    spread = values[:, usable].var(axis=0)
    if args.selection == "iqr":
        low, high = np.quantile(values[:, usable], [0.25, 0.75], axis=0)
        spread = high - low
    order = np.argsort(-spread, kind="stable")
    chosen = np.sort(usable[order[:keep]])
    values = values[:, chosen]
    channels = [f"series_{int(index):04d}" for index in chosen]
    config = {
        "source": source if source.startswith("http") else archive_url(args.dataset),
        "dataset": f"gluonts_{archive}",
        "description": what,
        "freq": {1.0: "h", 2.0: "30min"}.get(steps_per_hour, "D"),
        "dt": 1.0,
        "n_series": 1,
        "n_steps": int(n_steps),
        "n_channels": int(values.shape[1]),
        "n_series_in_archive": int(n_all),
        "n_series_complete": int(len(usable)),
        "channels": channels,
        "series_ids": [int(index) for index in chosen],
        "item_id": args.dataset,
        "selection": f"highest_{args.selection}" if args.n_channels else "all",
        "citation": (
            "Salinas et al., High-dimensional multivariate forecasting with "
            "low-rank Gaussian copula processes, 2019; distributed with GluonTS. "
            "Used by Tashiro et al., CSDI, 2021, Table 6."
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.parent / f".{output.stem}.tmp.npz"
    tmp.unlink(missing_ok=True)
    np.savez_compressed(
        tmp,
        values=values[None, :, :],
        times=np.arange(values.shape[0], dtype=np.float64),
        channels=np.asarray(channels),
        config=json.dumps(config, sort_keys=True),
    )
    tmp.replace(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "shape": [1, *values.shape],
                "series_in_archive": int(n_all),
                "complete": int(len(usable)),
            }
        )
    )


if __name__ == "__main__":
    main()
