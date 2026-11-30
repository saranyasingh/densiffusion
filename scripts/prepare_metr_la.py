"""Download METR-LA Los Angeles traffic speed (natural missingness).

Source: DCRNN release (Li et al., ICLR 2018, arXiv:1707.01926), mirrored on
Hugging Face. 207 loop detectors on LA County highways, 5-minute average speed
(mph), Mar 1 – Jun 27 2012 (34,272 steps). Missing readings are stored as
``0`` mph (~8% of cells, including network-wide outages); these are kept as
natural gaps via an ``observed`` mask — no synthetic base mask.

By default speeds are averaged to 15-minute bins (observed readings only; a bin
is observed if any reading in it is). At native 5 min, most gaps outlast a
97-step CSDI window; at 15 min they mostly fit while keeping ~11k steps.

``metr-la.h5`` is a pandas ``HDFStore`` (fixed format), read here with
``h5py`` so PyTables is not needed:

    uv run --with h5py python scripts/prepare_metr_la.py --output data/metr_la.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

H5_URL = (
    "https://huggingface.co/datasets/jimmygao3218/METRLA/resolve/main/metr-la.h5"
)
H5_SHA256 = "64784b76d6fb8ec9bff4b6decafb354da2bb37840468fdccee5044e511277c05"
METR_LA_CITATION = (
    "Li, Y., Yu, R., Shahabi, C., Liu, Y. Diffusion Convolutional Recurrent "
    "Neural Network: Data-Driven Traffic Forecasting. ICLR 2018 / arXiv:1707.01926"
)


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using cached {dest}")
        return dest
    print(f"Downloading {url} ...")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    with urllib.request.urlopen(url, timeout=600) as response, tmp.open("wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_h5(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return speeds (T, C), sensor ids, 5-min datetime64 grid."""
    try:
        import h5py
    except ImportError as error:
        raise SystemExit(
            "h5py is required: uv run --with h5py python scripts/prepare_metr_la.py"
        ) from error
    with h5py.File(path, "r") as handle:
        frame = handle["df"]
        values = np.asarray(frame["block0_values"], dtype=np.float64)
        sensors = [name.decode() for name in frame["block0_items"][:]]
        columns = [name.decode() for name in frame["axis0"][:]]
        index_ns = np.asarray(frame["axis1"], dtype=np.int64)
    if sensors != columns:
        raise ValueError("unexpected METR-LA layout: block items != columns")
    times = index_ns.astype("datetime64[ns]")
    steps = np.diff(times).astype("timedelta64[m]").astype(np.int64)
    if values.shape != (len(times), len(sensors)) or not np.all(steps == 5):
        raise ValueError("METR-LA must be a regular 5-minute (T, C) grid")
    return values, sensors, times.astype("datetime64[m]")


def select_sensors(
    values: np.ndarray, sensors: list[str], *, n_channels: int | None
) -> tuple[np.ndarray, list[str]]:
    """Keep all sensors, or the ``n_channels`` sparsest (most natural gaps)."""
    if n_channels is None or n_channels >= len(sensors):
        return values, sensors
    obs_frac = (np.isfinite(values) & (values > 0.0)).mean(axis=0)
    order = sorted(range(len(sensors)), key=lambda i: (obs_frac[i], i))
    picked = sorted(order[:n_channels])
    return values[:, picked], [sensors[i] for i in picked]


def resample(
    values: np.ndarray, times: np.ndarray, *, factor: int
) -> tuple[np.ndarray, np.ndarray]:
    """Average observed readings over ``factor`` consecutive steps.

    Bins with no observed reading stay ``0`` (missing). A trailing partial bin
    is dropped.
    """
    if factor == 1:
        return values, times
    n_bins = values.shape[0] // factor
    trimmed = values[: n_bins * factor].reshape(n_bins, factor, values.shape[1])
    observed = np.isfinite(trimmed) & (trimmed > 0.0)
    counts = observed.sum(axis=1)
    sums = np.where(observed, trimmed, 0.0).sum(axis=1)
    out = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return out, times[: n_bins * factor : factor]


def finalize(
    values: np.ndarray, *, channels: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """(T,C) → (1,T,C) values/observed; force endpoints observed per channel."""
    observed = np.isfinite(values) & (values > 0.0)
    out = np.zeros_like(values, dtype=np.float64)
    out[observed] = values[observed]
    for col in range(values.shape[1]):
        known = np.flatnonzero(observed[:, col])
        if known.size == 0:
            raise ValueError(f"sensor {channels[col]} has no nonzero readings")
        if not observed[0, col]:
            out[0, col] = out[known[0], col]
            observed[0, col] = True
        if not observed[-1, col]:
            out[-1, col] = out[known[-1], col]
            observed[-1, col] = True
    return out[None], observed[None]


def outage_runs(any_observed: np.ndarray) -> np.ndarray:
    """Lengths of consecutive steps where no sensor reported."""
    edges = np.diff(np.r_[0, (~any_observed).astype(np.int8), 0])
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/metr_la.npz"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/metr_la_cache"),
        help="Where to store the downloaded metr-la.h5",
    )
    parser.add_argument(
        "--n-channels",
        type=int,
        default=None,
        help="Keep only the N sparsest sensors (default: all 207)",
    )
    parser.add_argument(
        "--resample-minutes",
        type=int,
        default=15,
        help="Average to this step size (multiple of 5; 5 keeps native resolution)",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.n_channels is not None and args.n_channels < 1:
        raise SystemExit("--n-channels must be positive")
    if args.resample_minutes < 5 or args.resample_minutes % 5:
        raise SystemExit("--resample-minutes must be a positive multiple of 5")
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists; pass --force to overwrite")

    h5_path = download(H5_URL, args.cache_dir / "metr-la.h5")
    digest = sha256(h5_path)
    if digest != H5_SHA256:
        raise SystemExit(
            f"{h5_path} sha256 {digest} != expected {H5_SHA256}; delete and retry"
        )
    values, sensors, times_dt = load_h5(h5_path)
    print(f"Loaded {values.shape[0]} steps × {values.shape[1]} sensors")
    selected, names = select_sensors(values, sensors, n_channels=args.n_channels)
    selected, times_dt = resample(
        selected, times_dt, factor=args.resample_minutes // 5
    )
    print(f"Resampled to {args.resample_minutes} min: {selected.shape[0]} steps")
    values_out, observed = finalize(selected, channels=names)
    observed_fraction = float(observed.mean())
    any_obs = observed[0].any(axis=-1)
    runs = outage_runs(any_obs)
    print(
        f"C={len(names)} observed_fraction={observed_fraction:.3f}; "
        f"fully empty steps={int((~any_obs).sum())} "
        f"({float((~any_obs).mean()):.3f}); outages={len(runs)} "
        f"longest={int(runs.max()) if runs.size else 0} steps"
    )
    times = np.arange(values_out.shape[1], dtype=np.float64)
    config = {
        "source": H5_URL,
        "sha256": digest,
        "dataset": "metr_la",
        "variable": "speed_mph",
        "start": str(times_dt[0]),
        "freq": f"{args.resample_minutes}min",
        "resample_minutes": args.resample_minutes,
        "resample": "mean of observed readings per bin",
        "dt": 1.0,
        "n_series": 1,
        "n_steps": int(values_out.shape[1]),
        "n_channels": int(values_out.shape[2]),
        "channels": names,
        "item_id": "metr_la",
        "natural_missing": True,
        "missing_encoding": "speed == 0",
        "observed_fraction": observed_fraction,
        "fully_empty_step_fraction": float((~any_obs).mean()),
        "n_outages": int(len(runs)),
        "longest_outage_steps": int(runs.max()) if runs.size else 0,
        "selection": "all" if len(names) == len(sensors) else "sparsest",
        "citation": METR_LA_CITATION,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.parent / f".{args.output.stem}.tmp.npz"
    tmp.unlink(missing_ok=True)
    np.savez_compressed(
        tmp,
        values=values_out,
        observed=observed,
        times=times,
        channels=np.asarray(names),
        config=json.dumps(config),
    )
    tmp.replace(args.output)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
