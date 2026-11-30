"""Download Building Data Genome 2 electricity meters (natural missingness).

Source: https://github.com/buds-lab/building-data-genome-project-2
Miller et al., Scientific Data / arXiv:2006.02273. Hourly whole-building
meters (2016–2017). Uses the **cleaned** electricity file where zeros and
screened outliers are already ``NaN`` (kept as natural gaps — no synthetic
mask).

Default: pick one site, keep ``--n-channels`` meters with mid-range observed
fraction (enough gaps to matter, enough data to train), write zeros + an
``observed`` mask for the self-sup Chronos pipeline.

    uv run python scripts/prepare_bdg2.py --output data/bdg2.npz
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ELECTRICITY_URL = (
    "https://media.githubusercontent.com/media/buds-lab/"
    "building-data-genome-project-2/v1.0/data/meters/cleaned/"
    "electricity_cleaned.csv"
)
METADATA_URL = (
    "https://media.githubusercontent.com/media/buds-lab/"
    "building-data-genome-project-2/v1.0/data/metadata/metadata.csv"
)
BDG2_CITATION = (
    "Miller, C. et al. The Building Data Genome Project 2. "
    "https://doi.org/10.5281/zenodo.3887306 / arXiv:2006.02273"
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


def site_of(building_id: str) -> str:
    return building_id.split("_", 1)[0]


def load_electricity_csv(path: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return values (T, C) with NaNs, channel names, hourly datetime64 grid."""
    frame = pd.read_csv(path)
    time_col = frame.columns[0]
    if str(time_col).lower() not in {"timestamp", "datetime"}:
        raise ValueError(f"unexpected BDG2 time column: {time_col!r}")
    channels = [str(name) for name in frame.columns[1:]]
    times = pd.to_datetime(frame[time_col], utc=False).to_numpy(dtype="datetime64[h]")
    values = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    if values.ndim != 2 or not channels:
        raise ValueError("electricity CSV has no meter columns")
    return values, channels, times


def select_meters(
    values: np.ndarray,
    channels: list[str],
    *,
    n_channels: int,
    site: str | None,
    min_observed: float,
    max_observed: float,
) -> tuple[np.ndarray, list[str], str, dict]:
    """Pick meters at one site with observed fraction in [min, max]."""
    observed = np.isfinite(values) & (values >= 0.0)
    obs_frac = observed.mean(axis=0)
    # Sample variance on observed entries only (skip empty meters).
    variances = np.full(values.shape[1], -np.inf, dtype=np.float64)
    for col in range(values.shape[1]):
        known = observed[:, col]
        if known.sum() < 24:
            continue
        variances[col] = float(np.var(values[known, col]))

    by_site: dict[str, list[int]] = {}
    for index, name in enumerate(channels):
        by_site.setdefault(site_of(name), []).append(index)

    def eligible(indices: list[int]) -> list[int]:
        return [
            i
            for i in indices
            if min_observed <= obs_frac[i] <= max_observed and np.isfinite(variances[i])
        ]

    if site is not None:
        if site not in by_site:
            raise ValueError(
                f"unknown site {site!r}; choose from {sorted(by_site)}"
            )
        site_order = [site]
    else:
        # Prefer sites that can fill n_channels inside the band, then the
        # sparsest such site (lowest mean observed fraction).
        def site_key(name: str) -> tuple:
            pool_i = eligible(by_site[name])
            mean_obs = float(obs_frac[pool_i].mean()) if pool_i else 1.0
            can_fill = len(pool_i) >= n_channels
            return (not can_fill, mean_obs, -len(pool_i), name)

        site_order = sorted(by_site, key=site_key)

    chosen_site = None
    pool: list[int] = []
    relaxed = False
    for candidate in site_order:
        pool = eligible(by_site[candidate])
        if len(pool) >= n_channels:
            chosen_site = candidate
            break
    if chosen_site is None:
        # Fall back: best site by eligible count, then include denser meters.
        chosen_site = max(
            by_site,
            key=lambda s: (len(eligible(by_site[s])), len(by_site[s]), s),
        )
        pool = eligible(by_site[chosen_site])
        extras = [
            i
            for i in by_site[chosen_site]
            if i not in pool and obs_frac[i] >= min_observed and np.isfinite(variances[i])
        ]
        # Prefer extras closest to the band (least dense first).
        extras_sorted = sorted(extras, key=lambda i: (obs_frac[i], -variances[i], channels[i]))
        pool = pool + extras_sorted
        relaxed = True

    if len(pool) < n_channels:
        raise ValueError(
            f"site {chosen_site} has only {len(pool)} usable meters; lower "
            "--n-channels or widen --min/--max-observed"
        )
    # Highest variance first (interesting load), stable tie-break by name.
    pool_sorted = sorted(pool, key=lambda i: (-variances[i], channels[i]))
    picked = sorted(pool_sorted[:n_channels], key=lambda i: channels[i])
    names = [channels[i] for i in picked]
    stats = {
        "site": chosen_site,
        "candidate_meters": len(pool),
        "site_meter_count": len(by_site[chosen_site]),
        "selection_relaxed": relaxed,
        "observed_fraction_per_meter": {
            channels[i]: float(obs_frac[i]) for i in picked
        },
        "mean_observed_fraction_candidates": float(
            np.mean([obs_frac[i] for i in pool[: max(n_channels, 1)]])
        ),
    }
    return values[:, picked], names, chosen_site, stats


def finalize(
    values: np.ndarray, *, channels: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """(T,C) → (1,T,C) values/observed; force endpoints observed per channel."""
    observed = np.isfinite(values) & (values >= 0.0)
    out = np.zeros_like(values, dtype=np.float64)
    out[observed] = values[observed]
    for col in range(values.shape[1]):
        known = np.flatnonzero(observed[:, col])
        if known.size == 0:
            raise ValueError(f"meter {channels[col]} has no finite readings")
        if not observed[0, col]:
            out[0, col] = out[known[0], col]
            observed[0, col] = True
        if not observed[-1, col]:
            out[-1, col] = out[known[-1], col]
            observed[-1, col] = True
    return out[None], observed[None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("data/bdg2.npz"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/bdg2_cache"),
        help="Where to store the downloaded cleaned electricity CSV",
    )
    parser.add_argument("--n-channels", type=int, default=20)
    parser.add_argument(
        "--site",
        default=None,
        help="BDG2 site prefix (e.g. Fox, Panther). Default: auto-pick densest mid-sparsity site",
    )
    parser.add_argument(
        "--min-observed",
        type=float,
        default=0.50,
        help="Min observed fraction for a meter to be eligible",
    )
    parser.add_argument(
        "--max-observed",
        type=float,
        default=0.95,
        help="Max observed fraction (exclude nearly-complete meters)",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not 0.0 < args.min_observed <= args.max_observed <= 1.0:
        raise SystemExit("--min/max-observed must satisfy 0 < min <= max <= 1")
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists; pass --force to overwrite")

    csv_path = download(ELECTRICITY_URL, args.cache_dir / "electricity_cleaned.csv")
    # Metadata is optional (site is encoded in building_id); download for provenance.
    try:
        download(METADATA_URL, args.cache_dir / "metadata.csv")
    except Exception as error:  # noqa: BLE001
        print(f"Warning: metadata download failed ({error}); continuing")

    print("Parsing electricity CSV (this can take a minute) ...")
    values, channels, times_dt = load_electricity_csv(csv_path)
    print(f"Loaded {values.shape[0]} hours × {values.shape[1]} meters")
    selected, names, site, stats = select_meters(
        values,
        channels,
        n_channels=args.n_channels,
        site=args.site,
        min_observed=args.min_observed,
        max_observed=args.max_observed,
    )
    values_out, observed = finalize(selected, channels=names)
    observed_fraction = float(observed.mean())
    any_obs = observed[0].any(axis=-1)
    print(
        f"Site={site} C={len(names)} observed_fraction={observed_fraction:.3f}; "
        f"fully empty hours={int((~any_obs).sum())} "
        f"({float((~any_obs).mean()):.3f})"
    )
    times = np.arange(values_out.shape[1], dtype=np.float64)
    config = {
        "source": ELECTRICITY_URL,
        "dataset": "bdg2_electricity",
        "meter": "electricity_cleaned",
        "site": site,
        "start": str(times_dt[0]),
        "freq": "h",
        "dt": 1.0,
        "n_series": 1,
        "n_steps": int(values_out.shape[1]),
        "n_channels": int(values_out.shape[2]),
        "channels": names,
        "item_id": f"bdg2_{site}",
        "natural_missing": True,
        "observed_fraction": observed_fraction,
        "fully_empty_hour_fraction": float((~any_obs).mean()),
        "min_observed": args.min_observed,
        "max_observed": args.max_observed,
        "selection": stats,
        "citation": BDG2_CITATION,
        "portal": (
            "https://openenergyhub.ornl.gov/explore/assets/"
            "the-building-data-genome-2-bdg2-data-set/"
        ),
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
