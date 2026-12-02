"""Run the pre-GPU checklist on a dataset with natural missingness.

    uv run python scripts/check_dataset.py data/candidate.npz --season 24 --window 97

The .npz holds `values`, a (time, channels) float array with NaN where data is
missing. Splits are chronological (default 70/10/20). Each check is tied to a
failure seen before (electricity worked; Beijing, BDG2, Intel did not):

1. Gap size: most hidden cells are in gaps between 0.5 x season and the
   window; few windows are fully missing; few cells need linear fallback
   (gap longer than the window, or open-ended at the series edge); and there
   are enough medium gaps to matter (at least 100, covering 1% of cells).
2. Spread: similar observed fraction per split; every channel at least 20%
   observed in every split, with no outage longer than the window; almost no
   time steps where every channel is missing.
3. Stability and validity: test mean within 1 training SD of the training
   mean; few stuck runs (identical consecutive values) or zero runs.
4. Structure: seasonal-naive beats last-value on observed data; channels are
   correlated; other channels still report during medium gaps (not
   network-wide outages, as in METR-LA).
5. Scoring: thousands of observed test cells.

Prints a PASS/FAIL line per check and writes a JSON summary next to the file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def gap_runs(missing: np.ndarray):
    """(start, length, open_ended) for each run of True in a 1-D array."""
    padded = np.r_[False, missing, False].astype(int)
    edges = np.flatnonzero(np.diff(padded))
    starts, stops = edges[::2], edges[1::2]
    open_ended = (starts == 0) | (stops == len(missing))
    return starts, stops - starts, open_ended


def stuck_share(x: np.ndarray, min_run: int) -> float:
    """Share of observed cells inside runs of >= min_run identical values."""
    observed = np.isfinite(x)
    if observed.sum() < 2:
        return 0.0
    same = np.r_[False, (x[1:] == x[:-1]) & observed[1:] & observed[:-1]]
    _, lengths, _ = gap_runs(same)
    runs = (lengths[lengths + 1 >= min_run] + 1).sum()
    return float(runs / observed.sum())


def seasonal_vs_last(x: np.ndarray, season: int) -> tuple[float, float]:
    """MAE of seasonal-naive vs last-value over horizons of one season."""
    t = np.arange(season, len(x) - season, season)
    errs_s, errs_l = [], []
    for start in t:
        block = x[start : start + season]
        last = x[start - 1]
        seasonal = x[start - season : start]
        ok = np.isfinite(block) & np.isfinite(seasonal) & np.isfinite(last)
        if ok.sum() < season // 2:
            continue
        errs_s.append(np.abs(block - seasonal)[ok].mean())
        errs_l.append(np.abs(block - last)[ok].mean())
    if not errs_s:
        return np.nan, np.nan
    return float(np.mean(errs_s)), float(np.mean(errs_l))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("path", type=Path)
    parser.add_argument("--season", type=int, required=True, help="steps per cycle")
    parser.add_argument("--window", type=int, default=97, help="imputation window")
    parser.add_argument("--splits", default="0.7,0.1,0.2")
    parser.add_argument("--stuck-run", type=int, default=0, help="default: season / 4")
    parser.add_argument("--max-channels", type=int, default=0, help="0 = all")
    parser.add_argument(
        "--drop-bad-channels",
        action="store_true",
        help="drop channels with an outage longer than the window, under 50%% "
        "observed in some split, or over 5%% stuck values; saves <name>.clean.npz",
    )
    args = parser.parse_args()

    values = np.load(args.path, allow_pickle=False)["values"].astype(float)
    if args.max_channels:
        values = values[:, : args.max_channels]
    steps, channels = values.shape
    season, window = args.season, args.window
    stuck_run = args.stuck_run or max(3, season // 4)
    fractions = np.cumsum([float(f) for f in args.splits.split(",")])
    bounds = [0, *(int(f * steps) for f in fractions)]
    splits = [slice(bounds[i], bounds[i + 1]) for i in range(3)]
    if args.drop_bad_channels:
        gone = ~np.isfinite(values)
        keep = [
            max(gap_runs(gone[:, c])[1], default=0) <= window
            and min((1 - gone[s, c]).mean() for s in splits) >= 0.5
            and stuck_share(values[:, c], stuck_run) <= 0.05
            for c in range(channels)
        ]
        print(f"kept {sum(keep)}/{channels} channels")
        values = values[:, np.array(keep)]
        steps, channels = values.shape
        args.path = args.path.with_suffix(".clean.npz")
        np.savez_compressed(args.path, values=values)
    missing = ~np.isfinite(values)
    report = {"steps": steps, "channels": channels, "missing": float(missing.mean())}

    # 1. gap size
    in_range = fallback = total_hidden = 0
    longest = np.zeros(channels, dtype=int)
    lengths_hist = []
    medium = np.zeros_like(missing)  # cells in gaps of the target size
    for c in range(channels):
        starts, lengths, open_ended = gap_runs(missing[:, c])
        total_hidden += lengths.sum()
        target = (lengths >= 0.5 * season) & (lengths <= window)
        in_range += lengths[target].sum()
        for start, length in zip(starts[target], lengths[target], strict=True):
            medium[start : start + length, c] = True
        fallback += lengths[(lengths > window) | open_ended].sum()
        longest[c] = lengths.max() if len(lengths) else 0
        lengths_hist.extend(lengths.tolist())
    windows_all_missing = np.mean(
        [missing[s : s + window].all() for s in range(0, steps - window + 1, window)]
    )
    h = max(total_hidden, 1)
    events = int(sum(1 for x in lengths_hist if 0.5 * season <= x <= window))
    report["gap"] = {
        "medium_gap_events": events,
        "medium_gap_cell_share": float(medium.mean()),
        "share_in_target_range": in_range / h,
        "share_needing_fallback": fallback / h,
        "windows_fully_missing": float(windows_all_missing),
        "median_gap": float(np.median(lengths_hist)) if lengths_hist else 0.0,
        "share_hidden_in_gaps_below_half_season": float(
            sum(x for x in lengths_hist if x < 0.5 * season) / h
        ),
    }

    # 2. spread
    observed_by_split = [float(1 - missing[s].mean()) for s in splits]
    channel_min = float(min((1 - missing[s]).mean(axis=0).min() for s in splits))
    all_missing_steps = [float(missing[s].all(axis=1).mean()) for s in splits]
    report["spread"] = {
        "observed_by_split": observed_by_split,
        "worst_channel_observed_in_any_split": channel_min,
        "channels_with_outage_longer_than_window": int((longest > window).sum()),
        "all_missing_steps_by_split": all_missing_steps,
    }

    # 3. stability and validity
    train, test = values[splits[0]], values[splits[2]]
    sd = np.nanstd(train, axis=0) + 1e-9
    shift = np.abs(np.nanmean(test, axis=0) - np.nanmean(train, axis=0)) / sd
    stuck = np.array([stuck_share(values[:, c], stuck_run) for c in range(channels)])
    zeros = float(np.nanmean(values == 0)) if np.isfinite(values).any() else 0.0
    report["stability"] = {
        "level_shift_sd_median": float(np.nanmedian(shift)),
        "level_shift_sd_max": float(np.nanmax(shift)),
        "stuck_share_median": float(np.median(stuck)),
        "stuck_share_max": float(stuck.max()),
        "zero_share": zeros,
    }

    # 4. structure
    pairs = [seasonal_vs_last(values[:, c], season) for c in range(min(channels, 50))]
    ratio = [s / last for s, last in pairs if np.isfinite(s) and last > 0]
    sample = values[:, : min(channels, 50)]
    corr = []
    for i in range(sample.shape[1]):
        for j in range(i + 1, sample.shape[1]):
            ok = np.isfinite(sample[:, i]) & np.isfinite(sample[:, j])
            if ok.sum() > 100:
                corr.append(abs(np.corrcoef(sample[ok, i], sample[ok, j])[0, 1]))
    # Share of the other channels observed while a channel is in a medium gap:
    # low means the medium gaps are network-wide outages (METR-LA's problem).
    others = (~missing).sum(axis=1, keepdims=True) / max(channels - 1, 1)
    during = np.broadcast_to(others, missing.shape)[medium]
    report["structure"] = {
        "seasonal_over_last_mae_median": float(np.median(ratio)) if ratio else None,
        "channel_abs_corr_median": float(np.median(corr)) if corr else None,
        "others_observed_in_medium_gaps": float(np.mean(during)) if during.size else 0,
    }

    # 5. scoring
    report["scoring"] = {"observed_test_cells": int(np.isfinite(test).sum())}

    g, s, st, sr = (
        report["gap"],
        report["spread"],
        report["stability"],
        report["structure"],
    )
    checks = [
        (
            "1a gaps mostly in [0.5 season, window]",
            g["share_in_target_range"] > 0.5,
            f"{g['share_in_target_range']:.0%} "
            f"(median gap {g['median_gap']:.0f} steps; "
            f"{g['share_hidden_in_gaps_below_half_season']:.0%} in shorter gaps)",
        ),
        (
            "1d enough medium gaps (>=100, >=1% of cells)",
            g["medium_gap_events"] >= 100 and g["medium_gap_cell_share"] >= 0.01,
            f"{g['medium_gap_events']} gaps, {g['medium_gap_cell_share']:.1%} of cells",
        ),
        (
            "1b fully-missing windows < 5%",
            g["windows_fully_missing"] < 0.05,
            f"{g['windows_fully_missing']:.1%}",
        ),
        (
            "1c linear fallback < 5% of hidden",
            g["share_needing_fallback"] < 0.05,
            f"{g['share_needing_fallback']:.1%}",
        ),
        (
            "2a similar observed fraction per split",
            max(observed_by_split) - min(observed_by_split) < 0.1,
            " / ".join(f"{x:.0%}" for x in observed_by_split),
        ),
        (
            "2b every channel >= 20% observed per split",
            channel_min >= 0.2,
            f"worst {channel_min:.0%}",
        ),
        (
            "2c no outage longer than window",
            s["channels_with_outage_longer_than_window"] == 0,
            f"{s['channels_with_outage_longer_than_window']}/{channels} channels",
        ),
        (
            "2d all-channel-missing steps ~0",
            max(all_missing_steps) < 0.02,
            " / ".join(f"{x:.1%}" for x in all_missing_steps),
        ),
        (
            "3a level shift < 1 SD",
            st["level_shift_sd_max"] < 1,
            f"median {st['level_shift_sd_median']:.2f}, "
            f"max {st['level_shift_sd_max']:.2f}",
        ),
        (
            "3b few stuck/zero runs",
            st["stuck_share_max"] < 0.05 and st["zero_share"] < 0.05,
            f"stuck max {st['stuck_share_max']:.1%}, zeros {st['zero_share']:.1%}",
        ),
        (
            "4a seasonal-naive beats last-value",
            sr["seasonal_over_last_mae_median"] is not None
            and sr["seasonal_over_last_mae_median"] < 0.9,
            f"MAE ratio {sr['seasonal_over_last_mae_median']}",
        ),
        (
            "4b channels related",
            (sr["channel_abs_corr_median"] or 0) > 0.3,
            f"median |corr| {sr['channel_abs_corr_median']}",
        ),
        (
            "4c others report during medium gaps",
            sr["others_observed_in_medium_gaps"] >= 0.5,
            f"{sr['others_observed_in_medium_gaps']:.0%} of other channels observed",
        ),
        (
            "5 >= several thousand test cells",
            report["scoring"]["observed_test_cells"] >= 3000,
            f"{report['scoring']['observed_test_cells']}",
        ),
    ]
    print(
        f"{args.path.name}: {steps} steps x {channels} channels, "
        f"{report['missing']:.1%} missing, season {season}, window {window}"
    )
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<44} {detail}")
    report["passed"] = {name: bool(ok) for name, ok, _ in checks}
    out = args.path.with_suffix(".check.json")
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
