"""Pre-flight checks: is a dataset a good fit for CSDI densify -> Chronos-2?

Reads any ``prepare_*.py`` NPZ (values, optional natural ``observed`` mask)
and reports gap structure, split balance, channel coverage, distribution
shift, seasonality, cross-channel correlation, and scoreability. Optionally
overlays the runner's synthetic missingness (``--missing-mode block|random``)
on top of the natural mask, matching ``run_csdi_chronos2_selfsup.py``.

    uv run python scripts/preflight_dataset.py --data data/aqi36.npz --season 24
    uv run python scripts/preflight_dataset.py --data data/electricity.npz \
        --missing-mode block --block-length 12 --observe-length 12
    uv run python scripts/preflight_dataset.py --data data/intel_lab.npz \
        --preset intel_lab --json outputs/intel_lab_preflight.json

Exit code is 1 when any check FAILs and ``--strict`` is set.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from densiffusion.fx import build_observation_mask, load_multivariate_dataset

TIMING_KEYS = ("season", "window_length", "context", "horizon")
DEFAULTS = dict(season=24, window_length=97, context=168, horizon=24)


@dataclass
class Check:
    name: str
    value: float
    threshold: str
    status: str  # PASS / WARN / FAIL
    note: str = ""


def run_lengths(mask: np.ndarray) -> np.ndarray:
    """Lengths of consecutive True runs in a 1-D boolean array."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return edges[1::2] - edges[::2]


def constant_run_share(values: np.ndarray, observed: np.ndarray, min_run: int) -> float:
    """Fraction of observed cells sitting in runs of identical consecutive values."""
    stuck = 0
    for c in range(values.shape[1]):
        v, o = values[:, c], observed[:, c]
        same = np.zeros(len(v), dtype=bool)
        same[1:] = o[1:] & o[:-1] & (v[1:] == v[:-1])
        for length in run_lengths(same):
            if length + 1 >= min_run:
                stuck += length + 1
    return stuck / max(int(observed.sum()), 1)


def lag_mae(values: np.ndarray, observed: np.ndarray, lag: int) -> float:
    if lag >= len(values):
        return float("nan")
    both = observed[lag:] & observed[:-lag]
    if not both.any():
        return float("nan")
    return float(np.abs(values[lag:] - values[:-lag])[both].mean())


def median_abs_correlation(
    values: np.ndarray, observed: np.ndarray, *, max_channels: int, seed: int
) -> float:
    channels = np.arange(values.shape[1])
    if len(channels) > max_channels:
        channels = np.random.default_rng(seed).choice(
            channels, max_channels, replace=False
        )
    corrs = []
    for i, a in enumerate(channels):
        for b in channels[i + 1 :]:
            both = observed[:, a] & observed[:, b]
            if both.sum() < 50:
                continue
            x, y = values[both, a], values[both, b]
            if x.std() == 0 or y.std() == 0:
                continue
            corrs.append(abs(np.corrcoef(x, y)[0, 1]))
    return float(np.median(corrs)) if corrs else float("nan")


def status(ok: bool, warn: bool = False) -> str:
    if ok:
        return "PASS"
    return "WARN" if warn else "FAIL"


def preflight(
    values: np.ndarray,
    observed: np.ndarray,
    *,
    season: int,
    window_length: int,
    context: int,
    horizon: int,
    truth_observed: np.ndarray | None = None,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
    max_corr_channels: int = 40,
    seed: int = 0,
) -> tuple[list[Check], dict]:
    """``values`` / ``observed`` are ``(T, C)``. Returns checks and raw stats.

    ``observed`` is what CSDI conditions on (natural mask, possibly with
    synthetic gaps overlaid). ``truth_observed`` is where ground truth exists
    (the natural mask); it drives seasonality, correlation, and scoring.
    """
    if truth_observed is None:
        truth_observed = observed
    T, C = observed.shape
    gap_floor = max(min(season // 2, window_length // 2), 2)
    n_train = int(T * train_fraction)
    test_start = int(T * (train_fraction + validation_fraction))
    splits = {
        "train": slice(0, n_train),
        "val": slice(n_train, test_start),
        "test": slice(test_start, T),
    }
    stats: dict = {"T": T, "C": C, "observed_fraction": float(observed.mean())}
    checks: list[Check] = []

    # 1. Split balance and channel coverage.
    train_obs = float(observed[splits["train"]].mean())
    for name, sl in splits.items():
        o = observed[sl]
        stats[f"{name}_observed"] = float(o.mean())
        stats[f"{name}_min_channel_observed"] = float(o.mean(0).min())
        blackout = run_lengths((~o).all(1))
        stats[f"{name}_blackout_steps_beyond_window"] = float(
            blackout[blackout > window_length].sum() / max(len(o), 1)
        )
        stats[f"{name}_dead_channels"] = int((o.mean(0) < 0.05).sum())
    for name in ("val", "test"):
        ratio = stats[f"{name}_observed"] / max(train_obs, 1e-12)
        checks.append(
            Check(
                f"{name}_vs_train_observed_ratio",
                ratio,
                ">= 0.5",
                status(ratio >= 0.5),
                "missingness concentrated late in the series" if ratio < 0.5 else "",
            )
        )
    for name in splits:
        value = stats[f"{name}_min_channel_observed"]
        checks.append(
            Check(
                f"{name}_min_channel_observed",
                value,
                ">= 0.2",
                status(value >= 0.2),
                f"{stats[f'{name}_dead_channels']} channel(s) < 5% observed",
            )
        )
        value = stats[f"{name}_blackout_steps_beyond_window"]
        checks.append(
            Check(
                f"{name}_blackout_beyond_window",
                value,
                "<= 0.05",
                status(value <= 0.05),
                f"steps in all-channel outages > {window_length} (CSDI skips these)",
            )
        )

    # 2. Gap structure in the test region (where densification is scored).
    gaps = np.concatenate(
        [run_lengths(~observed[splits["test"], c]) for c in range(C)]
    ).astype(np.int64)
    hidden = max(int(gaps.sum()), 1)
    short = gaps < gap_floor
    long = gaps > window_length
    mid = ~short & ~long
    stats["test_gap_count"] = int(len(gaps))
    stats["test_gap_median"] = float(np.median(gaps)) if len(gaps) else 0.0
    stats["test_gap_max"] = int(gaps.max()) if len(gaps) else 0
    stats["gap_share_short"] = float(gaps[short].sum() / hidden)
    stats["gap_share_mid"] = float(gaps[mid].sum() / hidden)
    stats["gap_share_long"] = float(gaps[long].sum() / hidden)
    if len(gaps) == 0:
        checks.append(
            Check(
                "test_gap_share_mid",
                0.0,
                ">= 0.5",
                "FAIL",
                "no missing cells; use --missing-mode to add synthetic gaps",
            )
        )
    else:
        checks.append(
            Check(
                "test_gap_share_mid",
                stats["gap_share_mid"],
                ">= 0.5",
                status(stats["gap_share_mid"] >= 0.5),
                f"hidden cells in gaps [{gap_floor}, {window_length}] steps",
            )
        )
        checks.append(
            Check(
                "test_gap_share_long",
                stats["gap_share_long"],
                "<= 0.2",
                status(stats["gap_share_long"] <= 0.2),
                f"gaps > window ({window_length}): linear fallback, no conditioning",
            )
        )

    # 3. Data validity and stationarity.
    masked = np.where(truth_observed, values, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        train_mean = np.nanmean(masked[splits["train"]], 0)
        train_std = np.nanstd(masked[splits["train"]], 0)
        test_mean = np.nanmean(masked[splits["test"]], 0)
        shift = np.abs(test_mean - train_mean) / np.where(
            train_std > 0, train_std, np.nan
        )
    max_shift = float(np.nanmax(shift)) if np.isfinite(shift).any() else float("nan")
    stats["test_shift_std_per_channel"] = [float(x) for x in shift]
    checks.append(
        Check(
            "max_abs_test_shift_std",
            max_shift,
            "<= 1.0",
            status(np.isfinite(max_shift) and max_shift <= 1.0, warn=max_shift <= 2.0),
            "test level drift vs train (in train std units)",
        )
    )
    stuck = constant_run_share(values, truth_observed, min_run=max(season // 4, 6))
    stats["stuck_value_share"] = stuck
    checks.append(
        Check(
            "stuck_value_share",
            stuck,
            "<= 0.05",
            status(stuck <= 0.05, warn=True),
            "observed cells in long runs of identical values (sensor faults?)",
        )
    )
    zeros = float((values[truth_observed] == 0).mean()) if truth_observed.any() else 0.0
    stats["zero_share"] = zeros
    checks.append(
        Check(
            "zero_share",
            zeros,
            "<= 0.05",
            status(zeros <= 0.05, warn=True),
            "zeros recorded as observed (missing-as-zero?)",
        )
    )

    # 4. Learnable structure: seasonality and cross-channel correlation (train).
    tv, to = values[splits["train"]], truth_observed[splits["train"]]
    last_value = np.nanmean([lag_mae(tv, to, k) for k in range(1, horizon + 1)])
    seasonal = lag_mae(tv, to, season)
    ratio = seasonal / last_value if last_value > 0 else float("nan")
    stats["seasonal_naive_mae"] = seasonal
    stats["last_value_mae"] = float(last_value)
    checks.append(
        Check(
            "seasonal_vs_last_value_mae",
            ratio,
            "< 1.0",
            status(
                np.isfinite(ratio) and ratio < 1.0,
                warn=np.isfinite(ratio) and ratio < 1.2,
            ),
            f"lag-{season} error / mean lag-1..{horizon} error on train",
        )
    )
    corr = median_abs_correlation(tv, to, max_channels=max_corr_channels, seed=seed)
    stats["median_abs_channel_correlation"] = corr
    if C > 1:
        checks.append(
            Check(
                "median_abs_channel_correlation",
                corr,
                ">= 0.3",
                status(np.isfinite(corr) and corr >= 0.3, warn=True),
                "CSDI feature attention needs related channels",
            )
        )

    # 5. Scoreability on the runner's forecast origins.
    first = test_start + max(context, season)
    origins = list(range(first, T - horizon + 1, horizon))
    if origins:
        ctx_missing = np.array([1 - observed[o - context : o].mean() for o in origins])
        scored = int(sum(truth_observed[o : o + horizon].sum() for o in origins))
        stats["n_origins"] = len(origins)
        stats["mean_context_missing"] = float(ctx_missing.mean())
        stats["scored_cells"] = scored
        mean_missing = float(ctx_missing.mean())
        checks.append(
            Check(
                "mean_context_missing",
                mean_missing,
                "<= 0.5",
                status(mean_missing <= 0.5, warn=mean_missing <= 0.9),
                "share of each forecast context that is imputed",
            )
        )
        checks.append(
            Check(
                "scored_cells",
                float(scored),
                ">= 2000",
                status(scored >= 2000, warn=scored >= 500),
                f"observed horizon cells across {len(origins)} origins",
            )
        )
    else:
        checks.append(
            Check(
                "n_origins",
                0.0,
                ">= 1",
                "FAIL",
                "test region too short for context+horizon",
            )
        )
    return checks, stats


def format_report(path: Path, checks: list[Check], stats: dict, timing: dict) -> str:
    lines = [
        f"Pre-flight: {path}",
        f"  T={stats['T']} C={stats['C']} observed={stats['observed_fraction']:.3f}  "
        + " ".join(f"{k}={v}" for k, v in timing.items()),
        f"  observed by split: train={stats['train_observed']:.3f} "
        f"val={stats['val_observed']:.3f} test={stats['test_observed']:.3f}",
        f"  test gaps: n={stats['test_gap_count']} "
        f"median={stats['test_gap_median']:.0f} max={stats['test_gap_max']}  "
        "share short/mid/long="
        + "/".join(f"{stats[f'gap_share_{k}']:.2f}" for k in ("short", "mid", "long")),
        "",
        f"  {'status':6s} {'check':38s} {'value':>10s}  {'target':8s} note",
    ]
    for check in checks:
        lines.append(
            f"  {check.status:6s} {check.name:38s} {check.value:10.3f}  "
            f"{check.threshold:8s} {check.note}"
        )
    counts = {s: sum(c.status == s for c in checks) for s in ("PASS", "WARN", "FAIL")}
    lines += [
        "",
        f"  {counts['PASS']} pass, {counts['WARN']} warn, {counts['FAIL']} fail",
    ]
    return "\n".join(lines)


def load_preset_timing(preset: str) -> dict:
    scripts = Path(__file__).resolve().parent
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from run_csdi_chronos2_selfsup import PRESETS

    return {k: PRESETS[preset][k] for k in TIMING_KEYS}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--preset",
        default=None,
        help="season/window/context/horizon from a run_csdi_chronos2_selfsup preset",
    )
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--window-length", type=int, default=None)
    parser.add_argument("--context", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument(
        "--missing-mode",
        choices=("none", "grid", "block", "random"),
        default="none",
        help="Overlay synthetic missingness on top of the natural observed mask",
    )
    parser.add_argument("--sparse-step", type=int, default=2)
    parser.add_argument("--block-length", type=int, default=12)
    parser.add_argument("--observe-length", type=int, default=12)
    parser.add_argument("--keep-probability", type=float, default=0.5)
    parser.add_argument(
        "--series", type=int, default=0, help="Series index in values[S]"
    )
    parser.add_argument("--max-corr-channels", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--json", type=Path, default=None, help="Write checks + stats here"
    )
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 if any check fails"
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    timing = dict(DEFAULTS)
    if args.preset:
        timing.update(load_preset_timing(args.preset))
    for key in TIMING_KEYS:
        if getattr(args, key) is not None:
            timing[key] = getattr(args, key)

    values, _times, meta = load_multivariate_dataset(args.data)
    values = np.asarray(values[args.series], dtype=np.float64)
    if "observed" in meta:
        observed = np.asarray(meta["observed"][args.series], dtype=bool)
    else:
        observed = np.isfinite(values)
    observed &= np.isfinite(values)
    truth_observed = observed.copy()
    if args.missing_mode != "none":
        hidden = build_observation_mask(
            values.shape[0],
            mode=args.missing_mode,
            sparse_step=args.sparse_step,
            block_length=args.block_length,
            observe_length=args.observe_length,
            keep_probability=args.keep_probability,
            seed=args.seed,
        )
        observed &= ~np.asarray(hidden, dtype=bool)[:, None]
    values = np.where(truth_observed, values, 0.0)

    checks, stats = preflight(
        values,
        observed,
        **timing,
        truth_observed=truth_observed,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        max_corr_channels=args.max_corr_channels,
        seed=args.seed,
    )
    print(format_report(args.data, checks, stats, timing))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "data": str(args.data),
            "timing": timing,
            "missing_mode": args.missing_mode,
            "checks": [asdict(c) for c in checks],
            "stats": stats,
        }
        args.json.write_text(json.dumps(payload, indent=2, default=float))
    failed = any(c.status == "FAIL" for c in checks)
    return 1 if (failed and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
