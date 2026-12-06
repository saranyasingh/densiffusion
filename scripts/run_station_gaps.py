"""A weather station with real gaps, next to stations without: does a diffusion
model that also sees the neighbours fill the gaps better, and does that improve
the station's next-day forecast?

Run from the repository root (a quick CPU check):

    uv run --extra research python scripts/run_station_gaps.py \
        --history-sizes 32 --imputer-steps 20 --gru-steps 20 --test-windows 20

On Modal:

    modal run --detach --env Densiffusion scripts/modal_run.py \
        --script run_station_gaps.py --timeout-minutes 120 --spawn --args \
        "--seeds 0 --gru-device cuda \
         --data-path outputs/inputs/isd_neighbors_hourly.npz"

Data: scripts/prepare_isd_temperature.py --set neighbors: 11 groups of 4 US
weather stations, hourly temperature on a relative calendar (2001-2002 dense
history, 2003 sparse recent, 2004 test). The first station of each group went
from dense to sparse (its own real gaps); the other three are its nearest
stations that stayed nearly complete. Each station is scaled by its
dense-history mean and standard deviation.

A window holds CONTEXT past and HORIZON future hours of a group's 4 stations
from midnight, and one target station. Dense-history windows (for training):
any station without an unrecorded hour in the window can be the target, and
its past gets the gaps of a real recent window of a sparse station. Test
windows: the sparse station is the target, with its real gaps (20-95% of its
past and at least half of its future recorded); the other stations keep their
readings, apart from the hours they really lack.

Fills of the target's past (as in run_station_outage.py):
- linear, profile, neighbors (the other stations' mean, shifted to the target)
- sssd_single: SSSD on the target alone, trained on dense-history windows
  given real gap shapes half of the time and a random share otherwise
- sssd_multi, csdi_multi: SSSD or CSDI on all 4 stations, trained the same way
  with the real gap shape at a random station

Forecasts of the target's next HORIZON hours, all from the same N dense-history
windows: a GRU on each fill; grud (GRU-D on the gappy past); gru_multi (a GRU
reading all 4 stations' gappy pasts, no fill). No complete arm: the target's
real gaps have no known values. Fills are scored at recorded target hours
hidden in the shape of another test window's gaps (the fill check); forecasts
at the target's recorded future hours. Reference: profile_forecast.
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import date, datetime
from functools import partial
from pathlib import Path

import numpy as np
from run_dense_history import (
    ALL_FUTURE,
    NATURAL_FUTURE,
    NATURAL_PAST,
    Tools,
    check_gaps,
    daily_profiles,
    fill_scores,
    forecast_scores,
    pattern_targets,
    period_hours,
    profile_forecast,
    scale,
)
from run_dense_history import Windows as TargetView
from run_impute_then_forecast import (
    CONTEXT,
    HORIZON,
    LENGTH,
    N_FUTURES,
    N_HISTORIES,
    TEST_WINDOWS,
    GRUDForecaster,
    GRUForecaster,
    forecaster_data,
    gru_inputs,
    hide_some,
    train_gru,
    train_imputer,
)
from run_station_outage import MultiGRU, Windows, draws, fill_target, multi_inputs

from densiffusion.architectures.csdi import CSDIDenoiser
from densiffusion.architectures.sssd import SSSDDenoiser
from densiffusion.contracts import Array, Mask
from densiffusion.samplers import DDPMSampler
from densiffusion.training import TrainingConfig

DATA = Path("data/isd_neighbors_hourly.npz")
HISTORY_END, TEST_START = date(2003, 1, 1), date(2004, 1, 1)  # relative calendar
ARMS = (
    "linear",
    "profile",
    "neighbors",
    "sssd_single",
    "sssd_multi",
    "csdi_multi",
    "grud",
    "gru_multi",
)
CONSTANT = ("linear", "profile", "neighbors")  # fills that need no training
TRAINED = ("sssd_single", "sssd_multi", "csdi_multi")
MAX_HISTORY = 2048
RECENT_WINDOWS = 512  # real gappy windows whose gap shapes training borrows


@dataclass
class GroupWindows(Windows):
    rows: Array | None = None  # (n, sites) data row of each station in the window

    def take(self, rows) -> "GroupWindows":
        return GroupWindows(
            self.values[rows], self.targets[rows], self.starts[rows], self.rows[rows]
        )

    def view(self) -> TargetView:
        """The target series alone, with its own data row's profile."""
        clients = self.rows[np.arange(len(self)), self.targets]
        return TargetView(self.target(), clients, self.starts)


def load(path: Path) -> tuple[Array, str]:
    """(groups, stations, hours) temperatures and the ISO start time."""
    if not path.exists():
        prepare = Path(__file__).with_name("prepare_isd_temperature.py")
        subprocess.run(
            [sys.executable, str(prepare), "--set", "neighbors", "--output", str(path)],
            check=True,
        )
    with np.load(path, allow_pickle=False) as data:
        return data["values"].astype(float), str(data["start"])


def group_windows(
    flat: Array,
    groups: Array,
    first: int,
    last: int,
    count: int,
    rng: np.random.Generator,
    *,
    gappy: bool = False,
) -> GroupWindows:
    """Up to count windows from midnights in [first, last).

    flat holds one station per row; groups (groups, stations) gives each
    group's rows, sparse station first. By default any station without an
    unrecorded hour in the window can be the target. With gappy the target is
    the sparse station, with NATURAL_PAST of its past and at least
    NATURAL_FUTURE of its future recorded.
    """
    recorded = ~np.isnan(flat)
    candidates = []
    low, high = NATURAL_PAST
    for group, members in enumerate(groups):
        for start in range(first, last - LENGTH + 1, 24):
            if gappy:
                row = recorded[members[0]]
                past = row[start : start + CONTEXT].mean()
                future = row[start + CONTEXT : start + LENGTH].mean()
                if low <= past <= high and future >= NATURAL_FUTURE:
                    candidates.append((group, start, 0))
                continue
            for position, member in enumerate(members):
                if recorded[member, start : start + LENGTH].all():
                    candidates.append((group, start, position))
    candidates = np.array(candidates)
    picked = rng.choice(
        len(candidates), size=min(count, len(candidates)), replace=False
    )
    chosen = candidates[picked]
    values = np.stack(
        [flat[groups[group], start : start + LENGTH].T for group, start, _ in chosen]
    )
    return GroupWindows(values, chosen[:, 2], chosen[:, 1], groups[chosen[:, 0]])


def put_on_target(mask: Mask, windows: Windows, column: Mask) -> Mask:
    """mask with (n, hours) column OR-ed into each window's target station."""
    mask = mask.copy()
    rows = np.arange(len(windows))[:, None]
    hours = np.arange(column.shape[1])[None, :]
    mask[rows, hours, windows.targets[:, None]] |= column
    return mask


def with_real_gaps(windows: Windows, bank: Mask, rng: np.random.Generator) -> Mask:
    """Unrecorded readings, plus a random bank row's past gaps on each target."""
    shapes = bank[rng.integers(len(bank), size=len(windows)), :CONTEXT, 0]
    return put_on_target(np.isnan(windows.values), windows, shapes)


def real_gap_targets(bank: Mask):
    """Training targets: a real gap shape at a random station in half of the
    windows, and a random share of the available readings otherwise."""

    def targets(available: Mask, rng: np.random.Generator) -> Mask:
        count, length, sites = available.shape
        shaped = np.zeros_like(available)
        shapes = bank[rng.integers(len(bank), size=count), :length, 0]
        rows, hours = np.arange(count)[:, None], np.arange(length)[None, :]
        shaped[rows, hours, rng.integers(sites, size=(count, 1))] = shapes
        shaped &= available
        mixed = hide_some(available, rng)
        use = (
            (rng.random(count) < 0.5)
            & shaped.any(axis=(1, 2))
            & (available & ~shaped).any(axis=(1, 2))
        )
        return np.where(use[:, None, None], shaped, mixed)

    return targets


def parse_arms(text: str) -> list[str]:
    arms = [arm.strip() for arm in text.split(",") if arm.strip()]
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown or not arms:
        raise ValueError(f"Unknown arms {unknown}; choose from {', '.join(ARMS)}")
    return arms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--history-sizes", default="128,512,2048")
    parser.add_argument("--imputer-steps", type=int, default=1500)
    parser.add_argument("--gru-steps", type=int, default=3000)
    parser.add_argument("--test-windows", type=int, default=TEST_WINDOWS)
    parser.add_argument("--device", default="cpu", help="for the imputers")
    parser.add_argument("--gru-device", default="cpu")
    parser.add_argument("--seeds", default="0", help="comma-separated, run in turn")
    parser.add_argument("--data-path", type=Path, default=DATA)
    parser.add_argument("--arms", type=parse_arms, default=",".join(ARMS))
    parser.add_argument("--output", type=Path, default=Path("outputs/station_gaps"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.history_sizes = sorted(int(size) for size in args.history_sizes.split(","))
    if args.history_sizes[-1] > MAX_HISTORY:
        raise SystemExit(f"--history-sizes must be at most {MAX_HISTORY}")
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in (int(seed) for seed in args.seeds.split(",")):
        run(args, seed)


def run(args: argparse.Namespace, seed: int) -> None:
    """One seed: every history size; results go to <output>/seed<seed>.json."""
    path = args.output / f"seed{seed}.json"
    tag = f"[station gaps seed {seed}]"
    rng = np.random.default_rng(seed)
    values, start = load(args.data_path)
    count, sites, hours = values.shape
    groups = np.arange(count * sites).reshape(count, sites)
    history_end, test_start = period_hours(start, HISTORY_END, TEST_START)
    flat = scale(values.reshape(count * sites, hours), history_end)
    first_weekday = datetime.fromisoformat(start).weekday()
    tools = Tools(daily_profiles(flat, history_end, first_weekday), first_weekday)
    tools.samplers = {}

    # Gap shapes of real recent windows, for the dense-history training windows.
    recent = group_windows(
        flat, groups, history_end, test_start, RECENT_WINDOWS, rng, gappy=True
    )
    bank = np.isnan(recent.target())
    # The test windows are the same for every seed.
    test = group_windows(
        flat,
        groups,
        test_start,
        hours,
        args.test_windows,
        np.random.default_rng(999),
        gappy=True,
    )
    test_hidden = np.isnan(test.values)
    test_hidden[:, CONTEXT:] = True  # the future is never shown
    future_seen = ~np.isnan(test.target())[:, CONTEXT:]
    test.values = np.nan_to_num(test.values)  # unrecorded hours are never used
    target_test_hidden = test.target(test_hidden)
    check = check_gaps(target_test_hidden)  # (n, LENGTH, 1), recorded past hours
    check_hidden = put_on_target(test_hidden, test, check[..., 0])
    past, future = test.view().values[:, :CONTEXT], test.view().values[:, CONTEXT:]
    history = group_windows(flat, groups, 0, history_end, MAX_HISTORY, rng)
    history_hidden = with_real_gaps(history, bank, rng)

    results = {
        "data": "weather_neighbors",
        "pattern": "natural_station_gaps",
        "seed": seed,
        "test_windows": len(test),
        "rate": float(target_test_hidden[:, :CONTEXT].mean()),
        "check_rate": float(check[:, :CONTEXT].mean()),
        "future_recorded": float(future_seen.mean()),
        "references": {
            "profile_forecast": forecast_scores(
                profile_forecast(test.view(), target_test_hidden, tools),
                future,
                future_seen,
            )
        },
        "fills": {},
        "sizes": {},
    }
    start_time = time.perf_counter()
    timing = {}

    def lap(name: str) -> None:
        nonlocal start_time
        timing[name] = round(time.perf_counter() - start_time, 1)
        start_time = time.perf_counter()

    def test_fill(arm: str, copies: int) -> tuple[Array, dict[str, float]]:
        """Fills for forecasting, and fill scores at the check hours."""
        fills = fill_target(arm, test, test_hidden, tools, copies=copies, seed=seed + 1)
        checked = fill_target(
            arm, test, check_hidden, tools, copies=copies, seed=seed + 1
        )
        return fills, fill_scores(checked, past, check)

    test_fills = {}
    for arm in CONSTANT:
        if arm in args.arms:
            test_fills[arm], results["fills"][arm] = test_fill(arm, 1)
    results["timing_seconds"] = dict(timing)
    timing.clear()
    logging.info("%s fills %s", tag, results["fills"])
    path.write_text(json.dumps(results, indent=2))

    config = TrainingConfig(
        diffusion_steps=50, beta_start=1e-4, beta_end=0.2, device=args.device
    )
    sampling = replace(config, batch_size=1024)
    for size in args.history_sizes:
        cut = max(2, size // 5)
        windows, hidden = history.take(slice(size)), history_hidden[:size]
        train = (windows.take(slice(cut, None)), hidden[cut:])
        validation = (windows.take(slice(cut)), hidden[:cut])
        entry = {"windows": {"train": size - cut, "validation": cut}, "fills": {}}
        size_fills = dict(test_fills)
        # Imputers learn from the past alone, as they are used at test time;
        # only truly unrecorded readings count as missing.
        single = [
            (part.view().values[:, :CONTEXT], np.zeros((len(part), CONTEXT, 1), bool))
            for part, _ in (train, validation)
        ]
        multi = [
            (
                np.nan_to_num(part.values[:, :CONTEXT]),
                np.isnan(part.values[:, :CONTEXT]),
            )
            for part, _ in (train, validation)
        ]
        builders = {
            "sssd_single": (
                single,
                lambda: SSSDDenoiser(1),
                pattern_targets("natural", 0.0, bank=bank),
            ),
            "sssd_multi": (multi, lambda: SSSDDenoiser(sites), real_gap_targets(bank)),
            "csdi_multi": (
                multi,
                partial(CSDIDenoiser, sites),
                real_gap_targets(bank),
            ),
        }
        for arm in TRAINED:
            if arm not in args.arms:
                continue
            data, denoiser, targets = builders[arm]
            model = train_imputer(
                *data,
                config=config,
                steps=args.imputer_steps,
                seed=seed,
                targets=targets,
                denoiser=denoiser,
            )
            tools.samplers[arm] = DDPMSampler(model, sampling)
            lap(f"{size} {arm} training")
            size_fills[arm], entry["fills"][arm] = test_fill(arm, N_HISTORIES)
            lap(f"{size} {arm} test fills")

        entry["forecast"] = {}
        target_train = train[0].view().values
        mean = float(target_train[~train[0].target(train[1])].mean())
        for arm in args.arms:
            if arm == "gru_multi":
                sets = [
                    (
                        multi_inputs(part, part_hidden),
                        part.view().values[:, CONTEXT:],
                        np.ones((len(part), HORIZON), dtype=bool),
                    )
                    for part, part_hidden in (train, validation)
                ]
                factory = partial(MultiGRU, sites)
            else:
                sets = [
                    forecaster_data(
                        part.view().values,
                        part.target(part_hidden),
                        fill_target(
                            arm, part, part_hidden, tools, copies=1, seed=seed + 10 + i
                        ),
                        ALL_FUTURE,
                        complete=False,
                    )
                    for i, (part, part_hidden) in enumerate((train, validation))
                ]
                factory = (
                    partial(GRUDForecaster, mean) if arm == "grud" else GRUForecaster
                )
            forecaster = train_gru(
                *sets,
                steps=args.gru_steps,
                seed=seed,
                device=args.gru_device,
                factory=factory,
            )
            if arm == "gru_multi":
                inputs = multi_inputs(test, test_hidden)[:, None]
                n_draws = N_HISTORIES * N_FUTURES
            else:
                if arm in size_fills:
                    fills = size_fills[arm]
                else:  # grud
                    fills = fill_target(arm, test, test_hidden, tools, copies=1, seed=0)
                inputs = gru_inputs(
                    fills,
                    np.repeat(
                        target_test_hidden[:, None, :CONTEXT], fills.shape[1], axis=1
                    ),
                )
                n_draws = N_FUTURES if fills.shape[1] > 1 else N_HISTORIES * N_FUTURES
            samples = draws(forecaster, inputs, n_draws=n_draws, seed=seed)
            entry["forecast"][arm] = forecast_scores(samples, future, future_seen)
            lap(f"{size} {arm} gru")
        entry["timing_seconds"] = dict(timing)
        timing.clear()
        results["sizes"][str(size)] = entry
        logging.info(
            "%s size %d fills %s forecasts %s",
            tag,
            size,
            {k: round(v["crps"], 4) for k, v in entry["fills"].items()},
            {k: round(v["crps"], 4) for k, v in entry["forecast"].items()},
        )
        path.write_text(json.dumps(results, indent=2))
    logging.info("%s done: %s", tag, path)


if __name__ == "__main__":
    main()
