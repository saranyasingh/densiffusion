"""One station goes offline: can a diffusion model that also sees the other
stations fill its gap, and does that improve the station's next-day forecast?

Run from the repository root (a quick CPU check):

    uv run --extra research python scripts/run_station_outage.py \
        --history-sizes 32 --imputer-steps 20 --gru-steps 20 --test-windows 50

On Modal:

    modal run --detach --env Densiffusion scripts/modal_run.py \
        --script run_station_outage.py --timeout-minutes 120 --spawn --args \
        "--seeds 0 --gru-device cuda \
         --data-path outputs/inputs/air_quality_hourly.npz"

Data: hourly PM2.5 at 12 Beijing sites (scripts/prepare_air_quality.py), as
log(1 + value), each site scaled by its dense-history mean and standard
deviation. Dense history March 2013 to 2015, test September 2016 to February
2017. A window holds CONTEXT past and HORIZON future hours of all 12 sites
from midnight, plus one target site that has no unrecorded hour in it. The
target's --outage-hours before the forecast are hidden; the other sites keep
their readings, apart from the hours they really lack.

Fills of the target's gap:
- linear: a straight line through the target's own readings
- profile: the target's average day plus a straight-line correction
  (run_dense_history.py)
- neighbors: the other sites' average at each hour, shifted by the target's
  mean difference from it over the target's observed past hours
- sssd_single: SSSD on the target alone, trained on N dense-history windows,
  hiding the outage half of the time and a random share otherwise
- sssd_multi, csdi_multi: SSSD or CSDI on all 12 sites at once, trained the
  same way with the outage placed at a random site

Forecasts of the target's next HORIZON hours, all from the same N dense-history
windows: a GRU on each fill of the target's past; grud (GRU-D on the target's
gappy past); gru_multi (a GRU reading all 12 sites' gappy pasts, no fill); and
complete (the GRU on the target's complete past, a ceiling). Stochastic fills
give N_HISTORIES pasts with N_FUTURES draws each; the rest give N_HISTORIES *
N_FUTURES draws. References: profile_forecast as in run_dense_history.py.
Fills are scored at the hidden hours, forecasts at every future hour, with CRPS
and the absolute error of the median.
"""

import argparse
import json
import logging
import time
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from run_dense_history import (
    ALL_FUTURE,
    DATASETS,
    Tools,
    daily_profiles,
    fill_scores,
    forecast_scores,
    load_series,
    pattern_targets,
    period_hours,
    profile_fill,
    profile_forecast,
    scale,
    window_profiles,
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
    impute_pasts,
    linear_fill,
    train_gru,
    train_imputer,
)
from torch import nn

from densiffusion.architectures.csdi import CSDIDenoiser
from densiffusion.architectures.sssd import SSSDDenoiser
from densiffusion.contracts import Array, Mask
from densiffusion.samplers import DDPMSampler
from densiffusion.training import TrainingConfig

ARMS = (
    "linear",
    "profile",
    "neighbors",
    "sssd_single",
    "sssd_multi",
    "csdi_multi",
    "grud",
    "gru_multi",
    "complete",
)
CONSTANT = ("linear", "profile", "neighbors")  # fills that need no training
TRAINED = ("sssd_single", "sssd_multi", "csdi_multi")
MAX_HISTORY = 2048


@dataclass
class Windows:
    values: Array  # (n, LENGTH, sites) scaled; NaN where unrecorded
    targets: Array  # (n,) site that goes offline and is forecast
    starts: Array  # (n,) first hour, counted from the data start (a midnight)

    def take(self, rows) -> "Windows":
        return Windows(self.values[rows], self.targets[rows], self.starts[rows])

    def __len__(self) -> int:
        return len(self.values)

    def target(self, array: Array | None = None) -> Array:
        """(n, LENGTH, 1): the target site's column of array (default: values)."""
        array = self.values if array is None else array
        return array[np.arange(len(self))[:, None], :, self.targets[:, None]].transpose(
            0, 2, 1
        )

    def view(self) -> TargetView:
        """The target series alone, for the single-series helpers."""
        return TargetView(self.target(), self.targets, self.starts)


def station_windows(
    scaled: Array, first: int, last: int, count: int, rng: np.random.Generator
) -> Windows:
    """count (start, target) windows from [first, last); targets fully recorded."""
    starts = np.arange(first, last - LENGTH + 1, 24)
    unrecorded = np.concatenate(
        (np.zeros((len(scaled), 1), dtype=int), np.isnan(scaled).cumsum(axis=1)), 1
    )
    pairs = np.array(
        [
            (start, site)
            for start in starts
            for site in range(len(scaled))
            if unrecorded[site, start + LENGTH] == unrecorded[site, start]
        ]
    )
    chosen = pairs[rng.choice(len(pairs), size=count, replace=False)]
    values = np.stack([scaled[:, start : start + LENGTH].T for start, _ in chosen])
    return Windows(values, chosen[:, 1], chosen[:, 0])


def outage_mask(windows: Windows, hours: int, *, hide_future: bool) -> Mask:
    """(n, LENGTH, sites): unrecorded readings plus the target's outage.

    The outage covers the target's `hours` just before the forecast; with
    hide_future every site's future is hidden too (as at test time).
    """
    hidden = np.isnan(windows.values)
    rows = np.arange(len(windows))[:, None]
    hours_out = np.arange(CONTEXT - hours, CONTEXT)[None, :]
    hidden[rows, hours_out, windows.targets[:, None]] = True
    if hide_future:
        hidden[:, CONTEXT:] = True
    return hidden


def outage_targets(hours: int):
    """Training targets: an outage at a random site in half of the windows.

    The other half (and windows whose outage would hide nothing) hide a random
    share of the available readings instead.
    """

    def targets(available: Mask, rng: np.random.Generator) -> Mask:
        count, length, sites = available.shape
        shaped = np.zeros_like(available)
        rows = np.arange(count)[:, None]
        hours_out = np.arange(length - hours, length)[None, :]
        shaped[rows, hours_out, rng.integers(sites, size=(count, 1))] = True
        shaped &= available
        mixed = hide_some(available, rng)
        use = (rng.random(count) < 0.5) & shaped.any(axis=(1, 2))
        return np.where(use[:, None, None], shaped, mixed)

    return targets


def neighbor_fill(windows: Windows, hidden: Mask) -> Array:
    """(n, 1, CONTEXT, 1): the other sites' mean, shifted to the target's level."""
    past, gaps = windows.values[:, :CONTEXT], hidden[:, :CONTEXT]
    is_target = np.arange(past.shape[2])[None, :] == windows.targets[:, None]
    others = ~gaps & ~is_target[:, None, :]
    count = others.sum(axis=2)
    mean = np.where(others, np.nan_to_num(past), 0).sum(axis=2) / np.maximum(count, 1)
    target = windows.target(np.nan_to_num(past))[..., 0]
    target_gap = windows.target(gaps)[..., 0]
    target = np.where(target_gap, 0, target)  # hidden values are never used
    both = ~target_gap & (count > 0)
    shift = ((target - mean) * both).sum(axis=1, keepdims=True) / np.maximum(
        both.sum(axis=1, keepdims=True), 1
    )
    filled = np.where(target_gap & (count > 0), mean + shift, target)
    left = target_gap & (count == 0)  # no other site either: a straight line
    filled = linear_fill(filled[..., None], left[..., None])
    return filled[:, None]


class MultiGRU(nn.Module):
    """GRUForecaster for (value, observed) pairs of every site at once."""

    def __init__(self, sites: int, *, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(2 * sites, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 2 * HORIZON)

    def forward(self, past: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        states, _ = self.gru(past)
        mean, scale = self.head(states[:, -1]).chunk(2, dim=-1)
        return mean, F.softplus(scale) + 1e-3


def multi_inputs(windows: Windows, hidden: Mask) -> Array:
    """(n, CONTEXT, 2 * sites): every site's past (0 where hidden) and indicators."""
    gaps = hidden[:, :CONTEXT]
    values = np.where(gaps, 0, np.nan_to_num(windows.values[:, :CONTEXT]))
    return np.concatenate((values, (~gaps).astype(float)), axis=-1)


def draws(model: nn.Module, inputs: Array, *, n_draws: int, seed: int) -> Array:
    """(batch, histories * n_draws, HORIZON, 1) for (batch, histories, CONTEXT, k)."""
    batch, histories = inputs.shape[:2]
    device = next(model.parameters()).device
    flat = inputs.reshape(batch * histories, CONTEXT, inputs.shape[-1])
    with torch.no_grad():
        mean, std = model(torch.as_tensor(flat, dtype=torch.float32, device=device))
    mean, std = mean.cpu().double().numpy(), std.cpu().double().numpy()
    noise = np.random.default_rng(seed).standard_normal((len(mean), n_draws, HORIZON))
    samples = mean[:, None] + std[:, None] * noise
    return samples.reshape(batch, histories * n_draws, HORIZON, 1)


def fill_target(
    arm: str,
    windows: Windows,
    hidden: Mask,
    tools: Tools,
    *,
    copies: int,
    seed: int,
) -> Array:
    """(n, copies or 1, CONTEXT, 1) fills of the target's past by arm."""
    view = windows.view()
    target_hidden = windows.target(hidden)
    observed = np.where(target_hidden, 0, view.values)[:, :CONTEXT]
    gaps = target_hidden[:, :CONTEXT]
    if arm in ("grud", "gru_multi"):
        return observed[:, None]
    if arm == "complete":
        return view.values[:, None, :CONTEXT]
    if arm == "linear":
        return linear_fill(observed, gaps)[:, None]
    if arm == "profile":
        profile = window_profiles(tools, view)[:, :CONTEXT]
        return profile_fill(observed, gaps, profile)[:, None]
    if arm == "neighbors":
        return neighbor_fill(windows, hidden)
    sampler = tools.samplers[arm]
    if arm == "sssd_single":
        return impute_pasts(
            view.values, target_hidden, sampler, n_samples=copies, seed=seed
        )
    values = np.where(hidden, 0, np.nan_to_num(windows.values))
    fills = impute_pasts(values, hidden, sampler, n_samples=copies, seed=seed)
    return fills[np.arange(len(windows)), :, :, windows.targets][..., None]


def parse_arms(text: str) -> list[str]:
    arms = [arm.strip() for arm in text.split(",") if arm.strip()]
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown or not arms:
        raise ValueError(f"Unknown arms {unknown}; choose from {', '.join(ARMS)}")
    return arms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outage-hours", type=int, default=24)
    parser.add_argument("--history-sizes", default="128,512,2048")
    parser.add_argument("--imputer-steps", type=int, default=1500)
    parser.add_argument("--gru-steps", type=int, default=3000)
    parser.add_argument("--test-windows", type=int, default=TEST_WINDOWS)
    parser.add_argument("--device", default="cpu", help="for the imputers")
    parser.add_argument("--gru-device", default="cpu")
    parser.add_argument("--seeds", default="0", help="comma-separated, run in turn")
    parser.add_argument("--data-path", type=Path, default=DATASETS["air_quality"].path)
    parser.add_argument("--arms", type=parse_arms, default=",".join(ARMS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.history_sizes = sorted(int(size) for size in args.history_sizes.split(","))
    if args.history_sizes[-1] > MAX_HISTORY:
        raise SystemExit(f"--history-sizes must be at most {MAX_HISTORY}")
    args.output = args.output or Path(
        f"outputs/station_outage/outage{args.outage_hours}"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in (int(seed) for seed in args.seeds.split(",")):
        run(args, seed)


def run(args: argparse.Namespace, seed: int) -> None:
    """One seed: every history size; results go to <output>/seed<seed>.json."""
    path = args.output / f"seed{seed}.json"
    tag = f"[outage {args.outage_hours} seed {seed}]"
    rng = np.random.default_rng(seed)
    dataset = DATASETS["air_quality"]
    loads, start = load_series(dataset, args.data_path)
    history_end, test_start = period_hours(
        start, dataset.history_end, dataset.test_start
    )
    scaled = scale(loads, history_end)
    sites = len(scaled)
    first_weekday = datetime.fromisoformat(start).weekday()
    tools = Tools(daily_profiles(scaled, history_end, first_weekday), first_weekday)
    tools.samplers = {}

    # The test windows and their outages are the same for every seed.
    test = station_windows(
        scaled,
        test_start,
        scaled.shape[1],
        args.test_windows,
        np.random.default_rng(999),
    )
    test_hidden = outage_mask(test, args.outage_hours, hide_future=True)
    past, future = test.view().values[:, :CONTEXT], test.view().values[:, CONTEXT:]
    target_test_hidden = test.target(test_hidden)
    history = station_windows(scaled, 0, history_end, MAX_HISTORY, rng)
    history_hidden = outage_mask(history, args.outage_hours, hide_future=False)

    results = {
        "data": "air_quality",
        "pattern": "station_outage",
        "outage_hours": args.outage_hours,
        "seed": seed,
        "test_windows": len(test),
        "references": {
            "profile_forecast": forecast_scores(
                profile_forecast(test.view(), target_test_hidden, tools), future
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

    test_fills = {}
    for arm in CONSTANT:
        if arm in args.arms:
            test_fills[arm] = fill_target(
                arm, test, test_hidden, tools, copies=1, seed=seed + 1
            )
            results["fills"][arm] = fill_scores(
                test_fills[arm], past, target_test_hidden
            )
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
        single = [(part.view().values[:, :CONTEXT],) for part, _ in (train, validation)]
        single = [(v, np.zeros_like(v, dtype=bool)) for (v,) in single]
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
                pattern_targets("outage", 0.0, block_hours=args.outage_hours),
            ),
            "sssd_multi": (
                multi,
                lambda: SSSDDenoiser(sites),
                outage_targets(args.outage_hours),
            ),
            "csdi_multi": (
                multi,
                partial(CSDIDenoiser, sites),
                outage_targets(args.outage_hours),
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
            size_fills[arm] = fill_target(
                arm, test, test_hidden, tools, copies=N_HISTORIES, seed=seed + 1
            )
            entry["fills"][arm] = fill_scores(size_fills[arm], past, target_test_hidden)
            lap(f"{size} {arm} test fills")

        entry["forecast"] = {}
        target_train = train[0].view().values
        mean = float(target_train[~train[0].target(train[1])].mean())
        for arm in args.arms:
            complete = arm == "complete"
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
                        complete=complete,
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
                else:  # grud and complete
                    fills = fill_target(arm, test, test_hidden, tools, copies=1, seed=0)
                shown = (
                    np.zeros_like(target_test_hidden)
                    if complete
                    else target_test_hidden
                )
                inputs = gru_inputs(
                    fills, np.repeat(shown[:, None, :CONTEXT], fills.shape[1], axis=1)
                )
                n_draws = N_FUTURES if fills.shape[1] > 1 else N_HISTORIES * N_FUTURES
            samples = draws(forecaster, inputs, n_draws=n_draws, seed=seed)
            entry["forecast"][arm] = forecast_scores(samples, future)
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
