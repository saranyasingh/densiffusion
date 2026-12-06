"""Does forecasting from a densified past help on real exchange rates? SSSD on FRED.

Run from the repository root, on Modal (about 1-2 hours on an L4):

    modal run --env Densiffusion scripts/modal_run.py \
        --script run_sssd_fred.py --args "--output outputs/sssd_fred"

The data are the nine FRED H.10 daily exchange rates (public domain) from
scripts/prepare_fred_fx.py, downloaded first if data/fred_fx.npz is missing,
scaled so a daily move in the training period is about one unit. The model
observes every second trading day: each window has CONTEXT past and HORIZON
future points DT = 2 trading days apart, and the days in between are held out.

As in scripts/run_sssd_forecast.py, an SSSD imputer is trained on the observed
grid (4 -> 2 trading days), then three identical SSSD forecasters: direct,
past densified once (to daily), and past densified twice (to half-days, finer
than any data). Only the test past is densified; forecasts are scored with
CRPS at the observed future times on non-overlapping test windows.

--arms picks the forecasters (default: direct, densified_x2, densified_x4):

- direct: the observed past -> the HORIZON observed future points
- direct_long: the same, trained for twice the epochs (a compute control)
- densified_xF: past and future densified F times; trained on every densified
  future point, including filled-in ones; scored at the observed future times
- past_only_xF: only the past densified F times; trained and scored on the
  HORIZON observed future points, the same targets as direct

References: a random walk with the training period's daily variance (one unit)
and the last observed value. The daily fills of the test past are also scored
against the real held-out days, next to the random-walk bridge and linear
interpolation.
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from run_sssd_forecast import (
    crps_at_new_points,
    dense_training_windows,
    densify,
    forecast,
    future_mask,
)

from densiffusion.architectures.sssd import SSSDDenoiser
from densiffusion.baselines import GPPosteriorSampler
from densiffusion.contracts import Array, Densifier, Mask
from densiffusion.fred import fx_windows
from densiffusion.gp.posterior import gp_posterior
from densiffusion.metrics import evaluate
from densiffusion.models import ImputationModel
from densiffusion.pipeline import impute
from densiffusion.samplers import DDPMSampler
from densiffusion.training import TrainingConfig, train_densifier

DATA = Path("data/fred_fx.npz")
CONTEXT = 32
HORIZON = 8
FACTOR = 2  # the model observes every FACTOR-th trading day
DT = float(FACTOR)  # trading days between observed points
DAILY_LENGTH = (CONTEXT + HORIZON - 1) * FACTOR + 1
ARMS = (
    "direct",
    "direct_long",
    "densified_x2",
    "densified_x4",
    "past_only_x2",
    "past_only_x4",
)
N_HISTORIES = 10
N_FUTURES = 10


def fred_windows(log_prices: Array, *, train_stride: int, limit: int | None = None):
    """Observed-grid windows per split, plus the daily test windows behind them.

    Training and validation windows overlap (stride `train_stride` days); test
    windows do not. Every window starts at 0 in training-scale units.
    """
    overlapping = fx_windows(
        log_prices, window_length=DAILY_LENGTH, stride=train_stride
    )
    separate = fx_windows(log_prices, window_length=DAILY_LENGTH, stride=DAILY_LENGTH)
    cap = slice(None, limit)
    test = separate["test"]
    return {
        "train": overlapping["train"]["values"][cap, ::FACTOR],
        "validation": overlapping["validation"]["values"][cap, ::FACTOR],
        "test": test["values"][cap, ::FACTOR],
        "test_daily": test["values"][cap],
        "test_times": test["times"][cap],
        "test_series": test["series"][cap],
    }


def last_value_forecast(past: Array, horizon: int) -> Array:
    """(batch, 1, horizon, channels): the last past value repeated."""
    return np.repeat(past[:, None, -1:], horizon, axis=2)


def linear_fills(coarse: Array) -> Array:
    """(batch, 1, 2 * time - 1, channels): midpoints between observations."""
    fills = np.repeat(coarse, 2, axis=1)[:, :-1].copy()
    fills[:, 1::2] = (coarse[:, :-1] + coarse[:, 1:]) / 2
    return fills[:, None]


def past_only_mask(levels: int) -> Mask:
    """(time,) mask for a past densified `levels` times plus HORIZON future points."""
    mask = np.zeros((CONTEXT - 1) * 2**levels + 1 + HORIZON, dtype=bool)
    mask[-HORIZON:] = True
    return mask


def past_only_windows(
    values: Array, sampler: Densifier, *, levels: int, dt: float, seed: int
) -> Array:
    """Densify each window's past once; keep its HORIZON real future points."""
    past = densify(
        values[:, :CONTEXT], sampler, levels=levels, n_samples=1, dt=dt, seed=seed
    )
    return np.concatenate((past[:, 0], values[:, CONTEXT:]), axis=1)


def forecast_past_only(
    past: Array,
    densifier: Densifier,
    forecaster: Densifier,
    *,
    levels: int,
    n_histories: int,
    n_futures: int,
    dt: float,
    seed: int,
) -> Array:
    """Forecast the HORIZON observed future points from a densified past.

    The past is densified n_histories times, and each completion gets
    n_futures forecasts of the future at the observed spacing only, so the
    forecaster's targets match the direct forecaster's. Draws are pooled into
    (batch, n_histories * n_futures, HORIZON, channels).
    """
    batch, _, channels = past.shape
    histories = densify(
        past, densifier, levels=levels, n_samples=n_histories, dt=dt, seed=seed
    )
    histories = histories.reshape(batch * n_histories, -1, channels)
    window = np.concatenate(
        (histories, np.zeros((len(histories), HORIZON, channels))), axis=1
    )
    hidden = np.broadcast_to(past_only_mask(levels)[None, :, None], window.shape)
    draws = impute(
        window,
        forecaster,
        factor=1,
        n_samples=n_futures,
        dt=dt / 2**levels,
        seed=seed + levels + 1,
        mask=hidden,
    )
    draws = draws.reshape(batch, n_histories * n_futures, -1, channels)
    return draws[:, :, -HORIZON:].copy()


def parse_arms(text: str) -> list[str]:
    arms = [arm.strip() for arm in text.split(",") if arm.strip()]
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown or not arms:
        raise ValueError(f"Unknown arms {unknown}; choose from {', '.join(ARMS)}")
    return arms


def load_log_prices(path: Path) -> Array:
    if not path.exists():
        prepare = Path(__file__).with_name("prepare_fred_fx.py")
        subprocess.run(
            [sys.executable, str(prepare), "--output", str(path)], check=True
        )
    with np.load(path, allow_pickle=False) as data:
        config = json.loads(data["config"].item())
        days = data["values"].shape[1]
        logging.info(
            "[fred] data %s to %s, %d days", config["start"], config["end"], days
        )
        return data["values"][..., 0], {
            "start": config["start"],
            "end": config["end"],
            "days": days,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--train-stride", type=int, default=5)
    parser.add_argument("--limit", type=int, help="cap windows per split (smoke tests)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--arms",
        type=parse_arms,
        default="direct,densified_x2,densified_x4",
        help=f"comma-separated forecasters: {', '.join(ARMS)}",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/sssd_fred"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    timing = {}

    def lap(name):
        nonlocal start
        timing[name] = round(time.perf_counter() - start, 1)
        start = time.perf_counter()
        logging.info("[fred] %s took %.0f s", name, timing[name])

    log_prices, data_range = load_log_prices(DATA)
    windows = fred_windows(log_prices, train_stride=args.train_stride, limit=args.limit)
    train, validation, test = windows["train"], windows["validation"], windows["test"]
    past, future = test[:, :CONTEXT], test[:, CONTEXT:]
    times = np.broadcast_to(np.arange(CONTEXT + HORIZON) * DT, test.shape[:2])
    random_walk = GPPosteriorSampler(
        partial(gp_posterior, kernel="brownian", variance=1.0)
    )
    results = {
        "data": data_range,
        "windows": {k: len(windows[k]) for k in ("train", "validation", "test")},
    }
    logging.info("[fred] windows %s", results["windows"])

    config = TrainingConfig(
        epochs=args.epochs,
        diffusion_steps=50,
        beta_start=1e-4,
        beta_end=0.2,
        device=args.device,
    )

    def sampler_factory(model):
        # Larger sampling batches only change speed, not the draws' distribution.
        return DDPMSampler(model, replace(config, batch_size=1024))

    def fit(name, train_values, validation_values, *, spacing, mask=None, epochs=None):
        torch.manual_seed(args.seed)
        model = ImputationModel(SSSDDenoiser(1))
        train_densifier(
            model,
            train_values,
            validation_values,
            config=replace(config, epochs=epochs or config.epochs),
            dt=spacing,
            seed=args.seed,
            checkpoint=args.output / f"{name}.pt",
            train_mask=mask,
            validation_mask=mask,
        )
        return sampler_factory(model)

    hidden_future = np.broadcast_to(
        future_mask(CONTEXT, HORIZON, 1)[None, :, None], test.shape
    )
    walk = impute(
        test,
        random_walk,
        factor=1,
        n_samples=N_HISTORIES * N_FUTURES,
        dt=DT,
        seed=args.seed,
        mask=hidden_future,
        times=times,
    )
    results["random_walk_forecast"] = evaluate(walk[:, :, CONTEXT:], future)["crps"]
    results["last_observed_value"] = evaluate(
        last_value_forecast(past, HORIZON), future
    )["crps"]
    lap("references")

    imputer = fit("imputer", train, validation, spacing=DT)
    lap("imputer training")

    daily_past = windows["test_daily"][:, : (CONTEXT - 1) * FACTOR + 1]
    fills = densify(past, imputer, levels=1, n_samples=100, dt=DT, seed=1)
    bridge = impute(
        past,
        random_walk,
        factor=2,
        n_samples=100,
        dt=DT,
        seed=1,
        times=times[:, :CONTEXT],
    )
    results["daily_fills"] = {
        "sssd": crps_at_new_points(fills, daily_past, 2),
        "random_walk_bridge": crps_at_new_points(bridge, daily_past, 2),
        "linear_interpolation": crps_at_new_points(linear_fills(past), daily_past, 2),
    }
    logging.info("[fred] daily fills %s", results["daily_fills"])
    lap("daily fill check")

    for arm in args.arms:
        factor = int(arm.rsplit("x", 1)[1]) if "_x" in arm else 1
        levels = factor.bit_length() - 1
        if arm.startswith("past_only"):
            train_values, validation_values = (
                past_only_windows(
                    values, imputer, levels=levels, dt=DT, seed=args.seed + i
                )
                for i, values in enumerate((train, validation))
            )
            mask = past_only_mask(levels)
        elif arm.startswith("densified"):
            train_values, validation_values = (
                dense_training_windows(
                    values, imputer, levels=levels, dt=DT, seed=args.seed + i
                )
                for i, values in enumerate((train, validation))
            )
            mask = future_mask(CONTEXT, HORIZON, factor)
        else:
            train_values, validation_values = train, validation
            mask = future_mask(CONTEXT, HORIZON, 1)
        epochs = 2 * args.epochs if arm == "direct_long" else args.epochs
        forecaster = fit(
            arm,
            train_values,
            validation_values,
            spacing=DT / factor,
            mask=mask,
            epochs=epochs,
        )
        lap(f"{arm} training")
        if arm.startswith("past_only"):
            samples = forecast_past_only(
                past,
                imputer,
                forecaster,
                levels=levels,
                n_histories=N_HISTORIES,
                n_futures=N_FUTURES,
                dt=DT,
                seed=args.seed,
            )
        else:
            samples = forecast(
                past,
                imputer,
                forecaster,
                horizon=HORIZON,
                levels=levels,
                n_histories=N_HISTORIES if levels else 1,
                n_futures=N_FUTURES if levels else N_HISTORIES * N_FUTURES,
                dt=DT,
                seed=args.seed,
            )
        results[f"sssd_{arm}"] = evaluate(samples, future)["crps"]
        logging.info("[fred] %s CRPS %.5f", arm, results[f"sssd_{arm}"])
        lap(f"{arm} forecasting")

    results["timing_seconds"] = timing
    (args.output / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
