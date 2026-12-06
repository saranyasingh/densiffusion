"""Dense history, sparse later: does an imputer trained on complete past data fill
and forecast a series that has gone sparse better than strong baselines?

Run from the repository root (a quick CPU check):

    uv run --extra research python scripts/run_dense_history.py \
        --pattern random --rate 0.5 --history-sizes 32 --imputer-steps 20 \
        --gru-steps 20 --test-windows 50 --seeds 0

On Modal (one container per pattern, seeds in turn; --spawn survives sleep):

    modal run --detach --env Densiffusion scripts/modal_run.py \
        --script run_dense_history.py --timeout-minutes 180 --spawn --args \
        "--pattern random --rate 0.5 --seeds 0,1,2 --gru-device cuda \
         --electricity outputs/inputs/electricity_hourly.npz"

Data (--data): hourly UCI electricity loads (scripts/prepare_electricity.py),
hourly PM2.5 at 12 Beijing sites (scripts/prepare_air_quality.py, modelled as
log(1 + value)) or hourly temperature at 11 US weather stations that went from
dense to sparse (scripts/prepare_isd_temperature.py: on its relative calendar,
2001-2002 dense history, 2003 sparse recent, 2004 test). Each series is
scaled by its mean and standard deviation over the dense history; windows
with unrecorded hours are skipped (except natural recent and test windows).
Electricity:
dense history 2012-2013, January to August 2014 sparse recent, September to
December 2014 test. Air quality: dense history March 2013 to 2015, January to
August 2016 sparse recent, September 2016 to February 2017 test. --pattern
makes the recent and test periods sparse; hidden test values and futures are
used only for scoring. Windows have CONTEXT past and HORIZON future hours from
midnight.

Patterns: random (--rate of hours), stride (every other hour), daily_block
(12:00-23:00 every day, so the 12 hours before each forecast are missing) and
outage (the --block-hours just before the forecast). natural (datasets with
real gaps, such as --data weather) keeps the data's own gaps: the recent and
test windows are ones where 20-95% of the past and at least half of the future
were recorded, dense-history training windows get the gaps of real recent
windows, forecasts are scored at the recorded future hours, and fills at
recorded past hours hidden in the shape of another test window's gaps (the
fill check). With --test-gaps transplanted, the test windows are instead
complete ones given the gaps of real test windows, so the complete arm and the
hidden hours can be scored. With --imputer-span past
the imputers train on the past alone, as they are used at test time; with the
default (window) they train on whole windows, past and future.

Imputers of the test past (the future is never shown to them):

- linear: straight lines between the observed hours
- profile: the client's mean load by hour of day (weekdays and weekends apart)
  over the dense history, plus a straight-line correction through the
  observed hours
- gp: the profile as the mean, plus a Gaussian process (24-hour periodic x
  Matern-5/2, plus noise) fitted by marginal likelihood to dense-history
  residuals; conditioned on the observed hours
- sssd_sparse: SSSD trained only on the sparse recent windows, self-supervised
  as in run_impute_then_forecast.py (the sparse-only reference)
- sssd_dense: SSSD trained on N dense-history windows, hiding the hours of the
  test pattern half of the time and a random share otherwise; every hidden
  hour has its true value to learn from. --train-mask swaps that training
  mask (see TRAIN_MASKS) for the dense-history imputers; --train-mask rate
  hides a fixed share (--train-rate) of the observed hours; --train-mask
  bandit lets an EXP3 bandit pick among the uniform masks as training goes
  (see MaskBandit), rewarded by progress on held-out windows hidden by every
  one of those masks, and saves its picks with the results; bandit_target
  rewards progress on the test pattern's hiding alone. --menu large widens
  the masks uniform and the bandits choose between from 5 to 21: scattered
  hours and 3/12/24-hour blocks, each at a 10/25/50/75/90% hidden share, and
  the test pattern (see mask_arms)
- sssd_both: sssd_dense fine-tuned self-supervised on the sparse recent windows
- sssd_profile: sssd_dense trained on the difference from each client's
  profile; its fills of that difference are added back to the profile
- csdi_dense: sssd_dense with CSDI's network instead of SSSD's
- pristi_dense: sssd_dense with PriSTI's network (and its interpolating
  encoder) instead of SSSD's
- csdi_profile, pristi_profile: sssd_profile with CSDI's or PriSTI's network
- sssd_profin, csdi_profin: sssd_dense or csdi_dense given each window's
  profile as a second, always-recorded input channel that is never hidden or
  scored (the profile as an input instead of subtracted). PriSTI here never
  shares information across channels, so it has no such arm.
- csdi_sparse, pristi_sparse: sssd_sparse with CSDI's or PriSTI's network.
  --sparse-mask picks the observed hours the sparse-only imputers hide in
  training (see SPARSE_MASKS): CSDI's random, historical and mix strategies,
  runs shaped like the data's own gaps, an even mix of 11 such masks, or an
  EXP3 bandit over them rewarded by progress on held-out gappy windows
  hidden like real gaps (no true values needed). --pattern heavy hides a
  random 50-80% of each past in gaps of 6-48 hours (Nihar's heavy gaps)

The profile and gp baselines use the whole dense history; the trained imputers
see only N windows of it (each --history-sizes entry), which favours the
baselines.

Forecasts: one GRU per imputer, trained on the same N dense-history windows
with the past hidden in the test pattern and filled by that imputer, scored on
the full future. The trained imputers have seen those windows, so they may
fill them better than new ones; --gru-windows separate trains the GRUs on N
other history windows instead. Also grud (GRU-D on the gappy past) and
complete (the GRU on complete pasts; a ceiling, not a method). Stochastic
imputers forecast from N_HISTORIES fills and pool N_FUTURES draws from each;
the rest draw N_HISTORIES * N_FUTURES times. References: profile_forecast (the
profile of the future hours, shifted by the mean residual of the last observed
day).

Fills are scored at the hidden hours with CRPS and with the absolute error of
the median fill; forecasts at every future hour with CRPS and the absolute
error of the median draw. --ssl-score also scores every fill at recorded past
hours hidden in a time-shifted copy of the window's own gaps (ssl_gaps: the
self-check that is all one has on truly sparse data), to see whether it ranks
imputers and training masks as the hidden hours do. --median-forecasts adds,
for each stochastic imputer, a GRU trained on and fed the median of its fills
(<arm>_median), to see whether fill-to-fill noise hurts the forecasts.
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, datetime
from functools import partial
from pathlib import Path

import numpy as np
from run_impute_then_forecast import (
    CONTEXT,
    ELECTRICITY,
    HORIZON,
    LENGTH,
    N_FUTURES,
    N_HISTORIES,
    TEST_WINDOWS,
    TIMESTEPS,
    GRUDForecaster,
    GRUForecaster,
    forecaster_data,
    gru_forecast,
    gru_inputs,
    hide_some,
    impute_pasts,
    linear_fill,
    missing_mask,
    score_fills,
    train_gru,
    train_imputer,
)

from densiffusion.architectures.csdi import CSDIDenoiser
from densiffusion.architectures.pristi import PriSTIDenoiser, PriSTIEncoder
from densiffusion.architectures.sssd import SSSDDenoiser
from densiffusion.baselines import GPPosteriorSampler
from densiffusion.contracts import Array, Mask
from densiffusion.gp.fit import fit_kernel
from densiffusion.gp.kernels import matern_5_2, periodic
from densiffusion.gp.posterior import gp_posterior
from densiffusion.metrics import crps
from densiffusion.models import ImputationModel
from densiffusion.samplers import DDPMSampler
from densiffusion.training import TrainingConfig

HISTORY_END = date(2014, 1, 1)  # electricity: dense before, sparse from here
TEST_START = date(2014, 9, 1)


@dataclass(frozen=True)
class Dataset:
    path: Path
    prepare: str  # script in scripts/ that builds path if it is missing
    history_end: date
    test_start: date
    log: bool  # model log(1 + value), for skewed positive data
    natural: bool = False  # the recent and test periods have real gaps


DATASETS = {
    "electricity": Dataset(
        ELECTRICITY, "prepare_electricity.py", HISTORY_END, TEST_START, False
    ),
    "air_quality": Dataset(
        Path("data/air_quality_hourly.npz"),
        "prepare_air_quality.py",
        date(2016, 1, 1),
        date(2016, 9, 1),
        True,
    ),
    "weather": Dataset(
        Path("data/isd_temperature_hourly.npz"),
        "prepare_isd_temperature.py",
        date(2003, 1, 1),
        date(2004, 1, 1),
        False,
        natural=True,
    ),
    "buildings": Dataset(
        Path("data/bdg2_buildings_hourly.npz"),
        "prepare_bdg2_buildings.py",
        date(2017, 3, 1),
        date(2017, 9, 1),
        False,
    ),
}
ARMS = (
    "linear",
    "profile",
    "gp",
    "sssd_sparse",
    "sssd_dense",
    "sssd_both",
    "sssd_profile",
    "csdi_dense",
    "csdi_profile",
    "pristi_dense",
    "pristi_profile",
    "sssd_profin",
    "csdi_profin",
    "csdi_sparse",
    "pristi_sparse",
    "grud",
    "complete",
)
SPARSE = ("sssd_sparse", "csdi_sparse", "pristi_sparse")  # gappy recent data only
PROFILED = (
    "sssd_profile",
    "csdi_profile",
    "pristi_profile",
)  # fill the difference from the profile
DENSE = ("sssd_dense", "sssd_both", "sssd_profile", "csdi_dense", "csdi_profile")
PROFIN = ("sssd_profin", "csdi_profin")  # the profile as a second input channel
DENSE += ("pristi_dense", "pristi_profile", *PROFIN)
TRAINED = (*SPARSE, *DENSE)
STOCHASTIC = ("gp", *TRAINED)
NETWORKS = {  # the network behind each trained arm: its name's first word
    "sssd": lambda: SSSDDenoiser(1),
    "csdi": partial(CSDIDenoiser, 1),
    "pristi": lambda: ImputationModel(PriSTIDenoiser(), encoder=PriSTIEncoder()),
}
PROFIN_NETWORKS = {  # two channels: the series and its profile
    "sssd": lambda: SSSDDenoiser(2),
    "csdi": partial(CSDIDenoiser, 2),
}
PATTERNS = ("random", "stride", "daily_block", "outage", "natural", "heavy")
HEAVY_SHARE = (0.5, 0.8)  # heavy: hidden share of each window (Nihar's heavy gaps)
HEAVY_HOURS = (6, 48)  # heavy: shortest and longest gap
# How the dense-history imputers pick the hours they hide in training:
# test_mix: the test pattern in half of the windows, a random share otherwise
# random: a random 10-90% of the hours, scattered (hide_some)
# block: runs of --train-block-hours hours covering a random 10-90%
# mix: random or block, chosen per window with even odds
# test: exactly the test pattern (for natural, the gaps of a real recent window)
# uniform: random, block of each UNIFORM_BLOCKS length or test, chosen per window
#   with equal odds (the baseline for a bandit over those masks); --menu large
#   chooses among 21 masks instead (see mask_arms)
# bandit: one of the uniform masks at a time, picked by EXP3 from learning
#   progress (see MaskBandit)
TRAIN_MASKS = (
    "test_mix",
    "random",
    "rate",
    "block",
    "mix",
    "test",
    "uniform",
    "bandit",
    "bandit_target",
)
BANDITS = ("bandit", "bandit_target")  # built in run(), around held-out windows
UNIFORM_BLOCKS = (3, 12, 24)
MENUS = ("small", "large", "high")  # the masks uniform and bandit choose between
MENU_SHARES = (0.1, 0.25, 0.5, 0.75, 0.9)  # hidden shares in the large menu
HIGH_SHARES = (0.5, 0.75, 0.9)  # the high menu: the large one without 10 and 25%
# How the sparse-only imputers (SPARSE) pick the observed hours they hide:
# default: hide_some (a random 10-90%, scattered), as in PR #13
# csdi_random: CSDI's random strategy (hide_csdi)
# historical: CSDI's historical strategy (hide_historical)
# csdi_mix: csdi_random or historical, chosen per window with even odds (CSDI's mix)
# runs: runs with the lengths of the data's own gaps, hiding a random 10-90%
# even: one of sparse_arms per window, with equal odds
# bandit: one of sparse_arms at a time, picked by EXP3 from learning progress
#   on held-out gappy windows hidden like historical (no true values needed)
SPARSE_MASKS = ("default", "csdi_random", "historical", "csdi_mix", "runs", "even")
SPARSE_MASKS += ("bandit",)
BANDIT_INTERVAL = 25  # training steps between bandit picks (60 in 1,500 steps)
BANDIT_EXPLORE = 0.2  # CurrMask's share of uniform picks
BANDIT_RATE = 0.3  # EXP3 step size: about Auer et al.'s for 5 arms over 60 picks
BANDIT_MEMORY = 20  # recent progress values that set the reward scale
NATURAL_PAST = (0.2, 0.95)  # recorded share of a gappy window's past
NATURAL_FUTURE = 0.5  # least recorded share of a gappy window's future
MAX_HISTORY = 2048  # dense-history windows any run can draw from
RECENT_WINDOWS = 512  # sparse recent windows (80% train, 20% validation)
GP_FIT_WINDOWS = 1024
GP_START = {"variance": 0.3, "lengthscale": 1.0, "decay": 72.0, "noise": 0.05}
ALL_FUTURE = np.ones(HORIZON, dtype=bool)


@dataclass
class Windows:
    values: Array  # (n, LENGTH, 1) scaled loads
    clients: Array  # (n,) row of each window's client
    starts: Array  # (n,) first hour, counted from the data start (a midnight)

    def take(self, rows) -> "Windows":
        return Windows(self.values[rows], self.clients[rows], self.starts[rows])

    def __len__(self) -> int:
        return len(self.values)


@dataclass
class Tools:
    """What the fills need: profiles, the fitted GP, and trained samplers."""

    profiles: Array  # (clients, 2, 24): weekday and weekend hourly means
    first_weekday: int  # weekday of the data's first day (Monday = 0)
    gp: GPPosteriorSampler | None = None
    samplers: dict | None = None
    residual: tuple = ()  # sparse arms that fill the difference from the profile


def period_hours(
    start: str, history_end: date = HISTORY_END, test_start: date = TEST_START
) -> tuple[int, int]:
    """Hours (from the data start) where the dense history ends and the test starts."""
    first = datetime.fromisoformat(start).date()
    return 24 * (history_end - first).days, 24 * (test_start - first).days


def load_series(dataset: Dataset, path: Path) -> tuple[Array, str]:
    """(series, hours) values (NaN where unrecorded) and the ISO start time.

    Runs the dataset's prepare script first if the file is missing; returns
    log(1 + value) for datasets that are modelled on a log scale.
    """
    if not path.exists():
        prepare = Path(__file__).with_name(dataset.prepare)
        subprocess.run(
            [sys.executable, str(prepare), "--output", str(path)], check=True
        )
    with np.load(path, allow_pickle=False) as data:
        values, start = data["values"].astype(float), str(data["start"])
    return (np.log1p(values) if dataset.log else values), start


def scale(loads: Array, history_end: int) -> Array:
    """Scale each series by its dense-history mean and standard deviation."""
    history = loads[:, :history_end]
    return (loads - np.nanmean(history, axis=1, keepdims=True)) / np.nanstd(
        history, axis=1, keepdims=True
    )


def sample_windows(
    scaled: Array, first: int, last: int, count: int, rng: np.random.Generator
) -> Windows:
    """count complete windows that start at a midnight in [first, last).

    Windows end before last; any window with an unrecorded (NaN) hour is skipped.
    """
    starts = np.arange(first, last - LENGTH + 1, 24)
    unrecorded = np.concatenate(
        (np.zeros((len(scaled), 1), dtype=int), np.isnan(scaled).cumsum(axis=1)), 1
    )
    pairs = np.array(
        [
            (c, s)
            for c in range(len(scaled))
            for s in starts
            if unrecorded[c, s + LENGTH] == unrecorded[c, s]
        ]
    )
    chosen = pairs[rng.choice(len(pairs), size=count, replace=False)]
    values = np.stack([scaled[c, s : s + LENGTH] for c, s in chosen])[..., None]
    return Windows(values, chosen[:, 0], chosen[:, 1])


def tiled_windows(scaled: Array, first: int, last: int) -> Windows:
    """Every client's back-to-back windows over [first, last), from the first
    midnight; unrecorded hours stay NaN."""
    begin = first + (-first) % 24
    starts = np.arange(begin, last - LENGTH + 1, LENGTH)
    clients = np.repeat(np.arange(len(scaled)), len(starts))
    starts = np.tile(starts, len(scaled))
    values = scaled[clients[:, None], starts[:, None] + np.arange(LENGTH)]
    return Windows(values[..., None], clients, starts)


def gappy_windows(
    scaled: Array,
    first: int,
    last: int,
    count: int,
    rng: np.random.Generator,
    *,
    past: tuple[float, float] = NATURAL_PAST,
) -> Windows:
    """Up to count windows from midnights in [first, last) with real gaps.

    A window qualifies if the recorded share of its past hours is within past
    (low, high) and at least NATURAL_FUTURE of its future hours were recorded.
    Unrecorded hours stay NaN.
    """
    recorded = ~np.isnan(scaled)
    low, high = past
    pairs = []
    for c in range(len(scaled)):
        for s in range(first, last - LENGTH + 1, 24):
            share = recorded[c, s : s + CONTEXT].mean()
            future = recorded[c, s + CONTEXT : s + LENGTH].mean()
            if low <= share <= high and future >= NATURAL_FUTURE:
                pairs.append((c, s))
    if not pairs:
        raise ValueError(f"No window has {low}-{high} of its past recorded")
    pairs = np.array(pairs)
    chosen = pairs[rng.choice(len(pairs), size=min(count, len(pairs)), replace=False)]
    values = np.stack([scaled[c, s : s + LENGTH] for c, s in chosen])[..., None]
    return Windows(values, chosen[:, 0], chosen[:, 1])


def scored_future(missing: Mask, *, real_gaps: bool) -> Mask | None:
    """Future hours to score: the recorded ones for real gaps, else all (None).

    A test pattern's hidden future hours still have known values, so they are
    scored; only hours a station never recorded are not.
    """
    return ~missing[:, CONTEXT:] if real_gaps else None


def check_gaps(missing: Mask) -> Mask:
    """Recorded past hours to hide for the fill check, True where hidden.

    Each window gets the past gaps of the next window (wrapping around), kept
    to the hours it recorded; a window that would lose every recorded hour
    gets none.
    """
    past = missing[:, :CONTEXT]
    extra = np.zeros_like(missing)
    extra[:, :CONTEXT] = np.roll(past, -1, axis=0) & ~past
    lost = ~(~past & ~extra[:, :CONTEXT]).any(axis=(1, 2))
    extra[lost] = False
    return extra


def ssl_gaps(missing: Mask, rng: np.random.Generator, *, tries: int = 50) -> Mask:
    """Recorded past hours to hide for the ssl score, True where hidden.

    The self-check that self-supervised training relies on: each window's own
    past gaps, shifted in time by a random number of hours (wrapping around)
    and kept to the hours it recorded, as in the circular shifts of the real
    holes in run_csdi_chronos2_bandit.py. Unlike check_gaps it works when every
    window has the same gaps. A shift that hides nothing or every recorded hour
    is redrawn (up to tries times); a window without gaps gets none.
    """
    extra = np.zeros_like(missing)
    for row, gaps in enumerate(missing[:, :CONTEXT]):
        seen = ~gaps
        if not gaps.any():
            continue
        for _ in range(tries):
            hidden = np.roll(gaps, rng.integers(1, CONTEXT), axis=0) & seen
            if hidden.any() and (seen & ~hidden).any():
                extra[row, :CONTEXT] = hidden
                break
    return extra


def is_weekend(hours: Array, first_weekday: int) -> Array:
    return (first_weekday + hours // 24) % 7 >= 5


def daily_profiles(scaled: Array, history_end: int, first_weekday: int) -> Array:
    """(clients, 2, 24) mean of each hour of day over the dense history."""
    hours = np.arange(history_end)
    weekend = is_weekend(hours, first_weekday)
    profiles = np.empty((len(scaled), 2, 24))
    for kind in (0, 1):
        for hour in range(24):
            chosen = (weekend == kind) & (hours % 24 == hour)
            history = scaled[:, :history_end][:, chosen]
            profiles[:, kind, hour] = np.nanmean(history, axis=1)
    return profiles


def gappy_profiles(
    windows: Windows, missing: Mask, *, clients: int, first_weekday: int
) -> Array:
    """(clients, 2, 24) mean recorded value of each hour of day in gappy windows.

    Hidden values never count. An hour never recorded gets the client's mean
    recorded value, and a client with nothing recorded gets 0 (the scaled mean).
    """
    hours = windows.starts[:, None] + np.arange(windows.values.shape[1])
    weekend = is_weekend(hours, first_weekday).astype(int)
    seen = ~missing[..., 0]
    rows = np.broadcast_to(windows.clients[:, None], hours.shape)
    index = (rows[seen], weekend[seen], hours[seen] % 24)
    sums, counts = np.zeros((clients, 2, 24)), np.zeros((clients, 2, 24))
    np.add.at(sums, index, windows.values[..., 0][seen])
    np.add.at(counts, index, 1)
    totals = sums.sum(axis=(1, 2)) / np.maximum(counts.sum(axis=(1, 2)), 1)
    fallback = np.broadcast_to(totals[:, None, None], sums.shape)
    return np.where(counts > 0, sums / np.maximum(counts, 1), fallback)


def window_profiles(tools: Tools, windows: Windows) -> Array:
    """(n, LENGTH, 1) each window's client profile at its own hours."""
    hours = windows.starts[:, None] + np.arange(LENGTH)
    weekend = is_weekend(hours, tools.first_weekday).astype(int)
    return tools.profiles[windows.clients[:, None], weekend, hours % 24][..., None]


def profile_fill(observed: Array, gaps: Mask, profile: Array) -> Array:
    """The profile plus a straight-line correction through the observed hours."""
    return profile + linear_fill(observed - profile, gaps)


def daily_kernel(*, variance: float, lengthscale: float, decay: float, noise: float):
    """A 24-hour pattern that drifts over `decay` hours, plus independent noise."""

    def kernel(t: Array, s: Array) -> Array:
        pattern = periodic(
            t, s, variance=variance, lengthscale=lengthscale, period=24.0
        )
        drift = matern_5_2(t, s, variance=1.0, lengthscale=decay)
        return pattern * drift + noise * np.equal.outer(t, s)

    return kernel


def pattern_mask(
    shape: tuple[int, ...],
    pattern: str,
    rate: float,
    rng: np.random.Generator | None,
    *,
    block_hours: int = 24,
    bank: Mask | None = None,
) -> Mask:
    """True where a value is hidden, for windows that start at midnight.

    random and stride are run_impute_then_forecast.missing_mask (the last past
    hour stays observed). daily_block hides 12:00-23:00 of every day, so the 12
    hours before each forecast are missing; outage hides the block_hours just
    before the forecast; natural copies the gaps of random rows of bank (real
    gappy windows); heavy hides a random HEAVY_SHARE of each window in gaps of
    HEAVY_HOURS (anywhere, so not every window ends in a gap). Only the first
    shape[1] hours are used, so a mask for the past alone matches the past of a
    full window.
    """
    if pattern in ("random", "stride"):
        return missing_mask(shape, pattern, rate, rng)
    if pattern == "heavy":
        return heavy_mask(shape, rng)
    if pattern == "natural":
        rows = rng.integers(len(bank), size=shape[0])
        return bank[rows, : shape[1]].copy()
    hours = np.arange(shape[1])
    if pattern == "daily_block":
        hidden = hours % 24 >= 12
    elif pattern == "outage":
        hidden = (hours >= CONTEXT - block_hours) & (hours < CONTEXT)
    else:
        raise ValueError(f"Unknown pattern {pattern}; choose from {PATTERNS}")
    return np.broadcast_to(hidden[None, :, None], shape).copy()


def heavy_mask(shape: tuple[int, ...], rng: np.random.Generator) -> Mask:
    """Gaps of HEAVY_HOURS hours, added at random until a random HEAVY_SHARE of
    each window's past (and, separately, of its future) is hidden. Gaps may
    overlap or run past either end of the past or future; none pushes the
    hidden share past HEAVY_SHARE's top, so a past always keeps 20% of its
    hours."""
    count, length = shape[:2]
    hidden = np.zeros((count, length), dtype=bool)
    shortest, longest = HEAVY_HOURS
    segments = [(0, min(length, CONTEXT))] + ([(CONTEXT, length)] * (length > CONTEXT))
    for start, end in segments:
        size = end - start
        goal = rng.uniform(*HEAVY_SHARE, size=count) * size
        cap = int(HEAVY_SHARE[1] * size)
        for row in range(count):
            part = hidden[row, start:end]
            while part.sum() < goal[row] and cap - part.sum() >= shortest:
                hours = int(rng.integers(shortest, min(longest, cap - part.sum()) + 1))
                first = int(rng.integers(1 - hours, size))
                part[max(first, 0) : first + hours] = True
    return np.broadcast_to(hidden[:, :, None], shape).copy()


def run_lengths(missing: Mask) -> Array:
    """Lengths of every run of missing hours (an hour is missing if any channel
    is) in a (windows, hours, channels) mask."""
    hours = missing.any(axis=2).astype(np.int8)
    edges = np.diff(np.pad(hours, ((0, 0), (1, 1))), axis=1)
    starts, ends = np.nonzero(edges == 1), np.nonzero(edges == -1)
    return ends[1] - starts[1]


def hide_csdi(available: Mask, rng: np.random.Generator) -> Mask:
    """CSDI's random strategy: hide round(r x observed count) of each window's
    observed points, r ~ U(0, 1) per window (keeping at least one point and
    hiding at least one, as hide_some does)."""
    count = len(available)
    scores = np.where(available, rng.random(available.shape), np.inf)
    ranks = scores.reshape(count, -1).argsort(axis=1).argsort(axis=1)
    observed = available.reshape(count, -1).sum(axis=1)
    hide = np.round(observed * rng.random(count)).astype(int)
    hide = np.clip(hide, 1, np.maximum(observed - 1, 1))
    return (ranks < hide[:, None]).reshape(available.shape) & available


def hide_historical(available: Mask, rng: np.random.Generator, *, bank: Mask) -> Mask:
    """CSDI's historical strategy: hide each window's observed points that are
    missing in a random window of bank (real gaps). A window that this would
    leave with nothing hidden falls back to hide_csdi; one left with nothing
    observed keeps one point."""
    rows = rng.integers(len(bank), size=len(available))
    extra = available & bank[rows, : available.shape[1]]
    empty = ~extra.any(axis=(1, 2))
    if empty.any():
        extra[empty] = hide_csdi(available[empty], rng)
    for row in np.flatnonzero(~(available & ~extra).any(axis=(1, 2))):
        if extra[row].any():  # (a window with nothing observed hides nothing)
            extra[row].flat[rng.choice(np.flatnonzero(extra[row]))] = False
    return extra


def hide_runs(
    available: Mask,
    rng: np.random.Generator,
    *,
    lengths: Array,
    share: float | None = None,
) -> Mask:
    """hide_blocks with each run's length drawn from lengths (such as the
    run_lengths of the data's own gaps) instead of fixed."""
    return hide_blocks(available, rng, block_hours=0, share=share, lengths=lengths)


def sparse_arms(bank: Mask) -> dict[str, Callable[[Mask, np.random.Generator], Mask]]:
    """The masks a sparse-only imputer's even mix and bandit choose between:
    scattered hours and runs shaped like bank's gaps, each at every
    MENU_SHARES share, and historical (11 masks)."""
    lengths = run_lengths(bank)
    arms = {}
    for share in MENU_SHARES:
        arms[f"points{round(share * 100)}"] = partial(hide_rate, rate=share)
    for share in MENU_SHARES:
        arms[f"runs{round(share * 100)}"] = partial(
            hide_runs, lengths=lengths, share=share
        )
    return {**arms, "historical": partial(hide_historical, bank=bank)}


def profile_channel_targets(
    targets: Callable[[Mask, np.random.Generator], Mask],
) -> Callable[[Mask, np.random.Generator], Mask]:
    """targets for two-channel (series, profile) windows: hide hours of the
    series exactly as targets would, and never the profile channel."""

    def hide(available: Mask, rng: np.random.Generator) -> Mask:
        hidden = targets(available[..., :1], rng)
        return np.concatenate((hidden, np.zeros_like(hidden)), axis=-1)

    return hide


def with_profile(values: Array, gaps: Mask, profile: Array) -> tuple[Array, Mask]:
    """(series, profile) two-channel windows; the profile is always recorded."""
    span = values.shape[1]
    return (
        np.concatenate((values, profile[:, :span]), axis=-1),
        np.concatenate((gaps, np.zeros_like(gaps)), axis=-1),
    )


def even_mix(choices: tuple) -> Callable[[Mask, np.random.Generator], Mask]:
    """One of choices per window, with equal odds."""

    def pick(available: Mask, rng: np.random.Generator) -> Mask:
        chosen = rng.integers(len(choices), size=len(available))
        extra = np.zeros_like(available)
        for index, targets in enumerate(choices):
            rows = chosen == index
            if rows.any():
                extra[rows] = targets(available[rows], rng)
        return extra

    return pick


def sparse_targets(
    kind: str, bank: Mask
) -> Callable[[Mask, np.random.Generator], Mask]:
    """The hours a sparse-only imputer hides in training (see SPARSE_MASKS);
    bank holds the training windows' real gaps."""
    historical = partial(hide_historical, bank=bank)
    masks = {
        "default": hide_some,
        "csdi_random": hide_csdi,
        "historical": historical,
        "csdi_mix": even_mix((hide_csdi, historical)),
        "runs": partial(hide_runs, lengths=run_lengths(bank)),
        "even": even_mix(tuple(sparse_arms(bank).values())),
    }
    if kind not in masks:  # the bandit is built in run(): it needs held-out windows
        raise ValueError(f"Unknown sparse mask {kind}; choose from {SPARSE_MASKS}")
    return masks[kind]


def pattern_targets(
    pattern: str, rate: float, *, block_hours: int = 24, bank: Mask | None = None
):
    """Hide the test pattern in half of the windows and a random share otherwise."""

    def targets(available: Mask, rng: np.random.Generator) -> Mask:
        shaped = pattern_mask(
            available.shape, pattern, rate, rng, block_hours=block_hours, bank=bank
        )
        shaped &= available
        mixed = hide_some(available, rng)
        use = rng.random((len(available), 1, 1)) < 0.5
        return np.where(use, shaped, mixed)

    return targets


def hide_blocks(
    available: Mask,
    rng: np.random.Generator,
    *,
    block_hours: int,
    share: float | None = None,
    lengths: Array | None = None,
) -> Mask:
    """Hide runs of block_hours hours (or of lengths drawn from `lengths`)
    until a random 10-90% (or a fixed share) of each window's observed hours
    is hidden (whole hours: every channel at once).

    Blocks may overlap and may start before or end after the window, so every
    hour is equally likely to be hidden. Like hide_some, every window with two
    or more observed points keeps at least one and hides at least one.
    """
    count, length = available.shape[:2]
    recorded = available.any(axis=2)
    if share is None:
        share = rng.uniform(0.1, 0.9, size=count)
    goal = share * recorded.sum(axis=1)
    if lengths is None:
        tries = 4 * -(-length // block_hours) + 4
        starts = rng.integers(1 - block_hours, length, size=(count, tries))
        sizes = np.full((count, tries), block_hours)
    else:
        tries = 4 * -(-length // max(int(np.median(lengths)), 1)) + 4
        sizes = rng.choice(lengths, size=(count, tries))
        starts = rng.integers(1 - sizes, length)
    hours = np.arange(length)
    hidden = np.zeros((count, length), dtype=bool)
    for column in range(tries):
        short = (hidden & recorded).sum(axis=1) < goal
        if not short.any():
            break
        first = starts[:, column : column + 1]
        block = (hours >= first) & (hours < first + sizes[:, column : column + 1])
        hidden |= block & short[:, None]
    extra = hidden[:, :, None] & available
    for row in np.flatnonzero(~extra.any(axis=(1, 2))):
        extra[row].flat[rng.choice(np.flatnonzero(available[row]))] = True
    for row in np.flatnonzero(~(available & ~extra).any(axis=(1, 2))):
        extra[row].flat[rng.choice(np.flatnonzero(extra[row]))] = False
    return extra


def hide_rate(available: Mask, rng: np.random.Generator, *, rate: float) -> Mask:
    """Hide each observed point with probability rate (a fixed share, as in the
    "how much" grid; hide_some draws the share per window instead). Every
    window with two or more observed points keeps at least one and hides at
    least one."""
    scores = rng.random(available.shape)
    extra = available & (scores < rate)
    for row in np.flatnonzero(~extra.any(axis=(1, 2))):
        candidates = np.where(available[row], scores[row], np.inf)
        extra[row].flat[np.argmin(candidates)] = True
    for row in np.flatnonzero(~(available & ~extra).any(axis=(1, 2))):
        candidates = np.where(available[row], scores[row], -np.inf)
        extra[row].flat[np.argmax(candidates)] = False
    return extra


def training_targets(
    kind: str,
    pattern: str,
    rate: float,
    *,
    block_hours: int = 24,
    train_block_hours: int = 12,
    train_rate: float = 0.5,
    bank: Mask | None = None,
    menu: str = "small",
):
    """The hours a dense-history imputer hides in training (see TRAIN_MASKS);
    uniform picks from the masks of `menu` (see mask_arms)."""
    if kind == "test_mix":
        return pattern_targets(pattern, rate, block_hours=block_hours, bank=bank)
    if kind == "random":
        return hide_some
    if kind == "rate":
        return partial(hide_rate, rate=train_rate)
    if kind == "test":
        return partial(test_targets, pattern, rate, block_hours=block_hours, bank=bank)
    blocks = partial(hide_blocks, block_hours=train_block_hours)
    if kind == "block":
        return blocks
    if kind == "mix":

        def mix(available: Mask, rng: np.random.Generator) -> Mask:
            use = rng.random((len(available), 1, 1)) < 0.5
            return np.where(use, blocks(available, rng), hide_some(available, rng))

        return mix
    if kind != "uniform":  # bandits are built in run(): they need held-out windows
        raise ValueError(f"Unknown training mask {kind}; choose from {TRAIN_MASKS}")
    return even_mix(
        tuple(
            mask_arms(
                pattern, rate, block_hours=block_hours, bank=bank, menu=menu
            ).values()
        )
    )


def mask_arms(
    pattern: str,
    rate: float,
    *,
    block_hours: int = 24,
    bank: Mask | None = None,
    menu: str = "small",
) -> dict[str, Callable[[Mask, np.random.Generator], Mask]]:
    """The training masks that uniform and bandit choose between.

    small: scattered hours and blocks of each UNIFORM_BLOCKS length, each
    hiding a random 10-90% of a window, and the test pattern (5 masks).
    large: scattered hours and each block length, each at every MENU_SHARES
    share, and the test pattern (21 masks; the test pattern sets its own share).
    high: the large menu at HIGH_SHARES only (13 masks).
    """
    if menu not in MENUS:
        raise ValueError(f"Unknown menu {menu}; choose from {MENUS}")
    test = partial(test_targets, pattern, rate, block_hours=block_hours, bank=bank)
    if menu == "small":
        blocks = {
            f"block{hours}": partial(hide_blocks, block_hours=hours)
            for hours in UNIFORM_BLOCKS
        }
        return {"random": hide_some, **blocks, "test": test}
    arms = {}
    for share in MENU_SHARES if menu == "large" else HIGH_SHARES:
        percent = round(share * 100)
        arms[f"points{percent}"] = partial(hide_rate, rate=share)
        for hours in UNIFORM_BLOCKS:
            arms[f"block{hours}_{percent}"] = partial(
                hide_blocks, block_hours=hours, share=share
            )
    return {**arms, "test": test}


def exp3_rate(arms: int, picks: int) -> float:
    """EXP3's step size for this many arms and picks (Auer et al. 2002,
    Corollary 3.2, with the number of picks as the reward bound)."""
    return min(1.0, float(np.sqrt(arms * np.log(arms) / ((np.e - 1) * picks))))


class MaskBandit:
    """EXP3 over training masks, after CurrMask (Tang et al., NeurIPS 2024).

    Called like any training mask, it hides hours with its current arm in
    every window of every batch. Every `interval` steps, after(step, evaluate)
    measures learning progress: the drop in the denoising loss on fixed
    held-out windows, averaged over one probe mask per arm (or per entry of
    probes, to measure progress on other masks, such as the test pattern's,
    than the ones it trains with). With probe_missing, the held-out windows
    are gappy and only their observed points are hidden. The probe's masks,
    noise and noise levels never change, so the drop reflects the model rather
    than the draw. The drop is scaled to [-1, 1] by the 20th and 80th
    percentiles of the last BANDIT_MEMORY drops (as in Graves et al. 2017),
    credited to the arm just used (importance-weighted), and the next arm is
    drawn: with probability `explore` uniformly, otherwise in proportion to the
    arms' weights.
    """

    def __init__(
        self,
        arms: dict[str, Callable[[Mask, np.random.Generator], Mask]],
        probe: Array,
        *,
        diffusion_steps: int,
        seed: int,
        interval: int = BANDIT_INTERVAL,
        explore: float = BANDIT_EXPLORE,
        rate: float = BANDIT_RATE,
        probes: list[Callable[[Mask, np.random.Generator], Mask]] | None = None,
        probe_missing: Mask | None = None,
    ):
        self.names, self.arms = list(arms), list(arms.values())
        self.interval, self.explore, self.rate = interval, explore, rate
        self.rng = np.random.default_rng([seed, 7])  # apart from training draws
        if probe_missing is None:  # dense windows: every value is known
            probe_missing = np.zeros(probe.shape, dtype=bool)
        available = ~probe_missing
        self.probe = [
            (
                probe,
                probe_missing,
                targets(available, self.rng),
                self.rng.standard_normal(probe.shape),
                self.rng.integers(diffusion_steps, size=len(probe)),
            )
            for targets in (self.arms if probes is None else probes)
        ]
        self.weights = np.ones(len(self.arms))
        self.drops: list[float] = []
        self.trace: list[dict] = []
        self.last: float | None = None
        self.current = self.draw()

    def chances(self) -> Array:
        share = self.weights / self.weights.sum()
        return (1 - self.explore) * share + self.explore / len(share)

    def draw(self) -> int:
        return int(self.rng.choice(len(self.arms), p=self.chances()))

    def __call__(self, available: Mask, rng: np.random.Generator) -> Mask:
        return self.arms[self.current](available, rng)

    def after(self, step: int, evaluate: Callable[..., float]) -> None:
        if step % self.interval:
            return
        loss = float(np.mean([evaluate(*batch) for batch in self.probe]))
        if self.last is not None:
            drop = self.last - loss
            self.drops.append(drop)
            low, high = np.percentile(self.drops[-BANDIT_MEMORY:], [20, 80])
            reward = 0.0
            if high > low:
                reward = float(np.clip(2 * (drop - low) / (high - low) - 1, -1, 1))
            chance = self.chances()[self.current]
            self.weights[self.current] *= np.exp(
                self.rate * reward / chance / len(self.arms)
            )
            self.weights /= self.weights.max()
            self.trace.append(
                {
                    "step": step,
                    "arm": self.names[self.current],
                    "probe_loss": round(loss, 5),
                    "reward": round(reward, 3),
                    "chances": [round(c, 3) for c in self.chances()],
                }
            )
            self.current = self.draw()
        self.last = loss

    def summary(self) -> dict:
        used = [entry["arm"] for entry in self.trace]
        return {
            "arms": self.names,
            "final_chances": [round(c, 3) for c in self.chances()],
            "intervals_used": {name: used.count(name) for name in self.names},
            "trace": self.trace,
        }


def history_split(
    history: Windows, gaps: Mask, size: int, *, separate_forecaster: bool
) -> tuple[tuple, tuple]:
    """The imputers' (train, validation) windows: the first size history
    windows, a fifth of them for validation. The forecasters' are the same
    windows, or with separate_forecaster the next size windows that share no
    hour with the imputers' (same client, starts under LENGTH hours apart), so
    the imputers fill them as they would new data."""
    cut = max(2, size // 5)

    def split(rows: Array) -> tuple:
        windows, hidden = history.take(rows), gaps[rows]
        return (
            (windows.take(slice(cut, None)), hidden[cut:]),
            (windows.take(slice(cut)), hidden[:cut]),
        )

    imputer = split(np.arange(size))
    if not separate_forecaster:
        return imputer, imputer
    clash = (history.clients[size:, None] == history.clients[None, :size]) & (
        np.abs(history.starts[size:, None] - history.starts[None, :size]) < LENGTH
    )
    free = size + np.flatnonzero(~clash.any(axis=1))
    if len(free) < size:
        raise ValueError(
            f"Only {len(free)} history windows share no hour with the imputers' "
            f"{size}; use a smaller history size"
        )
    return imputer, split(free[:size])


def test_targets(
    pattern: str,
    rate: float,
    available: Mask,
    rng: np.random.Generator,
    *,
    block_hours: int = 24,
    bank: Mask | None = None,
) -> Mask:
    """Hide exactly the test pattern's hours among the observed ones; a window
    where that hides nothing or everything hides a random share instead."""
    extra = available & pattern_mask(
        available.shape, pattern, rate, rng, block_hours=block_hours, bank=bank
    )
    bad = ~extra.any(axis=(1, 2)) | ~(available & ~extra).any(axis=(1, 2))
    if bad.any():
        extra[bad] = hide_some(available[bad], rng)
    return extra


def fill_pasts(
    arm: str, windows: Windows, missing: Mask, tools: Tools, *, copies: int, seed: int
) -> Array:
    """(n, copies or 1, CONTEXT, 1) pasts as arm sees them; hidden values unused."""
    values, gaps = windows.values, missing[:, :CONTEXT]
    observed = np.where(missing, 0, values)[:, :CONTEXT]
    if arm == "grud":
        return observed[:, None]
    if arm == "complete":
        return values[:, None, :CONTEXT]
    if arm == "linear":
        return linear_fill(observed, gaps)[:, None]
    if arm in PROFIN:  # the profile as a second, recorded input channel
        profile = window_profiles(tools, windows)
        two, two_missing = with_profile(np.where(missing, 0, values), missing, profile)
        draws = impute_pasts(
            two, two_missing, tools.samplers[arm], n_samples=copies, seed=seed
        )
        return draws[..., :1]
    if arm in ("profile", "gp", *PROFILED, *tools.residual):
        profile = window_profiles(tools, windows)
        if arm == "profile":
            return profile_fill(observed, gaps, profile[:, :CONTEXT])[:, None]
        # Both fill the difference from the client's profile, then add it back.
        sampler = tools.gp if arm == "gp" else tools.samplers[arm]
        residual = np.where(missing, 0, values - profile)
        draws = impute_pasts(residual, missing, sampler, n_samples=copies, seed=seed)
        return draws + profile[:, None, :CONTEXT]
    return impute_pasts(
        values, missing, tools.samplers[arm], n_samples=copies, seed=seed
    )


def fill_scores(fills: Array, past: Array, missing: Mask) -> dict[str, float]:
    gaps = missing[:, :CONTEXT]
    median = np.median(fills, axis=1)
    return {
        "crps": score_fills(fills, past, missing),
        "mae": float(np.abs(median - past)[gaps].mean()),
    }


def forecast_scores(
    samples: Array, future: Array, seen: Mask | None = None
) -> dict[str, float]:
    """CRPS and median absolute error at the recorded (seen) future hours."""
    seen = np.ones(future.shape, dtype=bool) if seen is None else seen
    median = np.median(samples, axis=1)
    return {
        "crps": crps(samples, future, mask=seen),
        "mae": float(np.abs(median - future)[seen].mean()),
    }


def profile_forecast(windows: Windows, missing: Mask, tools: Tools) -> Array:
    """(n, 1, HORIZON, 1): the future profile shifted by the latest mean residual.

    The shift averages the residuals observed in the last 24 past hours, or the
    last 24 observed ones if that day is all hidden.
    """
    profile = window_profiles(tools, windows)
    residual = (windows.values - profile)[:, :CONTEXT, 0]
    shift = np.empty(len(windows))
    for row, gaps in enumerate(missing[:, :CONTEXT, 0]):
        seen = np.flatnonzero(~gaps)
        recent = seen[seen >= CONTEXT - 24]
        shift[row] = residual[row, recent if len(recent) else seen[-24:]].mean()
    return (profile[:, CONTEXT:] + shift[:, None, None])[:, None]


def parse_arms(text: str) -> list[str]:
    arms = [arm.strip() for arm in text.split(",") if arm.strip()]
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown or not arms:
        raise ValueError(f"Unknown arms {unknown}; choose from {', '.join(ARMS)}")
    return arms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pattern", choices=PATTERNS, default="random")
    parser.add_argument("--rate", type=float, default=0.5, help="random only")
    parser.add_argument("--block-hours", type=int, default=24, help="outage only")
    parser.add_argument(
        "--imputer-span",
        choices=("window", "past"),
        default="window",
        help="train imputers on whole windows, or on the past alone as at test time",
    )
    parser.add_argument(
        "--test-gaps",
        choices=("real", "transplanted"),
        default="real",
        help="natural only: real gappy test windows, or complete ones given real gaps",
    )
    parser.add_argument(
        "--natural-past",
        default=",".join(str(share) for share in NATURAL_PAST),
        help="natural only: least and most recorded share of a gappy window's past",
    )
    parser.add_argument(
        "--train-mask",
        choices=TRAIN_MASKS,
        default="test_mix",
        help="how the dense-history imputers pick the hours they hide in training",
    )
    parser.add_argument(
        "--train-block-hours",
        type=int,
        default=12,
        help="block length for --train-mask block or mix",
    )
    parser.add_argument(
        "--train-rate",
        type=float,
        default=0.5,
        help="share of observed hours hidden by --train-mask rate",
    )
    parser.add_argument(
        "--menu",
        choices=MENUS,
        default="small",
        help="the masks --train-mask uniform or a bandit choose between (mask_arms)",
    )
    parser.add_argument(
        "--timesteps",
        choices=TIMESTEPS,
        default="uniform",
        help="how the trained imputers draw noise levels in training",
    )
    parser.add_argument(
        "--sparse-mask",
        choices=SPARSE_MASKS,
        default="default",
        help="how the sparse-only imputers pick the observed hours they hide",
    )
    parser.add_argument(
        "--profile-source",
        choices=("history", "recent"),
        default="history",
        help="the daily profile's data: the dense history, or the gappy recent "
        "windows' recorded hours alone",
    )
    parser.add_argument(
        "--sparse-residual",
        action="store_true",
        help="sparse-only imputers fill the difference from the daily profile",
    )
    parser.add_argument(
        "--ssl-score",
        action="store_true",
        help="also score fills at recorded hours hidden like the gaps (ssl_gaps)",
    )
    parser.add_argument(
        "--median-forecasts",
        action="store_true",
        help="also forecast each stochastic imputer from its median fill",
    )
    parser.add_argument(
        "--gru-windows",
        choices=("same", "separate"),
        default="same",
        help="train the forecasters on the imputers' own history windows, or on "
        "as many others that the imputers never see (needs 2 x the largest "
        "--history-sizes <= MAX_HISTORY)",
    )
    parser.add_argument("--history-sizes", default="128,512,2048")
    parser.add_argument("--imputer-steps", type=int, default=1500)
    parser.add_argument("--gru-steps", type=int, default=3000)
    parser.add_argument("--test-windows", type=int, default=TEST_WINDOWS)
    parser.add_argument("--device", default="cpu", help="for the imputers")
    parser.add_argument("--gru-device", default="cpu")
    parser.add_argument("--seeds", default="0", help="comma-separated, run in turn")
    parser.add_argument("--data", choices=tuple(DATASETS), default="electricity")
    parser.add_argument(
        "--data-path",
        "--electricity",
        dest="data_path",
        type=Path,
        help="the dataset file (default: the dataset's own path)",
    )
    parser.add_argument("--arms", type=parse_arms, default=",".join(ARMS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.history_sizes = sorted(int(size) for size in args.history_sizes.split(","))
    if args.history_sizes[-1] > MAX_HISTORY:
        raise SystemExit(f"--history-sizes must be at most {MAX_HISTORY}")
    if args.gru_windows == "separate" and 2 * args.history_sizes[-1] > MAX_HISTORY:
        largest = MAX_HISTORY // 2
        raise SystemExit(f"--gru-windows separate needs --history-sizes <= {largest}")
    if args.train_block_hours < 1:
        raise SystemExit("--train-block-hours must be at least 1")
    if not 0 < args.train_rate < 1:
        raise SystemExit("--train-rate must be between 0 and 1")
    if (args.pattern == "natural") and not DATASETS[args.data].natural:
        raise SystemExit("--pattern natural needs a dataset with real gaps")
    args.natural_past = tuple(float(share) for share in args.natural_past.split(","))
    name = {
        "random": f"random{round(args.rate * 100)}",
        "outage": f"outage{args.block_hours}",
        "natural": "natural" if args.test_gaps == "real" else "natural_transplanted",
    }.get(args.pattern, args.pattern)
    folder = (
        "dense_history" if args.data == "electricity" else f"dense_history_{args.data}"
    )
    args.output = args.output or Path(f"outputs/{folder}/{name}")
    args.data_path = args.data_path or DATASETS[args.data].path
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in (int(seed) for seed in args.seeds.split(",")):
        run(args, seed)


def run(args: argparse.Namespace, seed: int) -> None:
    """One seed: every history size; results go to <output>/seed<seed>.json."""
    path = args.output / f"seed{seed}.json"
    tag = f"[{args.pattern} {args.rate} seed {seed}]"
    rng = np.random.default_rng(seed)
    dataset = DATASETS[args.data]
    loads, start = load_series(dataset, args.data_path)
    history_end, test_start = period_hours(
        start, dataset.history_end, dataset.test_start
    )
    scaled = scale(loads, history_end)
    first_weekday = datetime.fromisoformat(start).weekday()
    tools = Tools(daily_profiles(scaled, history_end, first_weekday), first_weekday)

    natural = args.pattern == "natural"
    real_gaps = natural and args.test_gaps == "real"
    past_range = args.natural_past
    arms = [arm for arm in args.arms if not (real_gaps and arm == "complete")]
    bank = None
    if natural:
        # Real gappy recent windows: the sparse-only imputer's data, and the gap
        # shapes that the dense-history windows are given for training.
        recent = gappy_windows(
            scaled, history_end, test_start, RECENT_WINDOWS, rng, past=past_range
        )
        recent_missing = np.isnan(recent.values)
        recent.values = np.nan_to_num(recent.values)
        bank = recent_missing
    mask = partial(
        pattern_mask,
        pattern=args.pattern,
        rate=args.rate,
        block_hours=args.block_hours,
        bank=bank,
    )
    span = CONTEXT if args.imputer_span == "past" else LENGTH  # imputer training

    # The test windows and their gaps are the same for every seed.
    if real_gaps:
        test = gappy_windows(
            scaled,
            test_start,
            scaled.shape[1],
            args.test_windows,
            np.random.default_rng(999),
            past=past_range,
        )
        test_missing = np.isnan(test.values)
        test.values = np.nan_to_num(test.values)  # unrecorded hours are never used
    else:
        test = sample_windows(
            scaled,
            test_start,
            scaled.shape[1],
            args.test_windows,
            np.random.default_rng(999),
        )
        test_mask = mask
        if natural:  # complete test windows, given the gaps of real test windows
            real = gappy_windows(
                scaled,
                test_start,
                scaled.shape[1],
                args.test_windows,
                np.random.default_rng(998),
                past=past_range,
            )
            test_mask = partial(mask, bank=np.isnan(real.values))
        test_missing = test_mask(test.values.shape, rng=np.random.default_rng(999))
    future_seen = scored_future(test_missing, real_gaps=real_gaps)
    test_missing[:, CONTEXT:] = True  # the future is never shown
    check = check_gaps(test_missing) if real_gaps else None
    check_missing = test_missing | check if real_gaps else None
    # Fixed like the test gaps, so every run and seed is scored on the same hours.
    ssl = ssl_gaps(test_missing, np.random.default_rng(997)) if args.ssl_score else None
    ssl_missing = test_missing | ssl if args.ssl_score else None
    past, future = test.values[:, :CONTEXT], test.values[:, CONTEXT:]
    history = sample_windows(scaled, 0, history_end, MAX_HISTORY, rng)
    history_missing = mask(history.values.shape, rng=rng)
    history_missing[:, CONTEXT:] = False  # dense history: the whole future is known
    if not natural:
        recent = sample_windows(scaled, history_end, test_start, RECENT_WINDOWS, rng)
        recent_missing = mask(recent.values.shape, rng=rng)
    cut = RECENT_WINDOWS // 5
    recent_sets = (
        (recent.values[cut:, :span], recent_missing[cut:, :span]),
        (recent.values[:cut, :span], recent_missing[:cut, :span]),
    )
    profile_hidden = None
    if args.profile_source == "recent":
        # No dense history behind the profile: each client's whole recent
        # period, with real gaps or with the test pattern's (own generator).
        tiles = tiled_windows(scaled, history_end, test_start)
        tiles_missing = np.isnan(tiles.values)
        if not natural:
            tiles_missing |= mask(tiles.values.shape, rng=np.random.default_rng(996))
        tiles.values = np.nan_to_num(tiles.values)
        tools.profiles = gappy_profiles(
            tiles, tiles_missing, clients=len(scaled), first_weekday=first_weekday
        )
        profile_hidden = float(tiles_missing.mean())
    sparse_sets = recent_sets
    if args.sparse_residual:
        tools.residual = SPARSE
        parts = (recent.take(slice(cut, None)), recent.take(slice(None, cut)))
        sparse_sets = tuple(
            (np.where(gaps, 0, values - window_profiles(tools, part)[:, :span]), gaps)
            for part, (values, gaps) in zip(parts, recent_sets, strict=True)
        )

    results = {
        "data": args.data,
        "pattern": args.pattern,
        "rate": float(test_missing[:, :CONTEXT].mean()),
        "block_hours": args.block_hours if args.pattern == "outage" else None,
        "imputer_span": args.imputer_span,
        "train_mask": args.train_mask,
        "train_block_hours": (
            args.train_block_hours if args.train_mask in ("block", "mix") else None
        ),
        "train_rate": args.train_rate if args.train_mask == "rate" else None,
        "menu": args.menu if args.train_mask in ("uniform", *BANDITS) else None,
        "sparse_mask": args.sparse_mask if set(SPARSE) & set(args.arms) else None,
        "imputer_steps": args.imputer_steps,
        "timesteps": args.timesteps,
        "profile_source": args.profile_source,
        "profile_hidden_share": profile_hidden,
        "sparse_residual": args.sparse_residual,
        "ssl_rate": (
            float(ssl[:, :CONTEXT].sum() / (~test_missing[:, :CONTEXT]).sum())
            if args.ssl_score
            else None
        ),
        "gru_windows": args.gru_windows,
        "test_gaps": args.test_gaps if natural else None,
        "check_rate": float(check[:, :CONTEXT].mean()) if real_gaps else None,
        "natural_past": list(past_range) if natural else None,
        "future_recorded": float(future_seen.mean()) if real_gaps else 1.0,
        "seed": seed,
        "test_windows": len(test),
        "references": {
            "profile_forecast": forecast_scores(
                profile_forecast(test, test_missing, tools), future, future_seen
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

    config = TrainingConfig(
        diffusion_steps=50, beta_start=1e-4, beta_end=0.2, device=args.device
    )
    sampling = replace(config, batch_size=1024)
    tools.samplers = {}
    if "gp" in args.arms:
        fit = sample_windows(scaled, 0, history_end, GP_FIT_WINDOWS, rng)
        residuals = (fit.values - window_profiles(tools, fit))[..., 0]
        parameters = fit_kernel(
            daily_kernel, GP_START, np.arange(LENGTH, dtype=float), residuals
        )
        results["gp_parameters"] = parameters
        tools.gp = GPPosteriorSampler(
            partial(gp_posterior, kernel=daily_kernel(**parameters))
        )
        logging.info("%s gp %s", tag, parameters)
        lap("gp fit")
    sparse_bank = recent_sets[0][1]  # the training windows' own gaps
    for arm in SPARSE:
        if arm not in args.arms:
            continue
        if args.sparse_mask == "bandit":
            arms_ = sparse_arms(sparse_bank)
            picks = args.imputer_steps // BANDIT_INTERVAL
            bandit = MaskBandit(
                arms_,
                sparse_sets[1][0],
                diffusion_steps=config.diffusion_steps,
                seed=seed,
                rate=exp3_rate(len(arms_), picks),
                # Progress at observed held-out hours hidden like real gaps.
                probes=[partial(hide_historical, bank=sparse_bank)] * len(arms_),
                probe_missing=sparse_sets[1][1],
            )
            kwargs = {
                "targets": bandit,
                "validation_targets": sparse_targets("even", sparse_bank),
                "on_step": bandit.after,
            }
            results.setdefault("sparse_bandit", {})[arm] = bandit
        else:
            kwargs = {"targets": sparse_targets(args.sparse_mask, sparse_bank)}
        tools.samplers[arm] = DDPMSampler(
            train_imputer(
                *sparse_sets,
                config=config,
                steps=args.imputer_steps,
                seed=seed,
                timesteps=args.timesteps,
                denoiser=NETWORKS[arm.split("_")[0]],
                **kwargs,
            ),
            sampling,
        )
        lap(f"{arm} training")
    for arm, bandit in results.get("sparse_bandit", {}).items():
        logging.info("%s %s bandit chances %s", tag, arm, bandit.chances())
        results["sparse_bandit"][arm] = bandit.summary()

    def test_fill(arm: str, copies: int) -> tuple[Array, dict]:
        """The arm's test fills, and its fill scores (at the check hours for
        real gaps, whose hidden values are unknown; under "ssl" at the ssl
        hours as well, with --ssl-score)."""
        fills = fill_pasts(arm, test, test_missing, tools, copies=copies, seed=seed + 1)
        if real_gaps:
            checked = fill_pasts(
                arm, test, check_missing, tools, copies=copies, seed=seed + 1
            )
            scores = fill_scores(checked, past, check)
        else:
            scores = fill_scores(fills, past, test_missing)
        if ssl is not None:
            shifted = fill_pasts(
                arm, test, ssl_missing, tools, copies=copies, seed=seed + 2
            )
            scores["ssl"] = fill_scores(shifted, past, ssl)
        return fills, scores

    # Fills that do not depend on the history size.
    test_fills = {}
    for arm in ("linear", "profile", "gp", *SPARSE):
        if arm in args.arms:
            copies = N_HISTORIES if arm in STOCHASTIC else 1
            test_fills[arm], results["fills"][arm] = test_fill(arm, copies)
            lap(f"{arm} test fills")
    results["timing_seconds"] = dict(timing)
    timing.clear()
    logging.info("%s fills %s", tag, results["fills"])
    path.write_text(json.dumps(results, indent=2))

    for size in args.history_sizes:
        (train, validation), forecaster_sets = history_split(
            history,
            history_missing,
            size,
            separate_forecaster=args.gru_windows == "separate",
        )
        cut = len(validation[1])
        dense = [
            (part.values[:, :span], np.zeros_like(gaps[:, :span]))
            for part, gaps in (train, validation)
        ]
        entry = {"windows": {"train": size - cut, "validation": cut}, "fills": {}}
        # A bandit trains on one uniform mask at a time, and its models are
        # validated on the uniform mix, as the uniform ones are.
        targets = training_targets(
            "uniform" if args.train_mask in BANDITS else args.train_mask,
            args.pattern,
            args.rate,
            block_hours=args.block_hours,
            train_block_hours=args.train_block_hours,
            train_rate=args.train_rate,
            bank=bank,
            menu=args.menu,
        )
        bandits = {}

        def masks(name: str, probe: Array, targets=targets, bandits=bandits) -> dict:
            """train_imputer's mask arguments; each model gets a new bandit."""
            if args.train_mask not in BANDITS:
                return {"targets": targets}
            arms = mask_arms(
                args.pattern,
                args.rate,
                block_hours=args.block_hours,
                bank=bank,
                menu=args.menu,
            )
            # bandit_target measures progress on the test pattern's hiding
            # alone, drawn as many times as there are arms.
            probes = [arms["test"]] * len(arms) if args.train_mask != "bandit" else None
            # The small menu keeps the step size of the earlier runs.
            picks = args.imputer_steps // BANDIT_INTERVAL
            step = BANDIT_RATE if args.menu == "small" else exp3_rate(len(arms), picks)
            bandit = bandits[name] = MaskBandit(
                arms,
                probe,
                diffusion_steps=config.diffusion_steps,
                seed=seed,
                rate=step,
                probes=probes,
            )
            return {
                "targets": bandit,
                "validation_targets": targets,
                "on_step": bandit.after,
            }

        size_fills = dict(test_fills)
        for arm in PROFILED:
            if arm not in args.arms:
                continue
            residuals = [
                (values - window_profiles(tools, part)[:, :span], gaps)
                for part, (values, gaps) in zip(
                    (train[0], validation[0]), dense, strict=True
                )
            ]
            model = train_imputer(
                *residuals,
                config=config,
                steps=args.imputer_steps,
                seed=seed,
                timesteps=args.timesteps,
                denoiser=NETWORKS[arm.split("_")[0]],
                **masks(arm, residuals[1][0]),
            )
            tools.samplers[arm] = DDPMSampler(model, sampling)
            lap(f"{size} {arm} training")
        if {"sssd_dense", "sssd_both"} & set(args.arms):
            model = train_imputer(
                *dense,
                config=config,
                steps=args.imputer_steps,
                seed=seed,
                timesteps=args.timesteps,
                **masks("sssd_dense", dense[1][0]),
            )
            tools.samplers["sssd_dense"] = DDPMSampler(model, sampling)
            lap(f"{size} sssd_dense training")
            if "sssd_both" in args.arms:
                tuned = train_imputer(
                    *recent_sets,
                    config=config,
                    steps=max(1, args.imputer_steps // 2),
                    seed=seed,
                    initial=model.state_dict(),
                )
                tools.samplers["sssd_both"] = DDPMSampler(tuned, sampling)
                lap(f"{size} sssd_both fine-tuning")
        for arm in PROFIN:
            if arm not in args.arms:
                continue
            if args.train_mask in BANDITS:
                raise SystemExit(
                    f"{arm} does not support --train-mask {args.train_mask}"
                )
            pairs = [
                with_profile(values, gaps, window_profiles(tools, part))
                for part, (values, gaps) in zip(
                    (train[0], validation[0]), dense, strict=True
                )
            ]
            model = train_imputer(
                *pairs,
                config=config,
                steps=args.imputer_steps,
                seed=seed,
                timesteps=args.timesteps,
                denoiser=PROFIN_NETWORKS[arm.split("_")[0]],
                targets=profile_channel_targets(masks(arm, pairs[1][0])["targets"]),
            )
            tools.samplers[arm] = DDPMSampler(model, sampling)
            lap(f"{size} {arm} training")
        for arm in ("csdi_dense", "pristi_dense"):
            if arm not in args.arms:
                continue
            model = train_imputer(
                *dense,
                config=config,
                steps=args.imputer_steps,
                seed=seed,
                timesteps=args.timesteps,
                denoiser=NETWORKS[arm.split("_")[0]],
                **masks(arm, dense[1][0]),
            )
            tools.samplers[arm] = DDPMSampler(model, sampling)
            lap(f"{size} {arm} training")
        if bandits:
            entry["bandit"] = {name: b.summary() for name, b in bandits.items()}
            for name, b in bandits.items():
                logging.info("%s %s bandit chances %s", tag, name, b.chances())
        for arm in DENSE:
            if arm in args.arms:
                size_fills[arm], entry["fills"][arm] = test_fill(arm, N_HISTORIES)
                lap(f"{size} {arm} test fills")

        gru_train = forecaster_sets[0]
        mean = float(gru_train[0].values[~gru_train[1]].mean())  # GRU-D's fallback
        entry["forecast"] = {}
        # (name, imputer, from its median fill?)
        variants = [(arm, arm, False) for arm in arms]
        if args.median_forecasts:
            variants += [
                (f"{arm}_median", arm, True)
                for arm in arms
                if arm in STOCHASTIC and arm in size_fills
            ]

        def training_pasts(arm, part, hidden, fill_seed, median):
            """One fill per window, or the median of N_HISTORIES fills."""
            if not median:
                return fill_pasts(arm, part, hidden, tools, copies=1, seed=fill_seed)
            fills = fill_pasts(
                arm, part, hidden, tools, copies=N_HISTORIES, seed=fill_seed
            )
            return np.median(fills, axis=1, keepdims=True)

        for name, arm, median in variants:
            complete = arm == "complete"
            sets = [
                forecaster_data(
                    part.values,
                    hidden,
                    training_pasts(arm, part, hidden, seed + 10 + i, median),
                    ALL_FUTURE,
                    complete=complete,
                )
                for i, (part, hidden) in enumerate(forecaster_sets)
            ]
            forecaster = train_gru(
                *sets,
                steps=args.gru_steps,
                seed=seed,
                device=args.gru_device,
                factory=partial(GRUDForecaster, mean)
                if arm == "grud"
                else GRUForecaster,
            )
            if median:
                fills = np.median(size_fills[arm], axis=1, keepdims=True)
                draws = N_HISTORIES * N_FUTURES
            elif arm in STOCHASTIC:
                fills, draws = size_fills[arm], N_FUTURES
            elif arm in size_fills:
                fills, draws = size_fills[arm], N_HISTORIES * N_FUTURES
            else:  # grud and complete
                fills = fill_pasts(arm, test, test_missing, tools, copies=1, seed=0)
                draws = N_HISTORIES * N_FUTURES
            shown = np.zeros_like(test_missing) if complete else test_missing
            inputs = gru_inputs(
                fills, np.repeat(shown[:, None, :CONTEXT], fills.shape[1], axis=1)
            )
            samples = gru_forecast(forecaster, inputs, n_draws=draws, seed=seed)
            entry["forecast"][name] = forecast_scores(samples, future, future_seen)
            lap(f"{size} {name} gru")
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
