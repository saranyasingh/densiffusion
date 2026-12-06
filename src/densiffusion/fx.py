"""Helpers for sparse FX imputation and Chronos-2 forecasting experiments."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from densiffusion.contracts import Array, positive_int, validate_array

FX_URL = (
    "https://github.com/laiguokun/multivariate-time-series-data/raw/master/"
    "exchange_rate/exchange_rate.txt.gz"
)
FX_CURRENCIES = (
    "AUD",
    "GBP",
    "CAD",
    "CHF",
    "CNY",
    "JPY",
    "NZD",
    "SGD",
)
FX_START = np.datetime64("1990-01-01")

ELECTRICITY_URL = (
    "https://github.com/laiguokun/multivariate-time-series-data/raw/master/"
    "electricity/electricity.txt.gz"
)
ELECTRICITY_START = np.datetime64("2012-01-01T00")
ELECTRICITY_N_CLIENTS = 321


@dataclass(frozen=True)
class ChannelNormalizer:
    """Per-channel z-score fit on finite training observations only."""

    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: Array) -> Array:
        values = validate_array(values, (None, None, len(self.mean)))
        return ((values - self.mean) / self.std).astype(np.float64, copy=False)

    def inverse(self, values: Array) -> Array:
        values = validate_array(values, (None, None, len(self.mean)))
        return (values * self.std + self.mean).astype(np.float64, copy=False)


def fit_normalizer(
    values: Array, *, observed: Array | None = None
) -> ChannelNormalizer:
    """Fit channel mean/std on observed entries; ``observed`` is True where known."""
    values = validate_array(values, (None, None, None))
    if observed is None:
        mask = np.isfinite(values)
    else:
        observed = np.asarray(observed, dtype=bool)
        if observed.shape != values.shape:
            raise ValueError("observed must match values shape")
        mask = observed & np.isfinite(values)
    mean = np.zeros(values.shape[-1], dtype=np.float64)
    std = np.ones(values.shape[-1], dtype=np.float64)
    for channel in range(values.shape[-1]):
        points = values[..., channel][mask[..., channel]]
        if points.size == 0:
            raise ValueError(f"channel {channel} has no observed training points")
        mean[channel] = float(points.mean())
        scale = float(points.std())
        std[channel] = scale if scale > 1e-8 else 1.0
    return ChannelNormalizer(mean=mean, std=std)


def sparse_observation_mask(
    length: int,
    *,
    step: int = 2,
    offset: int = 0,
) -> np.ndarray:
    """Return True at hidden positions for a regular observation grid.

    Observed indices are ``offset, offset+step, ...``. Endpoints are forced
    observed so every window has boundary conditioning.
    """
    positive_int("length", length)
    positive_int("step", step)
    if not 0 <= offset < step:
        raise ValueError("offset must satisfy 0 <= offset < step")
    hidden = np.ones(length, dtype=bool)
    hidden[offset::step] = False
    hidden[0] = False
    hidden[-1] = False
    if hidden.all() or not hidden.any():
        raise ValueError("sparse mask must leave both observed and hidden points")
    return hidden


def block_observation_mask(
    length: int,
    *,
    block_length: int = 12,
    observe_length: int = 12,
    offset: int = 0,
) -> np.ndarray:
    """Hide contiguous blocks so linear fill must bridge nonlinear gaps.

    Pattern repeats ``observe_length`` observed then ``block_length`` hidden.
    Endpoints are forced observed.
    """
    positive_int("length", length)
    positive_int("block_length", block_length)
    positive_int("observe_length", observe_length)
    if offset < 0:
        raise ValueError("offset must be nonnegative")
    period = observe_length + block_length
    hidden = np.zeros(length, dtype=bool)
    for start in range(offset, length, period):
        hide_from = start + observe_length
        hide_to = min(start + period, length)
        if hide_from < hide_to:
            hidden[hide_from:hide_to] = True
    hidden[0] = False
    hidden[-1] = False
    if hidden.all() or not hidden.any():
        raise ValueError("block mask must leave both observed and hidden points")
    return hidden


def random_observation_mask(
    length: int,
    *,
    keep_probability: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    """Bernoulli keep-mask; endpoints always observed. True = hidden."""
    positive_int("length", length)
    if not 0.0 < keep_probability < 1.0:
        raise ValueError("keep_probability must be in (0, 1)")
    rng = np.random.default_rng(seed)
    hidden = rng.random(length) >= keep_probability
    hidden[0] = False
    hidden[-1] = False
    if hidden.all() or not hidden.any():
        raise ValueError("random mask must leave both observed and hidden points")
    return hidden


def build_observation_mask(
    length: int,
    *,
    mode: str = "grid",
    sparse_step: int = 2,
    block_length: int = 12,
    observe_length: int = 12,
    keep_probability: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    """Dispatch to grid / block / random observation masks (True = hidden)."""
    if mode == "grid":
        return sparse_observation_mask(length, step=sparse_step, offset=0)
    if mode == "block":
        return block_observation_mask(
            length, block_length=block_length, observe_length=observe_length
        )
    if mode == "random":
        return random_observation_mask(
            length, keep_probability=keep_probability, seed=seed
        )
    raise ValueError("mode must be 'grid', 'block', or 'random'")


# Atomic synthetic patterns (dense GT densify + pattern-style SSL).
_ATOMIC_PATTERN_MODES = frozenset(
    {"mixed", "channel", "longgap", "seasonal", "burst"}
)
# Named OR-combinations of atomic patterns (hidden cells union).
_COMPOSITE_PATTERN_PARTS: dict[str, tuple[str, ...]] = {
    "seasonal_burst": ("seasonal", "burst"),
    "seasonal_channel": ("seasonal", "channel"),
    "seasonal_longgap": ("seasonal", "longgap"),
    "longgap_burst": ("longgap", "burst"),
    "channel_burst": ("channel", "burst"),
    "mixed_seasonal": ("mixed", "seasonal"),
    "mixed_burst": ("mixed", "burst"),
}
ARTIFICIAL_PATTERN_MODES = frozenset(
    _ATOMIC_PATTERN_MODES | _COMPOSITE_PATTERN_PARTS.keys()
)


def _finalize_observed(hidden: np.ndarray, *, name: str) -> np.ndarray:
    """Force endpoints observed and require both observed and hidden cells."""
    hidden = np.asarray(hidden, dtype=bool)
    if hidden.ndim != 3 or hidden.shape[0] != 1:
        raise ValueError(f"{name} hidden mask must have shape (1, length, channels)")
    hidden = hidden.copy()
    hidden[0, 0, :] = False
    hidden[0, -1, :] = False
    observed = ~hidden
    if not observed.any() or not hidden.any():
        raise ValueError(f"{name} mask must leave both observed and hidden cells")
    if (observed.sum(axis=(1, 2)) < 2).any():
        raise ValueError(f"{name} mask needs at least two observed cells")
    return observed


def _match_observed_fraction(
    observed: np.ndarray,
    *,
    target: float,
    rng: np.random.Generator,
    name: str,
) -> np.ndarray:
    """Adjust a structured mask to a target observed fraction.

    The seed still decides the gap geometry; this only nudges the total observed
    mass by shrinking or extending gap boundaries before falling back to any
    interior cell. Endpoints stay observed.
    """
    if not 0.0 < target < 1.0:
        raise ValueError("target observed fraction must be in (0, 1)")
    observed = np.asarray(observed, dtype=bool)
    if observed.ndim != 3 or observed.shape[0] != 1:
        raise ValueError(f"{name} observed mask must have shape (1, length, channels)")
    out = observed.copy()
    _, length, channels = out.shape
    if length < 3:
        raise ValueError(f"{name} mask needs length >= 3 for density matching")

    target_n = int(np.rint(target * out.size))
    target_n = max(channels * 2, min(target_n, out.size - 1))
    current_n = int(out.sum())
    if current_n == target_n:
        return out

    obs = out[0]
    prev_obs = np.zeros_like(obs)
    next_obs = np.zeros_like(obs)
    prev_obs[1:] = obs[:-1]
    next_obs[:-1] = obs[1:]
    hidden = ~obs
    boundary_hidden = hidden & (prev_obs | next_obs)
    boundary_observed = obs & (~prev_obs | ~next_obs)
    boundary_observed[0, :] = False
    boundary_observed[-1, :] = False
    boundary_hidden[0, :] = False
    boundary_hidden[-1, :] = False

    delta = target_n - current_n
    if delta > 0:
        candidates = np.flatnonzero(boundary_hidden.reshape(-1))
        if candidates.size < delta:
            interior_hidden = hidden.copy()
            interior_hidden[0, :] = False
            interior_hidden[-1, :] = False
            candidates = np.flatnonzero(interior_hidden.reshape(-1))
        if candidates.size < delta:
            raise ValueError(f"{name} mask cannot reach target observed fraction")
        chosen = rng.choice(candidates, size=delta, replace=False)
        flat = out.reshape(-1)
        flat[chosen] = True
    else:
        need_hide = -delta
        candidates = np.flatnonzero(boundary_observed.reshape(-1))
        if candidates.size < need_hide:
            interior_observed = obs.copy()
            interior_observed[0, :] = False
            interior_observed[-1, :] = False
            candidates = np.flatnonzero(interior_observed.reshape(-1))
        if candidates.size < need_hide:
            raise ValueError(f"{name} mask cannot reach target observed fraction")
        chosen = rng.choice(candidates, size=need_hide, replace=False)
        flat = out.reshape(-1)
        flat[chosen] = False

    out[0, 0, :] = True
    out[0, -1, :] = True
    if not out.any() or out.all():
        raise ValueError(f"{name} target fraction removed all variation")
    if (out.sum(axis=(1, 2)) < 2).any():
        raise ValueError(f"{name} target fraction removed too many observed cells")
    return out


def _paint_gap_runs(
    hidden: np.ndarray,
    *,
    channels: np.ndarray,
    start_prob: float,
    lengths: np.ndarray,
    rng: np.random.Generator,
) -> None:
    """OR gap runs onto ``hidden[0, :, channels]`` using a shared start process."""
    length = hidden.shape[1]
    if start_prob <= 0:
        return
    starts = rng.random(length) < start_prob
    run = rng.choice(lengths, size=length)
    time = np.arange(length)
    reach = np.maximum.accumulate(np.where(starts, time + run, 0))
    gap_idx = np.flatnonzero(reach > time)
    if gap_idx.size:
        hidden[0, gap_idx[:, None], channels] = True


def mixed_observation_mask(
    length: int,
    n_channels: int,
    *,
    block_length: int = 12,
    observe_length: int = 12,
    gap_rate: float = 0.2,
    gap_lengths: np.ndarray | Sequence[int] | None = None,
    channel_specific: float = 0.5,
    observed_fraction_target: float | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Artificial missingness mixing shared blocks and irregular gaps.

    Returns ``observed`` with shape ``(1, length, n_channels)`` (True = keep).
    Shared block gaps match classic densify; additional gap runs are sometimes
    shared across channels and sometimes channel-specific, approximating the
    historical / gap families used by the SSL bandit.
    """
    positive_int("length", length)
    positive_int("n_channels", n_channels)
    positive_int("block_length", block_length)
    positive_int("observe_length", observe_length)
    if not 0.0 <= gap_rate < 1.0:
        raise ValueError("gap_rate must be in [0, 1)")
    if not 0.0 <= channel_specific <= 1.0:
        raise ValueError("channel_specific must be in [0, 1]")
    rng = np.random.default_rng(seed)
    shared = block_observation_mask(
        length, block_length=block_length, observe_length=observe_length
    )
    hidden = np.broadcast_to(shared[None, :, None], (1, length, n_channels)).copy()
    lengths = (
        np.asarray([4, 8, 12, 24], dtype=np.int64)
        if gap_lengths is None
        else np.asarray(gap_lengths, dtype=np.int64)
    )
    if lengths.size == 0 or (lengths < 1).any():
        raise ValueError("gap_lengths must be positive")
    mean_len = float(lengths.mean())
    start_prob = 0.0 if gap_rate <= 0 else min(1.0, -np.log1p(-gap_rate) / mean_len)

    _paint_gap_runs(
        hidden,
        channels=np.arange(n_channels),
        start_prob=start_prob,
        lengths=lengths,
        rng=rng,
    )
    if channel_specific > 0:
        for channel in range(n_channels):
            if rng.random() < channel_specific:
                _paint_gap_runs(
                    hidden,
                    channels=np.array([channel]),
                    start_prob=start_prob,
                    lengths=lengths,
                    rng=rng,
                )
    observed = _finalize_observed(hidden, name="mixed")
    if observed_fraction_target is not None:
        observed = _match_observed_fraction(
            observed,
            target=float(observed_fraction_target),
            rng=rng,
            name="mixed",
        )
    return observed


def channel_observation_mask(
    length: int,
    n_channels: int,
    *,
    gap_rate: float = 0.25,
    gap_lengths: np.ndarray | Sequence[int] | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Mostly channel-specific gap runs with little shared structure.

    Returns ``observed`` with shape ``(1, length, n_channels)`` (True = keep).
    """
    positive_int("length", length)
    positive_int("n_channels", n_channels)
    if not 0.0 < gap_rate < 1.0:
        raise ValueError("gap_rate must be in (0, 1)")
    rng = np.random.default_rng(seed)
    lengths = (
        np.asarray([4, 8, 12, 24], dtype=np.int64)
        if gap_lengths is None
        else np.asarray(gap_lengths, dtype=np.int64)
    )
    if lengths.size == 0 or (lengths < 1).any():
        raise ValueError("gap_lengths must be positive")
    mean_len = float(lengths.mean())
    start_prob = min(1.0, -np.log1p(-gap_rate) / mean_len)
    hidden = np.zeros((1, length, n_channels), dtype=bool)
    for channel in range(n_channels):
        _paint_gap_runs(
            hidden,
            channels=np.array([channel]),
            start_prob=start_prob,
            lengths=lengths,
            rng=rng,
        )
    return _finalize_observed(hidden, name="channel")


def longgap_observation_mask(
    length: int,
    n_channels: int,
    *,
    n_gaps: int = 8,
    min_gap: int = 48,
    max_gap: int = 168,
    seed: int = 0,
) -> np.ndarray:
    """Rare long shared outages across all channels.

    Returns ``observed`` with shape ``(1, length, n_channels)`` (True = keep).
    """
    positive_int("length", length)
    positive_int("n_channels", n_channels)
    positive_int("n_gaps", n_gaps)
    positive_int("min_gap", min_gap)
    positive_int("max_gap", max_gap)
    if max_gap < min_gap:
        raise ValueError("max_gap must be >= min_gap")
    if min_gap >= length - 1:
        raise ValueError("min_gap must leave room for observed endpoints")
    rng = np.random.default_rng(seed)
    hidden = np.zeros((1, length, n_channels), dtype=bool)
    # Leave a one-step margin so endpoints stay free after finalize.
    for _ in range(n_gaps):
        gap = int(rng.integers(min_gap, max_gap + 1))
        gap = min(gap, length - 2)
        start = int(rng.integers(1, max(2, length - gap)))
        hidden[0, start : start + gap, :] = True
    return _finalize_observed(hidden, name="longgap")


def seasonal_observation_mask(
    length: int,
    n_channels: int,
    *,
    period: int = 24,
    hide_hours: Sequence[int] | None = None,
    hide_weekends: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Hide diurnal / weekly slots (shared across channels).

    ``hide_hours`` are indices into ``period`` (default night hours 0–5).
    Weekends are days ``(t // period) % 7 in {5, 6}`` when ``hide_weekends``.
    ``seed`` jitter: randomly shift the hour set by ±1 and, when weekends are
    on, randomly drop one weekend day ~25% of the time.
    """
    positive_int("length", length)
    positive_int("n_channels", n_channels)
    positive_int("period", period)
    rng = np.random.default_rng(seed)
    hours = (
        np.asarray([0, 1, 2, 3, 4, 5], dtype=np.int64)
        if hide_hours is None
        else np.asarray(hide_hours, dtype=np.int64)
    )
    if hours.size == 0 or (hours < 0).any() or (hours >= period).any():
        raise ValueError(f"hide_hours must be in [0, {period})")
    shift = int(rng.integers(-1, 2))
    hours = np.unique((hours + shift) % period)
    time = np.arange(length)
    hour = time % period
    day = (time // period) % 7
    hide_time = np.isin(hour, hours)
    if hide_weekends:
        weekend_days = [5, 6]
        if rng.random() < 0.25:
            weekend_days = [int(rng.choice(weekend_days))]
        hide_time |= np.isin(day, np.asarray(weekend_days, dtype=np.int64))
    hidden = np.broadcast_to(hide_time[None, :, None], (1, length, n_channels)).copy()
    return _finalize_observed(hidden, name="seasonal")


def burst_observation_mask(
    length: int,
    n_channels: int,
    *,
    burst_rate: float = 0.15,
    burst_lengths: np.ndarray | Sequence[int] | None = None,
    channel_specific: float = 0.7,
    seed: int = 0,
) -> np.ndarray:
    """Clustered short dropouts (bursty starts, short runs).

    Returns ``observed`` with shape ``(1, length, n_channels)`` (True = keep).
    Shared bursts hit all channels; additional channel-specific bursts are
    drawn with probability ``channel_specific``.
    """
    positive_int("length", length)
    positive_int("n_channels", n_channels)
    if not 0.0 < burst_rate < 1.0:
        raise ValueError("burst_rate must be in (0, 1)")
    if not 0.0 <= channel_specific <= 1.0:
        raise ValueError("channel_specific must be in [0, 1]")
    rng = np.random.default_rng(seed)
    lengths = (
        np.asarray([1, 2, 3, 4], dtype=np.int64)
        if burst_lengths is None
        else np.asarray(burst_lengths, dtype=np.int64)
    )
    if lengths.size == 0 or (lengths < 1).any():
        raise ValueError("burst_lengths must be positive")
    mean_len = float(lengths.mean())
    # Inflate start rate so short runs still hit ~burst_rate coverage, then
    # further cluster by gating starts behind a slow on/off process.
    start_prob = min(1.0, -np.log1p(-burst_rate) / mean_len)
    hidden = np.zeros((1, length, n_channels), dtype=bool)
    active = False
    gate = np.zeros(length, dtype=bool)
    for t in range(length):
        if active:
            if rng.random() < 0.25:
                active = False
        elif rng.random() < 0.05:
            active = True
        gate[t] = active
    gated_prob = np.where(gate, min(1.0, start_prob * 4.0), start_prob * 0.25)

    def _paint(channels: np.ndarray) -> None:
        starts = rng.random(length) < gated_prob
        run = rng.choice(lengths, size=length)
        time = np.arange(length)
        reach = np.maximum.accumulate(np.where(starts, time + run, 0))
        gap_idx = np.flatnonzero(reach > time)
        if gap_idx.size:
            hidden[0, gap_idx[:, None], channels] = True

    _paint(np.arange(n_channels))
    if channel_specific > 0:
        for channel in range(n_channels):
            if rng.random() < channel_specific:
                _paint(np.array([channel]))
    return _finalize_observed(hidden, name="burst")


def combine_observation_masks(
    *observed: np.ndarray, name: str = "combo"
) -> np.ndarray:
    """Union hidden cells across observation masks (True = keep)."""
    if not observed:
        raise ValueError("combine_observation_masks needs at least one mask")
    hidden = None
    for mask in observed:
        part = ~np.asarray(mask, dtype=bool)
        hidden = part if hidden is None else (hidden | part)
    return _finalize_observed(hidden, name=name)


def jitter_observation_mask(
    observed: np.ndarray,
    *,
    drop_rate: float = 0.0,
    noise_rate: float = 0.0,
    seed: int = 0,
    name: str = "jitter",
) -> np.ndarray:
    """Add randomness on top of a structured observation mask.

    ``drop_rate`` randomly restores a fraction of structured hidden cells
    (softens the pattern). ``noise_rate`` randomly hides a fraction of
    currently observed cells (MCAR sprinkle). Endpoints stay observed.
    """
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate must be in [0, 1)")
    if not 0.0 <= noise_rate < 1.0:
        raise ValueError("noise_rate must be in [0, 1)")
    observed = np.asarray(observed, dtype=bool)
    if drop_rate <= 0 and noise_rate <= 0:
        return observed
    rng = np.random.default_rng(seed)
    hidden = ~observed
    if drop_rate > 0 and hidden.any():
        restore = hidden & (rng.random(hidden.shape) < drop_rate)
        hidden = hidden & ~restore
    if noise_rate > 0:
        add = (~hidden) & (rng.random(hidden.shape) < noise_rate)
        hidden = hidden | add
    return _finalize_observed(hidden, name=name)


def _atomic_observation_mask(
    length: int,
    n_channels: int,
    *,
    mode: str,
    block_length: int = 12,
    observe_length: int = 12,
    gap_rate: float = 0.2,
    channel_specific: float = 0.5,
    n_gaps: int = 8,
    min_gap: int = 48,
    max_gap: int = 168,
    period: int = 24,
    hide_hours: Sequence[int] | None = None,
    hide_weekends: bool = True,
    burst_rate: float = 0.15,
    seed: int = 0,
) -> np.ndarray:
    """Build one atomic patterned observation mask (True = keep)."""
    if mode == "mixed":
        return mixed_observation_mask(
            length,
            n_channels,
            block_length=block_length,
            observe_length=observe_length,
            gap_rate=gap_rate,
            channel_specific=channel_specific,
            seed=seed,
        )
    if mode == "channel":
        return channel_observation_mask(
            length, n_channels, gap_rate=gap_rate, seed=seed
        )
    if mode == "longgap":
        return longgap_observation_mask(
            length,
            n_channels,
            n_gaps=n_gaps,
            min_gap=min_gap,
            max_gap=max_gap,
            seed=seed,
        )
    if mode == "seasonal":
        return seasonal_observation_mask(
            length,
            n_channels,
            period=period,
            hide_hours=hide_hours,
            hide_weekends=hide_weekends,
            seed=seed,
        )
    if mode == "burst":
        return burst_observation_mask(
            length,
            n_channels,
            burst_rate=burst_rate,
            channel_specific=channel_specific,
            seed=seed,
        )
    raise ValueError(f"unknown atomic pattern mode {mode!r}")


def artificial_observation_mask(
    length: int,
    n_channels: int,
    *,
    mode: str,
    block_length: int = 12,
    observe_length: int = 12,
    gap_rate: float = 0.2,
    channel_specific: float = 0.5,
    n_gaps: int = 8,
    min_gap: int = 48,
    max_gap: int = 168,
    period: int = 24,
    hide_hours: Sequence[int] | None = None,
    hide_weekends: bool = True,
    burst_rate: float = 0.15,
    combo_drop_rate: float = 0.0,
    combo_noise_rate: float = 0.0,
    combo_part_prob: float = 1.0,
    observed_fraction_target: float | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Dispatch to patterned artificial observation masks (True = keep).

    Atomic modes build one mechanism. Composite modes (``seasonal_burst``,
    ``mixed_seasonal``, …) OR the hidden cells of their parts, then optionally
    jitter with ``combo_drop_rate`` / ``combo_noise_rate``. ``combo_part_prob``
    randomly drops a subset of parts (keeps at least one).
    """
    if mode not in ARTIFICIAL_PATTERN_MODES:
        raise ValueError(
            f"mode must be one of {sorted(ARTIFICIAL_PATTERN_MODES)}, got {mode!r}"
        )
    if not 0.0 < combo_part_prob <= 1.0:
        raise ValueError("combo_part_prob must be in (0, 1]")
    parts = _COMPOSITE_PATTERN_PARTS.get(mode, (mode,))
    kwargs = dict(
        block_length=block_length,
        observe_length=observe_length,
        gap_rate=gap_rate,
        channel_specific=channel_specific,
        n_gaps=n_gaps,
        min_gap=min_gap,
        max_gap=max_gap,
        period=period,
        hide_hours=hide_hours,
        hide_weekends=hide_weekends,
        burst_rate=burst_rate,
    )
    rng = np.random.default_rng(seed + 91)
    if len(parts) > 1 and combo_part_prob < 1.0:
        keep = [rng.random() < combo_part_prob for _ in parts]
        if not any(keep):
            keep[int(rng.integers(0, len(parts)))] = True
        parts = tuple(part for part, ok in zip(parts, keep, strict=True) if ok)
    masks = [
        _atomic_observation_mask(
            length, n_channels, mode=part, seed=seed + i * 17, **kwargs
        )
        for i, part in enumerate(parts)
    ]
    observed = (
        masks[0]
        if len(masks) == 1
        else combine_observation_masks(*masks, name=mode)
    )
    observed = jitter_observation_mask(
        observed,
        drop_rate=combo_drop_rate,
        noise_rate=combo_noise_rate,
        seed=seed + 113,
        name=f"{mode}_jitter" if (combo_drop_rate or combo_noise_rate) else mode,
    )
    if observed_fraction_target is not None:
        observed = _match_observed_fraction(
            observed,
            target=float(observed_fraction_target),
            rng=np.random.default_rng(seed + 127),
            name=mode,
        )
    return observed


def sample_ssl_target_mask(
    available: np.ndarray,
    *,
    rate: float,
    seed: int = 0,
) -> np.ndarray:
    """Bernoulli-hide a fraction of available entries for self-supervised targets.

    ``available`` is True where a value exists (shape ``(batch, time, channels)``
    or broadcastable time mask). Returns a boolean mask of the same shape that
    is True only on a subset of available positions. Endpoints that are
    available are never selected as targets so every series keeps boundary
    conditioning when possible. Batches with no observations are left all-False
    (callers may drop those windows) instead of raising.
    """
    available = np.asarray(available, dtype=bool)
    if available.ndim not in (1, 3):
        raise ValueError("available must be 1-D or (batch, time, channels)")
    if not 0.0 < rate < 1.0:
        raise ValueError("rate must be in (0, 1)")
    rng = np.random.default_rng(seed)
    if available.ndim == 1:
        available = available[None, :, None]
        squeeze = True
    else:
        squeeze = False
    targets = np.zeros_like(available, dtype=bool)
    # Draw independently per time step, shared across channels (time-aligned hide).
    for batch in range(available.shape[0]):
        time_available = available[batch].any(axis=-1)
        candidates = np.flatnonzero(time_available)
        if candidates.size == 0:
            # Nothing to hide in this window (e.g. natural all-missing gaps);
            # leave targets False so callers can drop the region.
            continue
        # Prefer not to hide endpoints when other candidates exist.
        length = available.shape[1]
        interior = candidates[(candidates != 0) & (candidates != length - 1)]
        pool = interior if interior.size > 0 else candidates
        draw = rng.random(pool.size) < rate
        if not draw.any():
            draw[rng.integers(0, pool.size)] = True
        if draw.all() and pool.size == candidates.size and pool.size > 1:
            # Leave at least one conditioning time when every available time was hit.
            draw[rng.integers(0, pool.size)] = False
        chosen = pool[draw]
        targets[batch, chosen] = True
        targets[batch] &= available[batch]
    if (targets & ~available).any():
        raise RuntimeError("SSL targets escaped the available set")
    return targets[0, :, 0] if squeeze else targets


def expand_mask(hidden_time: np.ndarray, *, batch: int, channels: int) -> np.ndarray:
    """Broadcast a length-T hidden mask to (batch, time, channels)."""
    hidden_time = np.asarray(hidden_time, dtype=bool)
    if hidden_time.ndim != 1:
        raise ValueError("hidden_time must be 1-D")
    return np.broadcast_to(
        hidden_time[None, :, None], (batch, len(hidden_time), channels)
    ).copy()


def linear_fill(values: Array, hidden: Array) -> Array:
    """Channel-wise linear interpolation of hidden entries; endpoints must be known."""
    values = validate_array(values, (None, None, None))
    hidden = np.asarray(hidden, dtype=bool)
    if hidden.shape != values.shape:
        raise ValueError("hidden must match values shape")
    filled = values.copy()
    times = np.arange(values.shape[1], dtype=np.float64)
    for series in range(values.shape[0]):
        for channel in range(values.shape[2]):
            known = ~hidden[series, :, channel]
            if not known.any():
                raise ValueError("each series/channel needs at least one observation")
            filled[series, :, channel] = np.interp(
                times, times[known], values[series, known, channel]
            )
    return filled


def load_multivariate_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load prepare_*.py output: values (1, T, C), times (T,), metadata.

    Channel names are read from ``channels`` or legacy ``currencies``.
    Optional ``observed`` (bool, same shape as values) is attached to the
    returned config under ``observed`` for naturally sparse datasets, and an
    optional ``eval_mask`` (held-out cells with ground truth in ``values``)
    under ``eval_mask``.
    """
    with np.load(path, allow_pickle=False) as dataset:
        values = validate_array(dataset["values"], (None, None, None))
        times = np.asarray(dataset["times"], dtype=np.float64)
        if "channels" in dataset.files:
            channels = [str(name) for name in dataset["channels"].tolist()]
        elif "currencies" in dataset.files:
            channels = [str(name) for name in dataset["currencies"].tolist()]
        else:
            raise KeyError("dataset must contain 'channels' or 'currencies'")
        config = json.loads(str(dataset["config"]))
        observed = None
        if "observed" in dataset.files:
            observed = np.asarray(dataset["observed"], dtype=bool)
            if observed.shape != values.shape:
                raise ValueError("observed must match values shape")
        eval_mask = None
        if "eval_mask" in dataset.files:
            eval_mask = np.asarray(dataset["eval_mask"], dtype=bool)
            if eval_mask.shape != values.shape:
                raise ValueError("eval_mask must match values shape")
    if times.shape != (values.shape[1],):
        raise ValueError("times must have shape (n_steps,)")
    if len(channels) != values.shape[2]:
        raise ValueError("channel names length must match channel count")
    config = {
        **config,
        "channels": channels,
        "currencies": channels,  # back-compat for FX call sites
        "freq": config.get("freq", "D"),
        "start": config.get("start", str(FX_START)),
        "item_id": config.get("item_id", "series"),
    }
    if observed is not None:
        config["observed"] = observed
    if eval_mask is not None:
        config["eval_mask"] = eval_mask
    return values, times, config


def load_fx_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load ``prepare_fx.py`` output: values (1, T, C), times (T,), metadata."""
    return load_multivariate_dataset(path)


def to_chronos_frame(
    values: Array,
    *,
    channels: Sequence[str] | None = None,
    currencies: Sequence[str] | None = None,
    start: np.datetime64 | str = FX_START,
    freq: str = "D",
    item_id: str = "series",
    step: int = 1,
):
    """Build a Chronos-2 DataFrame for one multivariate series.

    ``values`` is ``(1, T, C)`` or ``(T, C)`` on a regular grid. ``freq`` is the
    native spacing of one step (``D`` or ``h``); ``step>1`` uses ``f"{step}{freq}"``.
    """
    import pandas as pd

    names = list(channels if channels is not None else currencies or ())
    if not names:
        raise ValueError("channels or currencies must be provided")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 3:
        if array.shape[0] != 1:
            raise ValueError("to_chronos_frame expects a single multivariate series")
        array = array[0]
    if array.ndim != 2:
        raise ValueError(
            "values must have shape (time, channels) or (1, time, channels)"
        )
    if len(names) != array.shape[1]:
        raise ValueError("channel names length must match channel count")
    positive_int("step", step)
    # Native Chronos grids: daily, hourly, or minute (Intel Lab, etc.).
    if freq in {"D"}:
        unit = "D"
    elif freq in {"h", "H"}:
        unit = "h"
    elif freq in {"min", "T", "1min"}:
        unit = "min"
    elif isinstance(freq, str) and freq.endswith("min") and freq[:-3].isdigit():
        # e.g. "5min" — bake bin size into the pandas offset when step==1.
        if step != 1:
            raise ValueError("step must be 1 when freq is already multi-minute")
        unit = freq
    else:
        raise ValueError("freq must be 'D', 'h', 'min', or like '5min'")
    if unit in {"D", "h", "min"}:
        offset = unit if step == 1 else f"{step}{unit}"
    else:
        offset = unit
    timestamps = pd.date_range(
        start=pd.Timestamp(start),
        periods=array.shape[0],
        freq=offset,
    )
    frame = pd.DataFrame({"item_id": item_id, "timestamp": timestamps})
    for name, column in zip(names, array.T, strict=True):
        frame[name] = column
    return frame


def quantile_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Pinball loss averaged over all elements."""
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    error = y_true - y_pred
    return float(np.maximum(quantile * error, (quantile - 1.0) * error).mean())


def weighted_quantile_loss(
    y_true: np.ndarray,
    quantile_forecasts: dict[float, np.ndarray],
) -> float:
    """Mean pinball loss across the supplied quantile forecasts."""
    if not quantile_forecasts:
        raise ValueError("quantile_forecasts must be non-empty")
    return float(
        np.mean(
            [
                quantile_loss(y_true, forecast, quantile)
                for quantile, forecast in quantile_forecasts.items()
            ]
        )
    )


def point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """MAE / RMSE / sMAPE for matched forecast arrays.

    Optional ``mask`` (True = score) selects entries; useful when only some
    horizon cells were naturally observed.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if mask is None:
        absolute = np.abs(y_true - y_pred)
        denom = np.abs(y_true) + np.abs(y_pred)
        smape = np.where(denom > 0, 2.0 * absolute / denom, 0.0)
        return {
            "mae": float(absolute.mean()),
            "rmse": float(np.sqrt(np.mean(np.square(y_true - y_pred)))),
            "smape": float(smape.mean()),
        }
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != y_true.shape:
        raise ValueError("mask must match y_true shape")
    if not mask.any():
        raise ValueError("mask must select at least one entry")
    truth = y_true[mask]
    pred = y_pred[mask]
    absolute = np.abs(truth - pred)
    denom = np.abs(truth) + np.abs(pred)
    smape = np.where(denom > 0, 2.0 * absolute / denom, 0.0)
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(np.square(truth - pred)))),
        "smape": float(smape.mean()),
    }


def seasonal_scale(history: np.ndarray, *, season: int) -> float:
    """Mean abs seasonal difference used as MASE/SQL denominator."""
    history = np.asarray(history, dtype=np.float64)
    if history.ndim == 3:
        history = history[0]
    if history.ndim != 2:
        raise ValueError("history must be (time, channels) or (1, time, channels)")
    positive_int("season", season)
    if history.shape[0] <= season:
        raise ValueError("history must be longer than season")
    scale = np.mean(np.abs(history[season:] - history[:-season]))
    return float(scale if scale > 1e-8 else 1.0)


def seasonal_naive_forecast(
    history: np.ndarray, *, horizon: int, season: int
) -> np.ndarray:
    """Seasonal-naive point forecast shaped ``(horizon, channels)``."""
    history = np.asarray(history, dtype=np.float64)
    if history.ndim == 3:
        history = history[0]
    if history.ndim != 2:
        raise ValueError("history must be (time, channels) or (1, time, channels)")
    positive_int("horizon", horizon)
    positive_int("season", season)
    if history.shape[0] < season:
        raise ValueError("history must contain at least one full season")
    last_season = history[-season:]
    return last_season[np.arange(horizon) % season]


def mase(y_true: np.ndarray, y_pred: np.ndarray, *, scale: float) -> float:
    """Mean absolute scaled error with a precomputed seasonal scale."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def scaled_quantile_loss(
    y_true: np.ndarray,
    quantile_forecasts: dict[float, np.ndarray],
    *,
    scale: float,
) -> float:
    """Pinball loss averaged over quantiles, scaled like MASE (SQL-style)."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    return weighted_quantile_loss(y_true, quantile_forecasts) / scale


def forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    scale: float,
    quantile_forecasts: dict[float, np.ndarray] | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Point metrics plus MASE; add WQL/SQL when quantile forecasts are given.

    Optional ``mask`` (True = score) restricts point metrics and MASE to
    observed horizon entries (natural-missing evaluation).
    """
    scores = {
        **point_metrics(y_true, y_pred, mask=mask),
        "mase": (
            mase(y_true[mask], y_pred[mask], scale=scale)
            if mask is not None
            else mase(y_true, y_pred, scale=scale)
        ),
    }
    if quantile_forecasts is not None:
        if mask is None:
            scores["wql"] = weighted_quantile_loss(y_true, quantile_forecasts)
            scores["sql"] = scaled_quantile_loss(
                y_true, quantile_forecasts, scale=scale
            )
        else:
            q_masked = {q: pred[mask] for q, pred in quantile_forecasts.items()}
            truth = y_true[mask]
            scores["wql"] = weighted_quantile_loss(truth, q_masked)
            scores["sql"] = scaled_quantile_loss(truth, q_masked, scale=scale)
    return scores


def extract_quantile_matrix(
    pred_df,
    *,
    currencies: Sequence[str],
    quantile_levels: Sequence[float],
    prediction_length: int,
) -> dict[float, np.ndarray]:
    """Reshape Chronos ``predict_df`` output to ``{q: (horizon, channels)}``."""
    ordered = pred_df.sort_values("timestamp")
    if len(ordered) % prediction_length != 0:
        # Multivariate predict_df returns one row per timestamp with all targets,
        # or stacked target rows; handle both.
        pass
    if "target_name" not in ordered.columns:
        raise KeyError(
            "Chronos predict_df output must include target_name "
            "(multivariate long format)"
        )
    matrices: dict[float, np.ndarray] = {}
    for quantile in quantile_levels:
        # Chronos-2 writes quantile columns as str(level), e.g. "0.1".
        column = str(quantile)
        if column not in ordered.columns and quantile == 0.5:
            column = "predictions"
        if column not in ordered.columns:
            raise KeyError(f"missing quantile column {column!r} in Chronos output")
        pieces = []
        for name in currencies:
            part = ordered.loc[ordered["target_name"] == name, column].to_numpy(
                dtype=np.float64
            )
            if len(part) != prediction_length:
                raise ValueError(
                    f"expected {prediction_length} forecasts for {name}, "
                    f"got {len(part)}"
                )
            pieces.append(part)
        matrices[float(quantile)] = np.stack(pieces, axis=1)
    return matrices
