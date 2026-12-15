"""Observation masks: which cells of a series the model may see.

``artificial_observation_mask`` hides cells of a dense series to make a test
(the gap mask of the grouped-sampling suite is its ``mixed`` mode). The
functions at the end describe a mask: ``task_codes`` gives every cell the
shape of the gap around it, and ``positivity_audit`` reports the hidden cells
no training mask could ever teach.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from divide_and_impute.contracts import positive_int
from divide_and_impute.datasets import (  # noqa: F401
    ELECTRICITY_N_CLIENTS,
    ELECTRICITY_START,
    ELECTRICITY_URL,
    FX_START,
    ChannelNormalizer,
    fit_normalizer,
    linear_fill,
    load_multivariate_dataset,
)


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


# Atomic synthetic patterns (dense GT densify + pattern-style SSL).
_ATOMIC_PATTERN_MODES = frozenset({"mixed", "channel", "longgap", "seasonal", "burst"})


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


def combine_observation_masks(*observed: np.ndarray, name: str = "combo") -> np.ndarray:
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
        masks[0] if len(masks) == 1 else combine_observation_masks(*masks, name=mode)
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


# Distance buckets: 1, 2, 3-4, 5-8, 9-16, 17-32, 33+ (also "no anchor in window").
DISTANCE_EDGES = (2, 3, 5, 9, 17, 33)


N_DISTANCE = len(DISTANCE_EDGES) + 1


N_CROSS = 3


# Share of same-channel cells within DENSITY_RADIUS steps that are conditioning.
DENSITY_RADIUS = 12


DENSITY_EDGES = (0.3, 0.6)


N_DENSITY = len(DENSITY_EDGES) + 1


def anchor_distances(conditioning: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Steps to the nearest conditioning cell on each side, same channel.

    ``conditioning`` is ``(windows, time, channels)``, True where the model is
    given a value. A side with no conditioning cell in the window gets ``time``.
    Conditioning cells get zero on both sides.
    """
    conditioning = np.asarray(conditioning, dtype=bool)
    if conditioning.ndim != 3:
        raise ValueError("conditioning must be (windows, time, channels)")
    length = conditioning.shape[1]
    time = np.arange(length)[None, :, None]
    last = np.maximum.accumulate(np.where(conditioning, time, -1), axis=1)
    left = np.where(last >= 0, time - last, length)
    nxt = np.where(conditioning, time, 2 * length)
    nxt = np.minimum.accumulate(nxt[:, ::-1], axis=1)[:, ::-1]
    right = np.where(nxt < 2 * length, nxt - time, length)
    return left, right


def task_codes(conditioning: np.ndarray) -> np.ndarray:
    """Integer geometry code of every cell seen as an imputation target.

    The code combines the distance to the nearer anchor, the distance to the
    farther anchor (same channel, bucketed by ``DISTANCE_EDGES``), how many
    other channels are conditioning at the same time step (none, at most half,
    more than half), and the share of same-channel cells within
    ``DENSITY_RADIUS`` steps that are conditioning (bucketed by
    ``DENSITY_EDGES``). Codes of conditioning cells are meaningless.
    """
    conditioning = np.asarray(conditioning, dtype=bool)
    left, right = anchor_distances(conditioning)
    near = np.digitize(np.minimum(left, right), DISTANCE_EDGES)
    far = np.digitize(np.maximum(left, right), DISTANCE_EDGES)
    channels = conditioning.shape[2]
    if channels == 1:
        cross = np.zeros(conditioning.shape, dtype=np.int64)
    else:
        others = conditioning.sum(axis=2, keepdims=True) - conditioning
        share = others / (channels - 1)
        cross = (share > 0).astype(np.int64) + (share > 0.5)
    density = np.digitize(local_density(conditioning), DENSITY_EDGES)
    return ((near * N_DISTANCE + far) * N_CROSS + cross) * N_DENSITY + density


def local_density(conditioning: np.ndarray, radius: int = DENSITY_RADIUS) -> np.ndarray:
    """Share of same-channel cells within ``radius`` steps that are conditioning."""
    conditioning = np.asarray(conditioning, dtype=bool)
    length = conditioning.shape[1]
    total = np.concatenate(
        (
            np.zeros_like(conditioning[:, :1], dtype=np.int64),
            conditioning.cumsum(axis=1),
        ),
        axis=1,
    )
    low = np.maximum(np.arange(length) - radius, 0)
    high = np.minimum(np.arange(length) + radius + 1, length)
    inside = total[:, high] - total[:, low] - conditioning
    return inside / np.maximum(high - low - 1, 1)[None, :, None]


def slot_coverage(observed: np.ndarray, period: int) -> np.ndarray:
    """Observed fraction of each (phase, channel) slot of a (time, channels) mask."""
    observed = np.asarray(observed, dtype=bool)
    if observed.ndim != 2:
        raise ValueError("observed must be (time, channels)")
    if type(period) is not int or period < 1:
        raise ValueError("period must be a positive integer")
    phase = np.arange(len(observed)) % period
    return np.stack([observed[phase == p].mean(axis=0) for p in range(period)])


def positivity_audit(
    observed: np.ndarray,
    *,
    period: int,
    min_fraction: float = 0.01,
) -> dict:
    """Split the missing cells into learnable ones and ones no SSL mask can reach.

    A slot is one phase of ``period`` in one channel (for hourly data and
    ``period=24``: one hour of the day for one client). If a slot is observed
    less than ``min_fraction`` of the time, no self-supervised target ever
    falls in it, so nothing in the sparse data says what the series does there.
    Returns the unlearnable slots, their share of all missing cells, and a
    boolean array marking the missing cells that are learnable.

    Use the period at which windows repeat in the series (a model with a
    position embedding and a window stride of 48 hours sees hour-of-day as a
    fixed position) and any known seasonality.
    """
    observed = np.asarray(observed, dtype=bool)
    coverage = slot_coverage(observed, period)
    dead = coverage < min_fraction
    phase = np.arange(len(observed)) % period
    missing = ~observed
    unlearnable = missing & dead[phase]
    n_missing = int(missing.sum())
    return {
        "period": period,
        "min_fraction": min_fraction,
        "observed_fraction": float(observed.mean()),
        "dead_slots": int(dead.sum()),
        "total_slots": int(dead.size),
        "dead_phases_all_channels": np.flatnonzero(dead.all(axis=1)).tolist(),
        "missing_cells": n_missing,
        "unlearnable_missing_cells": int(unlearnable.sum()),
        "unlearnable_share_of_missing": (
            float(unlearnable.sum() / n_missing) if n_missing else 0.0
        ),
        "coverage_by_phase": coverage.mean(axis=1).tolist(),
        "learnable": missing & ~dead[phase],
    }
