"""Chronos forecast probe for the bandit ``forecast_loss`` reward.

A frozen forecaster (Chronos-2; zero-shot unless the final evaluation is
fine-tuned, see ``--probe-finetune``)
forecasts held-out validation origins from two contexts:

* **sparse** — observed values with ``NaN`` at the base-missing cells; and
* **imputed** — the same context with those cells filled by the CSDI model as it
  currently stands.

``chronos_sparse_mae`` scores the sparse context once (constant baseline) and
``chronos_probe_mae`` re-scores the imputed context at every reward step. The
gap is how much the extra imputed information improves the forecasts. No SSL
mask is ever applied: holes are exactly the base-missing cells.

The probe steers training, so it only ever grades forecasts on future hours
that were **recorded** (``observed``). Hidden future values (known only
because the data set was sparsified artificially) are never used; they belong
to the final test alone.

The forecaster is injected (``ChronosProbe.forecaster``) so this module has no
Chronos dependency; the runner script supplies the real pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from torch import nn

from densiffusion.contracts import validate_array
from densiffusion.pipeline import impute
from densiffusion.samplers import DDPMSampler
from densiffusion.training import TrainingConfig

# (context values (context, channels), possibly NaN; origin) -> (horizon, channels)
type PointForecaster = Callable[[np.ndarray, int], np.ndarray]


@dataclass(frozen=True)
class ChronosProbe:
    """Fixed validation origins scored with a frozen point forecaster.

    ``values`` / ``observed`` are ``(1, T, C)``; ``observed`` False marks base
    holes, whose ``values`` are never read. Origin ``o`` uses context
    ``[o - context, o)`` and is scored against the recorded cells of
    ``values[0, o : o + horizon]`` on ``channels``; an origin with no recorded
    future cell on those channels is skipped. ``window`` is the CSDI
    imputation window used to tile the context, and the imputed context is the
    median of ``n_draws`` draws made from the context alone. ``grid`` is the
    training window stride: when set, windows start at absolute multiples of
    it, as in training (see ``grid_window_starts``).
    """

    values: np.ndarray
    observed: np.ndarray
    origins: tuple[int, ...]
    channels: tuple[int, ...]
    context: int
    horizon: int
    window: int
    forecaster: PointForecaster
    n_draws: int = 1
    grid: int | None = None

    def __post_init__(self) -> None:
        if self.n_draws < 1:
            raise ValueError("n_draws must be positive")
        if self.grid is not None and self.grid < 1:
            raise ValueError("grid must be positive")
        values = validate_array(self.values, (1, None, None))
        observed = np.asarray(self.observed, dtype=bool)
        if observed.shape != values.shape:
            raise ValueError("observed must match values shape")
        if not self.origins:
            raise ValueError("origins must be nonempty")
        if not self.channels:
            raise ValueError("channels must be nonempty")
        if self.context < 1 or self.horizon < 1 or self.window < 1:
            raise ValueError("context, horizon, and window must be positive")
        if self.window > self.context:
            raise ValueError("window must not exceed context")
        length, n_channels = values.shape[1], values.shape[2]
        for origin in self.origins:
            start, stop = int(origin) - self.context, int(origin) + self.horizon
            if start < 0 or stop > length:
                raise ValueError(
                    f"origin {origin} needs [{start}, {stop}) in [0, {length})"
                )
        if any(not 0 <= int(c) < n_channels for c in self.channels):
            raise ValueError("channels out of range")


def _context(probe: ChronosProbe, origin: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense context slice and its hidden (base-missing) mask, both ``(ctx, C)``."""
    start = int(origin) - probe.context
    segment = probe.values[0, start : int(origin)]
    hidden = ~np.asarray(probe.observed, dtype=bool)[0, start : int(origin)]
    return segment, hidden


def _future_recorded(probe: ChronosProbe, origin: int) -> np.ndarray:
    """``(horizon, len(channels))`` mask of the future cells that were recorded."""
    channels = np.asarray(probe.channels, dtype=np.int64)
    future = slice(int(origin), int(origin) + probe.horizon)
    return np.asarray(probe.observed, dtype=bool)[0, future][:, channels]


def _scoreable(probe: ChronosProbe, origin: int, hidden: np.ndarray) -> bool:
    """Context has something recorded and the future has a recorded cell."""
    return not bool(hidden.all()) and bool(_future_recorded(probe, origin).any())


def _score(probe: ChronosProbe, origin: int, context_values: np.ndarray) -> float:
    """MAE on the recorded future cells of the probe channels only."""
    prediction = np.asarray(probe.forecaster(context_values, int(origin)), dtype=float)
    channels = np.asarray(probe.channels, dtype=np.int64)
    n_channels = probe.values.shape[2]
    if prediction.shape != (probe.horizon, n_channels):
        raise ValueError(
            f"forecaster must return {(probe.horizon, n_channels)}, "
            f"got {prediction.shape}"
        )
    truth = probe.values[0, int(origin) : int(origin) + probe.horizon]
    error = np.abs(prediction[:, channels] - truth[:, channels])
    return float(error[_future_recorded(probe, origin)].mean())


def _mean_finite(errors: list[float]) -> float:
    errors = [e for e in errors if np.isfinite(e)]
    if not errors:
        raise RuntimeError("chronos probe produced no finite scores")
    return float(np.mean(errors))


def chronos_sparse_mae(probe: ChronosProbe) -> float:
    """MAE forecasting from the sparse context (``NaN`` holes); a constant baseline."""
    errors = []
    for origin in probe.origins:
        segment, hidden = _context(probe, origin)
        if not _scoreable(probe, origin, hidden):
            continue
        errors.append(_score(probe, origin, np.where(hidden, np.nan, segment)))
    return _mean_finite(errors)


def window_owners(length: int, window: int) -> tuple[list[int], np.ndarray]:
    """Window starts tiling ``[0, length)`` and each hour's owning window.

    Starts step by ``window`` plus a tail window ending at ``length``. An hour is
    owned by the covering window whose centre is nearest (ties go to the earlier
    window), so overlapping windows are never averaged.
    """
    if not 1 <= window <= length:
        raise ValueError("window must be in [1, length]")
    starts = list(range(0, length - window + 1, window))
    if starts[-1] + window < length:
        starts.append(length - window)
    owner = nearest_covering_window(length, window, starts, np.ones(len(starts), bool))
    return starts, owner


def grid_window_starts(offset: int, length: int, window: int, grid: int) -> list[int]:
    """Starts of the grid windows that overlap ``[offset, offset + length)``.

    Grid windows start at absolute multiples of ``grid`` (the training window
    stride), so every hour sits at the same position in its window, mod
    ``grid``, as it would in a training window. CSDI learns the time of day
    from that position, so windows off this grid get the clock wrong.

    Starts are returned relative to ``offset``; the first may be negative and
    the last window may run past ``length`` (those parts lie outside).
    """
    if length < 1 or window < 1 or grid < 1:
        raise ValueError("length, window and grid must be positive")
    first = ((int(offset) - window) // grid + 1) * grid
    return [start - int(offset) for start in range(first, int(offset) + length, grid)]


def nearest_covering_window(
    length: int, window: int, starts: list[int], usable: np.ndarray
) -> np.ndarray:
    """Per hour, the usable covering window with the nearest centre (-1 if none)."""
    hours = np.arange(length, dtype=np.float64)[:, None] + 0.5
    lo = np.asarray(starts, dtype=np.float64)[None, :]
    covers = (hours >= lo) & (hours < lo + window) & usable[None, :]
    distance = np.where(covers, np.abs(hours - (lo + window / 2)), np.inf)
    owner = np.argmin(distance, axis=1)
    owner[~covers.any(axis=1)] = -1
    return owner


def context_linear_fill(segment: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Straight lines between the recorded hours of one context, nothing else.

    Hidden hours before the first or after the last recording hold that
    recording flat, so the fill never uses a value from outside the context
    (in particular, never one from the forecast horizon). A channel with no
    recording in the context is filled with 0 (the training mean when
    normalized).
    """
    segment = np.asarray(segment, dtype=np.float64)
    hidden = np.asarray(hidden, dtype=bool)
    if hidden.shape != segment.shape or segment.ndim != 2:
        raise ValueError("segment and hidden must both be (length, channels)")
    filled = segment.copy()
    times = np.arange(len(segment), dtype=np.float64)
    for channel in range(segment.shape[1]):
        holes = hidden[:, channel]
        if not holes.any():
            continue
        known = ~holes
        filled[holes, channel] = (
            np.interp(times[holes], times[known], segment[known, channel])
            if known.any()
            else 0.0
        )
    return filled


def fill_context_draws(
    sampler,
    segment: np.ndarray,
    hidden: np.ndarray,
    *,
    window: int,
    n_samples: int,
    seed: int = 0,
    offset: int = 0,
    grid: int | None = None,
) -> np.ndarray:
    """``(n_samples, length, channels)`` CSDI draws for one context, no look-ahead.

    Only ``segment`` (the context itself) is shown to the imputer, with hidden
    cells zeroed. With ``grid`` set, the windows are the training-grid windows
    that overlap the context (``grid_window_starts``; ``offset`` is the
    context's absolute start), and their hours outside the context, before it
    or at and after the origin, are blank and hidden. Without ``grid`` the
    context is tiled with ``window_owners`` windows starting at its first hour.
    Windows with no hidden context cell or nothing recorded, or that end up
    owning no hidden hour, are not imputed.
    Each hidden cell takes its draws from the imputed covering window with the
    nearest centre (draws are never averaged across windows, which would
    shrink their spread). Cells no imputed window covers get
    ``context_linear_fill``. Recorded cells are copied through unchanged.
    """
    segment = np.asarray(segment, dtype=np.float64)
    hidden = np.asarray(hidden, dtype=bool)
    if hidden.shape != segment.shape or segment.ndim != 2:
        raise ValueError("segment and hidden must both be (length, channels)")
    length = segment.shape[0]
    if grid is None:
        starts, _ = window_owners(length, window)
    else:
        starts = grid_window_starts(int(offset), length, window, int(grid))
    # A frame wide enough for every window; the context sits at ``shift``.
    shift = -min(0, starts[0])
    frame_length = max(length, starts[-1] + window) + shift
    frame_values = np.zeros((frame_length, segment.shape[1]))
    frame_hidden = np.ones((frame_length, segment.shape[1]), dtype=bool)
    frame_values[shift : shift + length] = np.where(hidden, 0.0, segment)
    frame_hidden[shift : shift + length] = hidden
    in_context = np.zeros(frame_length, dtype=bool)
    in_context[shift : shift + length] = True
    starts = [start + shift for start in starts]
    # Impute a window only if it has context holes and something to condition on.
    context_holes = frame_hidden & in_context[:, None]
    usable = np.array(
        [
            bool(context_holes[s : s + window].any())
            and not bool(frame_hidden[s : s + window].all())
            for s in starts
        ]
    )
    result = np.repeat(np.where(hidden, 0.0, segment)[None], n_samples, axis=0)
    owner = nearest_covering_window(frame_length, window, starts, usable)[
        shift : shift + length
    ]
    # Only windows that own a hidden hour need CSDI draws.
    owns_hole = np.zeros(len(starts), dtype=bool)
    owns_hole[owner[(owner >= 0) & hidden.any(axis=1)]] = True
    chosen = [index for index, ok in enumerate(usable & owns_hole) if ok]
    if chosen:
        draws = impute(
            np.stack([frame_values[starts[i] : starts[i] + window] for i in chosen]),
            sampler,
            factor=1,
            mask=np.stack(
                [frame_hidden[starts[i] : starts[i] + window] for i in chosen]
            ),
            n_samples=n_samples,
            seed=int(seed),
        )
        for row, index in enumerate(chosen):
            hours = np.flatnonzero(owner == index)
            local = draws[row][:, hours + shift - starts[index]]
            result[:, hours] = np.where(hidden[hours][None], local, result[:, hours])
    uncovered = hidden & (owner < 0)[:, None]
    if uncovered.any():
        result[:, uncovered] = context_linear_fill(segment, hidden)[uncovered]
    return result


def context_fill(
    sampler,
    segment: np.ndarray,
    hidden: np.ndarray,
    *,
    window: int,
    n_samples: int,
    seed: int = 0,
    offset: int = 0,
    grid: int | None = None,
) -> np.ndarray:
    """Median over ``fill_context_draws``: one filled context, no look-ahead."""
    draws = fill_context_draws(
        sampler,
        segment,
        hidden,
        window=window,
        n_samples=n_samples,
        seed=seed,
        offset=offset,
        grid=grid,
    )
    return np.median(draws, axis=0)


def impute_context(
    model: nn.Module,
    config: TrainingConfig,
    probe: ChronosProbe,
    origin: int,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Context of ``origin`` with base holes filled from that context alone.

    The median of ``probe.n_draws`` CSDI draws (see ``fill_context_draws``),
    in windows on the training grid when ``probe.grid`` is set; nothing at or
    after ``origin`` is used.
    """
    segment, hidden = _context(probe, origin)
    sampler = DDPMSampler(model, replace(config, batch_size=max(1, config.batch_size)))
    return context_fill(
        sampler,
        segment,
        hidden,
        window=probe.window,
        n_samples=probe.n_draws,
        seed=int(seed),
        offset=int(origin) - probe.context,
        grid=probe.grid,
    )


def chronos_probe_mae(
    model: nn.Module,
    config: TrainingConfig,
    probe: ChronosProbe,
    *,
    seed: int = 0,
) -> float:
    """MAE forecasting from the sparse context plus current CSDI imputations."""
    errors = []
    for index, origin in enumerate(probe.origins):
        _, hidden = _context(probe, origin)
        if not _scoreable(probe, origin, hidden):
            continue
        filled = impute_context(model, config, probe, origin, seed=seed + 100 * index)
        errors.append(_score(probe, origin, filled))
    return _mean_finite(errors)
