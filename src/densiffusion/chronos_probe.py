"""Chronos forecast probe for the bandit ``forecast_loss`` reward.

A frozen forecaster (Chronos-2, fine-tuned once on the sparse training split)
forecasts held-out validation origins from two contexts:

* **sparse** — observed values with ``NaN`` at the base-missing cells; and
* **imputed** — the same context with those cells filled by the CSDI model as it
  currently stands.

``chronos_sparse_mae`` scores the sparse context once (constant baseline) and
``chronos_probe_mae`` re-scores the imputed context at every reward step. The
gap is how much the extra imputed information improves the forecasts. No SSL
mask is ever applied: holes are exactly the base-missing cells, and the scored
future is real dense data the forecaster never trained on.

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
    holes. Origin ``o`` uses context ``[o - context, o)`` and is scored against
    dense ``values[0, o : o + horizon]`` on ``channels``. ``window`` is the CSDI
    imputation window used to tile the context.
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

    def __post_init__(self) -> None:
        if self.n_draws < 1:
            raise ValueError("n_draws must be positive")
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


def _score(probe: ChronosProbe, origin: int, context_values: np.ndarray) -> float:
    prediction = np.asarray(probe.forecaster(context_values, int(origin)), dtype=float)
    channels = np.asarray(probe.channels, dtype=np.int64)
    n_channels = probe.values.shape[2]
    if prediction.shape != (probe.horizon, n_channels):
        raise ValueError(
            f"forecaster must return {(probe.horizon, n_channels)}, "
            f"got {prediction.shape}"
        )
    truth = probe.values[0, int(origin) : int(origin) + probe.horizon]
    return float(np.abs(prediction[:, channels] - truth[:, channels]).mean())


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
        if bool(hidden.all()):
            continue
        errors.append(_score(probe, origin, np.where(hidden, np.nan, segment)))
    return _mean_finite(errors)


def impute_context(
    model: nn.Module,
    config: TrainingConfig,
    probe: ChronosProbe,
    origin: int,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Sparse context with base holes filled by the mean of ``n_draws`` CSDI draws.

    The context is tiled with length-``window`` windows (plus a tail window).
    Windows with no observed cell are skipped; cells no window covered fall back
    to channel-wise linear interpolation (0 if a channel has no observation).
    Observed values are copied through unchanged.
    """
    segment, hidden = _context(probe, origin)
    length, n_channels = segment.shape
    window = probe.window
    starts = list(range(0, length - window + 1, window))
    if starts[-1] + window < length:
        starts.append(length - window)
    sampler = DDPMSampler(model, replace(config, batch_size=1))
    masked = np.where(hidden, 0.0, segment)
    total = np.zeros((length, n_channels))
    weight = np.zeros((length, n_channels))
    for index, start in enumerate(starts):
        local_hidden = hidden[start : start + window]
        if bool(local_hidden.all()) or not bool(local_hidden.any()):
            continue
        draws = impute(
            masked[None, start : start + window],
            sampler,
            factor=1,
            mask=local_hidden[None],
            n_samples=probe.n_draws,
            seed=int(seed + index),
        )
        local = local_hidden.astype(np.float64)
        total[start : start + window] += draws[0].mean(axis=0) * local
        weight[start : start + window] += local
    filled = segment.copy()
    covered = hidden & (weight > 0)
    filled[covered] = total[covered] / weight[covered]
    times = np.arange(length, dtype=np.float64)
    for channel in range(n_channels):
        uncovered = hidden[:, channel] & (weight[:, channel] == 0)
        if not uncovered.any():
            continue
        known = ~hidden[:, channel]
        filled[uncovered, channel] = (
            np.interp(times[uncovered], times[known], segment[known, channel])
            if known.any()
            else 0.0
        )
    return filled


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
        if bool(hidden.all()):
            continue
        filled = impute_context(model, config, probe, origin, seed=seed + 100 * index)
        errors.append(_score(probe, origin, filled))
    return _mean_finite(errors)
