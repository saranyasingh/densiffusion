"""Load a data set file, scale it, and fill gaps with straight lines.

A data set is an ``.npz`` written by one of ``scripts/prepare_*.py``:
``values`` shaped ``(series, time, channels)``, ``times``, a JSON ``config``,
and optionally ``observed`` (the cells that hold a reading) and ``eval_mask``
(the cells a benchmark scores).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from divide_and_impute.contracts import Array, validate_array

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
