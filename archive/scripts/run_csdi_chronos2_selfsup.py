"""Self-supervised CSDI on sparse electricity, then Chronos-2 forecast.

Simulates a sparse observation set, further-masks a fraction of those
observations as SSL targets (never using naturally missing values as
training targets), densifies the base-missing times, and zero-shot
Chronos-2 on sparse / CSDI / linear / dense-oracle contexts.

    uv run --extra research --extra chronos python \
        scripts/run_csdi_chronos2_selfsup.py \
        --data data/electricity.npz \
        --output outputs/elec_selfsup_block \
        --missing-mode block --ssl-mask-rate 0.25 --device cuda

Pass ``--supervised-baseline`` to also train the supervised densifier under
the same base mask into ``output/supervised/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from densiffusion.architectures.csdi import CSDIDenoiser
from densiffusion.architectures.pristi import PriSTIDenoiser, PriSTIEncoder
from densiffusion.chronos_probe import context_fill, context_linear_fill
from densiffusion.data import make_windows, split_data
from densiffusion.fx import (
    ARTIFICIAL_PATTERN_MODES,
    artificial_observation_mask,
    build_observation_mask,
    expand_mask,
    fit_normalizer,
    linear_fill,
    load_multivariate_dataset,
    sample_ssl_target_mask,
    seasonal_naive_forecast,
    seasonal_scale,
    to_chronos_frame,
)
from densiffusion.metrics import crps
from densiffusion.models import ImputationModel
from densiffusion.samplers import DDPMSampler
from densiffusion.ssl_masks import STRATEGIES, SSLMaskSampler, gap_lengths
from densiffusion.training import TrainingConfig, train_densifier

# Reuse Chronos / impute helpers from the supervised runner.
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
from run_csdi_chronos2 import (  # noqa: E402
    ENABLE_CHRONOS_FINETUNE,
    SPLITS,
    aggregate_imputations,
    chronos_forecast,
    finetune_chronos,
    imputation_skip_summary,
    impute_series,
    load_chronos,
    score_forecast,
    step_delta,
    windowed_masks,
    write_json,
)

LOGGER = logging.getLogger("csdi_chronos2_selfsup")

_ELECTRICITY_COMMON = dict(
    sparse_step=4,
    block_length=12,
    observe_length=12,
    keep_probability=0.5,
    window_length=97,
    stride=48,
    impute_stride=48,
    context=168,
    horizon=24,
    forecast_stride=24,
    season=24,
    ssl_mask_rate=0.25,
    natural_missing=False,
)
# Soften composites: restore some structured holes, sprinkle MCAR, occasionally
# drop one pattern part.
_COMBO_JITTER = dict(
    combo_drop_rate=0.15,
    combo_noise_rate=0.05,
    combo_part_prob=0.9,
)

PRESETS = {
    "electricity": {
        **_ELECTRICITY_COMMON,
        "missing_mode": "block",
    },
    "electricity_random": {
        **_ELECTRICITY_COMMON,
        "missing_mode": "random",
    },
    # Dense electricity + artificial mix of shared blocks and irregular /
    # channel-specific gaps (bandit family probe / densify GT experiment).
    "electricity_mixed": {
        **_ELECTRICITY_COMMON,
        "missing_mode": "mixed",
        "mixed_gap_rate": 0.1,
        "mixed_channel_specific": 0.35,
        "target_observed_fraction": 0.43633477798053527,
    },
    "electricity_channel": {
        **_ELECTRICITY_COMMON,
        "missing_mode": "channel",
        "mixed_gap_rate": 0.25,
    },
    "electricity_longgap": {
        **_ELECTRICITY_COMMON,
        "missing_mode": "longgap",
        "longgap_n_gaps": 8,
        "longgap_min": 48,
        "longgap_max": 168,
    },
    "electricity_seasonal": {
        **_ELECTRICITY_COMMON,
        "missing_mode": "seasonal",
        "mask_period": 24,
        "seasonal_hide_weekends": True,
    },
    "electricity_burst": {
        **_ELECTRICITY_COMMON,
        "missing_mode": "burst",
        "burst_rate": 0.15,
        "mixed_channel_specific": 0.7,
    },
    # OR-composites of atomic patterns + light MCAR jitter / random part keep.
    "electricity_seasonal_burst": {
        **_ELECTRICITY_COMMON,
        **_COMBO_JITTER,
        "missing_mode": "seasonal_burst",
        "mask_period": 24,
        "seasonal_hide_weekends": True,
        "burst_rate": 0.1,
        "mixed_channel_specific": 0.5,
    },
    "electricity_seasonal_channel": {
        **_ELECTRICITY_COMMON,
        **_COMBO_JITTER,
        "missing_mode": "seasonal_channel",
        "mask_period": 24,
        "seasonal_hide_weekends": True,
        "mixed_gap_rate": 0.2,
    },
    "electricity_seasonal_longgap": {
        **_ELECTRICITY_COMMON,
        **_COMBO_JITTER,
        "missing_mode": "seasonal_longgap",
        "mask_period": 24,
        "seasonal_hide_weekends": True,
        "longgap_n_gaps": 6,
        "longgap_min": 48,
        "longgap_max": 120,
    },
    "electricity_longgap_burst": {
        **_ELECTRICITY_COMMON,
        **_COMBO_JITTER,
        "missing_mode": "longgap_burst",
        "longgap_n_gaps": 6,
        "longgap_min": 48,
        "longgap_max": 120,
        "burst_rate": 0.1,
        "mixed_channel_specific": 0.5,
    },
    "electricity_channel_burst": {
        **_ELECTRICITY_COMMON,
        **_COMBO_JITTER,
        "missing_mode": "channel_burst",
        "mixed_gap_rate": 0.2,
        "burst_rate": 0.1,
        "mixed_channel_specific": 0.7,
    },
    "electricity_mixed_seasonal": {
        **_ELECTRICITY_COMMON,
        **_COMBO_JITTER,
        "missing_mode": "mixed_seasonal",
        "mixed_gap_rate": 0.1,
        "mixed_channel_specific": 0.35,
        "target_observed_fraction": 0.43633477798053527,
        "mask_period": 24,
        "seasonal_hide_weekends": True,
    },
    "electricity_mixed_burst": {
        **_ELECTRICITY_COMMON,
        **_COMBO_JITTER,
        "missing_mode": "mixed_burst",
        "mixed_gap_rate": 0.1,
        "mixed_channel_specific": 0.35,
        "target_observed_fraction": 0.43633477798053527,
        "burst_rate": 0.1,
    },
    # Intel Lab temps @ 1 min: natural ~50% missing, SSL rate from random Sweep B.
    "intel_lab": dict(
        missing_mode="random",  # unused when natural_missing=True
        sparse_step=2,
        block_length=12,
        observe_length=12,
        keep_probability=0.5,
        window_length=97,
        stride=48,
        impute_stride=48,
        context=180,  # 3h
        horizon=60,  # 1h
        forecast_stride=60,
        season=1440,  # 1 day of minutes
        ssl_mask_rate=0.25,
        natural_missing=True,
    ),
    # Beijing multi-site PM2.5 @ 1h: natural NA gaps, diurnal structure.
    "beijing_air": dict(
        missing_mode="random",  # unused when natural_missing=True
        sparse_step=2,
        block_length=12,
        observe_length=12,
        keep_probability=0.5,
        window_length=97,
        stride=48,
        impute_stride=48,
        context=168,  # 1 week
        horizon=24,
        forecast_stride=24,
        season=24,
        ssl_mask_rate=0.25,
        natural_missing=True,
    ),
    # BDG2 cleaned electricity @ 1h: natural NaNs, building-load diurnal structure.
    "bdg2": dict(
        missing_mode="random",  # unused when natural_missing=True
        sparse_step=2,
        block_length=12,
        observe_length=12,
        keep_probability=0.5,
        window_length=97,
        stride=48,
        impute_stride=48,
        context=168,
        horizon=24,
        forecast_stride=24,
        season=24,
        ssl_mask_rate=0.25,
        natural_missing=True,
    ),
    # AQI-36 (36 Beijing PM2.5 stations @ 1h): CSDI's benchmark; natural gaps
    # plus held-out eval cells scored against ground truth.
    "aqi36": dict(
        missing_mode="random",  # unused when natural_missing=True
        sparse_step=2,
        block_length=12,
        observe_length=12,
        keep_probability=0.5,
        window_length=97,
        stride=48,
        impute_stride=48,
        context=168,
        horizon=24,
        forecast_stride=24,
        season=24,
        ssl_mask_rate=0.25,
        natural_missing=True,
    ),
    # METR-LA traffic speed averaged to 15 min (prepare_metr_la.py default):
    # zeros = natural gaps (incl. network outages). At 15 min, most gaps fit a
    # 97-step (~1 day) window; 3h horizon so seasonal naive beats last value.
    "metr_la": dict(
        missing_mode="random",  # unused when natural_missing=True
        sparse_step=2,
        block_length=12,
        observe_length=12,
        keep_probability=0.5,
        window_length=97,  # ~1 day
        stride=48,
        impute_stride=48,
        context=192,  # 2 days
        horizon=12,  # 3h
        forecast_stride=12,
        season=96,  # 1 day of 15-min steps
        ssl_mask_rate=0.25,
        natural_missing=True,
    ),
}


def build_csdi(n_channels: int, args) -> ImputationModel:
    return ImputationModel(
        CSDIDenoiser(
            n_channels=n_channels,
            hidden_channels=args.hidden_channels,
            residual_layers=args.residual_layers,
            attention_heads=args.attention_heads,
            diffusion_embedding_dim=args.diffusion_embedding_dim,
            time_embedding_dim=args.time_embedding_dim,
            feature_embedding_dim=args.feature_embedding_dim,
            feedforward_dim=args.feedforward_dim,
            dropout=args.dropout,
        )
    )


def build_pristi(n_channels: int, args) -> ImputationModel:
    """Temporal-only PriSTI under the shared ImputationModel contract."""
    return ImputationModel(
        PriSTIDenoiser(
            width=args.hidden_channels,
            heads=args.attention_heads,
            layers=args.residual_layers,
            feedforward=args.feedforward_dim,
            time_dim=args.time_embedding_dim,
            channel_dim=args.feature_embedding_dim,
            step_dim=args.diffusion_embedding_dim,
            dropout=args.dropout,
        ),
        encoder=PriSTIEncoder(
            channels=n_channels,
            width=args.hidden_channels,
            heads=args.attention_heads,
            feedforward=args.feedforward_dim,
            time_dim=args.time_embedding_dim,
            channel_dim=args.feature_embedding_dim,
            dropout=args.dropout,
        ),
    )


def build_imputer(n_channels: int, args) -> ImputationModel:
    imputer = getattr(args, "imputer", "csdi")
    if imputer == "pristi":
        return build_pristi(n_channels, args)
    if imputer == "csdi":
        return build_csdi(n_channels, args)
    raise ValueError(f"unknown imputer {imputer!r}")


def windowed_available(
    available: np.ndarray, *, window: int, stride: int, channels: int | None = None
) -> np.ndarray:
    """Sliding windows of availability (True = observed).

    ``available`` is length-T (broadcast to all channels) or ``(1, T, C)``.
    """
    available = np.asarray(available)
    if available.ndim == 1:
        if channels is None:
            raise ValueError("channels required for 1-D availability")
        mask = np.broadcast_to(
            available.astype(np.float64)[None, :, None],
            (1, len(available), channels),
        ).copy()
    elif available.ndim == 3:
        mask = available.astype(np.float64)
    else:
        raise ValueError("available must be 1-D or (1, T, C)")
    return make_windows(mask, window_length=window, stride=stride) > 0.5


def fit_csdi_selfsup(
    model,
    checkpoint,
    train,
    validation,
    train_mask,
    validation_mask,
    train_availability,
    validation_availability,
    *,
    config,
    seed,
    train_mask_sampler=None,
):
    if checkpoint.exists():
        LOGGER.info("Loading CSDI checkpoint %s", checkpoint)
        state = torch.load(checkpoint, map_location=config.device, weights_only=False)
        model.to(config.device).load_state_dict(state["model_state_dict"])
        return model.eval()
    return train_densifier(
        model,
        train,
        validation,
        config=config,
        dt=1.0,
        seed=seed,
        checkpoint=checkpoint,
        train_mask=train_mask,
        validation_mask=validation_mask,
        train_availability=train_availability,
        validation_availability=validation_availability,
        train_mask_sampler=train_mask_sampler,
    )


def fit_csdi_supervised(
    model,
    checkpoint,
    train,
    validation,
    train_mask,
    validation_mask,
    *,
    config,
    seed,
):
    if checkpoint.exists():
        LOGGER.info("Loading supervised CSDI checkpoint %s", checkpoint)
        state = torch.load(checkpoint, map_location=config.device, weights_only=False)
        model.to(config.device).load_state_dict(state["model_state_dict"])
        return model.eval()
    return train_densifier(
        model,
        train,
        validation,
        config=config,
        dt=1.0,
        seed=seed,
        checkpoint=checkpoint,
        train_mask=train_mask,
        validation_mask=validation_mask,
    )


def filter_ssl_windows(values, availability, targets):
    """Keep windows with SSL targets and leftover conditioning observations."""
    ok = np.array(
        [
            tgt.any() and (avail & ~tgt).any()
            for avail, tgt in zip(availability, targets, strict=True)
        ],
        dtype=bool,
    )
    if not ok.any():
        raise ValueError(
            "No valid SSL windows under the current base mask / ssl-mask-rate"
        )
    return values[ok], availability[ok], targets[ok]


def keep_conditionable_windows(values, availability):
    """Keep windows with room for one SSL target plus one conditioning cell."""
    ok = availability.sum(axis=(1, 2)) >= 2
    if not ok.any():
        raise ValueError("No windows with at least two available cells")
    return values[ok], availability[ok]


def select_densest_ssl_region(
    values,
    availability,
    *,
    keep_fraction: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Quick sweep: keep one contiguous block of windows with max mean density.

    Scores each window by ``availability.mean()``, then finds the fixed-length
    contiguous span (``ceil(keep_fraction * n_windows)``) with the highest
    total density. Used when ``--ssl-dense-region`` is set so SSL trains on the
    densest local area rather than the full timeline.
    """
    if not 0.0 < keep_fraction <= 1.0:
        raise ValueError("keep_fraction must be in (0, 1]")
    availability = np.asarray(availability)
    n_windows = len(availability)
    if n_windows == 0:
        raise ValueError("no windows to select a dense SSL region from")
    densities = np.asarray(
        [float(np.asarray(avail, dtype=bool).mean()) for avail in availability],
        dtype=np.float64,
    )
    keep = max(1, min(n_windows, int(np.ceil(keep_fraction * n_windows))))
    if keep == n_windows:
        stats = {
            "n_windows_in": n_windows,
            "n_windows_kept": n_windows,
            "keep_fraction": float(keep_fraction),
            "window_start": 0,
            "window_stop": n_windows,
            "mean_density_selected": float(densities.mean()),
            "mean_density_all": float(densities.mean()),
        }
        return values, availability, stats
    cumsum = np.cumsum(np.concatenate([[0.0], densities]))
    window_sums = cumsum[keep:] - cumsum[:-keep]
    start = int(np.argmax(window_sums))
    stop = start + keep
    stats = {
        "n_windows_in": n_windows,
        "n_windows_kept": keep,
        "keep_fraction": float(keep_fraction),
        "window_start": start,
        "window_stop": stop,
        "mean_density_selected": float(densities[start:stop].mean()),
        "mean_density_all": float(densities.mean()),
    }
    return values[start:stop], availability[start:stop], stats


def week_only_contexts(
    sampler,
    full_n: np.ndarray,
    observed: np.ndarray,
    origin: int,
    *,
    context: int,
    history: int,
    window: int,
    n_samples: int,
    seed: int,
    grid: int | None = None,
) -> dict[str, np.ndarray]:
    """Normalized inputs for one forecast origin, built from the past alone.

    Nothing at or after ``origin`` is read, so a fill can never use a value
    from the forecast horizon (the whole-series fill could: a gap straddling
    the origin was filled from recordings after it).

    - ``csdi``: ``(context, C)`` median of ``n_samples`` CSDI draws made from
      ``[origin - context, origin)`` only (``context_fill``), in windows on
      the training grid (absolute multiples of ``grid``, the training stride)
      so each hour keeps the time-of-day position CSDI learned.
    - ``linear``: ``(context, C)`` straight lines between that context's
      recordings, last recording held flat (``context_linear_fill``).
    - ``history``: ``(history, C)`` the same straight-line fill over
      ``[origin - history, origin)``, for the seasonal-naive / last-value
      baselines.
    """
    origin = int(origin)
    if origin - max(context, history) < 0:
        raise ValueError("origin leaves too little past for context/history")
    hidden = ~np.asarray(observed[0], dtype=bool)
    past = np.asarray(full_n[0], dtype=np.float64)
    span = slice(origin - context, origin)
    return {
        "csdi": context_fill(
            sampler,
            past[span],
            hidden[span],
            window=min(int(window), int(context)),
            n_samples=n_samples,
            seed=int(seed),
            offset=origin - context,
            grid=grid,
        ),
        "linear": context_linear_fill(past[span], hidden[span]),
        "history": context_linear_fill(
            past[origin - history : origin], hidden[origin - history : origin]
        ),
    }


def run_imputation_and_forecast(
    *,
    args,
    output: Path,
    values,
    full_n,
    train_v,
    n_train,
    n_val,
    hidden_time,
    observed,
    normalizer,
    channels,
    series_start,
    series_freq,
    item_id,
    meta,
    usable,
    sampler: DDPMSampler,
    protocol: str,
    ssl_eval_mask=None,
    natural_missing: bool = False,
):
    """Impute base-missing times, backtest Chronos, write results.json.

    ``hidden_time`` is length-T (synthetic) or ``(1, T, C)`` (natural missing).
    With ``natural_missing``, skip dense-oracle CRPS / forecast arms and score
    Chronos only on horizon cells that were actually observed.

    Forecast inputs never look ahead: at each origin the CSDI and straight-line
    contexts are filled from that context alone (``week_only_contexts``), and
    the simple baselines use the gappy past. The whole-series fill is still
    used for the imputation CRPS and, as ``*_peek`` arms, to measure how much
    the old look-ahead helped. ``results["forecast_per_origin"]`` keeps each
    origin's MAEs and how much of its recent past was recorded.
    """
    imputed_path = output / "imputed.npz"
    impute_stats: dict | None = None
    heldout_mask = meta.get("eval_mask")
    if heldout_mask is not None:
        heldout_mask = np.asarray(heldout_mask, dtype=bool)
        if (heldout_mask & observed).any():
            raise ValueError("eval_mask overlaps observed entries")
        if not heldout_mask.any():
            heldout_mask = None
    if imputed_path.exists():
        LOGGER.info("Loading imputations from %s", imputed_path)
        with np.load(imputed_path, allow_pickle=False) as payload:
            imputed_norm = payload["imputed_norm"]
            linear_norm = payload["linear_norm"]
            imputation_crps = (
                float(payload["imputation_crps"])
                if "imputation_crps" in payload.files
                and np.isfinite(payload["imputation_crps"])
                else None
            )
            linear_crps = (
                float(payload["linear_crps"])
                if "linear_crps" in payload.files
                and np.isfinite(payload["linear_crps"])
                else None
            )
            ssl_crps = (
                float(payload["ssl_crps"]) if "ssl_crps" in payload.files else None
            )
            if "impute_stats_json" in payload.files:
                impute_stats = json.loads(str(payload["impute_stats_json"]))
    else:
        LOGGER.info(
            "Imputing full series with %d CSDI draws (%s)", args.n_samples, protocol
        )
        draws, impute_stats = impute_series(
            full_n,
            sampler,
            hidden_time=hidden_time,
            window=args.window_length,
            stride=args.impute_stride,
            n_samples=args.n_samples,
            seed=args.seed + 17,
            combine=getattr(args, "window_combine", "central"),
        )
        imputed_norm = aggregate_imputations(draws, args.aggregate)
        sparse_full = np.where(observed, full_n, 0.0)
        linear_norm = linear_fill(sparse_full, ~observed)
        imputation_crps = None
        linear_crps = None
        if not natural_missing:
            eval_mask = ~observed
            imputation_crps = crps(draws[None], full_n, mask=eval_mask)
            linear_crps = crps(linear_norm[:, None], full_n, mask=eval_mask)
        elif heldout_mask is not None:
            heldout_truth = normalizer.transform(values)
            imputation_crps = crps(draws[None], heldout_truth, mask=heldout_mask)
            linear_crps = crps(linear_norm[:, None], heldout_truth, mask=heldout_mask)
        ssl_crps = None
        if ssl_eval_mask is not None and np.asarray(ssl_eval_mask).any():
            ssl_targets = np.asarray(ssl_eval_mask, dtype=bool)
            if ssl_targets.ndim == 1:
                ssl_hidden = (
                    expand_mask(hidden_time, batch=1, channels=full_n.shape[2])
                    if np.asarray(hidden_time).ndim == 1
                    else np.asarray(hidden_time, dtype=bool)
                ) | expand_mask(ssl_targets, batch=1, channels=full_n.shape[2])
                ssl_score_mask = expand_mask(
                    ssl_targets, batch=1, channels=full_n.shape[2]
                )
            else:
                base_hidden = (
                    expand_mask(hidden_time, batch=1, channels=full_n.shape[2])
                    if np.asarray(hidden_time).ndim == 1
                    else np.asarray(hidden_time, dtype=bool)
                )
                ssl_hidden = base_hidden | ssl_targets
                ssl_score_mask = ssl_targets
            ssl_draws, _ssl_impute_stats = impute_series(
                full_n,
                sampler,
                hidden_time=ssl_hidden,
                window=args.window_length,
                stride=args.impute_stride,
                n_samples=args.n_samples,
                seed=args.seed + 31,
                combine=getattr(args, "window_combine", "central"),
            )
            ssl_crps = crps(ssl_draws[None], full_n, mask=ssl_score_mask)
        save_kwargs = dict(
            imputed_norm=imputed_norm,
            linear_norm=linear_norm,
            draws_norm=draws,
            target_norm=full_n,
            observed=observed,
            mean=normalizer.mean,
            std=normalizer.std,
            impute_stats_json=np.asarray(json.dumps(impute_stats, default=int)),
        )
        if imputation_crps is not None:
            save_kwargs["imputation_crps"] = np.asarray(imputation_crps)
            save_kwargs["linear_crps"] = np.asarray(linear_crps)
        if ssl_crps is not None:
            save_kwargs["ssl_crps"] = np.asarray(ssl_crps)
        np.savez_compressed(imputed_path, **save_kwargs)
        LOGGER.info(
            "Imputation CRPS: CSDI=%s linear=%s ssl=%s",
            f"{imputation_crps:.6f}" if imputation_crps is not None else "n/a",
            f"{linear_crps:.6f}" if linear_crps is not None else "n/a",
            f"{ssl_crps:.6f}" if ssl_crps is not None else "n/a",
        )

    imputed = normalizer.inverse(imputed_norm)
    linear_imputed = normalizer.inverse(linear_norm)
    heldout_mae = None
    if heldout_mask is not None:
        heldout_mae = {
            "csdi_mae": float(np.abs(imputed - values)[heldout_mask].mean()),
            "linear_mae": float(np.abs(linear_imputed - values)[heldout_mask].mean()),
            "n_eval_cells": int(heldout_mask.sum()),
        }
    dense_truth = values
    sparse_nan = values.astype(np.float64, copy=True)
    sparse_nan = np.where(observed, sparse_nan, np.nan)

    # MASE scale: use linear-filled train so sparse zeros do not dominate.
    train_filled = linear_fill(
        np.where(observed[:, :n_train], train_v, 0.0), ~observed[:, :n_train]
    )
    scale = seasonal_scale(train_filled, season=args.season)
    delta = step_delta(series_freq)
    pipeline = load_chronos(args.chronos_model, args.device)
    frame_kwargs = dict(
        channels=channels, start=series_start, freq=series_freq, item_id=item_id
    )
    # Chronos inputs per origin. ``zeroshot_csdi`` / ``zeroshot_linear`` are
    # filled from each context alone (``week_only_contexts``). The ``_peek``
    # arms slice the whole-series fills, which can use recordings from the
    # forecast horizon; they are kept only to measure that look-ahead.
    context_names = [
        "zeroshot_sparse",
        "zeroshot_csdi",
        "zeroshot_linear",
        "zeroshot_csdi_peek",
        "zeroshot_linear_peek",
    ]
    if not natural_missing:
        context_names.append("dense_oracle")
    baseline_names = ["seasonal_naive", "last_value"]
    if not natural_missing:
        baseline_names += ["oracle_seasonal_naive", "oracle_last_value"]
    history_length = max(args.context, args.season)
    recent_length = max(1, min(args.season, args.context))

    # NOTE: the (disabled) fine-tuned arms below still slice whole-series fills,
    # so they would peek like the ``_peek`` arms if ENABLE_CHRONOS_FINETUNE is on.
    finetuned_arms = {}
    if ENABLE_CHRONOS_FINETUNE and not args.skip_finetune:
        train_frames = {
            "sparse": to_chronos_frame(sparse_nan[:, :n_train], step=1, **frame_kwargs),
            "csdi_imputed": to_chronos_frame(
                imputed[:, :n_train], step=1, **frame_kwargs
            ),
            "linear_imputed": to_chronos_frame(
                linear_imputed[:, :n_train], step=1, **frame_kwargs
            ),
        }
        for name, frame in train_frames.items():
            finetuned_arms[name] = {
                "pipeline": finetune_chronos(
                    pipeline,
                    frame,
                    channels=channels,
                    prediction_length=args.horizon,
                    output_dir=output / f"chronos_{name}",
                    args=args,
                ),
                "series": {
                    "sparse": sparse_nan,
                    "csdi_imputed": imputed,
                    "linear_imputed": linear_imputed,
                }[name],
            }

    test_start = n_train + n_val
    first_origin = test_start + max(args.context, args.season)
    last_origin = usable - args.horizon
    origins = list(range(first_origin, last_origin + 1, args.forecast_stride))
    if not origins:
        raise ValueError("No forecast origins in test region; reduce context/horizon")
    if origins[-1] != last_origin:
        origins.append(last_origin)
    if args.max_origins is not None:
        origins = origins[: args.max_origins]

    LOGGER.info(
        "Backtesting %d origins on horizon=%d (%s, natural_missing=%s)",
        len(origins),
        args.horizon,
        protocol,
        natural_missing,
    )
    score_names = [
        *context_names,
        *baseline_names,
        *{f"finetuned_{name}" for name in finetuned_arms},
    ]
    arm_scores = {name: [] for name in score_names}
    per_origin: list[dict] = []

    for origin in origins:
        truth = dense_truth[0, origin : origin + args.horizon]
        horizon_mask = observed[0, origin : origin + args.horizon]
        if natural_missing and not horizon_mask.any():
            continue
        score_mask = horizon_mask if natural_missing else None
        forecast_kwargs = dict(channels=channels, freq=series_freq, item_id=item_id)
        start = series_start + (origin - args.context) * delta
        span = slice(origin - args.context, origin)
        week = week_only_contexts(
            sampler,
            full_n,
            observed,
            origin,
            context=args.context,
            history=history_length,
            window=args.window_length,
            n_samples=args.n_samples,
            seed=args.seed + 53 + int(origin),
            grid=int(args.stride),
        )
        contexts = {
            "zeroshot_sparse": sparse_nan[:, span],
            "zeroshot_csdi": normalizer.inverse(week["csdi"][None]),
            "zeroshot_linear": normalizer.inverse(week["linear"][None]),
            "zeroshot_csdi_peek": imputed[:, span],
            "zeroshot_linear_peek": linear_imputed[:, span],
        }
        if not natural_missing:
            contexts["dense_oracle"] = dense_truth[:, span]
        # Simple baselines see the gappy past (straight-line filled, no
        # look-ahead); the oracle versions see the complete past.
        histories = {"": normalizer.inverse(week["history"][None])[0]}
        if not natural_missing:
            histories["oracle_"] = dense_truth[0, :origin]
        row = {
            "origin": int(origin),
            "context_observed_share": float(observed[0, span].mean()),
            "last_season_observed_share": float(
                observed[0, origin - recent_length : origin].mean()
            ),
            "mae": {},
        }

        def record(name, scores, _row=row):
            arm_scores[name].append(scores)
            _row["mae"][name] = float(scores["mae"])

        for prefix, history in histories.items():
            naive = seasonal_naive_forecast(
                history, horizon=args.horizon, season=args.season
            )
            record(
                f"{prefix}seasonal_naive",
                score_forecast(truth, None, scale=scale, point=naive, mask=score_mask),
            )
            last_value = np.broadcast_to(history[-1][None, :], truth.shape)
            record(
                f"{prefix}last_value",
                score_forecast(
                    truth, None, scale=scale, point=last_value, mask=score_mask
                ),
            )

        for name, context_vals in contexts.items():
            allow_nan = name == "zeroshot_sparse"
            quantiles = chronos_forecast(
                pipeline,
                context_vals,
                prediction_length=args.horizon,
                step=1,
                start=start,
                validate_inputs=not allow_nan,
                **forecast_kwargs,
            )
            record(name, score_forecast(truth, quantiles, scale=scale, mask=score_mask))

        for name, arm in finetuned_arms.items():
            context_vals = arm["series"][:, span]
            quantiles = chronos_forecast(
                arm["pipeline"],
                context_vals,
                prediction_length=args.horizon,
                step=1,
                start=start,
                **forecast_kwargs,
            )
            record(
                f"finetuned_{name}",
                score_forecast(truth, quantiles, scale=scale, mask=score_mask),
            )
        per_origin.append(row)

    def summarize(scores: list[dict]) -> dict[str, float]:
        if not scores:
            return {}
        keys = scores[0].keys()
        return {key: float(np.mean([row[key] for row in scores])) for key in keys}

    observed_fraction = float(observed.mean())
    imputation = {}
    if imputation_crps is not None and linear_crps is not None:
        imputation = {
            "csdi_crps": float(imputation_crps),
            "linear_crps": float(linear_crps),
            "csdi_beats_linear": bool(imputation_crps < linear_crps),
        }
    if heldout_mae is not None:
        imputation.update(heldout_mae)
    if ssl_crps is not None:
        imputation["ssl_crps"] = float(ssl_crps)
    imputation.update(imputation_skip_summary(impute_stats))
    results = {
        "protocol": protocol,
        "ssl_mask_rate": float(args.ssl_mask_rate),
        "observed_fraction": observed_fraction,
        "natural_missing": bool(natural_missing),
        "imputation": imputation,
        "forecast": {
            name: summarize(rows) for name, rows in arm_scores.items() if rows
        },
        "seasonal_scale": scale,
        "n_origins": len(origins),
        "forecast_per_origin": per_origin,
        "forecast_protocol": {
            "fill": "week_only",
            # Week-only CSDI windows start on the training grid (multiples of
            # the training stride), so hours keep their time-of-day position.
            "window_grid": int(args.stride),
            "window_combine": getattr(args, "window_combine", "central"),
            "context_fill_samples": int(args.n_samples),
            "peek_arms": ["zeroshot_csdi_peek", "zeroshot_linear_peek"],
            "note": (
                "zeroshot_csdi/zeroshot_linear fill each context from the past "
                "alone; *_peek slice whole-series fills (look-ahead, diagnostic)"
            ),
        },
        "channels": channels,
        "meta": {k: v for k, v in meta.items() if k not in {"observed", "eval_mask"}},
        "enable_chronos_finetune": ENABLE_CHRONOS_FINETUNE,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
        },
        "args": vars(args),
    }
    if (
        "zeroshot_csdi" in results["forecast"]
        and "zeroshot_sparse" in results["forecast"]
    ):
        results["deltas_csdi_minus_sparse"] = {
            key: results["forecast"]["zeroshot_csdi"][key]
            - results["forecast"]["zeroshot_sparse"][key]
            for key in results["forecast"]["zeroshot_sparse"]
        }
    if (
        "zeroshot_csdi" in results["forecast"]
        and "zeroshot_linear" in results["forecast"]
    ):
        results["deltas_csdi_minus_linear"] = {
            key: results["forecast"]["zeroshot_csdi"][key]
            - results["forecast"]["zeroshot_linear"][key]
            for key in results["forecast"]["zeroshot_linear"]
        }
    return results


def run(args) -> dict:
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(args.output / "training.log"),
            logging.StreamHandler(),
        ],
    )
    started = time.time()
    torch.manual_seed(args.seed)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    natural_missing = bool(getattr(args, "natural_missing", False))
    synthetic_modes = {"block", "random"} | set(ARTIFICIAL_PATTERN_MODES)
    if not natural_missing and args.missing_mode not in synthetic_modes:
        raise ValueError(
            "self-sup runner supports missing-mode "
            f"{sorted(synthetic_modes)}, got {args.missing_mode!r}"
        )

    values, _times, meta = load_multivariate_dataset(args.data)
    channels = meta["channels"]
    series_start = np.datetime64(meta["start"])
    series_freq = meta.get("freq", "D")
    item_id = meta.get("item_id", "series")
    n_channels = values.shape[2]
    usable = values.shape[1]
    values = values[:, :usable]
    artificial_pattern = (not natural_missing) and (
        args.missing_mode in ARTIFICIAL_PATTERN_MODES
    )
    if (
        natural_missing
        or meta.get("natural_missing")
        or ("observed" in meta and not artificial_pattern)
    ):
        natural_missing = True
        args.natural_missing = True
        artificial_pattern = False
        if "observed" not in meta:
            raise ValueError(
                "natural-missing datasets must include an observed mask in the NPZ"
            )
        observed = np.asarray(meta["observed"], dtype=bool)[:, :usable]
        if observed.shape != values.shape:
            raise ValueError("observed mask shape mismatch")
        hidden_time = ~observed  # (1, T, C) per-channel natural gaps
    elif artificial_pattern:
        hide_hours = getattr(args, "seasonal_hide_hours", None)
        observed = artificial_observation_mask(
            usable,
            n_channels,
            mode=args.missing_mode,
            block_length=args.block_length,
            observe_length=args.observe_length,
            gap_rate=float(getattr(args, "mixed_gap_rate", 0.2) or 0.2),
            channel_specific=float(
                getattr(args, "mixed_channel_specific", 0.5) or 0.5
            ),
            n_gaps=int(getattr(args, "longgap_n_gaps", 8) or 8),
            min_gap=int(getattr(args, "longgap_min", 48) or 48),
            max_gap=int(getattr(args, "longgap_max", 168) or 168),
            period=int(getattr(args, "mask_period", 24) or 24),
            hide_hours=None if hide_hours is None else list(hide_hours),
            hide_weekends=bool(getattr(args, "seasonal_hide_weekends", True)),
            burst_rate=float(getattr(args, "burst_rate", 0.15) or 0.15),
            combo_drop_rate=float(getattr(args, "combo_drop_rate", 0.0) or 0.0),
            combo_noise_rate=float(getattr(args, "combo_noise_rate", 0.0) or 0.0),
            combo_part_prob=float(getattr(args, "combo_part_prob", 1.0) or 1.0),
            observed_fraction_target=getattr(args, "target_observed_fraction", None),
            seed=args.seed,
        )
        hidden_time = ~observed
    else:
        hidden_1d = build_observation_mask(
            usable,
            mode=args.missing_mode,
            sparse_step=args.sparse_step,
            block_length=args.block_length,
            observe_length=args.observe_length,
            keep_probability=args.keep_probability,
            seed=args.seed,
        )
        hidden_time = hidden_1d
        observed = ~expand_mask(hidden_1d, batch=1, channels=n_channels)
    pattern_ssl = bool(natural_missing or artificial_pattern)

    train_v, val_v, _test_v = split_data(values, axis="time", **SPLITS)
    n_train, n_val = train_v.shape[1], val_v.shape[1]

    normalizer = fit_normalizer(train_v, observed=observed[:, :n_train])
    train_n = np.where(observed[:, :n_train], normalizer.transform(train_v), 0.0)
    val_n = np.where(
        observed[:, n_train : n_train + n_val],
        normalizer.transform(val_v),
        0.0,
    )
    full_n = np.where(observed, normalizer.transform(values), 0.0)

    train_windows = make_windows(
        train_n, window_length=args.window_length, stride=args.stride
    )
    val_windows = make_windows(
        val_n, window_length=args.window_length, stride=args.stride
    )
    if pattern_ssl:
        train_available = windowed_available(
            observed[:, :n_train],
            window=args.window_length,
            stride=args.stride,
        )
        val_available = windowed_available(
            observed[:, n_train : n_train + n_val],
            window=args.window_length,
            stride=args.stride,
        )
    else:
        available_time = ~hidden_time
        train_available = windowed_available(
            available_time[:n_train],
            window=args.window_length,
            stride=args.stride,
            channels=n_channels,
        )
        val_available = windowed_available(
            available_time[n_train : n_train + n_val],
            window=args.window_length,
            stride=args.stride,
            channels=n_channels,
        )
    dense_region_stats = None
    if args.ssl_dense_region:
        train_windows, train_available, train_dense_stats = select_densest_ssl_region(
            train_windows,
            train_available,
            keep_fraction=args.ssl_dense_keep_fraction,
        )
        val_windows, val_available, val_dense_stats = select_densest_ssl_region(
            val_windows,
            val_available,
            keep_fraction=args.ssl_dense_keep_fraction,
        )
        dense_region_stats = {"train": train_dense_stats, "val": val_dense_stats}
        LOGGER.info(
            "SSL dense-region: train windows %d→%d (density %.3f→%.3f); "
            "val %d→%d (density %.3f→%.3f); keep_fraction=%.2f",
            train_dense_stats["n_windows_in"],
            train_dense_stats["n_windows_kept"],
            train_dense_stats["mean_density_all"],
            train_dense_stats["mean_density_selected"],
            val_dense_stats["n_windows_in"],
            val_dense_stats["n_windows_kept"],
            val_dense_stats["mean_density_all"],
            val_dense_stats["mean_density_selected"],
            args.ssl_dense_keep_fraction,
        )
    fixed_masks = args.ssl_mask_strategy == "fixed"
    train_mask_sampler = None
    ssl_mask_info = {"strategy": args.ssl_mask_strategy}
    if fixed_masks:
        train_ssl = sample_ssl_target_mask(
            train_available, rate=args.ssl_mask_rate, seed=args.seed
        )
        val_ssl = sample_ssl_target_mask(
            val_available, rate=args.ssl_mask_rate, seed=args.seed + 1
        )
        train_windows, train_available, train_ssl = filter_ssl_windows(
            train_windows, train_available, train_ssl
        )
        val_windows, val_available, val_ssl = filter_ssl_windows(
            val_windows, val_available, val_ssl
        )
    else:
        train_hidden = (
            hidden_time[:, :n_train] if pattern_ssl else hidden_time[:n_train]
        )
        ssl_gap_lengths = gap_lengths(train_hidden, max_length=args.ssl_max_gap)

        def ssl_sampler(available, strategy=args.ssl_mask_strategy):
            return SSLMaskSampler(
                available,
                rate=args.ssl_mask_rate,
                strategy=strategy,
                lengths=ssl_gap_lengths,
                historical_prob=args.ssl_historical_prob,
                shared_channels=not pattern_ssl,
            )

        train_windows, train_available = keep_conditionable_windows(
            train_windows, train_available
        )
        val_windows, val_available = keep_conditionable_windows(
            val_windows, val_available
        )
        train_mask_sampler = ssl_sampler(train_available)
        train_ssl = None
        val_ssl = ssl_sampler(val_available)(
            np.arange(len(val_available)), np.random.default_rng(args.seed + 1)
        )
        ssl_mask_info.update(
            historical_prob=float(args.ssl_historical_prob),
            max_gap=int(args.ssl_max_gap),
            shared_channels=not pattern_ssl,
            artificial_pattern=bool(artificial_pattern),
            n_base_gaps=int(ssl_gap_lengths.size),
            mean_gap_length=(
                float(ssl_gap_lengths.mean()) if ssl_gap_lengths.size else 1.0
            ),
            eval_strategy="gap",
        )
        LOGGER.info("SSL masks redrawn per batch: %s", ssl_mask_info)
    # Supervised masks only for synthetic missingness (dense GT exists).
    train_sup_masks = train_sup_windows = val_sup_masks = val_sup_windows = None
    train_sup_ok = val_sup_ok = np.array([], dtype=bool)
    if not natural_missing:
        if artificial_pattern:
            train_sup_masks = windowed_available(
                (~observed)[:, :n_train],
                window=args.window_length,
                stride=args.stride,
            )
            val_sup_masks = windowed_available(
                (~observed)[:, n_train : n_train + n_val],
                window=args.window_length,
                stride=args.stride,
            )
        else:
            train_sup_masks = windowed_masks(
                hidden_time[:n_train],
                window=args.window_length,
                stride=args.stride,
                channels=n_channels,
            )
            val_sup_masks = windowed_masks(
                hidden_time[n_train : n_train + n_val],
                window=args.window_length,
                stride=args.stride,
                channels=n_channels,
            )
        train_sup_ok = np.array(
            [mask.any() and not mask.all() for mask in train_sup_masks], dtype=bool
        )
        val_sup_ok = np.array(
            [mask.any() and not mask.all() for mask in val_sup_masks], dtype=bool
        )
        train_sup_windows = make_windows(
            train_n, window_length=args.window_length, stride=args.stride
        )[train_sup_ok]
        val_sup_windows = make_windows(
            val_n, window_length=args.window_length, stride=args.stride
        )[val_sup_ok]
        train_sup_masks = train_sup_masks[train_sup_ok]
        val_sup_masks = val_sup_masks[val_sup_ok]

    LOGGER.info(
        "%s selfsup natural=%s mode=%s ssl_rate=%.3f: T=%d C=%d; "
        "windows train/val=%d/%d; observed_fraction=%.3f",
        meta.get("dataset", "series"),
        natural_missing,
        args.missing_mode,
        args.ssl_mask_rate,
        usable,
        n_channels,
        len(train_windows),
        len(val_windows),
        float(observed.mean()),
    )

    csdi_config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        diffusion_steps=args.diffusion_steps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        schedule=args.schedule,
        weight_decay=args.weight_decay,
        lr_decay_fractions=tuple(args.lr_decay_fractions),
        lr_decay_factor=args.lr_decay_factor,
        validation_steps=args.validation_steps,
        validation_interval=args.validation_interval,
        device=args.device,
    )

    # Held-out SSL eval mask on available entries only.
    if fixed_masks:
        ssl_eval = sample_ssl_target_mask(
            observed, rate=args.ssl_mask_rate, seed=args.seed + 99
        )
    else:
        ssl_eval = ssl_sampler(observed, strategy="gap")(
            np.array([0]), np.random.default_rng(args.seed + 99)
        )

    model = build_imputer(n_channels, args)
    ckpt_name = "pristi.pt" if getattr(args, "imputer", "csdi") == "pristi" else "csdi.pt"
    model = fit_csdi_selfsup(
        model,
        args.output / ckpt_name,
        train_windows,
        val_windows,
        train_ssl,
        val_ssl,
        train_available,
        val_available,
        config=csdi_config,
        seed=args.seed,
        train_mask_sampler=train_mask_sampler,
    )
    sampler = DDPMSampler(
        model, replace(csdi_config, batch_size=args.sample_batch_size)
    )

    shared = dict(
        args=args,
        values=values,
        full_n=full_n,
        train_v=train_v,
        n_train=n_train,
        n_val=n_val,
        hidden_time=hidden_time,
        observed=observed,
        normalizer=normalizer,
        channels=channels,
        series_start=series_start,
        series_freq=series_freq,
        item_id=item_id,
        meta=meta,
        usable=usable,
        ssl_eval_mask=ssl_eval,
        natural_missing=natural_missing,
    )
    results = run_imputation_and_forecast(
        output=args.output,
        sampler=sampler,
        protocol="selfsup",
        **shared,
    )
    results["ssl_masks"] = ssl_mask_info
    if dense_region_stats is not None:
        results["ssl_dense_region"] = dense_region_stats
        results["ssl_dense_keep_fraction"] = float(args.ssl_dense_keep_fraction)
    results["elapsed_sec"] = time.time() - started
    write_json(args.output / "results.json", results)
    LOGGER.info("Self-sup results:\n%s", json.dumps(results["forecast"], indent=2))

    if args.supervised_baseline:
        if natural_missing:
            raise ValueError(
                "--supervised-baseline requires dense ground truth; "
                "not available with natural missingness"
            )
        sup_dir = args.output / "supervised"
        sup_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Training supervised baseline under the same base mask")
        if getattr(args, "imputer", "csdi") == "pristi":
            raise ValueError("--supervised-baseline is only supported with --imputer csdi")
        sup_model = build_csdi(n_channels, args)
        if not train_sup_ok.any() or not val_sup_ok.any():
            raise ValueError(
                "No valid supervised windows under the current missing mask"
            )
        # Rebuild windows aligned with filter above (already filtered).
        sup_model = fit_csdi_supervised(
            sup_model,
            sup_dir / "csdi.pt",
            train_sup_windows,
            val_sup_windows,
            train_sup_masks,
            val_sup_masks,
            config=csdi_config,
            seed=args.seed,
        )
        sup_sampler = DDPMSampler(
            sup_model, replace(csdi_config, batch_size=args.sample_batch_size)
        )
        sup_results = run_imputation_and_forecast(
            output=sup_dir,
            sampler=sup_sampler,
            protocol="supervised",
            ssl_eval_mask=None,
            **{
                k: v
                for k, v in shared.items()
                if k not in {"ssl_eval_mask", "natural_missing"}
            },
            natural_missing=False,
        )
        # Drop unused ssl from supervised shared call — already excluded.
        write_json(sup_dir / "results.json", sup_results)
        results["supervised_baseline"] = {
            "imputation": sup_results["imputation"],
            "forecast": sup_results["forecast"],
            "deltas_csdi_minus_sparse": sup_results.get("deltas_csdi_minus_sparse"),
        }
        write_json(args.output / "results.json", results)
        LOGGER.info("Supervised baseline written under %s", sup_dir)

    try:
        from plot_csdi_chronos2_results import main as plot_main

        plot_main(["--run", str(args.output)])
        if args.supervised_baseline:
            plot_main(["--run", str(args.output / "supervised")])
        LOGGER.info("Wrote visualizations under %s", args.output)
    except Exception as exc:  # plotting is best-effort
        LOGGER.warning("Skipping result plots (%s)", exc)
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", choices=tuple(PRESETS), default="electricity")
    parser.add_argument("--data", type=Path, default=Path("data/electricity.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--imputer",
        choices=("csdi", "pristi"),
        default="csdi",
        help="Diffusion imputer backbone (PriSTI is temporal-only)",
    )
    parser.add_argument(
        "--missing-mode",
        choices=("block", "random", *sorted(ARTIFICIAL_PATTERN_MODES)),
        default=None,
        help="Synthetic base sparsity (ignored with --natural-missing presets)",
    )
    parser.add_argument(
        "--mixed-gap-rate",
        type=float,
        default=None,
        help="Gap rate for --missing-mode mixed/channel",
    )
    parser.add_argument(
        "--mixed-channel-specific",
        type=float,
        default=None,
        help="Per-channel extra dropout probability for mixed/burst masks",
    )
    parser.add_argument(
        "--longgap-n-gaps",
        type=int,
        default=None,
        help="Number of shared outages for --missing-mode longgap",
    )
    parser.add_argument(
        "--longgap-min",
        type=int,
        default=None,
        help="Minimum longgap length (time steps)",
    )
    parser.add_argument(
        "--longgap-max",
        type=int,
        default=None,
        help="Maximum longgap length (time steps)",
    )
    parser.add_argument(
        "--mask-period",
        type=int,
        default=None,
        help="Diurnal period for --missing-mode seasonal (default 24)",
    )
    parser.add_argument(
        "--seasonal-hide-hours",
        type=int,
        nargs="*",
        default=None,
        help="Hours within --mask-period to hide for seasonal masks",
    )
    parser.add_argument(
        "--seasonal-hide-weekends",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Also hide weekend days for --missing-mode seasonal",
    )
    parser.add_argument(
        "--burst-rate",
        type=float,
        default=None,
        help="Target coverage for --missing-mode burst",
    )
    parser.add_argument(
        "--combo-drop-rate",
        type=float,
        default=None,
        help="Fraction of structured holes randomly restored (mix jitter)",
    )
    parser.add_argument(
        "--combo-noise-rate",
        type=float,
        default=None,
        help="Extra MCAR hide rate on top of patterned mixes",
    )
    parser.add_argument(
        "--combo-part-prob",
        type=float,
        default=None,
        help="Keep-prob for each part of a composite missing mode",
    )
    parser.add_argument(
        "--target-observed-fraction",
        type=float,
        default=None,
        help=(
            "If set, post-adjust artificial patterned masks to this observed "
            "fraction while preserving gap structure as much as possible"
        ),
    )
    parser.add_argument(
        "--natural-missing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use observed mask from the NPZ instead of synthetic missingness",
    )
    parser.add_argument("--sparse-step", type=int, default=None)
    parser.add_argument("--block-length", type=int, default=None)
    parser.add_argument("--observe-length", type=int, default=None)
    parser.add_argument("--keep-probability", type=float, default=None)
    parser.add_argument(
        "--ssl-mask-rate",
        type=float,
        default=None,
        help="Fraction of observed points held out as SSL training targets",
    )
    parser.add_argument(
        "--ssl-mask-strategy",
        choices=("fixed", *STRATEGIES),
        default="fixed",
        help=(
            "fixed: one Bernoulli mask for all epochs (v1). Others redraw every "
            "batch: random (Bernoulli), gap (runs matching base gap lengths), "
            "historical (shifted missingness of another window), mix"
        ),
    )
    parser.add_argument(
        "--ssl-historical-prob",
        type=float,
        default=0.5,
        help="With --ssl-mask-strategy mix, chance a window uses a historical mask",
    )
    parser.add_argument(
        "--ssl-max-gap",
        type=int,
        default=None,
        help="Cap on SSL gap-run length (default: half the window)",
    )
    parser.add_argument(
        "--ssl-dense-region",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Quick density sweep: train SSL only on the contiguous window block "
            "with highest mean observed fraction (per split)"
        ),
    )
    parser.add_argument(
        "--ssl-dense-keep-fraction",
        type=float,
        default=0.25,
        help="With --ssl-dense-region, fraction of windows to keep in that block",
    )
    parser.add_argument(
        "--supervised-baseline",
        action="store_true",
        help="Also train/evaluate supervised densification under the same base mask",
    )
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--window-length", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--impute-stride", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--aggregate", choices=("mean", "median"), default="median")
    parser.add_argument(
        "--window-combine",
        choices=("central", "average"),
        default="central",
        help=(
            "Overlapping imputation windows: take each hidden cell from the "
            "window whose centre is nearest (default), or average draws across "
            "windows (old behaviour; shrinks the spread of the draws)"
        ),
    )
    parser.add_argument("--context", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--forecast-stride", type=int, default=None)
    parser.add_argument("--max-origins", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sample-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--beta-start", type=float, default=1e-4)
    parser.add_argument("--beta-end", type=float, default=0.5)
    parser.add_argument(
        "--schedule", choices=("linear", "quadratic"), default="quadratic"
    )
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument(
        "--lr-decay-fractions", type=float, nargs="+", default=[0.75, 0.9]
    )
    parser.add_argument("--lr-decay-factor", type=float, default=0.1)
    parser.add_argument("--validation-steps", choices=("sampled", "all"), default="all")
    parser.add_argument("--validation-interval", type=int, default=10)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--residual-layers", type=int, default=4)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--diffusion-embedding-dim", type=int, default=128)
    parser.add_argument("--time-embedding-dim", type=int, default=128)
    parser.add_argument("--feature-embedding-dim", type=int, default=16)
    parser.add_argument("--feedforward-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--chronos-model", default="amazon/chronos-2")
    parser.add_argument("--finetune-mode", choices=("lora", "full"), default="lora")
    parser.add_argument("--chronos-steps", type=int, default=1000)
    parser.add_argument("--chronos-lr", type=float, default=1e-4)
    parser.add_argument("--chronos-batch-size", type=int, default=32)
    parser.add_argument("--skip-finetune", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Tiny CSDI + Chronos-2-small smoke settings",
    )
    args = parser.parse_args(argv)
    # PriSTI paper uses beta_end=0.2 (quadratic 50-step); keep CSDI default 0.5
    # unless the user overrode --beta-end.
    if args.imputer == "pristi" and abs(float(args.beta_end) - 0.5) < 1e-12:
        args.beta_end = 0.2
    if args.data == Path("data/electricity.npz"):
        if args.preset.startswith("electricity"):
            args.data = Path("data/electricity.npz")
        elif args.preset == "intel_lab":
            args.data = Path("data/intel_lab.npz")
        elif args.preset == "beijing_air":
            args.data = Path("data/beijing_air.npz")
        elif args.preset == "bdg2":
            args.data = Path("data/bdg2.npz")
        elif args.preset == "metr_la":
            args.data = Path("data/metr_la.npz")
        elif args.preset == "aqi36":
            args.data = Path("data/aqi36.npz")
    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.natural_missing is None:
        args.natural_missing = bool(PRESETS[args.preset].get("natural_missing", False))
    if args.window_length < 3:
        parser.error("--window-length must be at least 3")
    if args.season < 1:
        parser.error("--season must be positive")
    if not 0.0 < args.ssl_mask_rate < 1.0:
        parser.error("--ssl-mask-rate must be in (0, 1)")
    if not 0.0 < args.ssl_dense_keep_fraction <= 1.0:
        parser.error("--ssl-dense-keep-fraction must be in (0, 1]")
    if not 0.0 <= args.ssl_historical_prob <= 1.0:
        parser.error("--ssl-historical-prob must be in [0, 1]")
    if (
        not args.natural_missing
        and args.missing_mode == "random"
        and not 0.0 < args.keep_probability < 1.0
    ):
        parser.error("--keep-probability must be in (0, 1)")
    if args.quick:
        args.epochs = min(args.epochs, 2)
        args.n_samples = min(args.n_samples, 2)
        args.window_length = min(args.window_length, 49)
        args.stride = min(args.stride, 24)
        args.impute_stride = args.stride
        args.context = min(args.context, 48)
        args.horizon = min(args.horizon, 24)
        args.forecast_stride = max(args.horizon, args.forecast_stride)
        args.max_origins = 2 if args.max_origins is None else args.max_origins
        args.block_length = min(args.block_length, 6)
        args.observe_length = min(args.observe_length, 6)
        args.chronos_model = "autogluon/chronos-2-small"
        args.chronos_steps = min(args.chronos_steps, 20)
        args.hidden_channels = 32
        args.residual_layers = 2
        args.attention_heads = 4
        args.diffusion_embedding_dim = 64
        args.time_embedding_dim = 64
        args.feedforward_dim = 64
        args.batch_size = min(args.batch_size, 8)
        args.lr_decay_fractions = []
        args.validation_steps = "sampled"
    if args.ssl_max_gap is None:
        args.ssl_max_gap = max(1, args.window_length // 2)
    if args.ssl_max_gap < 1:
        parser.error("--ssl-max-gap must be positive")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
