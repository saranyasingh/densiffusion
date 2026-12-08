"""Self-supervised CSDI/PriSTI with bandit-chosen SSL mask families.

Same data and evaluation as ``run_csdi_chronos2_selfsup.py``. Pass
``--imputer pristi`` for the temporal PriSTI backbone (paper hybrid baseline via
``--mask-strategy pristi_hybrid``, or ``--arm-set combined`` / ``pristi`` /
``family`` for bandit). SSL training targets are chosen online:

- ``--mask-strategy bandit``: discounted Thompson over discrete mask arms.
  Default ``--arm-set family``: Bernoulli, CSDI-uniform, gap, historical, mix.
  ``--arm-set rates``: legacy Bernoulli-rate menu (+ optional uniform).
  Reward is selected by ``--reward-mode`` (``probe_loss``, ``probe_progress``,
  ``grad_alignment``, ``forecast_probe`` = mix of densify/SSL probe loss with a
  tiny local-impute → seasonal-naive forecast MAE, or ``forecast_loss`` = Chronos
  forecast gain: Chronos-2 is trained (full weights, no LoRA) once on the sparse
  training split, then
  at every reward step forecasts validation origins from the sparse context plus
  the current CSDI imputations; reward = MAE(sparse context) − MAE(sparse +
  imputed). No SSL mix and no mask is applied), or ``iscore_loss`` = negated
  DR I-Score (arXiv:2106.03742) of the model's imputations of the recorded
  validation series. It takes no probe: no dense-truth densify probe and no
  artificially masked ssl_heldout probe is built, and the score reads only
  recorded cells and imputer draws), or ``ssl_impute_loss`` = absolute SSL probe
  loss on the *sparse model input only*: validation windows of the sparse
  series (e.g. electricity_mixed as the model receives it) get a further CSDI
  historical mask, the model imputes those cells, and the loss is their CRPS.
  Dense ground truth never reaches this probe).
- ``--mask-strategy even_mix``: same arm menu as bandit, but for every
  training window draw one arm uniformly at random (non-adaptive equal-mix
  control; no Thompson updates).
- ``--mask-strategy replay``: replay ``ssl_masks.history`` from a prior bandit
  ``results.json`` (no Thompson updates). Use ``--replay-schedule PATH``.
- ``--mask-strategy fixed``: one Bernoulli ``rate`` for the whole run.
- ``--mask-strategy uniform``: CSDI baseline — per-window rate ~ U(0, 1).

Probes: densify base holes with dense GT for synthetic / patterned electricity
presets (``electricity_mixed``, ``electricity_channel``, ``longgap``,
``seasonal``, ``burst``, …); historical natural-hole overlays for true
natural-missing data (Beijing).

Controlled experiment (artificial patterned missingness on electricity):

    PRESET=electricity_mixed DATA=data/electricity.npz sbatch \\
        scripts/cluster/csdi_impute_masking.sbatch \\
        --csdi-masking --bandit-masking
    PRESET=electricity_channel DATA=data/electricity.npz sbatch \\
        scripts/cluster/csdi_impute_masking.sbatch --bandit-masking

Replay a learned intel_lab bandit schedule:

    PRESET=intel_lab sbatch scripts/cluster/csdi_impute_masking.sbatch \\
        --replay-masking \\
        --replay-schedule densiffusion_results/intel_lab_impute_bandit_65880820/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from densiffusion.bandit_masking import (
    DEFAULT_COMBINED_ARMS,
    DEFAULT_DISCRETE_RATES,
    DEFAULT_FAMILY_ARMS,
    DEFAULT_PRISTI_ARMS,
    MASK_FAMILIES,
    PRIOR_MODES,
    REWARD_TRANSFORMS,
    BanditMaskController,
    CurriculumSampler,
    DiscreteRateBandit,
    ForecastProbe,
    MaskSampler,
    Probe,
    arm_menu,
    build_sparse_ssl_probe,
    load_replay_schedule,
    make_policy,
    only_families,
    sample_capped_historical_ssl,
    sample_even_mix,
    ssl_probe_loss,
    train_with_bandit,
)
from densiffusion.chronos_probe import (
    ChronosProbe,
    chronos_probe_mae,
    chronos_sparse_mae,
)
from densiffusion.data import make_windows, split_data
from densiffusion.iscores import IScoreProbe, iscore_probe_loss
from densiffusion.fx import (
    ARTIFICIAL_PATTERN_MODES,
    artificial_observation_mask,
    build_observation_mask,
    expand_mask,
    fit_normalizer,
    linear_fill,
    load_multivariate_dataset,
    to_chronos_frame,
)
from densiffusion.metrics import crps
from densiffusion.samplers import DDPMSampler
from densiffusion.ssl_masks import gap_lengths
from densiffusion.training import TrainingConfig

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))
import run_csdi_chronos2_selfsup as selfsup  # noqa: E402
from run_csdi_chronos2 import (  # noqa: E402
    ENABLE_CHRONOS_FINETUNE,
    SPLITS,
    chronos_forecast,
    finetune_chronos,
    imputation_skip_summary,
    impute_series,
    load_chronos,
    step_delta,
    windowed_masks,
    write_json,
)

LOGGER = logging.getLogger("csdi_chronos2_bandit")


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
    natural_missing = bool(args.natural_missing)
    synthetic_modes = {"block", "random"} | set(ARTIFICIAL_PATTERN_MODES)
    if not natural_missing and args.missing_mode not in synthetic_modes:
        raise ValueError(
            "bandit runner supports missing-mode "
            f"{sorted(synthetic_modes)}, got {args.missing_mode!r}"
        )

    values, _times, meta = load_multivariate_dataset(args.data)
    channels = meta["channels"]
    n_channels = values.shape[2]
    usable = values.shape[1]
    artificial_pattern = (not natural_missing) and (
        args.missing_mode in ARTIFICIAL_PATTERN_MODES
    )
    artificial_mixed = artificial_pattern and args.missing_mode == "mixed"
    if (
        natural_missing
        or meta.get("natural_missing")
        or ("observed" in meta and not artificial_pattern)
    ):
        natural_missing = True
        args.natural_missing = True
        artificial_pattern = False
        artificial_mixed = False
        if "observed" not in meta:
            raise ValueError(
                "natural-missing datasets must include an observed mask in the NPZ"
            )
        observed = np.asarray(meta["observed"], dtype=bool)[:, :usable]
        if observed.shape != values.shape:
            raise ValueError("observed mask shape mismatch")
        hidden_time = ~observed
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
            seed=args.seed,
        )
        hidden_time = ~observed
    else:
        hidden_time = build_observation_mask(
            usable,
            mode=args.missing_mode,
            sparse_step=args.sparse_step,
            block_length=args.block_length,
            observe_length=args.observe_length,
            keep_probability=args.keep_probability,
            seed=args.seed,
        )
        observed = ~expand_mask(hidden_time, batch=1, channels=n_channels)

    # Pattern-style SSL for natural or artificial patterned base masks.
    pattern_ssl = bool(natural_missing or artificial_pattern)
    # Densify CRPS only when base holes have true dense GT (synthetic / mixed).
    score_base = not natural_missing

    train_v, val_v, _test_v = split_data(values, axis="time", **SPLITS)
    n_train, n_val = train_v.shape[1], val_v.shape[1]
    normalizer = fit_normalizer(train_v, observed=observed[:, :n_train])
    dense_n = normalizer.transform(values)
    train_n = np.where(observed[:, :n_train], dense_n[:, :n_train], 0.0)
    val_n = np.where(
        observed[:, n_train : n_train + n_val],
        dense_n[:, n_train : n_train + n_val],
        0.0,
    )
    full_n = np.where(observed, dense_n, 0.0)

    def windows(series):
        return make_windows(
            series, window_length=args.window_length, stride=args.stride
        )

    def available(start, stop):
        if pattern_ssl:
            return selfsup.windowed_available(
                observed[:, start:stop], window=args.window_length, stride=args.stride
            )
        return selfsup.windowed_available(
            ~hidden_time[start:stop],
            window=args.window_length,
            stride=args.stride,
            channels=n_channels,
        )

    train_windows, train_available = selfsup.keep_conditionable_windows(
        windows(train_n), available(0, n_train)
    )
    val_windows, val_available = selfsup.keep_conditionable_windows(
        windows(val_n), available(n_train, n_train + n_val)
    )
    shared_channels = not pattern_ssl
    train_hidden = hidden_time[:, :n_train] if pattern_ssl else hidden_time[:n_train]
    base_lengths = gap_lengths(train_hidden, max_length=args.ssl_max_gap)

    lengths = base_lengths if base_lengths.size else np.array([1], dtype=np.int64)
    ssl_eval_cap_info = None
    ssl_min_cond = (
        float(args.ssl_min_conditioning_frac)
        if args.ssl_min_conditioning_frac is not None
        else max(0.0, 1.0 - float(args.ssl_mask_rate))
    )
    ssl_max_draws = int(args.ssl_historical_draws)
    if pattern_ssl:
        donors = np.concatenate([train_available, val_available], axis=0)
        val_masks = MaskSampler(
            val_available, donors=donors, shared_channels=shared_channels
        )
        # Historical SSL can over-mask on unlucky donor shifts; redraw + floor.
        val_ssl, _ = sample_capped_historical_ssl(
            val_masks,
            np.arange(len(val_available)),
            rate=float(args.ssl_mask_rate),
            lengths=lengths,
            rng=np.random.default_rng(args.seed + 1),
            min_conditioning_frac=ssl_min_cond,
            max_draws=ssl_max_draws,
        )
        # Full-series eval: circular shifts of this series' holes, rate-capped.
        ssl_eval, ssl_eval_cap_info = sample_capped_historical_ssl(
            MaskSampler(observed, shared_channels=shared_channels),
            np.array([0]),
            rate=float(args.ssl_mask_rate),
            lengths=lengths,
            rng=np.random.default_rng(args.seed + 99),
            min_conditioning_frac=ssl_min_cond,
            max_draws=ssl_max_draws,
        )
        if ssl_eval_cap_info.get("capped") or float(
            ssl_eval_cap_info.get("raw_frac_selected", 0.0)
        ) > float(args.ssl_mask_rate) + 1e-6:
            LOGGER.warning(
                "Historical ssl_eval hide frac %.1f%% -> %.1f%% "
                "(min conditioning floor %.1f%%; %d conditioning cells; draws=%d)",
                100.0 * float(ssl_eval_cap_info["raw_frac_selected"]),
                100.0 * float(ssl_eval_cap_info["frac_after"]),
                100.0 * ssl_min_cond,
                int(ssl_eval_cap_info["conditioning"]),
                int(ssl_eval_cap_info["historical_draws"]),
            )
    else:
        val_masks = MaskSampler(val_available, shared_channels=shared_channels)
        val_ssl = val_masks.bernoulli(
            np.arange(len(val_available)),
            np.random.default_rng(args.seed + 1),
            rate=args.ssl_mask_rate,
        )
        ssl_eval = MaskSampler(observed, shared_channels=shared_channels).bernoulli(
            np.array([0]),
            np.random.default_rng(args.seed + 99),
            rate=args.ssl_mask_rate,
        )

    # The I-Score reward takes no probe: no dense-truth densify probe and no
    # artificially masked ssl_heldout probe are ever built for it.
    iscore_active = args.mask_strategy in ("bandit", "replay") and (
        args.reward_mode == "iscore_loss"
    )
    # The sparse SSL reward also takes no dense Probe: it windows the sparse
    # model input (``val_windows``, zero at base holes) and hides a further
    # historical mask on top. ``val_v`` / ``dense_n`` are never passed in.
    ssl_active = args.mask_strategy in ("bandit", "replay") and (
        args.reward_mode == "ssl_impute_loss"
    )
    sparse_ssl_probe = None
    sparse_ssl_info = None
    if iscore_active:
        probe, probe_kind = None, "none_iscore"
    elif ssl_active:
        probe, probe_kind = None, "sparse_ssl_historical"
        sparse_ssl_probe, sparse_ssl_info = build_sparse_ssl_probe(
            val_windows,
            val_available,
            donors=np.concatenate([train_available, val_available], axis=0),
            rate=float(args.ssl_mask_rate),
            lengths=lengths,
            rng=np.random.default_rng([args.seed, 3]),
            max_windows=int(args.ssl_probe_windows),
            n_draws=int(args.ssl_probe_draws),
            shared_channels=shared_channels,
            min_conditioning_frac=ssl_min_cond,
            max_draws=ssl_max_draws,
        )
    else:
        probe, probe_kind = build_probe(
            args,
            val_windows=val_windows,
            val_available=val_available,
            train_available=train_available,
            val_v=val_v,
            normalizer=normalizer,
            hidden_time=hidden_time,
            n_train=n_train,
            n_val=n_val,
            n_channels=n_channels,
            base_lengths=base_lengths,
            natural_missing=natural_missing,
            artificial_pattern=artificial_pattern,
            observed=observed,
            shared_channels=shared_channels,
        )

    donors = np.concatenate([train_available, val_available], axis=0)
    masks = MaskSampler(train_available, donors=donors, shared_channels=shared_channels)
    steps_per_epoch = math.ceil(len(train_windows) / args.batch_size)
    warmup_steps = int(args.warmup_fraction * args.epochs * steps_per_epoch)
    forecast_probe = None
    if args.mask_strategy in ("bandit", "replay") and args.reward_mode == "forecast_probe":
        forecast_probe = build_forecast_probe(
            args,
            dense_n=dense_n,
            observed=observed,
            n_train=n_train,
            n_val=n_val,
            n_channels=n_channels,
        )
    chronos_probe = None
    forecast_baseline = None
    forecast_factory = None
    bandit_forecast = (
        args.mask_strategy in ("bandit", "replay") and args.reward_mode == "forecast_loss"
    )
    # --probe-log-every builds the same Chronos probe for any strategy, so a
    # fixed-family or even-mix run records the score the bandit is rewarded by.
    if bandit_forecast or args.probe_log_every > 0:
        chronos_probe, forecast_baseline = build_chronos_probe(
            args,
            dense_n=dense_n,
            observed=observed,
            n_train=n_train,
            n_val=n_val,
            n_channels=n_channels,
            channels=channels,
            series_start=np.datetime64(meta["start"]),
            series_freq=meta.get("freq", "D"),
            item_id=meta.get("item_id", "series"),
        )

    if bandit_forecast:

        def forecast_factory(_model, _config, _probe=chronos_probe, _seed=args.seed):
            return lambda: chronos_probe_mae(_model, _config, _probe, seed=_seed + 41)

    probe_monitor = None
    if args.probe_log_every > 0:
        # Same probe, seed and fills as the bandit's forecast reward, so the
        # logged values are on the bandit's scale (forecast_loss, and the gain
        # over the sparse-context baseline that the bandit scores).
        def probe_monitor(
            _model, _config, _probe=chronos_probe, _seed=args.seed,
            _baseline=forecast_baseline,
        ):
            def _row():
                mae = float(chronos_probe_mae(_model, _config, _probe, seed=_seed + 41))
                return {"forecast_loss": mae, "forecast_gain": float(_baseline) - mae}

            return _row

    iscore_probe = None
    iscore_factory = None
    if iscore_active:
        # Recorded validation cells only: ``val_n`` is already zero at hidden
        # cells, and ``np.where`` keeps just the observed entries as NaN holes.
        iscore_probe = build_iscore_probe(
            args,
            val_sparse=np.where(
                observed[:, n_train : n_train + n_val], val_n, np.nan
            ),
            n_channels=n_channels,
            offset=n_train,
        )

        def iscore_factory(_model, _config, _probe=iscore_probe, _seed=args.seed):
            return lambda: iscore_probe_loss(_model, _config, _probe, seed=_seed + 67)

    ssl_factory = None
    if ssl_active:

        def ssl_factory(
            _model, _config, _probe=sparse_ssl_probe, _seed=args.seed
        ):
            return lambda: ssl_probe_loss(_model, _config, _probe, seed=_seed + 53)

    controller = None
    fixed_theta = None
    even_mix_arms = None
    curriculum_info = None
    replay_schedule = None
    replay_source = None
    train_mask_sampler = masks.uniform
    if args.mask_strategy in ("bandit", "replay"):
        prefer_uniform = bool(args.prefer_uniform_prior)
        menu = arm_menu(
            args.arm_set,
            rates=tuple(args.discrete_rates),
            include_uniform=args.include_uniform_arm,
        )
        # PriSTI menus prefer the paper hybrid under the legacy informed prior.
        preferred_family = (
            "pristi_hybrid" if args.arm_set in ("pristi", "combined") else "uniform"
        )
        if args.arm_set == "rates" and args.prior_mode == "informed":
            policy = DiscreteRateBandit(
                tuple(args.discrete_rates),
                include_uniform=args.include_uniform_arm,
                discount=args.discount,
                floor=args.floor,
                noise=float(args.bandit_noise),
                prefer_uniform=prefer_uniform and args.include_uniform_arm,
                uniform_prior_strength=float(args.uniform_prior_strength),
                uniform_prior_advantage=float(args.uniform_prior_advantage),
                auto_noise=bool(args.auto_noise),
            )
        else:
            policy = make_policy(
                menu,
                prior_mode=args.prior_mode,
                flat_prior_strength=float(args.flat_prior_strength),
                noise=float(args.bandit_noise),
                auto_noise=bool(args.auto_noise),
                discount=args.discount,
                floor=args.floor,
                prefer_uniform=prefer_uniform,
                preferred_family=preferred_family,
                uniform_prior_strength=float(args.uniform_prior_strength),
                uniform_prior_advantage=float(args.uniform_prior_advantage),
            )
        if args.mask_strategy == "replay":
            replay_source = Path(args.replay_schedule)
            replay_schedule = load_replay_schedule(replay_source)
            LOGGER.info(
                "Replaying %d-arm schedule from %s",
                len(replay_schedule),
                replay_source,
            )
        controller = BanditMaskController(
            masks,
            probe,
            burst_batches=args.burst_batches,
            warmup_steps=warmup_steps,
            easiness_penalty=args.easiness_penalty,
            reward_mode=args.reward_mode,
            alignment_last_params=args.alignment_last_params,
            forecast_probe=forecast_probe,
            forecast_weight=float(args.forecast_weight),
            forecast_evaluator_factory=forecast_factory,
            forecast_baseline=forecast_baseline,
            iscore_evaluator_factory=iscore_factory,
            ssl_evaluator_factory=ssl_factory,
            arms=policy.arms,
            rates=tuple(args.discrete_rates),
            include_uniform_arm=args.include_uniform_arm,
            prefer_uniform_prior=prefer_uniform,
            uniform_prior_strength=float(args.uniform_prior_strength),
            uniform_prior_advantage=float(args.uniform_prior_advantage),
            lengths=lengths,
            policy=policy,
            seed=args.seed,
            replay_schedule=replay_schedule,
            prior_mode=args.prior_mode,
            flat_prior_strength=float(args.flat_prior_strength),
            noise=float(args.bandit_noise),
            auto_noise=bool(args.auto_noise),
            reward_transform=args.reward_transform,
            trend_window=int(args.trend_window),
            pool_after_warmup=bool(args.pool_after_warmup),
        )
        train_mask_sampler = controller.sampler
    elif args.mask_strategy == "even_mix":
        even_mix_arms = even_mix_menu(args)
        LOGGER.info(
            "even_mix: per-window uniform draw over %d arms (%s)",
            len(even_mix_arms),
            ", ".join(arm.family for arm in even_mix_arms),
        )

        if args.curriculum_late_families:
            # Curriculum: the even-mix menu above until the switch step, then
            # even mix over --curriculum-late-families.
            late_arms = curriculum_late_menu(args)
            steps_per_epoch = math.ceil(len(train_windows) / args.batch_size)
            total_steps = args.epochs * steps_per_epoch
            switch_step = int(round(args.curriculum_switch * total_steps))
            train_mask_sampler = CurriculumSampler(
                masks, even_mix_arms, late_arms, switch_step, lengths
            )
            curriculum_info = {
                "early_families": [arm.family for arm in even_mix_arms],
                "late_families": [arm.family for arm in late_arms],
                "switch_fraction": float(args.curriculum_switch),
                "switch_step": switch_step,
                "total_steps": int(total_steps),
            }
            LOGGER.info("curriculum: %s", curriculum_info)
        else:

            def train_mask_sampler(indices, rng, _arms=even_mix_arms):
                return sample_even_mix(masks, _arms, indices, rng, lengths)

    elif args.mask_strategy == "fixed":
        fixed_theta = {"rate": float(args.fixed_rate)}

        def train_mask_sampler(indices, rng, _rate=fixed_theta["rate"]):
            return masks.bernoulli(indices, rng, rate=_rate)

    elif args.mask_strategy == "pristi_point":
        train_mask_sampler = masks.point
    elif args.mask_strategy == "pristi_block":
        train_mask_sampler = masks.block
    elif args.mask_strategy == "pristi_hybrid":
        hist_prob = float(args.pristi_hybrid_historical_prob)

        def train_mask_sampler(indices, rng, _hist=hist_prob):
            return masks.pristi_hybrid(indices, rng, historical_prob=_hist)

    LOGGER.info(
        "%s bandit-runner strategy=%s arm_set=%s natural=%s probe=%s reward=%s: "
        "T=%d C=%d; windows train/val/probe=%d/%d/%d; probe target fraction=%.3f; "
        "steps=%d (warmup %d, burst %d); easiness_penalty=%.3f%s",
        meta.get("dataset", "series"),
        args.mask_strategy,
        args.arm_set
        if args.mask_strategy in ("bandit", "replay", "even_mix")
        else "n/a",
        natural_missing,
        probe_kind,
        args.reward_mode if args.mask_strategy in ("bandit", "replay") else "n/a",
        usable,
        n_channels,
        len(train_windows),
        len(val_windows),
        len(probe.values)
        if probe is not None
        else (len(sparse_ssl_probe.values) if sparse_ssl_probe is not None else 0),
        float(probe.targets.sum() / max(probe.availability.sum(), 1))
        if probe is not None
        else (
            float(sparse_ssl_info["probe_target_frac"])
            if sparse_ssl_info is not None
            else float("nan")
        ),
        args.epochs * steps_per_epoch,
        warmup_steps,
        args.burst_batches,
        args.easiness_penalty,
        (
            f"; replay={replay_source} n={len(replay_schedule)}"
            if replay_schedule is not None
            else (f"; fixed={fixed_theta}" if fixed_theta is not None else "")
        ),
    )

    config = TrainingConfig(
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
    model = build_seeded_imputer(n_channels, args)
    checkpoint = args.output / (
        "pristi.pt" if getattr(args, "imputer", "csdi") == "pristi" else "csdi.pt"
    )
    fingerprint = checkpoint_fingerprint(args)
    probe_log: list[dict] = []
    epoch_log: list[dict] = []
    curves_path = args.output / "training_curves.json"
    curves_restored = False
    checkpoint_reused = checkpoint.exists()
    if checkpoint_reused and curves_path.exists():
        saved = json.loads(curves_path.read_text())
        if saved.get("fingerprint") == fingerprint:
            epoch_log.extend(saved.get("epochs") or [])
            probe_log.extend(saved.get("probe_log") or [])
            if controller is not None and saved.get("bandit_history"):
                controller.history[:] = saved["bandit_history"]
            curves_restored = True
    if checkpoint_reused:
        check_checkpoint(
            checkpoint, fingerprint, allow_stale=bool(args.allow_stale_checkpoint)
        )
        LOGGER.info("Loading checkpoint %s", checkpoint)
        state = torch.load(checkpoint, map_location=config.device, weights_only=False)
        model.to(config.device).load_state_dict(state["model_state_dict"])
        model.eval()
    else:
        model = train_with_bandit(
            model,
            train_windows,
            val_windows,
            train_availability=train_available,
            validation_availability=val_available,
            validation_mask=val_ssl,
            train_mask_sampler=train_mask_sampler,
            controller=controller,
            config=config,
            seed=args.seed,
            checkpoint=checkpoint,
            monitor_factory=probe_monitor,
            monitor_every=max(1, int(args.probe_log_every)),
            monitor_log=probe_log,
            epoch_log=epoch_log,
        )
        write_checkpoint_meta(checkpoint, fingerprint)
        # Written as soon as training ends, so a crash or retry later in the job
        # (imputation, scoring) cannot lose the curves or the bandit history.
        write_json(
            curves_path,
            {
                "fingerprint": fingerprint,
                "epochs": epoch_log,
                "probe_log": probe_log,
                "bandit_history": None if controller is None else controller.history,
            },
        )

    sampler = DDPMSampler(model, replace(config, batch_size=args.sample_batch_size))
    if args.impute_only:
        results = score_imputation(
            args,
            sampler,
            values=values,
            full_n=full_n,
            observed=observed,
            hidden_time=hidden_time,
            normalizer=normalizer,
            meta=meta,
            ssl_eval=ssl_eval,
            natural_missing=natural_missing,
            dense_n=dense_n,
            score_base=score_base,
            test_start=n_train + n_val,
        )
    else:
        results = selfsup.run_imputation_and_forecast(
            output=args.output,
            sampler=sampler,
            protocol="selfsup",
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
            series_start=np.datetime64(meta["start"]),
            series_freq=meta.get("freq", "D"),
            item_id=meta.get("item_id", "series"),
            meta=meta,
            usable=usable,
            ssl_eval_mask=ssl_eval,
            natural_missing=natural_missing,
        )
        if score_base:
            # ``imputation.csdi_crps`` above is scored against the zero-filled
            # ``full_n``; add CRPS on base-missing cells vs dense truth.
            add_base_crps(
                results,
                args.output / "imputed.npz",
                dense_n=dense_n,
                observed=observed,
                test_start=n_train + n_val,
            )
    if args.mask_strategy in ("bandit", "replay", "even_mix"):
        family_label = {
            "family": "family_menu",
            "pristi": "pristi_menu",
            "combined": "combined_menu",
            "rates": "bernoulli",
        }.get(args.arm_set, args.arm_set)
    elif args.mask_strategy.startswith("pristi_"):
        family_label = args.mask_strategy
    else:
        family_label = "bernoulli"
    results["imputer"] = getattr(args, "imputer", "csdi")
    results["checkpoint"] = {
        "reused": bool(checkpoint_reused),
        "config_hash": fingerprint["config_hash"],
        "code_hash": fingerprint["code_hash"],
        "git_commit": fingerprint["git_commit"],
    }
    results["ssl_masks"] = {
        "strategy": args.mask_strategy,
        "arm_set": args.arm_set
        if args.mask_strategy in ("bandit", "replay", "even_mix")
        else None,
        "family": family_label,
        "shared_channels": shared_channels,
        "pattern_ssl": bool(pattern_ssl),
        "artificial_pattern": bool(artificial_pattern),
        "artificial_mixed": bool(artificial_mixed),
        "score_base": bool(score_base),
        "mean_base_gap_length": float(base_lengths.mean())
        if base_lengths.size
        else 1.0,
        "probe_kind": probe_kind,
        "bandit_probe": getattr(args, "bandit_probe", "auto"),
        "probe_ssl_style": getattr(args, "probe_ssl_style", None)
        if getattr(args, "bandit_probe", "auto") == "ssl_heldout"
        or str(probe_kind).startswith("ssl_heldout")
        else None,
        "probe_windows": int(len(probe.values))
        if probe is not None
        else (int(len(sparse_ssl_probe.values)) if sparse_ssl_probe is not None else 0),
        "ssl_eval_cap": ssl_eval_cap_info,
        "ssl_min_conditioning_frac": ssl_min_cond if pattern_ssl else None,
        "ssl_historical_draws": ssl_max_draws if pattern_ssl else None,
        "easiness_penalty": float(args.easiness_penalty),
        "reward_mode": args.reward_mode,
        "alignment_last_params": int(args.alignment_last_params),
        "discrete_rates": list(args.discrete_rates),
        "include_uniform_arm": bool(args.include_uniform_arm),
        "warmup_steps": warmup_steps,
        "burst_batches": args.burst_batches,
        "forecast_weight": float(args.forecast_weight)
        if args.reward_mode == "forecast_probe"
        else None,
        "prefer_uniform_prior": bool(args.prefer_uniform_prior),
        "uniform_prior_strength": float(args.uniform_prior_strength),
        "uniform_prior_advantage": float(args.uniform_prior_advantage),
        "replay_schedule": str(replay_source) if replay_source is not None else None,
        "replay_n_bursts": len(replay_schedule) if replay_schedule is not None else None,
        "prior_mode": args.prior_mode,
        "flat_prior_strength": float(args.flat_prior_strength),
        "bandit_noise": float(args.bandit_noise),
        "auto_noise": bool(args.auto_noise),
        "reward_transform": args.reward_transform,
        "trend_window": int(args.trend_window),
        "pool_after_warmup": bool(args.pool_after_warmup),
        "discount": float(args.discount),
    }
    if forecast_probe is not None:
        results["ssl_masks"]["forecast_probe"] = {
            "origins": list(forecast_probe.origins),
            "channels": list(forecast_probe.channels),
            "horizon": int(forecast_probe.horizon),
            "season": int(forecast_probe.season),
            "window": int(forecast_probe.window),
        }
    if chronos_probe is not None:
        results["ssl_masks"]["chronos_probe"] = {
            "origins": list(chronos_probe.origins),
            "channels": list(chronos_probe.channels),
            "context": int(chronos_probe.context),
            "horizon": int(chronos_probe.horizon),
            "window": int(chronos_probe.window),
            "sparse_baseline_mae": forecast_baseline,
            "chronos_trained": probe_finetune_enabled(args),
            "final_eval_finetuned": final_eval_finetuned(args),
            "n_draws": int(chronos_probe.n_draws),
            # Each probe context is the median of n_draws CSDI draws from that
            # week alone, in windows on the training grid (window_grid); each
            # hour comes from its nearest-centred window.
            "fill": "context_only_median",
            "window_grid": chronos_probe.grid,
            "chronos_train_mode": "full",
            "chronos_steps": int(args.chronos_steps),
            "reward": "sparse_baseline_mae - mae(sparse + current CSDI imputations)",
        }
    if sparse_ssl_probe is not None:
        results["ssl_masks"]["sparse_ssl_probe"] = {
            **{k: v for k, v in sparse_ssl_info.items()},
            "n_draws": int(sparse_ssl_probe.n_draws),
            "mask": "historical",
            # Windows of the sparse model input only; dense truth is not read.
            "source": "sparse_validation_windows",
            "reads_dense_truth": False,
            "reward": "-CRPS(imputed SSL targets vs sparse-input values)",
        }
    if iscore_probe is not None:
        results["ssl_masks"]["iscore_probe"] = {
            "window": int(iscore_probe.window),
            "lags": list(iscore_probe.lags),
            "stride": int(iscore_probe.stride),
            "channels": None
            if iscore_probe.channels is None
            else list(iscore_probe.channels),
            "n_draws": int(iscore_probe.n_draws),
            "offset": int(iscore_probe.offset),
            "window_grid": iscore_probe.grid,
            "n_proj": int(iscore_probe.n_proj),
            "n_trees_per_proj": int(iscore_probe.n_trees_per_proj),
            "min_node_size": int(iscore_probe.min_node_size),
            "max_proj_dim": iscore_probe.max_proj_dim,
            "max_patterns": iscore_probe.max_patterns,
            # Recorded validation cells only; no dense truth, no extra masking.
            "reads": "recorded_cells_and_imputer_draws",
            "reward": "-DR_IScore_loss (higher is better)",
        }
    if controller is not None:
        results["ssl_masks"]["arms"] = [
            {
                "family": arm.family,
                "rate": arm.rate,
                "historical_prob": arm.historical_prob,
            }
            for arm in controller.policy.arms
        ]
    elif even_mix_arms is not None:
        results["ssl_masks"]["arms"] = [
            {
                "family": arm.family,
                "rate": arm.rate,
                "historical_prob": arm.historical_prob,
            }
            for arm in even_mix_arms
        ]
    if curriculum_info is not None:
        results["ssl_masks"]["curriculum"] = curriculum_info
    results["ssl_masks"]["reseed_before_model"] = bool(args.reseed_before_model)
    if fixed_theta is not None:
        results["ssl_masks"]["fixed_theta"] = fixed_theta
    if args.mask_strategy == "even_mix":
        results["ssl_masks"]["per_window"] = True
    if controller is not None:
        results["ssl_masks"].update(
            best_theta=controller.best_theta(), history=controller.history
        )
        plot_history(controller.history, args.output / "bandit.png")
    # Training curves for later analysis: per-epoch losses, and (with
    # --probe-log-every) the bandit's probe score along training. Empty when a
    # saved checkpoint was reused, since no training ran in this process.
    results["training_curves"] = {
        "checkpoint_reused": bool(checkpoint_reused),
        "restored_from_file": bool(curves_restored),
        "epochs": epoch_log,
        "probe_log_every": int(args.probe_log_every),
        "probe_log": probe_log,
    }
    results["elapsed_sec"] = time.time() - started
    write_json(args.output / "results.json", results)
    if args.impute_only:
        LOGGER.info("Imputation CRPS:\n%s", json.dumps(results["imputation"], indent=2))
        return results
    LOGGER.info("Bandit results:\n%s", json.dumps(results["forecast"], indent=2))

    try:
        from plot_csdi_chronos2_results import main as plot_main

        plot_main(["--run", str(args.output)])
    except Exception as exc:  # plotting is best-effort
        LOGGER.warning("Skipping result plots (%s)", exc)
    return results


# Args that change how a trained model is *used*, not how it is trained.
CHECKPOINT_IGNORED_ARGS = frozenset(
    {
        "output",
        "device",
        "n_samples",
        "sample_batch_size",
        "impute_stride",
        "impute_only",
        "allow_stale_checkpoint",
    }
)
_REPO = Path(__file__).resolve().parent.parent
# Source that determines how CSDI is trained under this runner.
_CODE_GLOBS = (
    "src/densiffusion/**/*.py",
    "scripts/run_csdi_chronos2.py",
    "scripts/run_csdi_chronos2_selfsup.py",
    "scripts/run_csdi_chronos2_bandit.py",
)


def _code_hash() -> str:
    digest = hashlib.sha256()
    for pattern in _CODE_GLOBS:
        for path in sorted(_REPO.glob(pattern)):
            digest.update(str(path.relative_to(_REPO)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _git_commit() -> str | None:
    env = os.environ.get("DENSIFFUSION_GIT_COMMIT")
    if env:
        return env
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def checkpoint_fingerprint(args) -> dict:
    """Hash of the training-relevant args and of the training code.

    Stored next to ``csdi.pt`` so a later run in the same output directory can
    tell whether the checkpoint was trained the way it is about to be used.
    """
    config = {
        key: value
        for key, value in sorted(vars(args).items())
        if key not in CHECKPOINT_IGNORED_ARGS
    }
    blob = json.dumps(config, sort_keys=True, default=str)
    return {
        "config_hash": hashlib.sha256(blob.encode()).hexdigest()[:16],
        "code_hash": _code_hash(),
        "git_commit": _git_commit(),
        "config": json.loads(blob),
    }


def _meta_path(checkpoint: Path) -> Path:
    return checkpoint.parent / f"{checkpoint.name}.meta.json"


def write_checkpoint_meta(checkpoint: Path, fingerprint: dict) -> None:
    _meta_path(checkpoint).write_text(json.dumps(fingerprint, indent=2))


def check_checkpoint(checkpoint: Path, fingerprint: dict, *, allow_stale: bool) -> None:
    """Refuse a checkpoint trained with other settings or code unless allowed."""
    meta_path = _meta_path(checkpoint)
    problems = []
    if not meta_path.is_file():
        problems.append(f"no {meta_path.name} (trained before fingerprints existed)")
    else:
        stored = json.loads(meta_path.read_text())
        if stored.get("config_hash") != fingerprint["config_hash"]:
            old, new = stored.get("config", {}), fingerprint["config"]
            changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
            problems.append(f"training args differ: {', '.join(changed) or '?'}")
        if stored.get("code_hash") != fingerprint["code_hash"]:
            problems.append(
                f"training code differs (code hash {stored.get('code_hash')} -> "
                f"{fingerprint['code_hash']})"
            )
    if not problems:
        return
    message = f"Checkpoint {checkpoint} does not match this run: " + "; ".join(
        problems
    )
    if allow_stale:
        LOGGER.warning("%s (loading anyway: --allow-stale-checkpoint)", message)
        return
    raise RuntimeError(
        message + ". Use a fresh --output, delete the checkpoint, or pass "
        "--allow-stale-checkpoint."
    )


def final_eval_finetuned(args) -> bool:
    """Whether the final Chronos-2 evaluation fine-tunes (else zero-shot)."""
    return bool(ENABLE_CHRONOS_FINETUNE) and not bool(args.skip_finetune)


def probe_finetune_enabled(args) -> bool:
    """Whether the bandit's Chronos reward probe is fine-tuned.

    ``--probe-finetune auto`` (default) matches the final evaluation, so the
    bandit is rewarded by the same kind of forecaster it is scored with.
    """
    choice = getattr(args, "probe_finetune", "auto") or "auto"
    if choice == "yes":
        return True
    if choice == "no" or args.skip_finetune:
        return False
    return final_eval_finetuned(args)


def build_chronos_probe(
    args,
    *,
    dense_n,
    observed,
    n_train,
    n_val,
    n_channels,
    channels,
    series_start,
    series_freq,
    item_id,
) -> tuple[ChronosProbe, float]:
    """Train Chronos-2 (full weights) on the sparse train split; return probe + sparse MAE.

    Chronos sees only observed training cells (NaN holes), never validation
    futures, so scoring forecasts at validation origins is held-out. Values are
    per-channel normalized so the MAE (and bandit reward) is on a ~unit scale.
    """
    horizon = int(getattr(args, "forecast_horizon", None) or args.horizon)
    context = int(args.context)
    # CSDI imputes the context in windows; a short context uses one shorter window.
    window = min(int(args.window_length), context)
    n_origins = int(getattr(args, "forecast_probe_origins", 3) or 3)
    n_channels_probe = int(getattr(args, "forecast_probe_channels", 4) or 4)
    lo = max(n_train, context)
    hi = n_train + n_val - horizon
    if hi <= lo:
        raise ValueError("validation split too short for chronos probe origins")
    rng = np.random.default_rng([args.seed, 11])
    n_origins = min(n_origins, hi - lo)
    origins = tuple(
        int(x)
        for x in np.sort(rng.choice(np.arange(lo, hi), size=n_origins, replace=False))
    )
    n_channels_probe = min(n_channels_probe, n_channels)
    probe_channels = tuple(
        int(x)
        for x in np.sort(rng.choice(n_channels, size=n_channels_probe, replace=False))
    )

    pipeline = load_chronos(args.chronos_model, args.device)
    if not probe_finetune_enabled(args):
        LOGGER.info(
            "Chronos probe: zero-shot (--probe-finetune=%s; final eval is %s)",
            getattr(args, "probe_finetune", "auto"),
            "fine-tuned" if final_eval_finetuned(args) else "zero-shot",
        )
    else:
        if not final_eval_finetuned(args):
            LOGGER.warning(
                "Chronos probe is fine-tuned but the final evaluation is zero-shot: "
                "the bandit is rewarded by a different forecaster than it is "
                "scored with"
            )
        sparse_train = np.where(
            observed[:, :n_train], dense_n[:, :n_train], np.nan
        )
        LOGGER.info(
            "Chronos probe: full-weight training on sparse train split (%d steps)",
            args.chronos_steps,
        )
        # Full-weight training of Chronos-2 (no LoRA adapters), whatever
        # --finetune-mode says; that flag only applies to the disabled final eval.
        probe_args = argparse.Namespace(**{**vars(args), "finetune_mode": "full"})
        pipeline = finetune_chronos(
            pipeline,
            to_chronos_frame(
                sparse_train,
                channels=channels,
                start=series_start,
                freq=series_freq,
                item_id=item_id,
                step=1,
            ),
            channels=channels,
            prediction_length=horizon,
            output_dir=args.output / "chronos_probe",
            args=probe_args,
        )
    delta = step_delta(series_freq)

    def forecaster(context_values: np.ndarray, origin: int) -> np.ndarray:
        quantiles = chronos_forecast(
            pipeline,
            context_values,
            channels=channels,
            prediction_length=horizon,
            step=1,
            start=series_start + (origin - context) * delta,
            freq=series_freq,
            item_id=item_id,
            validate_inputs=not bool(np.isnan(context_values).any()),
        )
        return quantiles[0.5]

    probe = ChronosProbe(
        values=dense_n,
        observed=observed,
        origins=origins,
        channels=probe_channels,
        context=context,
        horizon=horizon,
        window=window,
        forecaster=forecaster,
        n_draws=int(getattr(args, "forecast_probe_draws", 1) or 1),
        grid=int(args.stride),
    )
    baseline = chronos_sparse_mae(probe)
    LOGGER.info(
        "Chronos probe: %d origins, %d channels, sparse-context MAE=%.6g "
        "(reward = this minus MAE with current CSDI imputations)",
        len(origins),
        len(probe_channels),
        baseline,
    )
    return probe, baseline


def build_iscore_probe(args, *, val_sparse, n_channels, offset: int) -> IScoreProbe:
    """DR I-Score probe over the recorded validation series.

    ``val_sparse`` is ``(1, T_val, C)`` with ``NaN`` at base holes only, and
    starts at absolute hour ``offset``. The CSDI window is ``--window-length``,
    shortened to the series length if needed; fill windows start on the
    training grid (``--stride``), so each hour keeps its clock phase.
    """
    lags = tuple(int(x) for x in str(args.iscore_lags).split(",") if x.strip())
    n_keep = int(args.iscore_channels)
    channels = None
    if 0 < n_keep < n_channels:
        rng = np.random.default_rng([args.seed, 13])
        channels = tuple(
            int(x) for x in np.sort(rng.choice(n_channels, size=n_keep, replace=False))
        )
    window = min(int(args.window_length), val_sparse.shape[1])
    return IScoreProbe(
        sparse=val_sparse,
        window=window,
        lags=lags,
        stride=int(args.iscore_stride),
        channels=channels,
        n_draws=int(args.iscore_draws),
        n_proj=int(args.iscore_projections),
        n_trees_per_proj=int(args.iscore_trees),
        min_node_size=int(args.iscore_min_node_size),
        max_proj_dim=int(args.iscore_max_proj_dim),
        max_patterns=int(args.iscore_max_patterns),
        offset=int(offset),
        grid=int(args.stride),
    )


def build_forecast_probe(
    args,
    *,
    dense_n,
    observed,
    n_train,
    n_val,
    n_channels,
) -> ForecastProbe:
    """Tiny fixed forecast probe on validation-time origins / few channels."""
    horizon = int(getattr(args, "forecast_horizon", None) or args.horizon)
    season = int(args.season)
    window = int(args.window_length)
    if window < horizon + season:
        raise ValueError(
            "window_length must be >= forecast_horizon + season for forecast_probe"
        )
    n_origins = int(getattr(args, "forecast_probe_origins", 3) or 3)
    n_channels_probe = int(getattr(args, "forecast_probe_channels", 4) or 4)
    # Origins inside validation (have dense GT ahead) with room for a window.
    lo = max(n_train, window - horizon)
    hi = n_train + n_val - horizon
    if hi <= lo:
        raise ValueError("validation split too short for forecast_probe origins")
    rng = np.random.default_rng([args.seed, 11])
    n_origins = min(n_origins, hi - lo)
    origins = tuple(
        int(x)
        for x in np.sort(rng.choice(np.arange(lo, hi), size=n_origins, replace=False))
    )
    n_channels_probe = min(n_channels_probe, n_channels)
    channels = tuple(
        int(x)
        for x in np.sort(rng.choice(n_channels, size=n_channels_probe, replace=False))
    )
    return ForecastProbe(
        values=dense_n,
        observed=observed,
        origins=origins,
        channels=channels,
        horizon=horizon,
        season=season,
        window=window,
    )


def _ssl_heldout_probe(
    *,
    args,
    val_windows,
    val_available,
    train_available,
    base_lengths,
    shared_channels,
    kind: str,
) -> tuple[Probe, str]:
    """Fixed SSL targets on observed cells (aligned with ``ssl_*`` CRPS)."""
    probe_rng = np.random.default_rng([args.seed, 3])
    donors = np.concatenate([train_available, val_available], axis=0)
    masks = MaskSampler(val_available, donors=donors, shared_channels=shared_channels)
    lengths = base_lengths if base_lengths.size else np.array([1], dtype=np.int64)
    style = str(getattr(args, "probe_ssl_style", "historical") or "historical")
    indices = np.arange(len(val_available))
    if style == "pristi_hybrid":
        hist = float(getattr(args, "pristi_hybrid_historical_prob", 0.0) or 0.0)
        targets = masks.pristi_hybrid(indices, probe_rng, historical_prob=hist)
    elif style == "point":
        targets = masks.point(indices, probe_rng)
    elif style == "bernoulli":
        targets = masks.bernoulli(indices, probe_rng, rate=float(args.ssl_mask_rate))
    else:
        # historical (default): same family as natural-missing probes / pattern SSL eval
        targets = masks.sample(
            indices,
            probe_rng,
            rate=args.ssl_mask_rate,
            lengths=lengths,
            historical_prob=1.0,
        )
    ok = targets.any(axis=(1, 2)) & (val_available & ~targets).any(axis=(1, 2))
    if not ok.any():
        raise ValueError(
            "No validation windows with SSL-heldout targets and conditioning"
        )
    windows, targets, available = (
        val_windows[ok],
        targets[ok],
        val_available[ok],
    )
    n = min(args.probe_windows, len(windows))
    idx = np.sort(probe_rng.choice(len(windows), size=n, replace=False))
    return Probe(windows[idx], targets[idx], available[idx]), kind


def build_probe(
    args,
    *,
    val_windows,
    val_available,
    train_available,
    val_v,
    normalizer,
    hidden_time,
    n_train,
    n_val,
    n_channels,
    base_lengths,
    natural_missing,
    artificial_pattern,
    observed,
    shared_channels,
) -> tuple[Probe, str]:
    """Build a fixed probe for bandit rewards.

    ``--bandit-probe``:
    - ``auto``: natural → SSL historical; synthetic → densify base holes
    - ``densify``: dense GT + base-missing targets (needs dense truth)
    - ``ssl_heldout``: hide observed cells (aligned with ``ssl_*`` eval)
    """
    probe_task = str(getattr(args, "bandit_probe", "auto") or "auto")
    if probe_task not in {"auto", "densify", "ssl_heldout"}:
        raise ValueError(f"unknown bandit probe {probe_task!r}")

    use_ssl = probe_task == "ssl_heldout" or (
        probe_task == "auto" and natural_missing
    )
    if use_ssl:
        kind = (
            "natural_historical"
            if natural_missing and probe_task == "auto"
            else f"ssl_heldout_{getattr(args, 'probe_ssl_style', 'historical')}"
        )
        return _ssl_heldout_probe(
            args=args,
            val_windows=val_windows,
            val_available=val_available,
            train_available=train_available,
            base_lengths=base_lengths,
            shared_channels=shared_channels,
            kind=kind,
        )

    if natural_missing:
        raise ValueError("--bandit-probe densify requires dense ground truth")

    dense = make_windows(
        normalizer.transform(val_v),
        window_length=args.window_length,
        stride=args.stride,
    )
    if artificial_pattern:
        targets = selfsup.windowed_available(
            (~observed)[:, n_train : n_train + n_val],
            window=args.window_length,
            stride=args.stride,
        )
        kind = "pattern_base_densify"
    else:
        targets = windowed_masks(
            hidden_time[n_train : n_train + n_val],
            window=args.window_length,
            stride=args.stride,
            channels=n_channels,
        )
        kind = "base_missing_dense"
    ok = targets.any(axis=(1, 2)) & (~targets).any(axis=(1, 2))
    if not ok.any():
        raise ValueError(
            "No validation windows with both base-missing and observed cells"
        )
    dense, targets = dense[ok], targets[ok]
    n = min(args.probe_windows, len(dense))
    probe_rng = np.random.default_rng([args.seed, 3])
    idx = np.sort(probe_rng.choice(len(dense), size=n, replace=False))
    availability = np.ones_like(targets[idx], dtype=bool)
    return Probe(dense[idx], targets[idx], availability), kind


def add_base_crps(
    results: dict,
    imputed_path: Path,
    *,
    dense_n,
    observed,
    test_start: int,
) -> dict[str, float | int]:
    """Add ``base_{all,test}_{csdi,linear}_crps`` vs dense ground truth.

    Same keys as the ``--impute-only`` path (``score_imputation``). Uses the CSDI
    draws and linear fill that ``run_imputation_and_forecast`` saved to
    ``imputed_path``. ``dense_n`` is the fully observed series (normalized);
    scoring is on the base-missing cells ``~observed``.
    """
    with np.load(imputed_path, allow_pickle=False) as payload:
        draws, linear = payload["draws_norm"], payload["linear_norm"]
    truth = np.asarray(dense_n, dtype=np.float64)
    hidden = ~np.asarray(observed, dtype=bool)
    test = np.zeros(hidden.shape, dtype=bool)
    test[:, test_start:] = True
    added: dict[str, float | int] = {}
    for region, mask in (("all", hidden), ("test", hidden & test)):
        if not mask.any():
            continue
        added[f"base_{region}_csdi_crps"] = float(crps(draws[None], truth, mask=mask))
        added[f"base_{region}_linear_crps"] = float(
            crps(linear[:, None], truth, mask=mask)
        )
        added[f"base_{region}_n_cells"] = int(mask.sum())
    results["imputation"].update(added)
    return added


def score_imputation(
    args,
    sampler,
    *,
    values,
    full_n,
    observed,
    hidden_time,
    normalizer,
    meta,
    ssl_eval,
    natural_missing,
    dense_n,
    score_base,
    test_start,
) -> dict:
    """Impute the series and report CRPS (normalized units), no forecasting.

    - ``base``: base-missing cells vs dense truth (synthetic / mixed),
    - ``heldout``: the dataset's ``eval_mask`` cells vs ground truth (AQI-36),
    - ``ssl``: observed cells hidden by ``ssl_eval``, re-imputed and scored.

    Each is reported over the whole series and over the test split only, for
    CSDI draws and a linear-interpolation baseline.
    """
    n_channels = full_n.shape[2]
    base_hidden = (
        expand_mask(hidden_time, batch=1, channels=n_channels)
        if np.ndim(hidden_time) == 1
        else np.asarray(hidden_time, dtype=bool)
    )
    truth = np.asarray(dense_n, dtype=np.float64)
    test = np.zeros(observed.shape, dtype=bool)
    test[:, test_start:] = True
    LOGGER.info("Imputing full series with %d CSDI draws", args.n_samples)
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
    linear = linear_fill(np.where(observed, full_n, 0.0), ~observed)
    imputation: dict[str, float | int] = {}

    def score(name, csdi_draws, linear_fill_values, truth_values, mask):
        for region, region_mask in (("all", mask), ("test", mask & test)):
            if not region_mask.any():
                continue
            key = f"{name}_{region}"
            imputation[f"{key}_csdi_crps"] = float(
                crps(csdi_draws[None], truth_values, mask=region_mask)
            )
            imputation[f"{key}_linear_crps"] = float(
                crps(linear_fill_values[:, None], truth_values, mask=region_mask)
            )
            imputation[f"{key}_n_cells"] = int(region_mask.sum())

    if score_base:
        score("base", draws, linear, truth, ~observed)
    heldout = meta.get("eval_mask")
    if heldout is not None and np.asarray(heldout, dtype=bool).any():
        score(
            "heldout",
            draws,
            linear,
            truth,
            np.asarray(heldout, dtype=bool),
        )

    ssl_targets = np.asarray(ssl_eval, dtype=bool)
    ssl_draws, _ = impute_series(
        full_n,
        sampler,
        hidden_time=base_hidden | ssl_targets,
        window=args.window_length,
        stride=args.impute_stride,
        n_samples=args.n_samples,
        seed=args.seed + 31,
        combine=getattr(args, "window_combine", "central"),
    )
    ssl_linear = linear_fill(
        np.where(observed & ~ssl_targets, full_n, 0.0), ~observed | ssl_targets
    )
    score("ssl", ssl_draws, ssl_linear, truth, ssl_targets)
    imputation.update(imputation_skip_summary(impute_stats))

    np.savez_compressed(
        args.output / "imputed.npz",
        draws_norm=draws,
        ssl_draws_norm=ssl_draws,
        target_norm=truth,
        observed=observed,
        ssl_targets=ssl_targets,
        mean=normalizer.mean,
        std=normalizer.std,
    )
    return {
        "protocol": "selfsup_impute_only",
        "mask_strategy": args.mask_strategy,
        "observed_fraction": float(observed.mean()),
        "natural_missing": bool(natural_missing),
        "score_base": bool(score_base),
        "imputation": imputation,
        "meta": {k: v for k, v in meta.items() if k not in {"observed", "eval_mask"}},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(torch.__version__),
        },
        "args": vars(args),
    }


def plot_history(history: list[dict], path: Path) -> None:
    if not history:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        LOGGER.warning("matplotlib unavailable; skipping %s", path)
        return
    steps = [row["step"] for row in history]
    panels = [
        ("arm", "discrete arm index"),
        ("rate", "mask rate (NaN=uniform)"),
        ("historical_prob", "historical probability"),
        ("probe_loss", "probe loss"),
        ("forecast_loss", "forecast probe MAE (imputed context)"),
        ("iscore_loss", "I-Score loss (-DR I-Score)"),
        ("progress", "probe progress"),
        ("reward", "bandit reward"),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 15), sharex=True)
    explored = np.array([row["explored"] for row in history])
    for ax, (key, label) in zip(axes, panels, strict=True):
        ys = np.array([np.nan if row.get(key) is None else row[key] for row in history])
        ax.plot(steps, ys, color="0.7", lw=0.8)
        ax.scatter(np.array(steps)[~explored], ys[~explored], s=8, label="Thompson")
        ax.scatter(
            np.array(steps)[explored],
            ys[explored],
            s=8,
            label="random (warm-up / floor)",
        )
        ax.set_ylabel(label)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("optimizer step")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def even_mix_menu(args) -> tuple:
    """Arms for ``--mask-strategy even_mix``, cut to ``--menu-families`` if set."""
    menu = arm_menu(
        args.arm_set,
        rates=tuple(args.discrete_rates),
        include_uniform=args.include_uniform_arm,
    )
    if args.menu_families:
        menu = only_families(menu, args.menu_families)
    return menu


def curriculum_late_menu(args) -> tuple:
    """Arms for the second phase of an even-mix curriculum."""
    menu = arm_menu(
        args.arm_set,
        rates=tuple(args.discrete_rates),
        include_uniform=args.include_uniform_arm,
    )
    return only_families(menu, args.curriculum_late_families)


def build_seeded_imputer(n_channels: int, args):
    """Build the imputer; with --reseed-before-model, from a fresh torch seed.

    Building the Chronos or I-Score probe (bandit runs, --probe-log-every)
    draws from torch's global generator before the model exists, so without
    this a probed run starts from different weights than an unprobed one with
    the same seed. Reseeding here gives every arm the same initial weights.
    """
    if args.reseed_before_model:
        torch.manual_seed(args.seed)
    return selfsup.build_imputer(n_channels, args)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], add_help=False
    )
    parser.add_argument(
        "--mask-strategy",
        choices=(
            "bandit",
            "even_mix",
            "uniform",
            "fixed",
            "replay",
            "pristi_point",
            "pristi_block",
            "pristi_hybrid",
        ),
        default="bandit",
        help=(
            "SSL target curriculum: bandit / even_mix (per-window uniform draw "
            "over the bandit arm menu) / CSDI-uniform / fixed Bernoulli / "
            "replay, or PriSTI paper point/block/hybrid"
        ),
    )
    parser.add_argument(
        "--pristi-hybrid-historical-prob",
        type=float,
        default=0.0,
        help=(
            "With --mask-strategy pristi_hybrid: chance the non-point half uses "
            "historical missingness (else block). 0≈traffic-block, 1≈AQI"
        ),
    )
    parser.add_argument(
        "--bandit-probe",
        choices=("auto", "densify", "ssl_heldout"),
        default="auto",
        help=(
            "Bandit reward probe: auto (densify on synthetic / SSL on natural), "
            "densify (base holes vs dense GT), or ssl_heldout (hide observed cells)"
        ),
    )
    parser.add_argument(
        "--probe-ssl-style",
        choices=("historical", "pristi_hybrid", "point", "bernoulli"),
        default="historical",
        help="Target family for --bandit-probe ssl_heldout (default historical)",
    )
    parser.add_argument(
        "--fixed-rate",
        type=float,
        default=0.5,
        help="Bernoulli hide rate when --mask-strategy fixed",
    )
    parser.add_argument(
        "--replay-schedule",
        type=Path,
        default=None,
        help="Prior bandit results.json whose ssl_masks.history to replay",
    )
    parser.add_argument(
        "--burst-batches",
        type=int,
        default=200,
        help="Optimizer steps per arm before scoring absolute probe loss",
    )
    parser.add_argument(
        "--reward-mode",
        choices=(
            "probe_loss",
            "probe_progress",
            "grad_alignment",
            "forecast_probe",
            "forecast_loss",
            "iscore_loss",
            "ssl_impute_loss",
        ),
        default="probe_loss",
        help=(
            "Bandit reward: -probe_loss (default), relative drop, grad cosine, "
            "mix of probe loss + tiny local-impute seasonal-naive forecast MAE, "
            "or forecast_loss: Chronos-2 (trained once, full weights, no LoRA, "
            "on the sparse train split) forecast gain from adding current CSDI "
            "imputations to the "
            "sparse context (uses --chronos-* flags; --skip-finetune = zero-shot)"
        ),
    )
    parser.add_argument(
        "--ssl-probe-windows",
        type=int,
        default=64,
        help=(
            "With --reward-mode ssl_impute_loss: max sparse validation windows in "
            "the probe (each is imputed by full DDPM sampling every burst)"
        ),
    )
    parser.add_argument(
        "--ssl-probe-draws",
        type=int,
        default=2,
        help="With --reward-mode ssl_impute_loss: CSDI draws per probe window",
    )
    parser.add_argument(
        "--iscore-draws",
        type=int,
        default=4,
        help="With --reward-mode iscore_loss: CSDI draws per base hole (>= 2)",
    )
    parser.add_argument(
        "--iscore-channels",
        type=int,
        default=0,
        help="I-Score probe channels (random subset; 0 = all channels)",
    )
    parser.add_argument(
        "--iscore-lags",
        type=str,
        default="0,1,3,6",
        help="Comma-separated hour lags defining each spatiotemporal patch",
    )
    parser.add_argument(
        "--iscore-stride",
        type=int,
        default=2,
        help="Hours between I-Score patch starts",
    )
    parser.add_argument(
        "--iscore-projections",
        type=int,
        default=20,
        help="Random variable projections per pattern in the I-Score",
    )
    parser.add_argument(
        "--iscore-trees",
        type=int,
        default=5,
        help="Trees per probability forest in the I-Score",
    )
    parser.add_argument(
        "--iscore-min-node-size",
        type=int,
        default=10,
        help="Minimum forest leaf size in the I-Score",
    )
    parser.add_argument(
        "--iscore-max-proj-dim",
        type=int,
        default=6,
        help="Maximum variables per I-Score projection",
    )
    parser.add_argument(
        "--iscore-max-patterns",
        type=int,
        default=8,
        help="Missingness patterns kept in the I-Score (rarer ones are pooled)",
    )
    parser.add_argument(
        "--forecast-weight",
        type=float,
        default=0.5,
        help="With --reward-mode forecast_probe: weight on forecast MAE in [0, 1]",
    )
    parser.add_argument(
        "--forecast-probe-origins",
        type=int,
        default=3,
        help="Number of fixed validation origins in the tiny forecast probe",
    )
    parser.add_argument(
        "--forecast-probe-channels",
        type=int,
        default=4,
        help="Number of channels scored in the tiny forecast probe",
    )
    parser.add_argument(
        "--forecast-horizon",
        type=int,
        default=None,
        help="Forecast probe horizon (defaults to preset --horizon)",
    )
    parser.add_argument(
        "--alignment-last-params",
        type=int,
        default=0,
        help="If >0, cosine only over the last N parameter tensors (0=all)",
    )
    parser.add_argument(
        "--arm-set",
        choices=("family", "rates", "pristi", "combined"),
        default=None,
        help=(
            "Arm menu for bandit / even_mix / replay: CSDI-style families, "
            "legacy Bernoulli rates, PriSTI paper point/block/hybrid, or "
            "combined family∪PriSTI. Default: combined for --imputer pristi "
            "on bandit/replay, else family"
        ),
    )
    parser.add_argument(
        "--menu-families",
        nargs="+",
        choices=MASK_FAMILIES,
        default=None,
        help=(
            "With --mask-strategy even_mix, draw only from these families of the "
            "arm menu (one family = train on that family alone)"
        ),
    )
    parser.add_argument(
        "--curriculum-late-families",
        nargs="+",
        choices=MASK_FAMILIES,
        default=None,
        help=(
            "With --mask-strategy even_mix: after --curriculum-switch of training, "
            "draw only from these families (before it, from --menu-families or "
            "the full menu). Off by default"
        ),
    )
    parser.add_argument(
        "--curriculum-switch",
        type=float,
        default=0.5,
        help="Fraction of optimizer steps before the curriculum's second phase",
    )
    parser.add_argument(
        "--reseed-before-model",
        action="store_true",
        help=(
            "Reseed torch with --seed just before building the imputer, so probed "
            "and unprobed runs with one seed start from the same weights. Off by "
            "default so earlier runs reproduce"
        ),
    )
    parser.add_argument(
        "--discrete-rates",
        type=float,
        nargs="+",
        default=list(DEFAULT_DISCRETE_RATES),
        help="Bernoulli rates when --arm-set rates",
    )
    parser.add_argument(
        "--include-uniform-arm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --arm-set rates, include CSDI uniform as an arm",
    )
    parser.add_argument(
        "--prefer-uniform-prior",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start Thompson with a prior favoring the CSDI-uniform arm",
    )
    parser.add_argument(
        "--uniform-prior-strength",
        type=float,
        default=2.0,
        help="Pseudo-count strength on the uniform arm when prefer-uniform-prior",
    )
    parser.add_argument(
        "--uniform-prior-advantage",
        type=float,
        default=0.02,
        help="Prior mean advantage of uniform vs other arms (reward units)",
    )
    parser.add_argument("--discount", type=float, default=0.95)
    parser.add_argument("--floor", type=float, default=0.1)
    parser.add_argument(
        "--prior-mode",
        choices=PRIOR_MODES,
        default="informed",
        help=(
            "Thompson prior: 'informed' (legacy; favors the preferred family) or "
            "'flat' (no favorite; every arm's prior mean is the pooled mean of all "
            "rewards seen so far, warmup included, with --flat-prior-strength)"
        ),
    )
    parser.add_argument(
        "--flat-prior-strength",
        type=float,
        default=1.0,
        help="Pseudo-count per arm under --prior-mode flat (default 1)",
    )
    parser.add_argument(
        "--bandit-noise",
        type=float,
        default=0.05,
        help=(
            "Thompson sampling variance (reward units squared). Ignored once "
            "--auto-noise has two rewards to estimate it from"
        ),
    )
    parser.add_argument(
        "--auto-noise",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Set the Thompson variance from the pooled variance of observed rewards",
    )
    parser.add_argument(
        "--reward-transform",
        choices=REWARD_TRANSFORMS,
        default="none",
        help=(
            "'delta' credits each burst with the change in its score since the "
            "previous burst, removing the training-progress trend; 'level' credits "
            "how far its score lands above a straight-line trend through the "
            "previous --trend-window bursts (earlier bursts only)"
        ),
    )
    parser.add_argument(
        "--probe-log-every",
        type=int,
        default=0,
        help=(
            "Record the bandit's Chronos probe score every N optimizer steps in "
            "any run (results.json training_curves.probe_log); 0 = off. "
            "Recording only: random state is restored, so training is unchanged"
        ),
    )
    parser.add_argument(
        "--trend-window",
        type=int,
        default=8,
        help="Earlier bursts in the --reward-transform level trend (default 8)",
    )
    parser.add_argument(
        "--pool-after-warmup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Keep warmup rewards out of the pooled prior mean and --auto-noise "
            "variance (default off, which reproduces earlier runs)"
        ),
    )
    parser.add_argument(
        "--forecast-probe-draws",
        type=int,
        default=1,
        help=(
            "CSDI draws per context in the Chronos reward probe; the probe "
            "forecasts from their median (filled from the context alone)"
        ),
    )
    parser.add_argument(
        "--probe-finetune",
        choices=("auto", "yes", "no"),
        default="auto",
        help=(
            "Fine-tune the Chronos reward probe? 'auto' (default) matches the "
            "final evaluation, so the bandit optimizes the forecaster it is "
            "scored with"
        ),
    )
    parser.add_argument(
        "--allow-stale-checkpoint",
        action="store_true",
        help=(
            "Load an existing csdi.pt even if it was trained with different "
            "settings or code (otherwise refused)"
        ),
    )
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--probe-windows", type=int, default=256)
    parser.add_argument(
        "--easiness-penalty",
        type=float,
        default=0.0,
        help="Optional subtract λ·(1−rate) from the probe/alignment score",
    )
    parser.add_argument(
        "--ssl-min-conditioning-frac",
        type=float,
        default=None,
        help=(
            "Floor on fraction of observed cells kept as conditioning after "
            "historical SSL eval (default: 1 - --ssl-mask-rate). Prevents "
            "seed-dependent over-masking."
        ),
    )
    parser.add_argument(
        "--ssl-historical-draws",
        type=int,
        default=8,
        help="Max historical donor/shift redraws before hard-capping SSL eval",
    )
    parser.add_argument(
        "--impute-only",
        action="store_true",
        help="Skip Chronos-2; only score imputation CRPS",
    )
    ours, rest = parser.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        parser.print_help()
        print("\nPlus all self-sup runner flags:\n")
    args = selfsup.parse_args(rest)
    if ours.burst_batches < 1 or ours.probe_windows < 1:
        parser.error("--burst-batches and --probe-windows must be positive")
    if not 0.0 < ours.discount <= 1.0:
        parser.error("--discount must be in (0, 1]")
    if not 0.0 <= ours.floor <= 1.0 or not 0.0 <= ours.warmup_fraction < 1.0:
        parser.error("--floor must be in [0, 1] and --warmup-fraction in [0, 1)")
    if not ours.discrete_rates or any(
        not 0.0 < float(r) < 1.0 for r in ours.discrete_rates
    ):
        parser.error("--discrete-rates must be nonempty values in (0, 1)")
    if not np.isfinite(ours.easiness_penalty) or ours.easiness_penalty < 0:
        parser.error("--easiness-penalty must be finite and nonnegative")
    if ours.alignment_last_params < 0:
        parser.error("--alignment-last-params must be nonnegative")
    if not 0.0 <= ours.forecast_weight <= 1.0:
        parser.error("--forecast-weight must be in [0, 1]")
    if ours.forecast_probe_origins < 1 or ours.forecast_probe_channels < 1:
        parser.error("--forecast-probe-origins/channels must be positive")
    if ours.forecast_horizon is not None and ours.forecast_horizon < 1:
        parser.error("--forecast-horizon must be positive")
    if ours.uniform_prior_strength <= 0:
        parser.error("--uniform-prior-strength must be positive")
    if ours.flat_prior_strength <= 0 or ours.bandit_noise <= 0:
        parser.error("--flat-prior-strength and --bandit-noise must be positive")
    if ours.forecast_probe_draws < 1:
        parser.error("--forecast-probe-draws must be positive")
    if ours.ssl_probe_windows < 1 or ours.ssl_probe_draws < 1:
        parser.error("--ssl-probe-windows and --ssl-probe-draws must be positive")
    if ours.iscore_draws < 2:
        parser.error("--iscore-draws must be at least 2")
    if (
        ours.iscore_channels < 0
        or ours.iscore_stride < 1
        or ours.iscore_projections < 1
        or ours.iscore_trees < 1
        or ours.iscore_min_node_size < 1
        or ours.iscore_max_proj_dim < 1
        or ours.iscore_max_patterns < 1
    ):
        parser.error("--iscore-* counts, stride and sizes must be positive")
    try:
        iscore_lags = [int(x) for x in ours.iscore_lags.split(",") if x.strip()]
    except ValueError:
        parser.error("--iscore-lags must be comma-separated integers")
    if not iscore_lags or min(iscore_lags) < 0:
        parser.error("--iscore-lags must be nonempty nonnegative integers")
    if ours.reward_transform in ("delta", "level") and ours.reward_mode in (
        "grad_alignment",
        "probe_progress",
    ):
        parser.error(
            f"--reward-transform {ours.reward_transform} is meaningless for "
            f"{ours.reward_mode}"
        )
    if ours.probe_log_every < 0:
        parser.error("--probe-log-every must be nonnegative")
    if ours.trend_window < 2:
        parser.error("--trend-window must be at least 2")
    if not 0.0 < ours.fixed_rate < 1.0:
        parser.error("--fixed-rate must be in (0, 1)")
    if ours.ssl_min_conditioning_frac is not None and not (
        0.0 <= float(ours.ssl_min_conditioning_frac) < 1.0
    ):
        parser.error("--ssl-min-conditioning-frac must be in [0, 1)")
    if ours.ssl_historical_draws < 1:
        parser.error("--ssl-historical-draws must be positive")
    if ours.mask_strategy == "replay":
        if ours.replay_schedule is None:
            parser.error("--mask-strategy replay requires --replay-schedule")
        if not Path(ours.replay_schedule).is_file():
            parser.error(f"--replay-schedule not found: {ours.replay_schedule}")
    elif ours.replay_schedule is not None:
        parser.error("--replay-schedule is only valid with --mask-strategy replay")
    if not 0.0 <= float(ours.pristi_hybrid_historical_prob) <= 1.0:
        parser.error("--pristi-hybrid-historical-prob must be in [0, 1]")
    for key, value in vars(ours).items():
        setattr(args, key, value)
    # Default arm menu: combined (family∪PriSTI) for PriSTI bandit, else family.
    # Explicit --arm-set family|pristi|… is always respected (no silent override).
    if args.arm_set is None:
        if (
            getattr(args, "imputer", "csdi") == "pristi"
            and args.mask_strategy in ("bandit", "replay", "even_mix")
        ):
            args.arm_set = "combined"
        else:
            args.arm_set = "family"
    if args.menu_families is not None:
        if args.mask_strategy != "even_mix":
            parser.error("--menu-families is only valid with --mask-strategy even_mix")
        try:
            even_mix_menu(args)
        except ValueError as exc:
            parser.error(f"--menu-families: {exc} (--arm-set {args.arm_set})")
    if args.curriculum_late_families is not None:
        if args.mask_strategy != "even_mix":
            parser.error(
                "--curriculum-late-families is only valid with --mask-strategy even_mix"
            )
        if not 0.0 < float(args.curriculum_switch) < 1.0:
            parser.error("--curriculum-switch must be in (0, 1)")
        try:
            curriculum_late_menu(args)
        except ValueError as exc:
            parser.error(
                f"--curriculum-late-families: {exc} (--arm-set {args.arm_set})"
            )
    return args


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
