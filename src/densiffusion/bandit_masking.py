"""Self-supervised CSDI masks chosen online by a discounted discrete bandit.

Every ``burst_batches`` optimizer steps the bandit scores the current arm and
picks the next mask setting. Default arms are mask *families* (Bernoulli, CSDI-uniform, gap, historical,
and CSDI mix = random↔historical) so training can match a natural-missing
probe. A rate-only menu remains available via ``DiscreteRateBandit``.

Default reward is absolute probe quality ``-probe_loss``.
``reward_mode="probe_progress"`` uses relative drop; ``grad_alignment`` uses
train–probe gradient cosine; ``forecast_probe`` mixes densify/SSL probe loss
with a tiny local-impute → seasonal-naive forecast MAE; ``forecast_loss`` is
that forecast MAE alone (no SSL probe mix). An optional
``easiness_penalty * (1 - rate)`` can be subtracted. Arm values are tracked
with discounted means; Thompson sampling picks the next arm, with probability
``floor`` of uniform exploration.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import Tensor, nn

from densiffusion.conditioning import prepare_availability
from densiffusion.contracts import Array, Mask, validate_array
from densiffusion.fx import seasonal_naive_forecast
from densiffusion.metrics import crps
from densiffusion.objectives import DenoisingBatch, Objective, noise_mse
from densiffusion.pipeline import impute
from densiffusion.samplers import DDPMSampler
from densiffusion.training import TrainingConfig

logger = logging.getLogger(__name__)

POLICY_DIMS = 1
DEFAULT_DISCRETE_RATES = (0.1, 0.25, 0.5, 0.75, 0.9)
# CSDI-style families plus PriSTI paper point / block / hybrid.
MASK_FAMILIES = (
    "bernoulli",
    "uniform",
    "gap",
    "historical",
    "mix",
    "point",
    "block",
    "pristi_hybrid",
)
_RATELESS_FAMILIES = frozenset({"uniform", "point", "block", "pristi_hybrid"})


@dataclass(frozen=True)
class MaskArm:
    """One discrete bandit arm: a mask family plus optional rate knobs."""

    family: str
    rate: float | None = 0.5
    historical_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.family not in MASK_FAMILIES:
            raise ValueError(f"family must be one of {MASK_FAMILIES}")
        if self.family in _RATELESS_FAMILIES:
            if self.rate is not None:
                raise ValueError(f"{self.family} arms must set rate=None")
        elif self.rate is None or not 0.0 < float(self.rate) < 1.0:
            raise ValueError("rate-based arms need rate in (0, 1)")
        if not 0.0 <= float(self.historical_prob) <= 1.0:
            raise ValueError("historical_prob must be in [0, 1]")


DEFAULT_FAMILY_ARMS: tuple[MaskArm, ...] = (
    MaskArm("bernoulli", rate=0.5),
    MaskArm("uniform", rate=None),
    MaskArm("gap", rate=0.5, historical_prob=0.0),
    MaskArm("historical", rate=0.5, historical_prob=1.0),
    # CSDI mix: per window, historical_prob chance historical else random.
    MaskArm("mix", rate=0.5, historical_prob=0.5),
)
# PriSTI paper curriculum as discrete arms (Liu et al., ICDE 2023).
DEFAULT_PRISTI_ARMS: tuple[MaskArm, ...] = (
    MaskArm("point", rate=None),
    MaskArm("block", rate=None),
    MaskArm("pristi_hybrid", rate=None, historical_prob=0.0),  # alt = block
    MaskArm("pristi_hybrid", rate=None, historical_prob=1.0),  # alt = historical
)
# CSDI-style families plus PriSTI paper arms (for PriSTI densify+SSL tradeoffs).
DEFAULT_COMBINED_ARMS: tuple[MaskArm, ...] = (
    *DEFAULT_FAMILY_ARMS,
    *DEFAULT_PRISTI_ARMS,
)


def rate_arms(
    rates: Sequence[float] = DEFAULT_DISCRETE_RATES, *, include_uniform: bool = True
) -> tuple[MaskArm, ...]:
    """Bernoulli-rate menu used by the legacy rate-only bandit."""
    arms = tuple(MaskArm("bernoulli", rate=float(r)) for r in rates)
    if include_uniform:
        arms = (*arms, MaskArm("uniform", rate=None))
    return arms


def arm_menu(
    arm_set: str = "family",
    *,
    rates: Sequence[float] = DEFAULT_DISCRETE_RATES,
    include_uniform: bool = True,
) -> tuple[MaskArm, ...]:
    """Return the discrete arm menu used by bandit / even_mix for ``arm_set``."""
    if arm_set == "family":
        return DEFAULT_FAMILY_ARMS
    if arm_set == "pristi":
        return DEFAULT_PRISTI_ARMS
    if arm_set == "combined":
        return DEFAULT_COMBINED_ARMS
    if arm_set == "rates":
        return rate_arms(rates, include_uniform=include_uniform)
    raise ValueError(f"unknown arm_set {arm_set!r}")


def only_families(
    arms: Sequence[MaskArm], families: Sequence[str]
) -> tuple[MaskArm, ...]:
    """Keep the arms of ``arms`` whose family is in ``families``, in menu order.

    Used to train on one family alone (``--menu-families gap``) with the same
    arm settings the bandit and even mix use.
    """
    wanted = set(families)
    if not wanted:
        raise ValueError("families must be nonempty")
    missing = sorted(wanted - {arm.family for arm in arms})
    if missing:
        raise ValueError(f"families {missing} are not on this menu")
    return tuple(arm for arm in arms if arm.family in wanted)


def pick_arm(
    arms: Sequence[MaskArm],
    rng: np.random.Generator | int,
) -> tuple[int, MaskArm]:
    """Draw one arm uniformly from ``arms``."""
    if len(arms) == 0:
        raise ValueError("arms must be nonempty")
    generator = np.random.default_rng(rng)
    index = int(generator.integers(0, len(arms)))
    return index, arms[index]


def arm_theta(arm: MaskArm, index: int = 0) -> dict:
    """Serialize a ``MaskArm`` into the controller / results theta dict."""
    uniform = arm.family == "uniform"
    return {
        "arm": int(index),
        "family": arm.family,
        "rate": None if uniform or arm.family in _RATELESS_FAMILIES else arm.rate,
        "historical_prob": float(arm.historical_prob),
        "uniform": uniform,
    }


def sample_with_arm(
    masks: MaskSampler,
    arm: MaskArm,
    indices: np.ndarray,
    rng: np.random.Generator,
    lengths: np.ndarray | None = None,
) -> np.ndarray:
    """Draw SSL targets for ``indices`` using a single fixed ``MaskArm``."""
    if arm.family == "uniform":
        return masks.uniform(indices, rng)
    if arm.family == "point":
        return masks.point(indices, rng)
    if arm.family == "block":
        return masks.block(indices, rng)
    if arm.family == "pristi_hybrid":
        return masks.pristi_hybrid(
            indices, rng, historical_prob=float(arm.historical_prob)
        )
    rate = float(arm.rate)
    if arm.family == "bernoulli":
        return masks.bernoulli(indices, rng, rate=rate)
    if arm.family == "mix":
        # CSDI mix (paper §4.3): random ↔ historical, not gap ↔ historical.
        return masks.mix(
            indices, rng, historical_prob=float(arm.historical_prob)
        )
    hist = float(arm.historical_prob)
    if arm.family == "gap":
        hist = 0.0
    elif arm.family == "historical":
        hist = 1.0
    else:
        raise ValueError(f"unknown mask family {arm.family!r}")
    gap_lengths = (
        np.asarray(lengths, dtype=np.int64)
        if lengths is not None and np.asarray(lengths).size
        else np.array([1], dtype=np.int64)
    )
    return masks.sample(
        indices,
        rng,
        rate=rate,
        lengths=gap_lengths,
        historical_prob=hist,
    )


def sample_even_mix(
    masks: MaskSampler,
    arms: Sequence[MaskArm],
    indices: np.ndarray,
    rng: np.random.Generator,
    lengths: np.ndarray | None = None,
) -> np.ndarray:
    """Draw SSL targets by picking a fresh arm uniformly for each window."""
    if len(arms) == 0:
        raise ValueError("arms must be nonempty")
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return np.zeros((0, *masks.availability.shape[1:]), dtype=bool)
    choices = rng.integers(0, len(arms), size=len(indices))
    out = np.zeros((len(indices), *masks.availability.shape[1:]), dtype=bool)
    for arm_index in np.unique(choices):
        rows = np.flatnonzero(choices == arm_index)
        out[rows] = sample_with_arm(
            masks, arms[int(arm_index)], indices[rows], rng, lengths
        )
    return out


class CurriculumSampler:
    """Even mix over ``early`` arms until ``switch_step``, then over ``late`` arms.

    Each call draws one training batch, so the call count is the optimizer
    step. Arms are drawn per window, as in :func:`sample_even_mix`.
    """

    def __init__(
        self,
        masks: MaskSampler,
        early: Sequence[MaskArm],
        late: Sequence[MaskArm],
        switch_step: int,
        lengths: np.ndarray | None = None,
    ) -> None:
        if len(early) == 0 or len(late) == 0:
            raise ValueError("early and late arms must be nonempty")
        if switch_step < 0:
            raise ValueError("switch_step must be nonnegative")
        self.masks = masks
        self.early = tuple(early)
        self.late = tuple(late)
        self.switch_step = int(switch_step)
        self.lengths = lengths
        self.step = 0

    def arms_now(self) -> tuple[MaskArm, ...]:
        return self.early if self.step < self.switch_step else self.late

    def __call__(self, indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        arms = self.arms_now()
        self.step += 1
        return sample_even_mix(self.masks, arms, indices, rng, self.lengths)


def family_arm_index(arms: Sequence[MaskArm], family: str) -> int | None:
    """First index of an arm with the given family, if present."""
    for index, arm in enumerate(arms):
        if arm.family == family:
            return int(index)
    return None


def uniform_arm_index(arms: Sequence[MaskArm]) -> int | None:
    """Index of the CSDI-uniform arm, if present."""
    return family_arm_index(arms, "uniform")


def load_replay_schedule(path: Path | str) -> tuple[dict, ...]:
    """Load an ordered arm schedule from a prior bandit ``results.json``.

    Uses ``ssl_masks.history`` in burst order: entry ``i`` is the arm that was
    active for the burst ending at ``history[i]["step"]``. Replay advances one
    entry per ``burst_batches`` optimizer steps and holds the last arm if
    training outlasts the schedule.
    """
    path = Path(path)
    payload = json.loads(path.read_text())
    history = payload.get("ssl_masks", {}).get("history")
    if not history:
        raise ValueError(f"no ssl_masks.history in {path}")
    schedule: list[dict] = []
    for index, row in enumerate(history):
        if not isinstance(row, dict):
            raise ValueError(f"history[{index}] must be an object")
        for key in ("arm", "family", "uniform"):
            if key not in row:
                raise ValueError(f"history[{index}] missing {key!r}")
        family = str(row["family"])
        if family not in MASK_FAMILIES:
            raise ValueError(f"history[{index}] unknown family {family!r}")
        uniform = bool(row["uniform"]) or family == "uniform"
        rate = row.get("rate")
        if family in _RATELESS_FAMILIES or uniform:
            rate = None
        elif rate is None or not 0.0 < float(rate) < 1.0:
            raise ValueError(f"history[{index}] needs rate in (0, 1)")
        else:
            rate = float(rate)
        hist = float(row.get("historical_prob", 0.0))
        if not 0.0 <= hist <= 1.0:
            raise ValueError(f"history[{index}] historical_prob must be in [0, 1]")
        schedule.append(
            {
                "arm": int(row["arm"]),
                "family": family,
                "rate": rate,
                "historical_prob": hist,
                "uniform": uniform or family == "uniform",
            }
        )
    return tuple(schedule)


def informed_uniform_priors(
    arms: Sequence[MaskArm],
    *,
    strength: float = 2.0,
    advantage: float = 0.02,
    other_strength: float = 1.0,
    preferred_family: str = "uniform",
) -> tuple[np.ndarray, np.ndarray]:
    """Prior mean/strength favoring ``preferred_family`` when present.

    Other arms get prior mean ``0`` and ``other_strength``. The preferred arm
    gets prior mean ``advantage`` (>0 looks better under ``-probe_loss``-scale
    rewards once data arrives) and larger ``strength``, so Thompson sampling
    starts on that curriculum and only leaves if other arms earn it.
    """
    n = len(arms)
    if n == 0:
        raise ValueError("arms must be nonempty")
    if strength <= 0 or other_strength <= 0:
        raise ValueError("prior strengths must be positive")
    prior_mean = np.zeros(n, dtype=np.float64)
    prior_strength = np.full(n, float(other_strength), dtype=np.float64)
    index = family_arm_index(arms, preferred_family)
    if index is not None:
        prior_mean[index] = float(advantage)
        prior_strength[index] = float(strength)
    return prior_mean, prior_strength


class MaskSampler:
    """Draw SSL targets inside ``availability`` windows.

    ``availability`` is ``(N, L, C)`` with True where a value exists. Targets
    are available cells, and every window keeps at least one target and one
    conditioning cell. With ``shared_channels``, Bernoulli masks hide whole
    time steps. Gap/historical helpers remain for probes and legacy callers.
    """

    def __init__(
        self,
        availability: np.ndarray,
        *,
        donors: np.ndarray | None = None,
        shared_channels: bool = False,
    ) -> None:
        availability = np.asarray(availability, dtype=bool)
        if availability.ndim != 3:
            raise ValueError("availability must be (windows, time, channels)")
        if (availability.sum(axis=(1, 2)) < 2).any():
            raise ValueError("every window needs at least two available cells")
        donors = availability if donors is None else np.asarray(donors, dtype=bool)
        if (
            donors.ndim != 3
            or donors.shape[1:] != availability.shape[1:]
            or not len(donors)
        ):
            raise ValueError("donors must be nonempty (windows, time, channels)")
        self.availability = availability
        self.donors = donors
        self.shared_channels = bool(shared_channels)

    def bernoulli(
        self, indices: np.ndarray, rng: np.random.Generator, *, rate: float
    ) -> np.ndarray:
        """Hide each available cell independently with fixed probability ``rate``."""
        if not 0.0 < rate < 1.0:
            raise ValueError("rate must be in (0, 1)")
        indices = np.asarray(indices, dtype=np.int64)
        pattern = rng.random(self._shape(len(indices))) < rate
        available = self.availability[indices]
        return _repair(available & pattern, available, rng)

    def uniform(self, indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """CSDI's random strategy: per-window rate ~ U(0, 1), Bernoulli cells."""
        indices = np.asarray(indices, dtype=np.int64)
        rates = rng.random(len(indices))[:, None, None]
        pattern = rng.random(self._shape(len(indices))) < rates
        available = self.availability[indices]
        return _repair(available & pattern, available, rng)

    def point(self, indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """PriSTI point strategy: hide m% of cells with m ~ U[0, 100]."""
        indices = np.asarray(indices, dtype=np.int64)
        rates = rng.random(len(indices))[:, None, None]
        pattern = rng.random(self._shape(len(indices))) < rates
        available = self.availability[indices]
        return _repair(available & pattern, available, rng)

    def block(self, indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """PriSTI block strategy: long per-channel runs + 5% point noise.

        For each channel, with probability ~U(0, 0.15) hide a contiguous run of
        length in ``[L/2, L]``, then OR an independent 5% Bernoulli on available
        cells (Liu et al., ICDE 2023 §IV-D).
        """
        indices = np.asarray(indices, dtype=np.int64)
        available = self.availability[indices]
        n, length, channels = available.shape
        pattern = np.zeros((n, length, channels), dtype=bool)
        for window in range(n):
            for channel in range(channels):
                # Each channel gets a long run with probability p ~ U(0, 0.15).
                if rng.random() >= float(rng.uniform(0.0, 0.15)):
                    continue
                run = int(rng.integers(max(1, length // 2), length + 1))
                start = int(rng.integers(0, max(1, length - run + 1)))
                pattern[window, start : start + run, channel] = True
        pattern |= rng.random((n, length, channels)) < 0.05
        if self.shared_channels:
            shared = pattern.any(axis=-1, keepdims=True)
            pattern = np.broadcast_to(shared, pattern.shape).copy()
        return _repair(available & pattern, available, rng)

    def pristi_hybrid(
        self,
        indices: np.ndarray,
        rng: np.random.Generator,
        *,
        historical_prob: float = 0.0,
    ) -> np.ndarray:
        """PriSTI hybrid: 50% point, else block or historical.

        ``historical_prob`` is the chance the non-point half uses historical
        missingness (else block), matching AQI vs traffic-block curricula.
        """
        if not 0.0 <= historical_prob <= 1.0:
            raise ValueError("historical_prob must be in [0, 1]")
        indices = np.asarray(indices, dtype=np.int64)
        n = len(indices)
        use_point = rng.random(n) < 0.5
        available = self.availability[indices]
        out = np.zeros_like(available, dtype=bool)
        point_idx = np.flatnonzero(use_point)
        other_idx = np.flatnonzero(~use_point)
        if point_idx.size:
            out[point_idx] = self.point(indices[point_idx], rng)
        if other_idx.size:
            use_hist = rng.random(other_idx.size) < historical_prob
            hist_idx = other_idx[use_hist]
            block_idx = other_idx[~use_hist]
            if hist_idx.size:
                hist = self._historical(hist_idx.size, rng)
                if hist.shape[-1] == 1 and available.shape[-1] > 1:
                    hist = np.broadcast_to(
                        hist, (hist_idx.size, *available.shape[1:])
                    ).copy()
                out[hist_idx] = _repair(
                    available[hist_idx] & hist, available[hist_idx], rng
                )
            if block_idx.size:
                out[block_idx] = self.block(indices[block_idx], rng)
        return out

    def mix(
        self,
        indices: np.ndarray,
        rng: np.random.Generator,
        *,
        historical_prob: float = 0.5,
    ) -> np.ndarray:
        """CSDI mix strategy: per window, historical or random (1:1 by default).

        Matches Tashiro et al. §4.3 / Appendix B.2: with probability
        ``historical_prob`` use a donor missingness pattern, otherwise CSDI
        random (per-window rate ~ U(0, 1) Bernoulli). This is *not* gap↔historical.
        """
        if not 0.0 <= historical_prob <= 1.0:
            raise ValueError("historical_prob must be in [0, 1]")
        indices = np.asarray(indices, dtype=np.int64)
        n = len(indices)
        use_history = rng.random(n) < historical_prob
        available = self.availability[indices]
        out = np.zeros_like(available, dtype=bool)
        hist_idx = np.flatnonzero(use_history)
        rand_idx = np.flatnonzero(~use_history)
        if hist_idx.size:
            hist = self._historical(hist_idx.size, rng)
            if hist.shape[-1] == 1 and available.shape[-1] > 1:
                hist = np.broadcast_to(
                    hist, (hist_idx.size, *available.shape[1:])
                ).copy()
            out[hist_idx] = _repair(
                available[hist_idx] & hist, available[hist_idx], rng
            )
        if rand_idx.size:
            out[rand_idx] = self.uniform(indices[rand_idx], rng)
        return out

    def sample(
        self,
        indices: np.ndarray,
        rng: np.random.Generator,
        *,
        rate: float,
        lengths: np.ndarray,
        historical_prob: float,
    ) -> np.ndarray:
        """Gap / historical hides (legacy probe / gap arm path).

        Bandit ``mix`` uses :meth:`mix` (CSDI random↔historical) instead.
        """
        indices = np.asarray(indices, dtype=np.int64)
        n = len(indices)
        gaps = self._gaps(n, rng, rate=rate, lengths=np.asarray(lengths))
        use_history = rng.random(n) < historical_prob
        pattern = np.where(use_history[:, None, None], self._historical(n, rng), gaps)
        available = self.availability[indices]
        return _repair(available & pattern, available, rng)

    def _shape(self, n: int) -> tuple[int, int, int]:
        _, length, channels = self.availability.shape
        return n, length, 1 if self.shared_channels else channels

    def _gaps(
        self, n: int, rng: np.random.Generator, *, rate: float, lengths: np.ndarray
    ) -> np.ndarray:
        shape = self._shape(n)
        start_prob = min(1.0, -np.log1p(-rate) / float(lengths.mean()))
        starts = rng.random(shape) < start_prob
        run = rng.choice(lengths, size=shape)
        time = np.arange(shape[1])[None, :, None]
        reach = np.maximum.accumulate(np.where(starts, time + run, 0), axis=1)
        return reach > time

    def _historical(self, n: int, rng: np.random.Generator) -> np.ndarray:
        windows, length, _ = self.donors.shape
        donors = rng.integers(0, windows, size=n)
        shifts = rng.integers(0, length, size=n)
        time = (np.arange(length)[None, :] - shifts[:, None]) % length
        return ~self.donors[donors[:, None], time]


def _repair(
    targets: np.ndarray, available: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    for window, avail in zip(targets, available, strict=True):
        if not window.any():
            window.flat[rng.choice(np.flatnonzero(avail))] = True
        if not (avail & ~window).any():
            window.flat[rng.choice(np.flatnonzero(window))] = False
    return targets


def cap_targets_to_rate(
    targets: np.ndarray,
    available: np.ndarray,
    *,
    rate: float,
    rng: np.random.Generator | int,
    min_conditioning_frac: float | None = None,
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """Subsample SSL targets so masking cannot wipe out conditioning.

    Enforces both:
    - at most ``rate`` of available cells are targets, and
    - at least ``min_conditioning_frac`` of available cells stay as
      conditioning (default ``1 - rate``).

    Historical SSL eval can otherwise cover ~all observed cells when a donor
    shift aligns with shared block missingness (seed-dependent over-masking).
    """
    if not 0.0 < rate < 1.0:
        raise ValueError("rate must be in (0, 1)")
    if min_conditioning_frac is None:
        min_conditioning_frac = 1.0 - float(rate)
    if not 0.0 <= float(min_conditioning_frac) < 1.0:
        raise ValueError("min_conditioning_frac must be in [0, 1)")
    max_hide = min(float(rate), 1.0 - float(min_conditioning_frac))
    if max_hide <= 0.0:
        raise ValueError("rate and min_conditioning_frac leave no room for targets")

    targets = np.asarray(targets, dtype=bool).copy()
    available = np.asarray(available, dtype=bool)
    if targets.shape != available.shape:
        raise ValueError("targets and available must share a shape")
    generator = np.random.default_rng(rng)
    before = int((targets & available).sum())
    avail_n = int(available.sum())
    capped = False

    def _cap_one(targ: np.ndarray, avail: np.ndarray) -> bool:
        idx = np.flatnonzero(avail & targ)
        n_avail = int(avail.sum())
        if n_avail == 0:
            return False
        budget = int(np.floor(max_hide * n_avail))
        # Keep ≥1 target and ≥1 conditioning cell when possible.
        budget = max(1, min(budget, max(0, n_avail - 1)))
        if idx.size <= budget:
            return False
        drop = generator.choice(idx, size=idx.size - budget, replace=False)
        flat = targ.reshape(-1)
        flat[drop] = False
        return True

    if avail_n:
        if targets.ndim == 3:
            for targ, avail in zip(targets, available, strict=True):
                capped = _cap_one(targ, avail) or capped
        else:
            capped = _cap_one(targets, available) or capped

    targets = _repair(targets, available, generator)
    after = int((targets & available).sum())
    cond = int((available & ~targets).sum())
    info = {
        "capped": bool(capped),
        "targets_before": before,
        "targets_after": after,
        "available": avail_n,
        "conditioning": cond,
        "rate": float(rate),
        "min_conditioning_frac": float(min_conditioning_frac),
        "max_hide": float(max_hide),
        "frac_before": float(before / avail_n) if avail_n else 0.0,
        "frac_after": float(after / avail_n) if avail_n else 0.0,
        "conditioning_frac": float(cond / avail_n) if avail_n else 0.0,
    }
    return targets, info


def sample_capped_historical_ssl(
    masks: MaskSampler,
    indices: np.ndarray,
    *,
    rate: float,
    lengths: np.ndarray,
    rng: np.random.Generator,
    min_conditioning_frac: float | None = None,
    max_draws: int = 8,
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """Historical SSL targets with redraws, then a hard rate/conditioning floor.

    Tries up to ``max_draws`` historical donor/shift draws and keeps the one
    whose hide fraction is closest to ``rate`` without exceeding the
    conditioning floor. Always finishes with :func:`cap_targets_to_rate`.
    """
    if max_draws < 1:
        raise ValueError("max_draws must be positive")
    available = masks.availability[np.asarray(indices, dtype=np.int64)]
    floor = 1.0 - float(rate) if min_conditioning_frac is None else float(
        min_conditioning_frac
    )
    best = None
    best_score = None
    raw_frac = None
    for draw in range(max_draws):
        cand = masks.sample(
            indices,
            rng,
            rate=rate,
            lengths=lengths,
            historical_prob=1.0,
        )
        avail_n = max(int(available.sum()), 1)
        frac = float((cand & available).sum() / avail_n)
        cond_frac = float((available & ~cand).sum() / avail_n)
        # Prefer under the hide cap; among those, closest to target rate.
        over = max(0.0, frac - rate) + max(0.0, floor - cond_frac)
        score = (over, abs(frac - rate))
        if best_score is None or score < best_score:
            best, best_score, raw_frac = cand, score, frac
            if over == 0.0:
                break
    assert best is not None and raw_frac is not None
    capped, info = cap_targets_to_rate(
        best,
        available,
        rate=rate,
        rng=rng,
        min_conditioning_frac=floor,
    )
    info = {
        **info,
        "historical_draws": int(draw + 1),
        "raw_frac_selected": float(raw_frac),
    }
    return capped, info


@dataclass(frozen=True)
class MaskPolicySpace:
    """Map ``u`` in ``[0, 1]`` to a Bernoulli mask rate (logit scale)."""

    rate_min: float = 0.05
    rate_max: float = 0.95

    def __post_init__(self) -> None:
        if not 0.0 < self.rate_min < self.rate_max < 1.0:
            raise ValueError("require 0 < rate_min < rate_max < 1")

    def theta(self, u: np.ndarray) -> dict[str, float]:
        u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        if u.shape != (POLICY_DIMS,):
            raise ValueError(f"u must have shape ({POLICY_DIMS},)")
        low, high = _logit(self.rate_min), _logit(self.rate_max)
        rate = 1.0 / (1.0 + np.exp(-(low + u[0] * (high - low))))
        return {"rate": float(rate)}


def _logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def scale_lengths(lengths: np.ndarray, multiplier: float, max_gap: int) -> np.ndarray:
    lengths = np.asarray(lengths, dtype=np.float64)
    return np.clip(np.rint(lengths * multiplier), 1, max_gap).astype(np.int64)


class DiscountedGPThompson:
    """Thompson sampling with a GP whose old observations fade by ``discount``.

    Kept for experiments / tests; the default bandit uses ``DiscreteMaskBandit``.
    """

    def __init__(
        self,
        *,
        dims: int = POLICY_DIMS,
        lengthscale: float = 0.25,
        discount: float = 0.95,
        floor: float = 0.1,
        noise: float = 0.1,
        n_candidates: int = 1024,
    ) -> None:
        if lengthscale <= 0 or noise <= 0:
            raise ValueError("lengthscale and noise must be positive")
        if not 0.0 < discount <= 1.0:
            raise ValueError("discount must be in (0, 1]")
        if not 0.0 <= floor <= 1.0:
            raise ValueError("floor must be in [0, 1]")
        self.dims = dims
        self.lengthscale = float(lengthscale)
        self.discount = float(discount)
        self.floor = float(floor)
        self.noise = float(noise)
        self.n_candidates = int(n_candidates)
        self.points = np.empty((0, dims))
        self.rewards = np.empty(0)
        self.ages = np.empty(0)

    def update(self, u: np.ndarray, reward: float) -> None:
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        self.ages = self.ages + 1
        self.points = np.vstack([self.points, np.asarray(u, dtype=np.float64)])
        self.rewards = np.append(self.rewards, float(reward))
        self.ages = np.append(self.ages, 0.0)

    def propose(self, rng: np.random.Generator) -> tuple[np.ndarray, bool]:
        """Return the next ``u`` and whether it came from the exploration floor."""
        if not len(self.rewards) or rng.random() < self.floor:
            return rng.random(self.dims), True
        candidates = rng.random((self.n_candidates, self.dims))
        mean, cov = self.posterior(candidates)
        jitter = 1e-6 * np.eye(len(candidates))
        try:
            draw = mean + np.linalg.cholesky(cov + jitter) @ rng.standard_normal(
                len(candidates)
            )
        except np.linalg.LinAlgError:
            draw = mean + np.sqrt(np.clip(np.diag(cov), 0, None)) * rng.standard_normal(
                len(candidates)
            )
        return candidates[int(np.argmax(draw))], False

    def best(self, n_candidates: int = 4096, seed: int = 0) -> np.ndarray:
        """Posterior-mean argmax over a fixed random candidate set."""
        candidates = np.random.default_rng(seed).random((n_candidates, self.dims))
        if not len(self.rewards):
            return np.full(self.dims, 0.5)
        mean, _ = self.posterior(candidates, full_cov=False)
        return candidates[int(np.argmax(mean))]

    def posterior(
        self, x: np.ndarray, *, full_cov: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance (or variance) of standardized reward at ``x``."""
        x = np.asarray(x, dtype=np.float64)
        prior = self._kernel(x, x) if full_cov else np.ones(len(x))
        if not len(self.rewards):
            return np.zeros(len(x)), prior
        weights = self.discount**self.ages
        center = np.average(self.rewards, weights=weights)
        spread = np.sqrt(np.average((self.rewards - center) ** 2, weights=weights))
        y = (self.rewards - center) / (spread if spread > 1e-12 else 1.0)
        gram = self._kernel(self.points, self.points) + np.diag(self.noise / weights)
        chol = np.linalg.cholesky(gram + 1e-9 * np.eye(len(y)))
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
        cross = self._kernel(x, self.points)
        mean = cross @ alpha
        v = np.linalg.solve(chol, cross.T)
        if full_cov:
            return mean, prior - v.T @ v
        return mean, prior - (v * v).sum(axis=0)

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        sq = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)
        return np.exp(-0.5 * sq / self.lengthscale**2)


class DiscreteMaskBandit:
    """Discounted Thompson sampling over a finite menu of ``MaskArm``s.

    Rewards use exponentially discounted sums; proposals sample
    ``N(mean, noise / (weight + prior_strength))`` per arm and pick the max
    (with an exploration ``floor``). Per-arm Gaussian priors
    ``(prior_mean, prior_strength)`` bias the start toward ``preferred_family``
    when configured via ``informed_uniform_priors``.
    """

    def __init__(
        self,
        arms: Sequence[MaskArm] = DEFAULT_FAMILY_ARMS,
        *,
        discount: float = 0.95,
        floor: float = 0.1,
        noise: float = 0.05,
        prior_mean: float | Sequence[float] = 0.0,
        prior_strength: float | Sequence[float] = 1.0,
        prefer_uniform: bool = True,
        preferred_family: str = "uniform",
        uniform_prior_strength: float = 2.0,
        uniform_prior_advantage: float = 0.02,
        empirical_prior: bool = False,
        auto_noise: bool = False,
        min_noise: float = 1e-8,
    ) -> None:
        """``empirical_prior``: every arm's prior mean tracks the discounted mean
        of *all* observed rewards (warmup included), so an unpulled arm looks
        average rather than optimistic or pessimistic, and the prior follows
        reward drift during training. ``auto_noise``: the Thompson variance
        ``noise`` is replaced by the discounted variance of observed rewards
        once at least two have been seen.
        """
        arms = tuple(arms)
        if not arms:
            raise ValueError("arms must be nonempty")
        if min_noise <= 0:
            raise ValueError("min_noise must be positive")
        if not 0.0 < discount <= 1.0:
            raise ValueError("discount must be in (0, 1]")
        if not 0.0 <= floor <= 1.0:
            raise ValueError("floor must be in [0, 1]")
        if noise <= 0:
            raise ValueError("noise must be positive")
        self.arms = arms
        self.discount = float(discount)
        self.floor = float(floor)
        self.noise = float(noise)
        n = len(self.arms)
        mean_arr = np.asarray(prior_mean, dtype=np.float64)
        strength_arr = np.asarray(prior_strength, dtype=np.float64)
        explicit = mean_arr.ndim > 0 or strength_arr.ndim > 0
        prefer = prefer_uniform and family_arm_index(arms, preferred_family) is not None
        if prefer and not explicit:
            mean, strength = informed_uniform_priors(
                arms,
                strength=uniform_prior_strength,
                advantage=uniform_prior_advantage,
                preferred_family=preferred_family,
            )
        else:
            mean = (
                np.full(n, float(mean_arr), dtype=np.float64)
                if mean_arr.ndim == 0
                else mean_arr
            )
            strength = (
                np.full(n, float(strength_arr), dtype=np.float64)
                if strength_arr.ndim == 0
                else strength_arr
            )
        self.preferred_family = preferred_family
        if mean.shape != (n,) or strength.shape != (n,):
            raise ValueError(
                "prior_mean/prior_strength must be scalar or length=n_arms"
            )
        if (strength <= 0).any():
            raise ValueError("prior_strength must be positive")
        self.prior_mean = mean
        self.prior_strength = strength
        self.empirical_prior = bool(empirical_prior)
        self.auto_noise = bool(auto_noise)
        self.min_noise = float(min_noise)
        self.sum_reward = np.zeros(n, dtype=np.float64)
        self.weight = np.zeros(n, dtype=np.float64)
        self.rewards = np.empty(0)
        # Discounted pooled statistics over every observed reward (all arms and
        # warmup), used by ``empirical_prior`` and ``auto_noise``.
        self._pool_sum = 0.0
        self._pool_sq = 0.0
        self._pool_weight = 0.0
        self._pool_count = 0

    def __len__(self) -> int:
        return len(self.arms)

    def observe(self, reward: float) -> None:
        """Add ``reward`` to the pooled statistics without crediting an arm."""
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        self._pool_sum = self._pool_sum * self.discount + float(reward)
        self._pool_sq = self._pool_sq * self.discount + float(reward) ** 2
        self._pool_weight = self._pool_weight * self.discount + 1.0
        self._pool_count += 1

    def update(self, arm: int, reward: float) -> None:
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        arm = int(arm)
        if not 0 <= arm < len(self.arms):
            raise IndexError("arm out of range")
        self.sum_reward *= self.discount
        self.weight *= self.discount
        self.sum_reward[arm] += float(reward)
        self.weight[arm] += 1.0
        self.rewards = np.append(self.rewards, float(reward))
        self.observe(reward)

    def current_prior_mean(self) -> np.ndarray:
        """Per-arm prior mean in use now (pooled mean under ``empirical_prior``)."""
        if self.empirical_prior and self._pool_weight > 0:
            pooled = self._pool_sum / self._pool_weight
            return np.full(len(self.arms), pooled, dtype=np.float64)
        return self.prior_mean

    def current_noise(self) -> float:
        """Thompson variance in use now (pooled reward variance if ``auto_noise``)."""
        if self.auto_noise and self._pool_count >= 2 and self._pool_weight > 0:
            mean = self._pool_sum / self._pool_weight
            var = self._pool_sq / self._pool_weight - mean**2
            return float(max(var, self.min_noise))
        return self.noise

    def propose(self, rng: np.random.Generator) -> tuple[int, bool]:
        """Return arm index and whether it came from the exploration floor."""
        if rng.random() < self.floor:
            return int(rng.integers(0, len(self.arms))), True
        means = self.means()
        std = np.sqrt(self.current_noise() / (self.weight + self.prior_strength))
        draw = means + std * rng.standard_normal(len(self.arms))
        return int(np.argmax(draw)), False

    def best(self) -> int:
        return int(np.argmax(self.means()))

    def means(self) -> np.ndarray:
        """Posterior means with Gaussian priors (fixes unused-arm → 0 bias)."""
        prior_mean = self.current_prior_mean()
        return (self.sum_reward + prior_mean * self.prior_strength) / (
            self.weight + self.prior_strength
        )

    def theta(self, arm: int) -> dict[str, float | bool | str | None]:
        chosen = self.arms[int(arm)]
        return {
            "arm": int(arm),
            "family": chosen.family,
            "rate": None if chosen.rate is None else float(chosen.rate),
            "historical_prob": float(chosen.historical_prob),
            "uniform": chosen.family == "uniform",
        }


class DiscreteRateBandit(DiscreteMaskBandit):
    """Legacy Bernoulli-rate menu (+ optional CSDI-uniform arm)."""

    def __init__(
        self,
        rates: tuple[float, ...] = DEFAULT_DISCRETE_RATES,
        *,
        include_uniform: bool = True,
        discount: float = 0.95,
        floor: float = 0.1,
        noise: float = 0.05,
        prior_mean: float | Sequence[float] = 0.0,
        prior_strength: float | Sequence[float] = 1.0,
        prefer_uniform: bool = True,
        uniform_prior_strength: float = 2.0,
        uniform_prior_advantage: float = 0.02,
        empirical_prior: bool = False,
        auto_noise: bool = False,
    ) -> None:
        rates = tuple(float(r) for r in rates)
        if not rates or any(not 0.0 < r < 1.0 for r in rates):
            raise ValueError("rates must be nonempty values in (0, 1)")
        self.rates: tuple[float | None, ...] = (
            (*rates, None) if include_uniform else rates
        )
        self.include_uniform = bool(include_uniform)
        super().__init__(
            rate_arms(rates, include_uniform=include_uniform),
            discount=discount,
            floor=floor,
            noise=noise,
            prior_mean=prior_mean,
            prior_strength=prior_strength,
            prefer_uniform=prefer_uniform and include_uniform,
            uniform_prior_strength=uniform_prior_strength,
            uniform_prior_advantage=uniform_prior_advantage,
            empirical_prior=empirical_prior,
            auto_noise=auto_noise,
        )


@dataclass(frozen=True)
class Probe:
    """Fixed held-out windows and SSL targets used to score each burst."""

    values: np.ndarray
    targets: np.ndarray
    availability: np.ndarray

    def __post_init__(self) -> None:
        prepare_availability(self.values, self.targets, self.availability)


@dataclass(frozen=True)
class SparseSSLProbe:
    """Held-out SSL imputation probe built from the sparse model input only.

    ``values`` are windows of the series *as the model receives it*: zero at
    every cell the base mask hides. ``availability`` marks the cells that exist
    in that input, and ``targets`` is a second (historical) mask drawn on top of
    ``availability``. The probe imputes ``targets`` from the remaining
    conditioning cells and scores them against the sparse input's own values.

    Dense ground truth is never an input, and ``__post_init__`` rejects any
    window that carries a nonzero value at a base-hidden cell, so a dense array
    cannot be passed in by mistake.
    """

    values: np.ndarray
    availability: np.ndarray
    targets: np.ndarray
    n_draws: int = 2

    def __post_init__(self) -> None:
        prepare_availability(self.values, self.targets, self.availability)
        values = np.asarray(self.values)
        availability = np.asarray(self.availability, dtype=bool)
        if not np.isfinite(values[availability]).all():
            raise ValueError("available probe values must be finite")
        if np.any(values[~availability] != 0):
            raise ValueError(
                "SparseSSLProbe values must be zero at base-hidden cells; got "
                "nonzero values there (dense data must never reach this probe)"
            )
        if self.n_draws < 1:
            raise ValueError("n_draws must be positive")

    @property
    def conditioning(self) -> np.ndarray:
        return np.asarray(self.availability, dtype=bool) & ~np.asarray(
            self.targets, dtype=bool
        )


def build_sparse_ssl_probe(
    sparse_windows: np.ndarray,
    availability: np.ndarray,
    *,
    donors: np.ndarray | None = None,
    rate: float,
    lengths: np.ndarray,
    rng: np.random.Generator,
    max_windows: int,
    n_draws: int = 2,
    shared_channels: bool = False,
    min_conditioning_frac: float | None = None,
    max_draws: int = 8,
) -> tuple[SparseSSLProbe, dict[str, float | int | bool]]:
    """Window the sparse input, then hide a *further* historical mask on it.

    ``sparse_windows`` / ``availability`` are windows of the sparse series the
    model gets as input (``availability`` True where recorded, values zero
    elsewhere). Each window gets a CSDI historical mask: another window's
    missingness, circularly shifted, applied to the cells that are available.
    The mask is rate-capped with :func:`sample_capped_historical_ssl`. Only
    sparse arrays enter, so the dense series cannot influence the probe.
    """
    sparse_windows = np.asarray(sparse_windows)
    availability = np.asarray(availability, dtype=bool)
    if sparse_windows.shape != availability.shape or sparse_windows.ndim != 3:
        raise ValueError("sparse_windows and availability must be (N, L, C)")
    if max_windows < 1:
        raise ValueError("max_windows must be positive")
    if np.any(sparse_windows[~availability] != 0):
        raise ValueError(
            "sparse_windows must be zero at base-hidden cells (sparse input only)"
        )
    masks = MaskSampler(availability, donors=donors, shared_channels=shared_channels)
    targets, info = sample_capped_historical_ssl(
        masks,
        np.arange(len(availability)),
        rate=rate,
        lengths=lengths,
        rng=rng,
        min_conditioning_frac=min_conditioning_frac,
        max_draws=max_draws,
    )
    ok = targets.any(axis=(1, 2)) & (availability & ~targets).any(axis=(1, 2))
    if not ok.any():
        raise ValueError("No sparse windows with SSL targets and conditioning cells")
    keep = np.flatnonzero(ok)
    if len(keep) > max_windows:
        keep = np.sort(rng.choice(keep, size=max_windows, replace=False))
    probe = SparseSSLProbe(
        sparse_windows[keep], availability[keep], targets[keep], n_draws=int(n_draws)
    )
    info = {
        **info,
        "windows_available": int(len(availability)),
        "windows_valid": int(ok.sum()),
        "windows_used": int(len(keep)),
        "probe_target_frac": float(
            probe.targets.sum() / max(int(probe.availability.sum()), 1)
        ),
    }
    return probe, info


def ssl_probe_loss(
    model: nn.Module,
    config: TrainingConfig,
    probe: SparseSSLProbe,
    *,
    seed: int = 0,
) -> float:
    """Imputation CRPS of the probe's SSL targets (lower is better).

    Each probe window is imputed with the model from its conditioning cells
    (``availability & ~targets``) only. The score is the empirical-ensemble CRPS
    of the ``n_draws`` draws against the sparse input's recorded values at
    ``targets``; with one draw this is the MAE.
    """
    conditioning = probe.conditioning
    hidden = ~conditioning
    sparse = np.where(conditioning, np.asarray(probe.values, dtype=np.float64), 0.0)
    sampler = DDPMSampler(model, config)
    draws = impute(
        sparse,
        sampler,
        factor=1,
        mask=hidden,
        n_samples=int(probe.n_draws),
        seed=int(seed),
    )
    return float(
        crps(
            draws,
            np.asarray(probe.values, dtype=np.float64),
            mask=np.asarray(probe.targets, dtype=bool),
        )
    )


type ProbeEvaluator = Callable[[Probe], float]
type ForecastEvaluator = Callable[[], float]
# Builds a zero-arg forecast scorer bound to the model being trained.
type ForecastEvaluatorFactory = Callable[[nn.Module, TrainingConfig], ForecastEvaluator]
# Zero-arg DR I-Score loss (lower is better), bound to the model being trained.
type IScoreEvaluator = Callable[[], float]
type IScoreEvaluatorFactory = Callable[[nn.Module, TrainingConfig], IScoreEvaluator]
# Zero-arg sparse-input SSL imputation loss (lower is better).
type SSLEvaluator = Callable[[], float]
type SSLEvaluatorFactory = Callable[[nn.Module, TrainingConfig], SSLEvaluator]


REWARD_MODES = (
    "probe_loss",
    "probe_progress",
    "grad_alignment",
    "forecast_probe",
    "forecast_loss",
    "iscore_loss",
    "ssl_impute_loss",
)
PRIOR_MODES = ("informed", "flat")
REWARD_TRANSFORMS = ("none", "delta", "level")


def causal_linear_trend(
    steps: Sequence[float],
    values: Sequence[float],
    at_step: float,
    window: int = 8,
) -> float | None:
    """Least-squares line through the last ``window`` (step, value) points,
    evaluated at ``at_step``. Only the points passed in are used, so callers
    pass earlier bursts only. ``None`` with fewer than two points."""
    if window < 2:
        raise ValueError("window must be at least 2")
    if len(steps) != len(values):
        raise ValueError("steps and values must have the same length")
    x = np.asarray(steps, dtype=np.float64)[-window:]
    y = np.asarray(values, dtype=np.float64)[-window:]
    if len(x) < 2:
        return None
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("trend points must be finite")
    if np.ptp(x) == 0:
        return float(y.mean())
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope * float(at_step) + intercept)


def make_policy(
    arms: Sequence[MaskArm],
    *,
    prior_mode: str = "informed",
    flat_prior_strength: float = 1.0,
    noise: float = 0.05,
    auto_noise: bool = False,
    discount: float = 0.95,
    floor: float = 0.1,
    prefer_uniform: bool = True,
    preferred_family: str = "uniform",
    uniform_prior_strength: float = 2.0,
    uniform_prior_advantage: float = 0.02,
) -> DiscreteMaskBandit:
    """Build the Thompson policy for ``prior_mode``.

    ``"flat"``: no arm is favored; all arms share strength
    ``flat_prior_strength`` and an empirical prior mean (pooled discounted mean
    of observed rewards). ``"informed"``: legacy preferred-family prior.
    """
    if prior_mode not in PRIOR_MODES:
        raise ValueError(f"prior_mode must be one of {PRIOR_MODES}")
    if prior_mode == "flat":
        return DiscreteMaskBandit(
            arms,
            discount=discount,
            floor=floor,
            noise=noise,
            prior_mean=np.zeros(len(arms)),
            prior_strength=np.full(len(arms), float(flat_prior_strength)),
            prefer_uniform=False,
            preferred_family=preferred_family,
            empirical_prior=True,
            auto_noise=auto_noise,
        )
    return DiscreteMaskBandit(
        arms,
        discount=discount,
        floor=floor,
        noise=noise,
        prefer_uniform=prefer_uniform,
        preferred_family=preferred_family,
        uniform_prior_strength=uniform_prior_strength,
        uniform_prior_advantage=uniform_prior_advantage,
        auto_noise=auto_noise,
    )


def _call_or_none(obj, name: str) -> float | None:
    method = getattr(obj, name, None)
    return None if method is None else float(method())


def _mean_or_none(obj, name: str) -> float | None:
    method = getattr(obj, name, None)
    return None if method is None else float(np.mean(method()))


@dataclass(frozen=True)
class ForecastProbe:
    """Fixed tiny forecast probe: local CSDI impute, then seasonal-naive.

    For each origin, imputes only the length-``window`` segment ending at
    ``origin + horizon`` (so the forecast horizon is covered), then scores
    seasonal-naive MAE on selected channels against dense truth.
    """

    values: np.ndarray
    observed: np.ndarray
    origins: tuple[int, ...]
    channels: tuple[int, ...]
    horizon: int
    season: int
    window: int

    def __post_init__(self) -> None:
        values = validate_array(self.values, (1, None, None))
        observed = np.asarray(self.observed, dtype=bool)
        if observed.shape != values.shape:
            raise ValueError("observed must match values shape")
        if not self.origins:
            raise ValueError("origins must be nonempty")
        if not self.channels:
            raise ValueError("channels must be nonempty")
        if self.horizon < 1 or self.season < 1 or self.window < 1:
            raise ValueError("horizon, season, and window must be positive")
        if self.window < self.horizon + self.season:
            raise ValueError("window must cover season of history plus horizon")
        length, n_channels = values.shape[1], values.shape[2]
        for origin in self.origins:
            stop = int(origin) + self.horizon
            start = stop - self.window
            if start < 0 or stop > length:
                raise ValueError(
                    f"origin {origin} needs [{start}, {stop}) in [0, {length})"
                )
        if any(not 0 <= int(c) < n_channels for c in self.channels):
            raise ValueError("channels out of range")


def forecast_probe_mae(
    model: nn.Module,
    config: TrainingConfig,
    probe: ForecastProbe,
    *,
    seed: int = 0,
) -> float:
    """Mean abs seasonal-naive forecast error after local single-draw imputes."""
    sampler = DDPMSampler(model, replace(config, batch_size=1))
    channels = np.asarray(probe.channels, dtype=np.int64)
    errors: list[float] = []
    for index, origin in enumerate(probe.origins):
        stop = int(origin) + probe.horizon
        start = stop - probe.window
        segment = probe.values[:, start:stop]
        hidden = ~probe.observed[:, start:stop]
        if bool(hidden.all()) or not bool(hidden.any()):
            continue
        sparse = np.where(hidden, 0.0, segment)
        draws = impute(
            sparse,
            sampler,
            factor=1,
            mask=hidden,
            n_samples=1,
            seed=int(seed + index),
        )
        imputed = draws[0, 0]
        origin_rel = probe.window - probe.horizon
        history = imputed[:origin_rel, :]
        if history.shape[0] < probe.season:
            continue
        pred = seasonal_naive_forecast(
            history, horizon=probe.horizon, season=probe.season
        )
        truth = probe.values[0, int(origin) : stop, :]
        err = np.abs(pred[:, channels] - truth[:, channels]).mean()
        if np.isfinite(err):
            errors.append(float(err))
    if not errors:
        raise RuntimeError("forecast probe produced no finite scores")
    return float(np.mean(errors))


@dataclass
class BanditMaskController:
    """Pick a discrete mask arm per burst from a probe reward.

    Default arms are ``DEFAULT_FAMILY_ARMS`` (Bernoulli / uniform / gap /
    historical / mix). Reward modes (``--reward-mode``):

    - ``probe_loss`` (default): ``-probe_loss``
    - ``probe_progress``: relative drop in probe loss
    - ``grad_alignment``: train–probe gradient cosine
    - ``forecast_probe``: ``-((1-w)·probe_loss + w·forecast_mae)`` with a tiny
      local-impute + seasonal-naive forecast probe
    - ``forecast_loss``: forecast MAE only, no SSL mix. With
      ``forecast_evaluator_factory`` (Chronos probe) the evaluator forecasts from
      the sparse context plus current CSDI imputations and, when
      ``forecast_baseline`` (MAE from the sparse context alone) is set, the
      reward is the gain ``baseline - mae``; otherwise it is ``-mae``.
    - ``iscore_loss``: DR I-Score (arXiv:2106.03742) of the model's imputations
      of the recorded validation series. The reward is ``-loss``, so higher is
      better. This mode takes no ``probe``: it reads neither dense ground truth
      nor any artificially masked evaluation cells.
    - ``ssl_impute_loss``: absolute SSL probe loss, reward ``-loss``. Windows of
      the *sparse model input* get a further historical mask; the model imputes
      those cells and the loss is their CRPS (see :class:`SparseSSLProbe`). The
      dense series is never read, so this mode takes no ``Probe``.

    Optional ``easiness_penalty * (1 - rate)`` (skipped for the uniform arm).

    ``prior_mode``: ``"informed"`` (legacy; favors ``preferred_family``) or
    ``"flat"`` (every arm gets strength ``flat_prior_strength`` and a prior mean
    equal to the pooled mean of all rewards seen so far, warmup included).
    ``auto_noise`` sets the Thompson variance from the pooled reward variance.
    ``reward_transform="delta"`` credits each burst with the *change* in its score
    since the previous burst, which removes the slow training-progress trend
    that otherwise rewards whichever arm happens to run late.
    ``reward_transform="level"`` credits each burst with how far its score lands
    above a straight-line trend fitted to the previous ``trend_window`` burst
    scores (all arms, warmup included; earlier bursts only, never this one),
    extrapolated to this burst. Unlike ``delta`` it does not subtract the
    previous burst's own measurement, so burst-to-burst jitter is not doubled
    and is not credited to the next arm. Needs two earlier scores; until then
    the burst gets no reward.
    ``pool_after_warmup`` keeps warmup rewards out of the policy's pooled
    statistics (the flat prior mean and ``auto_noise`` variance), so the large
    first rewards of an untrained model do not set the Thompson noise for the
    rest of training. Off by default to reproduce earlier runs.
    """

    masks: MaskSampler
    probe: Probe | None = None
    burst_batches: int = 200
    warmup_steps: int = 0
    easiness_penalty: float = 0.0
    reward_mode: str = "probe_loss"
    alignment_last_params: int = 0
    forecast_probe: ForecastProbe | None = None
    forecast_weight: float = 0.5
    forecast_evaluate: ForecastEvaluator | None = None
    forecast_evaluator_factory: ForecastEvaluatorFactory | None = None
    forecast_baseline: float | None = None
    iscore_evaluate: IScoreEvaluator | None = None
    iscore_evaluator_factory: IScoreEvaluatorFactory | None = None
    ssl_evaluate: SSLEvaluator | None = None
    ssl_evaluator_factory: SSLEvaluatorFactory | None = None
    arms: tuple[MaskArm, ...] = DEFAULT_FAMILY_ARMS
    rates: tuple[float, ...] = DEFAULT_DISCRETE_RATES
    include_uniform_arm: bool = True
    prefer_uniform_prior: bool = True
    uniform_prior_strength: float = 2.0
    uniform_prior_advantage: float = 0.02
    lengths: np.ndarray | None = None
    policy: DiscreteMaskBandit | None = None
    seed: int = 0
    history: list[dict] = field(default_factory=list)
    replay_schedule: tuple[dict, ...] | None = None
    prior_mode: str = "informed"
    flat_prior_strength: float = 1.0
    noise: float = 0.05
    auto_noise: bool = False
    reward_transform: str = "none"
    trend_window: int = 8
    pool_after_warmup: bool = False

    def __post_init__(self) -> None:
        if self.burst_batches < 1:
            raise ValueError("burst_batches must be positive")
        if self.prior_mode not in PRIOR_MODES:
            raise ValueError(f"prior_mode must be one of {PRIOR_MODES}")
        if self.reward_transform not in REWARD_TRANSFORMS:
            raise ValueError(f"reward_transform must be one of {REWARD_TRANSFORMS}")
        if self.trend_window < 2:
            raise ValueError("trend_window must be at least 2")
        if self.reward_transform in ("delta", "level") and self.reward_mode in (
            "grad_alignment",
            "probe_progress",
        ):
            raise ValueError(
                f"reward_transform={self.reward_transform!r} is meaningless for "
                f"{self.reward_mode}"
            )
        if self.flat_prior_strength <= 0 or self.noise <= 0:
            raise ValueError("flat_prior_strength and noise must be positive")
        if not np.isfinite(self.easiness_penalty) or self.easiness_penalty < 0:
            raise ValueError("easiness_penalty must be finite and nonnegative")
        if self.reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        if self.reward_mode == "iscore_loss":
            if self.probe is not None:
                raise ValueError(
                    "iscore_loss takes no probe: it must not read dense truth or "
                    "artificially masked evaluation cells"
                )
            if self.iscore_evaluate is None and self.iscore_evaluator_factory is None:
                raise ValueError("iscore_loss reward requires an iscore evaluator")
        elif self.reward_mode == "ssl_impute_loss":
            if self.probe is not None:
                raise ValueError(
                    "ssl_impute_loss takes no Probe: it scores a SparseSSLProbe "
                    "built from the sparse input, never dense truth"
                )
            if self.ssl_evaluate is None and self.ssl_evaluator_factory is None:
                raise ValueError("ssl_impute_loss reward requires an ssl evaluator")
        elif self.probe is None:
            raise ValueError(f"{self.reward_mode} reward requires a probe")
        if self.alignment_last_params < 0:
            raise ValueError("alignment_last_params must be nonnegative")
        if not 0.0 <= float(self.forecast_weight) <= 1.0:
            raise ValueError("forecast_weight must be in [0, 1]")
        has_factory = (
            self.reward_mode == "forecast_loss"
            and self.forecast_evaluator_factory is not None
        )
        if (
            self.reward_mode in ("forecast_probe", "forecast_loss")
            and self.forecast_probe is None
            and not has_factory
        ):
            raise ValueError(f"{self.reward_mode} reward requires a ForecastProbe")
        if self.forecast_baseline is not None and not np.isfinite(
            self.forecast_baseline
        ):
            raise ValueError("forecast_baseline must be finite")
        if self.uniform_prior_strength <= 0:
            raise ValueError("uniform_prior_strength must be positive")
        if self.lengths is None:
            self.lengths = np.array([1], dtype=np.int64)
        else:
            self.lengths = np.asarray(self.lengths, dtype=np.int64)
            if self.lengths.size == 0:
                raise ValueError("lengths must be nonempty")
        if self.policy is None:
            self.policy = make_policy(
                self.arms,
                prior_mode=self.prior_mode,
                flat_prior_strength=self.flat_prior_strength,
                noise=self.noise,
                auto_noise=self.auto_noise,
                prefer_uniform=self.prefer_uniform_prior,
                uniform_prior_strength=self.uniform_prior_strength,
                uniform_prior_advantage=self.uniform_prior_advantage,
            )
        if self.replay_schedule is not None:
            if len(self.replay_schedule) == 0:
                raise ValueError("replay_schedule must be nonempty")
            for index, theta in enumerate(self.replay_schedule):
                self._validate_theta(theta, label=f"replay_schedule[{index}]")
        self._rng = np.random.default_rng([self.seed, 2])
        self._burst_start = 0
        self._last_loss: float | None = None
        self._prev_score: float | None = None
        self._score_steps: list[float] = []
        self._score_values: list[float] = []
        self._replay_index = 0
        self.arm = 0
        if self.replay_schedule is not None:
            self._set_theta(self.replay_schedule[0], explored=False)
            return
        start = None
        if self.prior_mode == "informed":
            preferred = getattr(self.policy, "preferred_family", "uniform")
            start = family_arm_index(self.policy.arms, preferred)
            if start is None:
                start = uniform_arm_index(self.policy.arms)
        if start is None:
            start = int(self._rng.integers(0, len(self.policy)))
        self._set(start, explored=True)

    def sampler(self, indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        arm = MaskArm(
            family=str(self.theta["family"]),
            rate=None
            if self.theta["uniform"]
            or str(self.theta["family"]) in _RATELESS_FAMILIES
            else self.theta["rate"],
            historical_prob=float(self.theta["historical_prob"]),
        )
        return sample_with_arm(self.masks, arm, indices, rng, self.lengths)

    def _probe_loss(self, evaluate: ProbeEvaluator) -> float:
        if self.reward_mode == "ssl_impute_loss":
            if self.ssl_evaluate is None:
                raise RuntimeError("ssl_impute_loss reward requires ssl_evaluate")
            return float(self.ssl_evaluate())
        return evaluate(self.probe)

    def begin(self, evaluate: ProbeEvaluator) -> None:
        if self.reward_mode == "iscore_loss":
            self._last_loss = None
        else:
            self._last_loss = self._probe_loss(evaluate)
        if self.reward_transform == "delta":
            # Score the untrained model so the first burst has something to beat.
            self._prev_score, _, _ = self._score(self._last_loss, 0.0, None)

    def _score(
        self, loss: float | None, progress: float, alignment: float | None
    ) -> tuple[float, float | None, float | None]:
        """Raw (untransformed) score, forecast MAE, and I-Score loss."""
        forecast_loss = None
        iscore_loss = None
        if self.reward_mode == "iscore_loss":
            if self.iscore_evaluate is None:
                raise RuntimeError("iscore_loss reward requires iscore_evaluate")
            iscore_loss = float(self.iscore_evaluate())
            score = -iscore_loss
        elif self.reward_mode == "grad_alignment":
            if alignment is None or not np.isfinite(alignment):
                raise RuntimeError("grad_alignment reward requires a finite alignment")
            score = float(alignment)
        elif self.reward_mode == "probe_progress":
            score = float(progress)
        elif self.reward_mode == "forecast_probe":
            if self.forecast_evaluate is None:
                raise RuntimeError("forecast_probe reward requires forecast_evaluate")
            forecast_loss = float(self.forecast_evaluate())
            weight = float(self.forecast_weight)
            score = -((1.0 - weight) * float(loss) + weight * forecast_loss)
        elif self.reward_mode == "forecast_loss":
            if self.forecast_evaluate is None:
                raise RuntimeError("forecast_loss reward requires forecast_evaluate")
            forecast_loss = float(self.forecast_evaluate())
            score = (
                -forecast_loss
                if self.forecast_baseline is None
                else float(self.forecast_baseline) - forecast_loss
            )
        else:
            score = -float(loss)
        return score, forecast_loss, iscore_loss

    def on_step(
        self,
        step: int,
        evaluate: ProbeEvaluator,
        *,
        alignment: float | None = None,
    ) -> None:
        if step % self.burst_batches:
            return
        if self.reward_mode == "iscore_loss":
            loss = None
            progress = 0.0
        else:
            if self._last_loss is None:
                raise RuntimeError("call begin() before training")
            loss = self._probe_loss(evaluate)
            progress = (self._last_loss - loss) / max(self._last_loss, 1e-12)
        rate = self.theta["rate"]
        family = str(self.theta["family"])
        hist = float(self.theta["historical_prob"])
        easiness = (
            0.0
            if self.theta["uniform"] or rate is None
            else 1.0 - float(rate)
        )
        score, forecast_loss, iscore_loss = self._score(loss, progress, alignment)
        if self.reward_transform == "delta":
            base = None if self._prev_score is None else score - self._prev_score
            self._prev_score = score
        elif self.reward_transform == "level":
            trend = causal_linear_trend(
                self._score_steps, self._score_values, step, self.trend_window
            )
            base = None if trend is None else score - trend
            self._score_steps.append(float(step))
            self._score_values.append(float(score))
        else:
            base = score
        reward = None if base is None else base - self.easiness_penalty * easiness
        replaying = self.replay_schedule is not None
        learned = (
            (not replaying)
            and reward is not None
            and self._burst_start >= self.warmup_steps
        )
        if learned:
            self.policy.update(self.arm, reward)
        elif (
            reward is not None
            and not replaying
            and not self.pool_after_warmup
            and hasattr(self.policy, "observe")
        ):
            # Warmup rewards inform the pooled prior mean / noise only (legacy;
            # pool_after_warmup=True keeps them out entirely).
            self.policy.observe(reward)
        self.history.append(
            {
                "step": int(step),
                "arm": int(self.arm),
                "family": family,
                "rate": None if rate is None else float(rate),
                "historical_prob": hist,
                "uniform": bool(self.theta["uniform"]),
                "probe_loss": None if loss is None else float(loss),
                "forecast_loss": forecast_loss,
                "iscore_loss": iscore_loss,
                "forecast_baseline": None
                if forecast_loss is None or self.forecast_baseline is None
                else float(self.forecast_baseline),
                "progress": float(progress),
                "easiness": float(easiness),
                "alignment": None if alignment is None else float(alignment),
                "score": float(score),
                "warmup_reward": float(reward)
                if (reward is not None and not learned and not replaying)
                else None,
                "reward": float(reward) if learned else None,
                "explored": bool(self.explored),
                "prior_mean": _mean_or_none(self.policy, "current_prior_mean"),
                "noise": _call_or_none(self.policy, "current_noise"),
            }
        )
        arm_s = (
            family
            if rate is None
            else f"{family}:rate={float(rate):.3f}:hist={hist:.2f}"
        )
        logger.info(
            "%s step=%d arm=%d %s probe=%s iscore=%s forecast=%s align=%s "
            "progress=%+.4f reward=%s%s",
            "replay" if replaying else "bandit",
            step,
            self.arm,
            arm_s,
            f"{loss:.6g}" if loss is not None else "n/a",
            f"{iscore_loss:.6g}" if iscore_loss is not None else "n/a",
            f"{forecast_loss:.6g}" if forecast_loss is not None else "n/a",
            f"{alignment:+.4f}" if alignment is not None else "n/a",
            progress,
            "replay"
            if replaying
            else (f"{reward:+.4f}" if learned else "warmup"),
            " (floor)" if self.explored and learned else "",
        )
        self._last_loss = loss
        self._burst_start = step
        if replaying:
            self._replay_index += 1
            if self._replay_index < len(self.replay_schedule):
                self._set_theta(
                    self.replay_schedule[self._replay_index], explored=False
                )
            return
        if step < self.warmup_steps:
            self._set(int(self._rng.integers(0, len(self.policy))), explored=True)
        else:
            self._set(*self.policy.propose(self._rng))

    def best_theta(self) -> dict[str, float | bool | str | None]:
        if self.replay_schedule is not None:
            index = min(self._replay_index, len(self.replay_schedule) - 1)
            return dict(self.replay_schedule[index])
        return self.policy.theta(self.policy.best())

    def _validate_theta(
        self, theta: dict, *, label: str = "theta"
    ) -> dict[str, float | bool | str | None]:
        if not isinstance(theta, dict):
            raise ValueError(f"{label} must be a dict")
        family = str(theta.get("family", ""))
        if family not in MASK_FAMILIES:
            raise ValueError(f"{label} unknown family {family!r}")
        uniform = bool(theta.get("uniform", family == "uniform")) or family == "uniform"
        rate = theta.get("rate")
        if family in _RATELESS_FAMILIES or uniform:
            rate = None
            if uniform:
                family = "uniform"
        elif rate is None or not 0.0 < float(rate) < 1.0:
            raise ValueError(f"{label} needs rate in (0, 1)")
        else:
            rate = float(rate)
        hist = float(theta.get("historical_prob", 0.0))
        if not 0.0 <= hist <= 1.0:
            raise ValueError(f"{label} historical_prob must be in [0, 1]")
        arm = theta.get("arm")
        if arm is None:
            arm = 0
        return {
            "arm": int(arm),
            "family": family,
            "rate": rate,
            "historical_prob": hist,
            "uniform": uniform,
        }

    def _set(self, arm: int, explored: bool) -> None:
        self.arm = int(arm)
        self.explored = explored
        self.theta = self.policy.theta(self.arm)

    def _set_theta(self, theta: dict, *, explored: bool) -> None:
        self.theta = self._validate_theta(theta)
        self.arm = int(self.theta["arm"])
        self.explored = explored


def train_with_bandit[T: nn.Module](
    model: T,
    train: Array,
    validation: Array,
    *,
    train_availability: Mask,
    validation_availability: Mask,
    validation_mask: Mask,
    train_mask_sampler: Callable[[np.ndarray, np.random.Generator], Mask],
    controller: BanditMaskController | None = None,
    config: TrainingConfig | None = None,
    objective: Objective = noise_mse,
    dt: float = 1.0,
    seed: int = 0,
    checkpoint: Path | None = None,
    monitor_factory: Callable[[nn.Module, TrainingConfig], Callable[[], dict]]
    | None = None,
    monitor_every: int = 100,
    monitor_log: list | None = None,
    epoch_log: list | None = None,
) -> T:
    """SSL-train ``model`` with fresh per-batch targets; return the final-epoch weights.

    Matches reference CSDI: all epochs are trained and the last weights are kept
    (checkpointed once at the end). Validation loss is logged only.

    ``train_mask_sampler(indices, rng)`` draws each batch's targets. With a
    ``controller``, ``controller.on_step`` runs after every optimizer step and
    may change the sampler's settings. Validation uses the fixed
    ``validation_mask``.

    Recording only (training is unchanged): with ``monitor_factory`` and a
    ``monitor_log`` list, ``monitor_factory(model, config)()`` runs every
    ``monitor_every`` optimizer steps and its dict is appended with the step.
    The global torch / CUDA / NumPy random states are saved before each call and
    restored after it, so a monitored run trains exactly like an unmonitored
    one. A monitor that raises is recorded as an ``error`` row, not fatal.
    ``epoch_log`` gets one dict per epoch: train loss, learning rate and, on
    validation epochs, validation loss.
    """
    train = validate_array(train, (None, None, None))
    validation = validate_array(validation, (None, *train.shape[1:]))
    validation, validation_mask, validation_availability = prepare_availability(
        validation, validation_mask, validation_availability
    )
    train_availability = np.asarray(train_availability, dtype=bool)
    if train_availability.shape != train.shape:
        raise ValueError("train_availability must match train")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if checkpoint is not None and checkpoint.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint}")
    if monitor_factory is not None and (monitor_log is None or monitor_every < 1):
        raise ValueError("monitor_factory needs a monitor_log and monitor_every >= 1")
    config = config or TrainingConfig()
    model.to(config.device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("Model must have trainable parameters")
    dtype, device = parameters[0].dtype, parameters[0].device
    optimizer = torch.optim.Adam(
        parameters, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[max(1, int(f * config.epochs)) for f in config.lr_decay_fractions],
        gamma=config.lr_decay_factor,
    )
    alpha_bar = (1 - config.betas(dtype=dtype, device=device)).cumprod(0)
    seeds = np.random.SeedSequence(seed).generate_state(4, dtype=np.uint64)
    order_rng = np.random.default_rng(seeds[0])
    mask_rng = np.random.default_rng([seed, 1])
    train_noise = torch.Generator().manual_seed(int(seeds[1]))
    torch.manual_seed(seed)

    def batch_loss(data, masks, availability, indices, rng, step=None):
        _, batch_mask, _ = prepare_availability(
            data[indices], masks, availability[indices]
        )
        loss = _loss(
            model,
            torch.as_tensor(data[indices], dtype=dtype, device=device),
            torch.as_tensor(batch_mask, device=device),
            alpha_bar,
            rng,
            dt,
            objective,
            step=step,
            availability=torch.as_tensor(availability[indices], device=device),
        )
        if not isinstance(loss, Tensor) or loss.ndim != 0:
            raise ValueError("Objective must return a scalar tensor")
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite objective loss")
        return loss, int(batch_mask.sum())

    def evaluate(probe: Probe) -> float:
        training = model.training
        model.eval()
        rng = torch.Generator().manual_seed(int(seeds[3]))
        total = count = 0.0
        with torch.no_grad():
            for start in range(0, len(probe.values), config.batch_size):
                indices = np.arange(
                    start, min(start + config.batch_size, len(probe.values))
                )
                loss, n = batch_loss(
                    probe.values,
                    probe.targets[indices],
                    probe.availability,
                    indices,
                    rng,
                )
                total += loss.item() * n
                count += n
        model.train(training)
        return total / count

    align_params = parameters
    align_indices = np.array([], dtype=np.int64)
    if controller is not None and controller.reward_mode == "grad_alignment":
        align_params = _alignment_parameters(
            parameters, controller.alignment_last_params
        )
        n_align = min(config.batch_size, len(train))
        align_indices = np.sort(
            np.random.default_rng([seed, 9]).choice(
                len(train), size=n_align, replace=False
            )
        )

    def gradient_alignment() -> float:
        """Cosine(∇L_train(mask_θ), ∇L_probe) with fixed noise/timesteps."""
        training = model.training
        model.train()
        optimizer.zero_grad(set_to_none=True)
        probe_rng = torch.Generator().manual_seed(int(seeds[3]))
        probe_count = 0
        for start in range(0, len(controller.probe.values), config.batch_size):
            indices = np.arange(
                start, min(start + config.batch_size, len(controller.probe.values))
            )
            loss, n = batch_loss(
                controller.probe.values,
                controller.probe.targets[indices],
                controller.probe.availability,
                indices,
                probe_rng,
            )
            (loss * n).backward()
            probe_count += n
        if probe_count == 0:
            raise RuntimeError("probe is empty")
        # Average gradient over probe cells (backward summed weighted losses).
        for param in align_params:
            if param.grad is not None:
                param.grad.div_(probe_count)
        probe_grad = _flat_grads(align_params)

        optimizer.zero_grad(set_to_none=True)
        align_mask_rng = np.random.default_rng([seed, 7])
        train_rng = torch.Generator().manual_seed(int(seeds[1]) ^ 0xA11C)
        train_masks = train_mask_sampler(align_indices, align_mask_rng)
        train_loss, train_n = batch_loss(
            train,
            train_masks,
            train_availability,
            align_indices,
            train_rng,
        )
        train_loss.backward()
        train_grad = _flat_grads(align_params)
        optimizer.zero_grad(set_to_none=True)
        model.train(training)
        return float(_cosine(train_grad, probe_grad))

    if controller is not None and controller.reward_mode == "iscore_loss":
        if controller.iscore_evaluator_factory is not None:
            controller.iscore_evaluate = controller.iscore_evaluator_factory(
                model, config
            )
        elif controller.iscore_evaluate is None:
            raise ValueError("iscore_loss reward requires an iscore evaluator")

    if controller is not None and controller.reward_mode == "ssl_impute_loss":
        if controller.ssl_evaluator_factory is not None:
            controller.ssl_evaluate = controller.ssl_evaluator_factory(model, config)
        elif controller.ssl_evaluate is None:
            raise ValueError("ssl_impute_loss reward requires an ssl evaluator")

    if controller is not None and controller.reward_mode in (
        "forecast_probe",
        "forecast_loss",
    ):
        if (
            controller.reward_mode == "forecast_loss"
            and controller.forecast_evaluator_factory is not None
        ):
            controller.forecast_evaluate = controller.forecast_evaluator_factory(
                model, config
            )
        else:
            if controller.forecast_probe is None:
                raise ValueError(
                    f"{controller.reward_mode} reward requires "
                    "controller.forecast_probe"
                )

            def _forecast_evaluate(
                _model=model,
                _config=config,
                _probe=controller.forecast_probe,
                _seed=seed,
            ) -> float:
                return forecast_probe_mae(_model, _config, _probe, seed=_seed + 41)

            controller.forecast_evaluate = _forecast_evaluate

    monitor = None if monitor_factory is None else monitor_factory(model, config)

    def record_monitor(step: int) -> None:
        torch_state = torch.get_rng_state()
        cuda_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        numpy_state = np.random.get_state()
        try:
            row = {"step": int(step), **monitor()}
        except Exception as exc:  # a failed probe must not end the run
            row = {"step": int(step), "error": f"{type(exc).__name__}: {exc}"}
        finally:
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)
            np.random.set_state(numpy_state)
        monitor_log.append(row)
        logger.info(
            "monitor step=%d %s",
            step,
            " ".join(f"{k}={v}" for k, v in row.items() if k != "step"),
        )

    final: dict = {}
    global_step = 0
    if controller is not None:
        controller.begin(evaluate)
    if monitor is not None:
        record_monitor(0)

    for epoch in range(1, config.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        model.train()
        total = count = 0.0
        order = order_rng.permutation(len(train))
        for start in range(0, len(train), config.batch_size):
            indices = order[start : start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss, n = batch_loss(
                train,
                train_mask_sampler(indices, mask_rng),
                train_availability,
                indices,
                train_noise,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(
                parameters, config.max_grad_norm, error_if_nonfinite=True
            )
            optimizer.step()
            global_step += 1
            total += loss.item() * n
            count += n
            if controller is not None:
                alignment = None
                if (
                    controller.reward_mode == "grad_alignment"
                    and global_step % controller.burst_batches == 0
                ):
                    alignment = gradient_alignment()
                controller.on_step(global_step, evaluate, alignment=alignment)
            if monitor is not None and global_step % monitor_every == 0:
                record_monitor(global_step)
        train_loss = total / count
        scheduler.step()

        if epoch % config.validation_interval and epoch != config.epochs:
            logger.info(
                "epoch=%d train_loss=%.6g lr=%.6g", epoch, train_loss, learning_rate
            )
            if epoch_log is not None:
                epoch_log.append(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "train_loss": float(train_loss),
                        "learning_rate": float(learning_rate),
                    }
                )
            continue
        model.eval()
        rng = torch.Generator().manual_seed(int(seeds[2]))
        total = count = 0.0
        with torch.no_grad():
            for start in range(0, len(validation), config.batch_size):
                indices = np.arange(
                    start, min(start + config.batch_size, len(validation))
                )
                masks = validation_mask[indices]
                if config.validation_steps == "all":
                    losses = [
                        batch_loss(
                            validation, masks, validation_availability, indices, rng, s
                        )
                        for s in range(config.diffusion_steps)
                    ]
                    loss = sum(item[0] for item in losses) / config.diffusion_steps
                    n = losses[0][1]
                else:
                    loss, n = batch_loss(
                        validation, masks, validation_availability, indices, rng
                    )
                total += loss.item() * n
                count += n
        validation_loss = total / count
        logger.info(
            "epoch=%d train_loss=%.6g validation_loss=%.6g lr=%.6g",
            epoch,
            train_loss,
            validation_loss,
            learning_rate,
        )
        final = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": learning_rate,
        }
        if epoch_log is not None:
            epoch_log.append(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "train_loss": float(train_loss),
                    "validation_loss": float(validation_loss),
                    "learning_rate": float(learning_rate),
                }
            )
    # Reference CSDI behaviour: train every epoch and keep the final weights.
    # Validation loss is only logged; it never selects or restores a checkpoint.
    if checkpoint is not None:
        _save_checkpoint(
            checkpoint,
            {
                "model_state_dict": model.state_dict(),
                "config": asdict(config),
                "objective": getattr(
                    objective, "__qualname__", type(objective).__qualname__
                ),
                "stage": "densifier",
                "factor": None,
                "target_dt": dt,
                "seed": seed,
                **final,
                "mask_policy": "bandit" if controller else "sampler",
            },
        )
    model.eval()
    return model


def _alignment_parameters(parameters: list[Tensor], last_n: int) -> list[Tensor]:
    if last_n <= 0 or last_n >= len(parameters):
        return parameters
    return parameters[-last_n:]


def _flat_grads(parameters: list[Tensor]) -> Tensor:
    pieces = []
    for param in parameters:
        if param.grad is None:
            pieces.append(
                torch.zeros(param.numel(), device=param.device, dtype=param.dtype)
            )
        else:
            pieces.append(param.grad.detach().reshape(-1))
    if not pieces:
        raise ValueError("no parameters to flatten")
    return torch.cat(pieces)


def _cosine(left: Tensor, right: Tensor) -> Tensor:
    denom = left.norm() * right.norm()
    if float(denom) < 1e-12:
        return left.new_zeros(())
    return (left @ right) / denom


def _loss(
    model,
    target,
    mask,
    alpha_bar,
    rng,
    dt,
    objective,
    *,
    step=None,
    availability,
):
    """Denoising loss on SSL targets ``mask``; conditioning is available & ~mask."""
    steps = (
        torch.randint(len(alpha_bar), (len(target),), generator=rng, device="cpu")
        if step is None
        else torch.full((len(target),), step, dtype=torch.long)
    )
    noise = torch.randn(
        target.shape, generator=rng, dtype=target.dtype, device="cpu"
    ).to(target.device)
    steps = steps.to(target.device)
    alpha = alpha_bar[steps, None, None]
    conditioning = availability & ~mask
    observed = torch.where(conditioning, target, torch.zeros_like(target))
    noised = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
    noisy = torch.where(mask, noised, observed)
    prediction = model(noisy, steps, observed=observed, mask=~conditioning, dt=dt)
    batch = DenoisingBatch(
        clean=target,
        noisy=noisy,
        noise=noise,
        observed=observed,
        mask=~conditioning,
        steps=steps,
        alpha_bar=alpha,
        dt=dt,
        loss_mask=mask,
    )
    return objective(prediction, batch)


def _save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
