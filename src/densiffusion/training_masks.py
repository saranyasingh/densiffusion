"""Training masks: which observed cells are hidden as targets in a training step.

A ``MaskArm`` names one way of hiding cells (a family and its rate);
``MaskSampler`` draws the hidden cells of a batch of windows for an arm.
``DEFAULT_FAMILY_ARMS`` are the five arms of the even mix that every model of
the grouped-sampling suite is trained with.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
        return masks.mix(indices, rng, historical_prob=float(arm.historical_prob))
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
