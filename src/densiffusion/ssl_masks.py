"""Per-batch self-supervised target masks shaped like the real missingness."""

from __future__ import annotations

import numpy as np

STRATEGIES = ("random", "gap", "historical", "mix")


def gap_lengths(hidden: np.ndarray, *, max_length: int | None = None) -> np.ndarray:
    """Lengths of contiguous hidden runs along time.

    ``hidden`` is length-T or ``(batch, T, C)``; runs are counted per channel.
    """
    hidden = np.asarray(hidden, dtype=bool)
    if hidden.ndim == 1:
        rows = hidden[None, :]
    elif hidden.ndim == 3:
        rows = np.moveaxis(hidden, 1, 2).reshape(-1, hidden.shape[1])
    else:
        raise ValueError("hidden must be 1-D or (batch, time, channels)")
    padded = np.pad(rows.astype(np.int8), ((0, 0), (1, 1)))
    edges = np.diff(padded, axis=1)
    lengths = np.flatnonzero(edges.ravel() == -1) - np.flatnonzero(edges.ravel() == 1)
    if max_length is not None:
        lengths = np.minimum(lengths, max_length)
    return lengths.astype(np.int64)


class SSLMaskSampler:
    """Draw fresh SSL targets inside ``availability`` windows on every call.

    ``availability`` is ``(N, L, C)`` with True where a value exists. Targets
    are a subset of available cells, and every window keeps at least one target
    and one conditioning cell (so each window needs two available cells).

    Strategies:

    - ``random``: Bernoulli per step at ``rate`` (v1 shape, redrawn each call).
    - ``gap``: contiguous runs with lengths drawn from ``lengths``; the start
      rate is set so about ``rate`` of steps are covered.
    - ``historical``: CSDI's historical mask, i.e. another window's missingness
      circularly shifted by a random offset.
    - ``mix``: ``historical`` with probability ``historical_prob``, else ``gap``.

    With ``shared_channels``, ``random`` / ``gap`` hide whole time steps.
    """

    def __init__(
        self,
        availability: np.ndarray,
        *,
        rate: float,
        strategy: str = "mix",
        lengths: np.ndarray | None = None,
        historical_prob: float = 0.5,
        shared_channels: bool = False,
    ) -> None:
        availability = np.asarray(availability, dtype=bool)
        if availability.ndim != 3:
            raise ValueError("availability must be (windows, time, channels)")
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if not 0.0 < rate < 1.0:
            raise ValueError("rate must be in (0, 1)")
        if not 0.0 <= historical_prob <= 1.0:
            raise ValueError("historical_prob must be in [0, 1]")
        if (availability.sum(axis=(1, 2)) < 2).any():
            raise ValueError("every window needs at least two available cells")
        lengths = np.asarray(
            [1] if lengths is None or len(lengths) == 0 else lengths, dtype=np.int64
        )
        if (lengths < 1).any():
            raise ValueError("gap lengths must be positive")
        self.availability = availability
        self.rate = float(rate)
        self.strategy = strategy
        self.lengths = lengths
        self.historical_prob = float(historical_prob)
        self.shared_channels = bool(shared_channels)
        self.start_prob = min(1.0, -np.log1p(-self.rate) / float(lengths.mean()))

    def __call__(self, indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        available = self.availability[indices]
        n = len(indices)
        if self.strategy == "random":
            pattern = rng.random(self._shape(n)) < self.rate
        elif self.strategy == "gap":
            pattern = self._gaps(n, rng)
        elif self.strategy == "historical":
            pattern = self._historical(n, rng)
        else:
            use_history = rng.random(n) < self.historical_prob
            pattern = np.where(
                use_history[:, None, None],
                self._historical(n, rng),
                self._gaps(n, rng),
            )
        return _repair(available & pattern, available, rng)

    def _shape(self, n: int) -> tuple[int, int, int]:
        _, length, channels = self.availability.shape
        return n, length, 1 if self.shared_channels else channels

    def _gaps(self, n: int, rng: np.random.Generator) -> np.ndarray:
        shape = self._shape(n)
        starts = rng.random(shape) < self.start_prob
        run = rng.choice(self.lengths, size=shape)
        time = np.arange(shape[1])[None, :, None]
        reach = np.maximum.accumulate(np.where(starts, time + run, 0), axis=1)
        return reach > time

    def _historical(self, n: int, rng: np.random.Generator) -> np.ndarray:
        windows, length, _ = self.availability.shape
        donors = rng.integers(0, windows, size=n)
        shifts = rng.integers(0, length, size=n)
        time = (np.arange(length)[None, :] - shifts[:, None]) % length
        return ~self.availability[donors[:, None], time]


def _repair(
    targets: np.ndarray, available: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    for window, avail in zip(targets, available, strict=True):
        if not window.any():
            window.flat[rng.choice(np.flatnonzero(avail))] = True
        if not (avail & ~window).any():
            window.flat[rng.choice(np.flatnonzero(window))] = False
    return targets
