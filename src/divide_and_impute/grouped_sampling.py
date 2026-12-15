"""Fill the missing cells a few groups at a time.

A self-supervised denoiser is trained on tasks of one kind: predict a set of
target cells from the conditioning cells, while the natural gaps hold zeros or
scaled noise (``TrainingConfig.unavailable_fill``). Sampling every missing cell
at once shows it something else: noise at every hidden cell.

``GroupedDDPMSampler`` samples one group of missing cells per pass and shows
the other missing cells the way training showed natural gaps, so every pass is
a task of the kind the model was trained on. It needs no retraining and reads
nothing but the observed values. See archive/docs/optimal_masking.md, section 2.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn

from divide_and_impute.conditioning import prepare_observations
from divide_and_impute.contracts import Array, Mask, positive_int
from divide_and_impute.samplers import DDPMSampler
from divide_and_impute.training import TrainingConfig


def group_labels(
    hidden: Mask,
    groups: int,
    rng: np.random.Generator,
    *,
    mode: Literal["runs", "spans", "steps", "cells"] = "runs",
) -> np.ndarray:
    """Group index of every cell of a ``(batch, time, channels)`` hidden mask.

    ``cells`` draws a group for each cell. ``runs`` gives every run of hidden
    steps in a channel the group of its start time, so a gap is filled in one
    piece and a block hidden in all channels stays together. Two channels
    whose gaps start at different times can still land in two groups while
    both are hidden. ``spans`` rules that out: every stretch of time steps in
    which some channel is hidden is one unit, so all cells hidden at one time
    step are filled in the same pass. It has fewer units to split, and a
    single one where the gaps leave no time step fully observed. ``steps`` is
    for that case, values missing at scattered single cells: every time step
    is a unit, so the cells of a time step stay together and a gap that runs
    over several steps does not.
    """
    positive_int("groups", groups)
    hidden = np.asarray(hidden, dtype=bool)
    if hidden.ndim != 3:
        raise ValueError("hidden must be (batch, time, channels)")
    if mode == "cells":
        return rng.integers(0, groups, size=hidden.shape)
    if mode == "steps":
        by_step = rng.integers(0, groups, size=hidden.shape[:2])
        return np.broadcast_to(by_step[:, :, None], hidden.shape).copy()
    if mode not in ("runs", "spans"):
        raise ValueError("mode must be 'runs', 'spans', 'steps' or 'cells'")
    if mode == "spans":
        hidden = np.broadcast_to(hidden.any(axis=2, keepdims=True), hidden.shape)
    batch, length, channels = hidden.shape
    before = np.concatenate(
        (np.zeros((batch, 1, channels), dtype=bool), hidden[:, :-1]), axis=1
    )
    time = np.arange(length)[None, :, None]
    run_start = np.maximum.accumulate(np.where(hidden & ~before, time, -1), axis=1)
    by_start = rng.integers(0, groups, size=(batch, length))
    return by_start[np.arange(batch)[:, None, None], np.maximum(run_start, 0)]


def window_score_totals(draws: Array, target: Array, cells: Mask) -> np.ndarray:
    """CRPS of an ensemble of draws, summed over ``cells`` in each window.

    ``draws`` is ``(windows, draws, time, channels)`` and ``target`` and
    ``cells`` are ``(windows, time, channels)``. The score of a cell is the one
    :func:`divide_and_impute.metrics.crps` averages. ``target`` is read at the
    cells of ``cells`` only, so scoring held-out observed cells never touches
    a value that was not observed.
    """
    cells = np.asarray(cells, dtype=bool)
    target = np.where(cells, np.asarray(target, dtype=np.float64), 0.0)
    draws = np.asarray(draws, dtype=np.float64)
    if draws.ndim != 4 or target.shape != (draws.shape[0], *draws.shape[2:]):
        raise ValueError("draws must be (windows, draws, time, channels)")
    errors = np.sort(draws - target[:, None], axis=1)
    count = draws.shape[1]
    weights = (2 * np.arange(1, count + 1) - count - 1) / count**2
    scores = np.abs(errors).mean(axis=1) - np.sum(
        errors * weights[None, :, None, None], axis=1
    )
    return np.where(cells, scores, 0.0).sum(axis=(1, 2))


def paired_score_change(first: Array, second: Array) -> dict[str, float]:
    """Relative change of ``second`` against ``first``, with a standard error.

    ``first`` and ``second`` hold one score total per window for two samplers
    scored on the same cells, for instance the CRPS of one-shot and of grouped
    sampling summed over the held-out observed cells of each window. The
    windows are the sampling units: ``change`` is the ratio of the summed
    differences to the summed first scores, and ``standard_error`` the
    delta-method error of that ratio. ``z`` below -2 says the second sampler is
    better by more than the windows and the sampling noise explain. Windows
    where both totals are zero hold no scored cell and are left out.

    Scored on held-out observed cells this compares two samplers without a
    dense value. See archive/docs/optimal_masking.md, section 2.8.
    """
    a = np.asarray(first, dtype=np.float64).ravel()
    b = np.asarray(second, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError("first and second must hold one total per window")
    keep = (a != 0) | (b != 0)
    a, b = a[keep], b[keep]
    if len(a) < 2 or a.sum() <= 0:
        raise ValueError("need two or more scored windows with a positive first score")
    change = float((b - a).sum() / a.sum())
    residual = (b - a) - change * a
    count = len(a)
    error = float(np.sqrt(count / (count - 1) * np.sum(residual**2)) / a.sum())
    return {
        "change": change,
        "standard_error": error,
        "z": change / error if error > 1e-12 * max(abs(change), 1.0) else 0.0,
        "n_windows": count,
    }


class _OneGroup(nn.Module):
    """Show the denoiser one group of hidden cells; the rest look like training."""

    def __init__(
        self,
        model: nn.Module,
        active: np.ndarray,
        alpha_bar: Tensor | None,
        generator: torch.Generator | None,
    ):
        super().__init__()
        self.model = model
        self.alpha_bar = alpha_bar  # None: zeros at the other hidden cells
        self.generator = generator
        parameter = next(model.parameters())
        self.register_buffer(
            "active", torch.as_tensor(active, device=parameter.device), persistent=False
        )

    def forward(self, noisy, steps, *, observed, mask, dt):
        fill = torch.zeros_like(noisy)
        if self.alpha_bar is not None:
            scale = (1 - self.alpha_bar[steps]).sqrt()[:, None, None]
            noise = torch.randn(
                noisy.shape, generator=self.generator, dtype=noisy.dtype
            )
            fill = scale * noise.to(noisy.device)
        shown = torch.where(mask & ~self.active, fill, noisy)
        return self.model(shown, steps, observed=observed, mask=mask, dt=dt)


class _LateGroups(nn.Module):
    """Group at the low-noise steps only, inside one reverse pass.

    At a step below ``group_below`` the denoiser is called once per group, each
    time with the other hidden cells shown as training showed natural gaps, and
    every hidden cell takes the prediction of the call that showed its own
    group. At the steps above it there is one call that shows every hidden cell.
    """

    def __init__(
        self,
        model: nn.Module,
        labels: np.ndarray,
        groups: int,
        alpha_bar: Tensor | None,
        generator: torch.Generator | None,
        group_below: int,
    ):
        super().__init__()
        self.model = model
        self.groups = groups
        self.alpha_bar = alpha_bar  # None: zeros at the other hidden cells
        self.generator = generator
        self.group_below = group_below
        parameter = next(model.parameters())
        self.register_buffer(
            "labels", torch.as_tensor(labels, device=parameter.device), persistent=False
        )

    def forward(self, noisy, steps, *, observed, mask, dt):
        grouped = (steps < self.group_below)[:, None, None]
        if not grouped.any():
            return self.model(noisy, steps, observed=observed, mask=mask, dt=dt)
        out = torch.zeros_like(noisy)
        for group in range(self.groups):
            active = mask & (self.labels == group)
            if not active.any():
                continue
            fill = torch.zeros_like(noisy)
            if self.alpha_bar is not None:
                scale = (1 - self.alpha_bar[steps]).sqrt()[:, None, None]
                noise = torch.randn(
                    noisy.shape, generator=self.generator, dtype=noisy.dtype
                )
                fill = scale * noise.to(noisy.device)
            shown = torch.where(mask & ~active & grouped, fill, noisy)
            prediction = self.model(shown, steps, observed=observed, mask=mask, dt=dt)
            out = torch.where(active, prediction, out)
        return out


class GroupedDDPMSampler:
    """DDPM imputation that fills ``groups`` groups of hidden cells in turn.

    ``unavailable_fill`` must be the value the model was trained with: it is
    what the hidden cells outside the current group hold. Draws of different
    groups are independent given the observed values.

    ``group_below`` restricts the grouping to diffusion steps below that index
    (the low-noise end). The steps above it are run once for all hidden cells,
    as in one-shot sampling, so a draw costs
    ``(diffusion_steps - group_below) + groups * group_below`` denoiser calls
    instead of ``groups * diffusion_steps``. With ``None`` every group runs
    its own full pass.

    After a call, ``last_labels`` holds the group of every cell of that call
    (``group_labels``), for scores that ask which cells were drawn together.
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        *,
        groups: int = 3,
        mode: Literal["runs", "spans", "steps", "cells"] = "runs",
        unavailable_fill: Literal["zeros", "noise"] | None = None,
        prediction_type: Literal["noise", "clean"] = "noise",
        group_below: int | None = None,
    ):
        positive_int("groups", groups)
        if group_below is not None:
            positive_int("group_below", group_below)
        if mode not in ("runs", "spans", "steps", "cells"):
            raise ValueError("mode must be 'runs', 'spans', 'steps' or 'cells'")
        fill = config.unavailable_fill if unavailable_fill is None else unavailable_fill
        if fill not in ("zeros", "noise"):
            raise ValueError("unavailable_fill must be 'zeros' or 'noise'")
        self.model = model
        self.config = config
        self.groups = groups
        self.mode = mode
        self.unavailable_fill = fill
        self.prediction_type = prediction_type
        self.group_below = group_below
        self.last_labels: np.ndarray | None = None

    @torch.no_grad()
    def sample(
        self,
        observed: Array,
        *,
        factor: int,
        n_samples: int,
        dt: float,
        rng: np.random.Generator,
        mask: Mask | None = None,
        times: Array | None = None,
    ) -> Array:
        """Fill ``mask=True`` cells; same contract as ``DDPMSampler.sample``."""
        positive_int("n_samples", n_samples)
        if mask is None or factor != 1:
            raise ValueError("Grouped sampling fills mask=True cells at factor=1")
        observed, hidden, _ = prepare_observations(
            observed, factor=1, dt=dt, mask=mask, times=times
        )
        labels = group_labels(hidden, self.groups, rng, mode=self.mode)
        self.last_labels = labels
        alpha_bar = generator = None
        if self.unavailable_fill == "noise":
            parameter = next(self.model.parameters())
            beta = self.config.betas(dtype=parameter.dtype, device=parameter.device)
            alpha_bar = (1 - beta).cumprod(0)
            generator = torch.Generator().manual_seed(int(rng.integers(2**63)))
        out = np.repeat(observed[:, None], n_samples, axis=1)
        per_pass = max(1, self.config.batch_size // n_samples)
        for start in range(0, len(observed), per_pass):
            rows = slice(start, start + per_pass)
            config = replace(self.config, batch_size=len(observed[rows]) * n_samples)
            if self.group_below is not None:
                shown = _LateGroups(
                    self.model,
                    np.repeat(labels[rows], n_samples, axis=0),
                    self.groups,
                    alpha_bar,
                    generator,
                    self.group_below,
                )
                out[rows] = DDPMSampler(
                    shown, config, prediction_type=self.prediction_type
                ).sample(
                    observed[rows],
                    factor=1,
                    n_samples=n_samples,
                    dt=dt,
                    rng=rng,
                    mask=hidden[rows],
                    times=None if times is None else np.asarray(times)[rows],
                )
                continue
            for group in range(self.groups):
                active = hidden[rows] & (labels[rows] == group)
                if not active.any():
                    continue
                shown = _OneGroup(
                    self.model,
                    np.repeat(active, n_samples, axis=0),
                    alpha_bar,
                    generator,
                )
                draws = DDPMSampler(
                    shown, config, prediction_type=self.prediction_type
                ).sample(
                    observed[rows],
                    factor=1,
                    n_samples=n_samples,
                    dt=dt,
                    rng=rng,
                    mask=hidden[rows],
                    times=None if times is None else np.asarray(times)[rows],
                )
                out[rows] = np.where(active[:, None], draws, out[rows])
        return out
