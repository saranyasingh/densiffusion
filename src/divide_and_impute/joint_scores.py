"""Scores for a set of draws: the metrics of the CSDI paper, and joint checks.

A score computed cell by cell (CRPS, MAE, RMSE) sees the distribution of each
cell and nothing else. It cannot tell draws in which two cells rise and fall
together from draws in which each cell is right and the two are unrelated.
Take two cells that are both high or both low, each with probability one half.
Draws that give each cell its own fair coin have the right distribution in
every cell and put both cells high in a quarter of the draws, where the truth
does so in half. The scores of sums, of whole windows and of pairs below are
the ones that see this.

:func:`paper_scores` holds the metrics of Tashiro et al., "CSDI" (2021),
appendix E.3: CRPS by quantile losses at 19 levels, normalised by the summed
absolute targets (Eq. 17 and 18), CRPS-sum (Eq. 19), and MAE, RMSE and MSE of
the median draw. :func:`joint_scores` adds the energy score, the variogram
score and the two direct readings of dependence. :func:`shuffle_groups` gives
the control: the same draws with the link between groups of cells removed.

Every function takes ``draws`` shaped ``(windows, draws, time, channels)`` and
``target``, ``cells`` and ``labels`` shaped ``(windows, time, channels)``, as
:mod:`divide_and_impute.grouped_sampling` does. ``target`` is read at ``cells``
only. See archive/docs/optimal_masking.md, section 2.10.
"""

from __future__ import annotations

import numpy as np

from divide_and_impute.contracts import Array, Mask
from divide_and_impute.grouped_sampling import paired_score_change

QUANTILE_LEVELS = np.arange(1, 20) / 20.0  # 0.05 ... 0.95, CSDI appendix E.3

# Per-window totals of ``paper_scores`` and ``joint_scores`` that two samplers
# scored on the same cells can be compared on, window by window.
PAIRED_TOTALS = (
    "crps",
    "crps_sum",
    "crps_time_sum",
    "crps_window_sum",
    "abs_error",
    "squared_error",
    "energy",
    "variogram_cross",
    "variogram_within",
)


def quantile_crps(draws: Array, target: Array, *, axis: int) -> np.ndarray:
    """CRPS of an ensemble by the quantile losses of CSDI (appendix E.3, Eq. 17).

    ``draws`` holds the ensemble along ``axis`` and has the shape of ``target``
    without it. The loss of level ``a`` at quantile ``q`` is
    ``(a - 1[x < q]) (x - q)``; the score is twice its mean over the 19 levels.
    """
    draws = np.asarray(draws, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    quantiles = np.quantile(draws, QUANTILE_LEVELS, axis=axis)
    if quantiles.shape[1:] != target.shape:
        raise ValueError("draws without the ensemble axis must match target")
    error = target[None] - quantiles
    level = QUANTILE_LEVELS.reshape(-1, *([1] * target.ndim))
    loss = np.where(error >= 0, level * error, (level - 1.0) * error)
    return 2.0 * loss.mean(axis=0)


def _checked(draws: Array, target: Array, cells: Mask):
    draws = np.asarray(draws, dtype=np.float64)
    cells = np.asarray(cells, dtype=bool)
    if draws.ndim != 4 or cells.shape != (draws.shape[0], *draws.shape[2:]):
        raise ValueError("draws must be (windows, draws, time, channels)")
    target = np.asarray(target, dtype=np.float64)
    if target.shape != cells.shape:
        raise ValueError("target and cells must be (windows, time, channels)")
    if draws.shape[1] < 2:
        raise ValueError("need two or more draws")
    return draws, np.where(cells, target, 0.0), cells


def paper_scores(
    draws: Array,
    target: Array,
    cells: Mask,
    *,
    scale: Array | None = None,
    shift: Array | None = None,
) -> dict:
    """The metrics of the CSDI paper on the imputation targets ``cells``.

    ``scale`` and ``shift`` (one value per channel) take normalised values back
    to the units of the data, where the paper scores its forecasting sets.

    - ``crps``: Eq. 18, the summed cell scores over the summed ``|target|``.
    - ``crps_sum``: Eq. 19. At each time step the targets of all channels are
      summed, in the draws and in the truth, and the sum is scored. The
      denominator is the summed ``|sum of targets|``, as in the paper's code;
      for data that are never negative it equals that of Eq. 18.
    - ``crps_time_sum`` and ``crps_window_sum``: the same with the sum taken
      over the time steps of a channel, and over all targets of a window. They
      are not in the paper; a sum over time crosses gaps that a sum over
      channels at one time step does not.
    - ``mae``, ``rmse``, ``mse``: errors of the median draw.

    ``totals`` holds the numerator of each score for every window, so that
    :func:`compare_scores` can pair two samplers scored on the same cells.
    """
    draws, target, cells = _checked(draws, target, cells)
    if scale is not None:
        draws = draws * np.asarray(scale, dtype=np.float64)
        target = target * np.asarray(scale, dtype=np.float64)
    if shift is not None:
        draws = draws + np.asarray(shift, dtype=np.float64)
        target = target + np.asarray(shift, dtype=np.float64)
    target = np.where(cells, target, 0.0)
    held = np.where(cells[:, None], draws, 0.0)
    n_cells = int(cells.sum())
    if n_cells == 0:
        raise ValueError("no scored cell")

    totals: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    cell = np.where(cells, quantile_crps(draws, target, axis=1), 0.0)
    totals["crps"] = cell.sum(axis=(1, 2))
    scores["crps"] = float(cell.sum() / np.abs(target).sum())
    for name, axes in (
        ("crps_sum", (2,)),  # over channels, one sum per time step
        ("crps_time_sum", (1,)),  # over time, one sum per channel
        ("crps_window_sum", (1, 2)),  # over both, one sum per window
    ):
        draw_axes = tuple(axis + 1 for axis in axes)
        truth = target.sum(axis=axes)
        any_cell = cells.any(axis=axes)
        summed = np.where(
            any_cell, quantile_crps(held.sum(axis=draw_axes), truth, axis=1), 0.0
        )
        per_window = summed.reshape(len(summed), -1).sum(axis=1)
        totals[name] = per_window
        scores[name] = float(per_window.sum() / np.abs(truth).sum())
    error = np.where(cells, np.median(draws, axis=1) - target, 0.0)
    totals["abs_error"] = np.abs(error).sum(axis=(1, 2))
    totals["squared_error"] = (error**2).sum(axis=(1, 2))
    scores["mae"] = float(totals["abs_error"].sum() / n_cells)
    scores["mse"] = float(totals["squared_error"].sum() / n_cells)
    scores["rmse"] = float(np.sqrt(scores["mse"]))
    return {
        "n_windows": int(len(draws)),
        "n_draws": int(draws.shape[1]),
        "n_cells": n_cells,
        **scores,
        "totals": {name: values.tolist() for name, values in totals.items()},
    }


def joint_scores(draws: Array, target: Array, cells: Mask, labels: Array) -> dict:
    """Scores of whole windows and of pairs of the scored cells.

    ``labels`` gives the group of every cell (``group_labels``). A pair of
    scored cells of one window is *within* when both cells carry one label and
    *cross* when they carry two; grouped sampling draws cross pairs
    independently of each other. ``same_time`` pairs are two channels at one
    time step, whatever their groups, and ``same_time_cross`` those of them
    that lie in two groups.

    - ``energy``: mean over windows of the energy score of the vector of
      scored cells, ``E|X - y| - E|X - X'| / 2`` with Euclidean norms and
      distinct draws. Proper for the joint distribution.
    - ``variogram_*``: variogram score of order one half,
      ``(|y_a - y_b|^0.5 - E|X_a - X_b|^0.5)^2`` averaged over the pairs of a
      kind. It is sensitive to how cells move together and blind to a shift
      common to both.
    - ``same_side_predicted_*`` and ``same_side_realised_*``: how often the two
      cells of a pair lie on one side of their own median draws, counted over
      the draws and for the truth. Draws that are independent across a pair
      predict one half. If the truth is on one side more often than the draws
      predict, the draws under-state how much the two cells move together.
    - ``correlation_*``: mean correlation, over the draws, of the two cells.

    ``totals`` holds, for every window, the energy score and the cross and
    within variogram sums (for :func:`compare_scores`), and for each kind of
    pair the number of pairs and the summed ``same_side`` readings (for
    :func:`same_side_gap`).
    """
    draws, target, cells = _checked(draws, target, cells)
    labels = np.asarray(labels)
    if labels.shape != cells.shape:
        raise ValueError("labels must be (windows, time, channels)")
    count, channels = draws.shape[1], draws.shape[3]
    kinds = ("cross", "within", "same_time", "same_time_cross")
    measures = ("variogram", "same_side_predicted", "same_side_realised")
    totals = {name: [] for name in ("energy", "variogram_cross", "variogram_within")}
    for kind in kinds:
        for name in ("pairs", "same_side_predicted", "same_side_realised"):
            totals[f"{name}_{kind}"] = []
    pairs = dict.fromkeys(kinds, 0)
    correlated = dict.fromkeys(kinds, 0)
    sums = {
        f"{name}_{kind}": 0.0 for name in (*measures, "correlation") for kind in kinds
    }
    for window in range(len(draws)):
        index = np.flatnonzero(cells[window].ravel())
        x = draws[window].reshape(count, -1)[:, index]
        y = target[window].ravel()[index]
        group = labels[window].ravel()[index]
        time = index // channels
        # Energy score with distinct pairs of draws.
        gram = x @ x.T
        square = np.diag(gram)
        apart = np.sqrt(np.maximum(square[:, None] + square[None, :] - 2 * gram, 0.0))
        totals["energy"].append(
            float(
                np.linalg.norm(x - y, axis=1).mean()
                - 0.5 * apart.sum() / (count * (count - 1))
            )
            if len(index)
            else 0.0
        )
        upper = np.triu(np.ones((len(index), len(index)), dtype=bool), 1)
        same_group = group[:, None] == group[None, :]
        same_time = time[:, None] == time[None, :]
        which = {
            "cross": upper & ~same_group,
            "within": upper & same_group,
            "same_time": upper & same_time,
            "same_time_cross": upper & same_time & ~same_group,
        }
        values = {}
        # Variogram score of order one half.
        spread = np.sqrt(np.abs(x[:, :, None] - x[:, None, :])).mean(axis=0)
        values["variogram"] = (np.sqrt(np.abs(y[:, None] - y[None, :])) - spread) ** 2
        # Same side of the median draw: over the draws, and for the truth.
        median = np.median(x, axis=0)
        side = np.sign(x - median)
        values["same_side_predicted"] = (1.0 + side.T @ side / count) / 2.0
        truth_side = np.sign(y - median)
        values["same_side_realised"] = (
            1.0 + truth_side[:, None] * truth_side[None, :]
        ) / 2.0
        # Correlation over the draws; a cell whose draws are all equal has none.
        centred = x - x.mean(axis=0)
        deviation = np.sqrt((centred**2).sum(axis=0))
        varies = deviation > 1e-12
        both_vary = varies[:, None] & varies[None, :]
        correlation = (centred.T @ centred) / np.where(
            both_vary, deviation[:, None] * deviation[None, :], np.inf
        )
        for kind in kinds:
            chosen = which[kind]
            pairs[kind] += int(chosen.sum())
            totals[f"pairs_{kind}"].append(int(chosen.sum()))
            for name in measures:
                total = float(values[name][chosen].sum())
                sums[f"{name}_{kind}"] += total
                if name != "variogram":
                    totals[f"{name}_{kind}"].append(total)
            correlated[kind] += int((chosen & both_vary).sum())
            sums[f"correlation_{kind}"] += float(correlation[chosen & both_vary].sum())
        for kind in ("cross", "within"):
            totals[f"variogram_{kind}"].append(
                float(values["variogram"][which[kind]].sum())
            )
    out: dict = {
        "n_windows": int(len(draws)),
        "n_draws": int(count),
        "energy": float(np.mean(totals["energy"])),
    }
    for kind in kinds:
        out[f"pairs_{kind}"] = int(pairs[kind])
        for name in measures:
            out[f"{name}_{kind}"] = sums[f"{name}_{kind}"] / max(pairs[kind], 1)
        out[f"correlation_{kind}"] = sums[f"correlation_{kind}"] / max(
            correlated[kind], 1
        )
    out["totals"] = totals
    return out


def same_side_gap(scores: dict, kind: str, other: dict | None = None) -> dict:
    """How far the truth's share of same-side pairs lies above the draws' share.

    ``scores`` is a result of :func:`joint_scores` or :func:`score_draws` and
    ``kind`` one of its kinds of pairs. ``gap`` is ``same_side_realised`` minus
    ``same_side_predicted``. It is zero for draws that move together as the
    truth does and positive for draws that are too independent of each other
    (one half for the two cells of the module's example, drawn apart). An
    error common to both cells raises it too, so it is read next to the same
    gap of another sampler: with ``other``, the result is the gap of ``other``
    minus that of ``scores``, on the same pairs.

    The standard error treats windows as independent draws of the ratio of
    two sums (the pairs of one window share cells and are not independent).
    """

    def sums(result: dict) -> tuple[np.ndarray, np.ndarray]:
        totals = result["totals"]
        count = np.asarray(totals[f"pairs_{kind}"], dtype=np.float64)
        excess = np.asarray(
            totals[f"same_side_realised_{kind}"], dtype=np.float64
        ) - np.asarray(totals[f"same_side_predicted_{kind}"], dtype=np.float64)
        return count, excess

    count, excess = sums(scores)
    if other is not None:
        other_count, other_excess = sums(other)
        if not np.array_equal(count, other_count):
            raise ValueError("the two results are not on the same pairs")
        excess = other_excess - excess
    used = count > 0
    windows = int(used.sum())
    if windows == 0:
        raise ValueError(f"no pair of kind {kind}")
    gap = float(excess.sum() / count.sum())
    residual = (excess - gap * count)[used]
    error = (
        float(np.sqrt(windows / (windows - 1) * np.sum(residual**2)) / count.sum())
        if windows > 1
        else float("nan")
    )
    return {
        "gap": gap,
        "standard_error": error,
        "n_windows": windows,
        "n_pairs": int(count.sum()),
    }


def shuffle_groups(draws: Array, labels: Array, rng: np.random.Generator) -> Array:
    """The same draws with every group of cells given its own order of draws.

    Each cell keeps its set of values and each group keeps its draws whole, so
    every score computed cell by cell, or inside one group, is unchanged. What
    goes is the link between cells of different groups. Scored against the
    draws they came from, the shuffled draws say how much that link is worth.
    """
    draws = np.asarray(draws)
    labels = np.asarray(labels)
    if draws.ndim != 4 or labels.shape != (draws.shape[0], *draws.shape[2:]):
        raise ValueError("draws must be (windows, draws, time, channels)")
    out = draws.copy()
    for window in range(len(draws)):
        for group in np.unique(labels[window]):
            member = labels[window] == group
            order = rng.permutation(draws.shape[1])
            out[window][:, member] = draws[window][order][:, member]
    return out


def rank_repair(values: Array, order: Array) -> Array:
    """Draws with the values of ``values`` and the ordering of ``order``.

    Both are ``(windows, draws, time, channels)`` draws of the same windows.
    At every cell the values of ``values`` are sorted and handed out by the
    ranks of ``order`` there: the draw that is lowest in ``order`` gets the
    lowest value, and so on. Every cell keeps exactly its set of values, so
    every score computed cell by cell (CRPS, MAE of the median) is unchanged.
    How the cells of one draw move together is taken from ``order``, because
    one draw of ``order`` supplies the ranks at every cell of its window.
    Ties in ``order`` are broken by draw index.
    """
    values, order = np.asarray(values), np.asarray(order)
    if values.ndim != 4 or values.shape != order.shape:
        raise ValueError("both must be (windows, draws, time, channels), same shape")
    ranks = np.argsort(np.argsort(order, axis=1, kind="stable"), axis=1, kind="stable")
    return np.take_along_axis(np.sort(values, axis=1), ranks, axis=1)


def score_draws(
    draws: Array,
    target: Array,
    cells: Mask,
    labels: Array,
    *,
    scale: Array | None = None,
    shift: Array | None = None,
) -> dict:
    """:func:`paper_scores` in the units of the data and :func:`joint_scores`.

    The joint scores are computed on the values as given (normalised values
    weigh the channels alike), the paper's in the units ``scale`` and ``shift``
    lead to.
    """
    paper = paper_scores(draws, target, cells, scale=scale, shift=shift)
    joint = joint_scores(draws, target, cells, labels)
    totals = {**paper.pop("totals"), **joint.pop("totals")}
    return {**paper, **joint, "totals": totals}


def compare_scores(first: dict, second: dict) -> dict:
    """Relative change of every paired total from ``first`` to ``second``.

    Both are results of :func:`score_draws` (or :func:`paper_scores`) on the
    same cells. Each entry is a :func:`paired_score_change`: the change of the
    summed score, its standard error over windows, and ``z``. For the scores
    that are normalised by the targets the denominators are the same on both
    sides, so this is the relative change of the score itself. ``rmse`` is
    derived from the change of the squared error.
    """
    changes = {}
    for name in PAIRED_TOTALS:
        if name not in first["totals"] or name not in second["totals"]:
            continue
        a = np.asarray(first["totals"][name], dtype=np.float64)
        b = np.asarray(second["totals"][name], dtype=np.float64)
        if a.sum() <= 0 or np.count_nonzero((a != 0) | (b != 0)) < 2:
            continue
        changes[name] = paired_score_change(a, b)
    if "squared_error" in changes:
        squared = changes["squared_error"]
        ratio = np.sqrt(max(1.0 + squared["change"], 0.0))
        changes["rmse"] = {
            "change": float(ratio - 1.0),
            "standard_error": float(
                squared["standard_error"] / (2 * max(ratio, 1e-12))
            ),
            "n_windows": squared["n_windows"],
        }
    return changes
