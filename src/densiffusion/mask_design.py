"""Design the self-supervised mask from the observation mask alone.

Nothing here reads a value the sparse data set does not contain. Under
missing-completely-at-random data, the loss of an imputer on a task depends on
the task's geometry (which cells are conditioning, which cell is the target)
and not on whether the gap is natural or was made by a self-supervised mask.
The geometry of the real task is fully visible: it is the observation mask.
So three questions can be answered before any model is trained:

1. ``slot_coverage`` / ``positivity_audit``: which missing cells can any
   self-supervised imputer learn at all?
2. ``task_codes`` / ``histogram`` / ``compare``: how far is a mask policy from
   the real task, as a density ratio between task geometries?
3. ``fit_mask_design``: which mixture of mask arms is closest to the real
   task, and which per-cell weights remove the rest of the gap?

``telescoping_tasks`` builds the chain of tasks whose losses add up to the
likelihood of the observed data, and ``lag_covariance`` / ``kappa_interval``
give a condition-number proxy with an error band.

See docs/optimal_masking.md for the statements these functions implement.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

# Distance buckets: 1, 2, 3-4, 5-8, 9-16, 17-32, 33+ (also "no anchor in window").
DISTANCE_EDGES = (2, 3, 5, 9, 17, 33)
N_DISTANCE = len(DISTANCE_EDGES) + 1
N_CROSS = 3
# Share of same-channel cells within DENSITY_RADIUS steps that are conditioning.
DENSITY_RADIUS = 12
DENSITY_EDGES = (0.3, 0.6)
N_DENSITY = len(DENSITY_EDGES) + 1
N_CODES = N_DISTANCE * N_DISTANCE * N_CROSS * N_DENSITY

type ArmSampler = Callable[[int, np.ndarray, np.random.Generator], np.ndarray]


def anchor_distances(conditioning: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Steps to the nearest conditioning cell on each side, same channel.

    ``conditioning`` is ``(windows, time, channels)``, True where the model is
    given a value. A side with no conditioning cell in the window gets ``time``.
    Conditioning cells get zero on both sides.
    """
    conditioning = np.asarray(conditioning, dtype=bool)
    if conditioning.ndim != 3:
        raise ValueError("conditioning must be (windows, time, channels)")
    length = conditioning.shape[1]
    time = np.arange(length)[None, :, None]
    last = np.maximum.accumulate(np.where(conditioning, time, -1), axis=1)
    left = np.where(last >= 0, time - last, length)
    nxt = np.where(conditioning, time, 2 * length)
    nxt = np.minimum.accumulate(nxt[:, ::-1], axis=1)[:, ::-1]
    right = np.where(nxt < 2 * length, nxt - time, length)
    return left, right


def task_codes(conditioning: np.ndarray) -> np.ndarray:
    """Integer geometry code of every cell seen as an imputation target.

    The code combines the distance to the nearer anchor, the distance to the
    farther anchor (same channel, bucketed by ``DISTANCE_EDGES``), how many
    other channels are conditioning at the same time step (none, at most half,
    more than half), and the share of same-channel cells within
    ``DENSITY_RADIUS`` steps that are conditioning (bucketed by
    ``DENSITY_EDGES``). Codes of conditioning cells are meaningless.
    """
    conditioning = np.asarray(conditioning, dtype=bool)
    left, right = anchor_distances(conditioning)
    near = np.digitize(np.minimum(left, right), DISTANCE_EDGES)
    far = np.digitize(np.maximum(left, right), DISTANCE_EDGES)
    channels = conditioning.shape[2]
    if channels == 1:
        cross = np.zeros(conditioning.shape, dtype=np.int64)
    else:
        others = conditioning.sum(axis=2, keepdims=True) - conditioning
        share = others / (channels - 1)
        cross = (share > 0).astype(np.int64) + (share > 0.5)
    density = np.digitize(local_density(conditioning), DENSITY_EDGES)
    return ((near * N_DISTANCE + far) * N_CROSS + cross) * N_DENSITY + density


def local_density(conditioning: np.ndarray, radius: int = DENSITY_RADIUS) -> np.ndarray:
    """Share of same-channel cells within ``radius`` steps that are conditioning."""
    conditioning = np.asarray(conditioning, dtype=bool)
    length = conditioning.shape[1]
    total = np.concatenate(
        (
            np.zeros_like(conditioning[:, :1], dtype=np.int64),
            conditioning.cumsum(axis=1),
        ),
        axis=1,
    )
    low = np.maximum(np.arange(length) - radius, 0)
    high = np.minimum(np.arange(length) + radius + 1, length)
    inside = total[:, high] - total[:, low] - conditioning
    return inside / np.maximum(high - low - 1, 1)[None, :, None]


def describe_code(code: int) -> str:
    """Readable form of one geometry code, for reports."""
    lows = (1, *DISTANCE_EDGES)
    highs = (*(edge - 1 for edge in DISTANCE_EDGES), None)

    def span(bucket: int) -> str:
        low, high = lows[bucket], highs[bucket]
        if high is None:
            return f"{low}+"
        return str(low) if low == high else f"{low}-{high}"

    cross = ("no other channel", "some other channels", "most other channels")
    density = ("sparse", "medium", "dense")
    rest, d = divmod(int(code), N_DENSITY)
    pair, c = divmod(rest, N_CROSS)
    near, far = divmod(pair, N_DISTANCE)
    return (
        f"near {span(near)}, far {span(far)}, {cross[c]} observed, "
        f"{density[d]} surroundings"
    )


def histogram(conditioning: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Share of ``cells`` (targets) in each geometry code, given ``conditioning``."""
    cells = np.asarray(cells, dtype=bool)
    if not cells.any():
        raise ValueError("cells must select at least one target")
    counts = np.bincount(task_codes(conditioning)[cells], minlength=N_CODES)
    return counts / counts.sum()


@dataclass(frozen=True)
class Shift:
    """How far a training task distribution is from the real one, in mask space."""

    uncovered: float  # real-task mass on geometries the policy never produces
    renyi2: float  # sum q_test^2 / q_train over covered codes; 1 means identical
    max_ratio: float  # largest q_test / q_train over covered codes
    effective_share: float  # 1 / renyi2: share of training cells that count
    coverage: float = 0.0  # real-task mass reproduced with weights of at most cap


def compare(q_test: np.ndarray, q_train: np.ndarray, cap: float = 10.0) -> Shift:
    """Density-ratio summaries between real-task and training-task geometries.

    ``max_ratio`` is the distribution-shift coefficient of Ye & Chen
    (arXiv:2510.02216, Corollary 1) for functions of the geometry code.
    ``renyi2`` is the factor by which importance weighting inflates variance.
    """
    q_test, q_train = np.asarray(q_test, float), np.asarray(q_train, float)
    covered = (q_test > 0) & (q_train > 0)
    uncovered = float(q_test[(q_test > 0) & ~covered].sum())
    if not covered.any():
        return Shift(uncovered, float("inf"), float("inf"), 0.0, 0.0)
    scale = q_test[covered].sum()
    ratio = (q_test[covered] / scale) / q_train[covered]
    renyi2 = float(((q_test[covered] / scale) * ratio).sum())
    coverage = float(np.minimum(q_test, cap * q_train).sum())
    return Shift(uncovered, renyi2, float(ratio.max()), 1.0 / renyi2, coverage)


def optimal_mixture(
    q_test: np.ndarray,
    q_arms: np.ndarray,
    cells_per_window: np.ndarray,
    *,
    objective: str = "coverage",
    cap: float = 10.0,
    iterations: int = 5000,
    tolerance: float = 1e-12,
) -> np.ndarray:
    """Per-window arm probabilities whose targets best match the real task.

    ``q_arms`` is ``(arms, codes)``; ``cells_per_window[k]`` is the mean number
    of targets arm ``k`` makes per window. Targets are pooled over a batch, so a
    window drawn from arm ``k`` contributes that many cells. The share of
    target cells from each arm is optimised, then converted to probabilities.

    ``coverage`` (default) maximises ``sum min(q_test, cap * q_mix)``: the share
    of the real task that training reproduces with importance weights of at most
    ``cap``. ``renyi2`` minimises ``sum q_test^2 / q_mix`` (variance of the
    importance-weighted risk) and ``max`` minimises ``max q_test / q_mix`` (the
    distribution-shift coefficient); both chase geometries that an arm produces
    only by accident, so prefer ``coverage``. ``coverage`` and ``max`` are
    linear programs and need scipy. Codes no arm can produce are left out;
    ``compare`` reports their mass.
    """
    q_test = np.asarray(q_test, float)
    q_arms = np.asarray(q_arms, float)
    cells_per_window = np.asarray(cells_per_window, float)
    if q_arms.ndim != 2 or q_arms.shape[1] != q_test.shape[0]:
        raise ValueError("q_arms must be (arms, codes)")
    if cells_per_window.shape != (len(q_arms),) or (cells_per_window <= 0).any():
        raise ValueError("cells_per_window must be positive, one per arm")
    keep = (q_test > 0) & (q_arms.sum(axis=0) > 0)
    if not keep.any():
        raise ValueError("no arm produces any real-task geometry")
    target = q_test[keep] / q_test[keep].sum()
    arms = q_arms[:, keep]
    if objective == "coverage":
        share = _coverage_share(q_test[keep], arms, cap)
    elif objective == "max":
        share = _minimax_share(target, arms)
    elif objective == "renyi2":
        share = np.full(len(arms), 1.0 / len(arms))
        value = np.inf
        for _ in range(iterations):
            mix = share @ arms
            # Multiplicative step for sum c / mix (A-optimal design, power 1/2).
            gradient = (arms * (target / mix) ** 2).sum(axis=1)
            new = share * np.sqrt(gradient)
            new /= new.sum()
            new_value = float((target**2 / (new @ arms)).sum())
            if new_value > value - tolerance:
                break
            share, value = new, new_value
    else:
        raise ValueError("objective must be 'coverage', 'renyi2' or 'max'")
    probs = share / cells_per_window
    return probs / probs.sum()


def _coverage_share(target: np.ndarray, arms: np.ndarray, cap: float) -> np.ndarray:
    from scipy.optimize import linprog

    # maximise sum(s) with s <= target and s <= cap * share @ arms.
    n_arms, n_codes = arms.shape
    cost = np.concatenate((np.zeros(n_arms), -np.ones(n_codes)))
    upper = np.concatenate((-cap * arms.T, np.eye(n_codes)), axis=1)
    result = linprog(
        cost,
        A_ub=upper,
        b_ub=np.zeros(n_codes),
        A_eq=np.concatenate((np.ones(n_arms), np.zeros(n_codes)))[None],
        b_eq=[1.0],
        bounds=[(0, None)] * n_arms + [(0, t) for t in target],
    )
    if not result.success:
        raise RuntimeError(f"coverage mixture failed: {result.message}")
    share = np.clip(result.x[:n_arms], 0, None)
    return share / share.sum()


def _minimax_share(target: np.ndarray, arms: np.ndarray) -> np.ndarray:
    from scipy.optimize import linprog

    # maximise u subject to share @ arms >= u * target, share on the simplex.
    n_arms, n_codes = arms.shape
    cost = np.zeros(n_arms + 1)
    cost[-1] = -1.0
    upper = np.concatenate((-arms.T, target[:, None]), axis=1)
    result = linprog(
        cost,
        A_ub=upper,
        b_ub=np.zeros(n_codes),
        A_eq=np.concatenate((np.ones(n_arms), [0.0]))[None],
        b_eq=[1.0],
        bounds=[(0, None)] * (n_arms + 1),
    )
    if not result.success:
        raise RuntimeError(f"minimax mixture failed: {result.message}")
    share = np.clip(result.x[:n_arms], 0, None)
    return share / share.sum()


@dataclass(frozen=True)
class MaskDesign:
    """A static mask policy fitted in mask space: arm mixture plus cell weights."""

    arm_probs: np.ndarray
    weights: np.ndarray  # per geometry code, mean one over training targets
    q_test: np.ndarray
    q_arms: np.ndarray
    cells_per_window: np.ndarray
    shift_even: Shift
    shift_design: Shift
    weight_cap: float
    report: dict = field(default_factory=dict)

    def choose_arms(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(len(self.arm_probs), size=n, p=self.arm_probs)

    def cell_weights(self, conditioning: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Importance weight of every target cell; zero elsewhere."""
        targets = np.asarray(targets, dtype=bool)
        return np.where(targets, self.weights[task_codes(conditioning)], 0.0)


def _mixture_histogram(
    probs: np.ndarray, q_arms: np.ndarray, cells_per_window: np.ndarray
) -> np.ndarray:
    share = probs * cells_per_window
    return (share / share.sum()) @ q_arms


def fit_mask_design(
    sample_arm: ArmSampler,
    n_arms: int,
    availability: np.ndarray,
    *,
    task_availability: np.ndarray | None = None,
    arm_probs: Sequence[float] | None = None,
    objective: str = "coverage",
    draws: int = 8,
    weight_cap: float = 10.0,
    seed: int = 0,
) -> MaskDesign:
    """Fit the arm mixture and cell weights that match training to the real task.

    ``sample_arm(arm, indices, rng)`` returns SSL targets for the availability
    windows ``indices``. ``availability`` is ``(windows, time, channels)``, True
    where a value exists. The real task is "fill ``~task_availability`` given
    ``task_availability``" (defaults to ``availability``): its geometry is read
    straight off the natural missingness. Each arm is simulated ``draws`` times
    per window; no values and no model are involved.

    With ``arm_probs`` the mixture is kept as given (for example the even mix)
    and only the per-cell weights are fitted.
    """
    availability = np.asarray(availability, dtype=bool)
    task = (
        availability
        if task_availability is None
        else np.asarray(task_availability, dtype=bool)
    )
    if not (~task).any():
        raise ValueError("the real task has no missing cell")
    q_test = histogram(task, ~task)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(availability))
    counts = np.zeros((n_arms, N_CODES))
    cells = np.zeros(n_arms)
    for arm in range(n_arms):
        for _ in range(draws):
            targets = np.asarray(sample_arm(arm, indices, rng), dtype=bool)
            if (targets & ~availability).any():
                raise ValueError("an arm proposed a target that is not available")
            codes = task_codes(availability & ~targets)[targets]
            counts[arm] += np.bincount(codes, minlength=N_CODES)
            cells[arm] += targets.sum()
    if (cells == 0).any():
        raise ValueError("an arm produced no targets")
    q_arms = counts / cells[:, None]
    cells_per_window = cells / (draws * len(availability))
    even = np.full(n_arms, 1.0 / n_arms)
    if arm_probs is None:
        probs = optimal_mixture(
            q_test, q_arms, cells_per_window, objective=objective, cap=weight_cap
        )
    else:
        probs = np.asarray(arm_probs, float)
        if probs.shape != (n_arms,) or (probs < 0).any() or probs.sum() <= 0:
            raise ValueError("arm_probs must be nonnegative, one per arm")
        probs = probs / probs.sum()
    q_mix = _mixture_histogram(probs, q_arms, cells_per_window)
    q_even = _mixture_histogram(even, q_arms, cells_per_window)
    ratio = np.divide(q_test, q_mix, out=np.zeros(N_CODES), where=q_mix > 0)
    ratio = np.minimum(ratio, weight_cap)
    mean = float((q_mix * ratio).sum())
    weights = ratio / mean if mean > 0 else np.ones(N_CODES)
    order = np.argsort(-q_test)[:8]
    report = {
        "arm_probs": probs.tolist(),
        "cells_per_window": cells_per_window.tolist(),
        "top_real_task_geometries": [
            {
                "geometry": describe_code(code),
                "real_task_share": float(q_test[code]),
                "even_mix_share": float(q_even[code]),
                "design_share": float(q_mix[code]),
            }
            for code in order
            if q_test[code] > 0
        ],
        "weight_cap": weight_cap,
        "capped_real_task_mass": float(
            q_test[(q_mix > 0) & (q_test > weight_cap * q_mix)].sum()
        ),
    }
    return MaskDesign(
        arm_probs=probs,
        weights=weights,
        q_test=q_test,
        q_arms=q_arms,
        cells_per_window=cells_per_window,
        shift_even=compare(q_test, q_even, weight_cap),
        shift_design=compare(q_test, q_mix, weight_cap),
        weight_cap=weight_cap,
        report=report,
    )


def telescoping_tasks(
    availability: np.ndarray, hides: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Every step of the chain that thins ``availability`` by each pattern in turn.

    ``hides`` stacks ``J`` boolean patterns of the shape of ``availability``.
    Write ``B_0`` for the available cells and ``B_j`` for ``B_{j-1}`` without
    the cells pattern ``j`` hides. Step ``j < J`` predicts ``B_j \\ B_{j+1}``
    from ``B_{j+1}`` and the last step predicts ``B_J`` from nothing. Returns
    ``(targets, visible)``, each of shape ``(J + 1, *availability.shape)``:
    the cells to predict at each step and the cells that step may use at all
    (its targets plus its conditioning cells).

    The targets of the steps split the available cells without overlap, so the
    conditional log-likelihoods of the steps add up to the log-likelihood of
    the observed data (docs/optimal_masking.md, Proposition 4).
    """
    availability = np.asarray(availability, dtype=bool)
    hides = np.asarray(hides, dtype=bool)
    if hides.shape[1:] != availability.shape:
        raise ValueError("hides must be (steps, *availability.shape)")
    visible = [availability]
    for hide in hides:
        visible.append(visible[-1] & ~hide)
    visible = np.stack(visible)
    targets = np.concatenate((visible[:-1] & hides, visible[-1:]))
    return targets, visible


def slot_coverage(observed: np.ndarray, period: int) -> np.ndarray:
    """Observed fraction of each (phase, channel) slot of a (time, channels) mask."""
    observed = np.asarray(observed, dtype=bool)
    if observed.ndim != 2:
        raise ValueError("observed must be (time, channels)")
    if type(period) is not int or period < 1:
        raise ValueError("period must be a positive integer")
    phase = np.arange(len(observed)) % period
    return np.stack([observed[phase == p].mean(axis=0) for p in range(period)])


def positivity_audit(
    observed: np.ndarray,
    *,
    period: int,
    min_fraction: float = 0.01,
) -> dict:
    """Split the missing cells into learnable ones and ones no SSL mask can reach.

    A slot is one phase of ``period`` in one channel (for hourly data and
    ``period=24``: one hour of the day for one client). If a slot is observed
    less than ``min_fraction`` of the time, no self-supervised target ever
    falls in it, so nothing in the sparse data says what the series does there.
    Returns the unlearnable slots, their share of all missing cells, and a
    boolean array marking the missing cells that are learnable.

    Use the period at which windows repeat in the series (a model with a
    position embedding and a window stride of 48 hours sees hour-of-day as a
    fixed position) and any known seasonality.
    """
    observed = np.asarray(observed, dtype=bool)
    coverage = slot_coverage(observed, period)
    dead = coverage < min_fraction
    phase = np.arange(len(observed)) % period
    missing = ~observed
    unlearnable = missing & dead[phase]
    n_missing = int(missing.sum())
    return {
        "period": period,
        "min_fraction": min_fraction,
        "observed_fraction": float(observed.mean()),
        "dead_slots": int(dead.sum()),
        "total_slots": int(dead.size),
        "dead_phases_all_channels": np.flatnonzero(dead.all(axis=1)).tolist(),
        "missing_cells": n_missing,
        "unlearnable_missing_cells": int(unlearnable.sum()),
        "unlearnable_share_of_missing": (
            float(unlearnable.sum() / n_missing) if n_missing else 0.0
        ),
        "coverage_by_phase": coverage.mean(axis=1).tolist(),
        "learnable": missing & ~dead[phase],
    }


def lag_covariance(
    values: np.ndarray, observed: np.ndarray, max_lag: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete covariance by lag for a sparse ``(time, channels)`` series.

    Each channel is centred on its observed mean; a lag is averaged over every
    pair of cells that are both observed. Under missing-completely-at-random
    data this is unbiased for a stationary series (up to the centring), with no
    dense values needed. Returns the covariances and the pair counts; a count
    of zero means that lag is never seen and its covariance is not identified.
    """
    values = np.asarray(values, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    if values.ndim != 2 or observed.shape != values.shape:
        raise ValueError("values and observed must share a (time, channels) shape")
    if not 0 <= max_lag < len(values):
        raise ValueError("max_lag must be in [0, time)")
    weight = observed.astype(np.float64)
    mean = (values * weight).sum(axis=0) / np.maximum(weight.sum(axis=0), 1)
    centred = np.where(observed, values - mean, 0.0)
    gamma = np.zeros(max_lag + 1)
    counts = np.zeros(max_lag + 1)
    for lag in range(max_lag + 1):
        stop = len(values) - lag
        gamma[lag] = (centred[:stop] * centred[lag:]).sum()
        counts[lag] = (weight[:stop] * weight[lag:]).sum()
    return np.divide(gamma, counts, out=np.zeros_like(gamma), where=counts > 0), counts


def conditional_covariance(
    sigma: np.ndarray, conditioning: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Covariance of the targets given the conditioning, and the regression map."""
    conditioning, targets = np.asarray(conditioning), np.asarray(targets)
    cross = sigma[np.ix_(targets, conditioning)]
    regression = np.linalg.solve(sigma[np.ix_(conditioning, conditioning)], cross.T).T
    return sigma[np.ix_(targets, targets)] - regression @ cross.T, regression


def kappa_interval(
    sigma_hat: np.ndarray,
    conditioning: np.ndarray,
    targets: np.ndarray,
    error_norm: float,
) -> dict[str, float]:
    """Condition number of the conditional covariance, with a guaranteed interval.

    ``sigma_hat`` is an estimate with ``||sigma_hat - sigma||_2 <= error_norm``
    on the cells involved. With S the true conditional covariance, S_hat the
    plug-in one, B_hat the plug-in regression map and c the conditioning block,

        S <= S_hat + e * (1 + ||B_hat||^2) I,        e = error_norm
        S >= S_hat - e * (1 + (||sigma_hat_tt|| + e) / (lmin(sigma_hat_cc) - e)) I

    (docs/optimal_masking.md, Proposition 3), so every eigenvalue of S lies in
    a known band and so does kappa. ``upper`` is infinite when the band reaches
    zero: the data cannot bound kappa at this accuracy.
    """
    s_hat, b_hat = conditional_covariance(sigma_hat, conditioning, targets)
    eigenvalues = np.linalg.eigvalsh(0.5 * (s_hat + s_hat.T))
    e = float(error_norm)
    up = e * (1.0 + np.linalg.norm(b_hat, 2) ** 2)
    cc = sigma_hat[np.ix_(conditioning, conditioning)]
    tt = sigma_hat[np.ix_(targets, targets)]
    floor = float(np.linalg.eigvalsh(0.5 * (cc + cc.T))[0]) - e
    down = e * (1.0 + (np.linalg.norm(tt, 2) + e) / floor) if floor > 0 else np.inf
    low_min, high_min = eigenvalues[0] - down, eigenvalues[0] + up
    low_max, high_max = eigenvalues[-1] - down, eigenvalues[-1] + up
    estimate = float(eigenvalues[-1] / eigenvalues[0]) if eigenvalues[0] > 0 else np.inf
    return {
        "kappa": estimate,
        "lower": float(max(low_max, 0.0) / high_min) if high_min > 0 else 0.0,
        "upper": float(high_max / low_min) if low_min > 0 else float("inf"),
        "smallest_eigenvalue": float(eigenvalues[0]),
        "eigenvalue_slack_down": float(down),
        "eigenvalue_slack_up": float(up),
    }
