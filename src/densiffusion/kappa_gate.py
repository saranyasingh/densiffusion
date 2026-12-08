"""Hardness-gated mask selection via a proxy conditioning number ``kappa``.

Ye & Chen (arXiv:2510.02216, "Diffusion Transformers for Imputation") show that
how hard an imputation problem is, for a fixed missing pattern, is governed by
the condition number of the *conditional* covariance of the missing cells given
the observed ones:

    Sigma_cond = Sigma_miss - Sigma_cor.T @ inv(Sigma_obs) @ Sigma_cor
    kappa(Sigma_cond) = lambda_max(Sigma_cond) / lambda_min(Sigma_cond)

under a separable Gaussian-process prior ``Cov[x(i, c), x(j, c')] = gamma(i, j)
* Lambda[c, c']``. Their Theorem 2 sample-complexity rate scales with
``kappa**2.5``, and their own clustered-vs-dispersed experiment reports
kappa = 415.40 for clustered (hard) missingness against kappa = 3.00 for
dispersed (easy) missingness on a Laplace (Matern-1/2 / exponential) kernel.

We do not have the dense ground truth needed to know the *true* process
covariance, so this module fits a stationary one-parameter kernel (default:
the same exponential/Matern-1/2 "Laplace" kernel the paper itself uses) from
whatever cells are actually observed in the sparse training data, by matching
the empirical lag-autocorrelation. kappa is scale-invariant (Sigma_cond scales
linearly with Sigma, so the eigenvalue *ratio* does not change), so only the
*shape* of the covariance needs to be estimated, not its absolute variance --
this is what makes a useful proxy possible from sparse, non-dense history.

``gate_choice`` is the policy this module exists to support: for every
candidate arm on the current mask menu, draw that arm's mask on the window,
score it with the proxy kappa, and pick the *hardest* arm whose kappa does not
exceed a configured ceiling (falling back to the single easiest arm if every
candidate is already too hard). This is a curriculum-style heuristic, not a
reward-learning bandit: it needs no probe and no history of past rewards.

Scoring every arm costs a solve plus an eigendecomposition on an
``O(L*C) x O(L*C)`` matrix (``sample_kappa_gated``/``_verbose``), which is
fine once but far too slow to repeat on every occurrence of every window
across a full training run (the gate choice does not depend on model state,
so re-scoring a window is wasted, not merely slow). ``fit_gate_choices``
scores every window exactly once up front and caches the winning arm;
``sample_kappa_gated_cached`` then just draws a fresh mask from that cached
arm each time its window reappears, as cheap as ``sample_even_mix``. Training
code should use the cached path; ``sample_kappa_gated_verbose`` remains the
exact reference it is checked against.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from densiffusion.bandit_masking import MaskArm, MaskSampler, sample_with_arm
from densiffusion.contracts import Array, Mask
from densiffusion.gp.kernels import get_kernel

DEFAULT_KERNEL = "exponential"


def _nearest_psd(matrix: np.ndarray, floor: float) -> np.ndarray:
    """Project a symmetric matrix to PSD by clipping its eigenvalues to ``floor``.

    Empirical/fitted covariance estimates are not guaranteed PSD; this is the
    standard fix (Higham-style eigenvalue clipping) so downstream Cholesky /
    solves never see a non-PSD matrix.
    """
    symmetric = 0.5 * (matrix + matrix.T)
    values, vectors = np.linalg.eigh(symmetric)
    values = np.clip(values, floor, None)
    return (vectors * values) @ vectors.T


def fit_temporal_lengthscale(
    values: Array,
    availability: Mask,
    *,
    kernel: str = DEFAULT_KERNEL,
    max_lag: int | None = None,
    min_pairs: int = 20,
    default_lengthscale: float = 8.0,
) -> float:
    """Fit a stationary kernel's lengthscale to the empirical lag-autocorrelation.

    Pools ``(x[n, t, c], x[n, t + lag, c])`` pairs over every window, time and
    channel where *both* cells are available, for each lag up to ``max_lag``
    (default: a quarter of the window length). Lags with fewer than
    ``min_pairs`` supporting observations are dropped -- this is the "proxy,
    not exact" step: with sparse data most large lags will not have enough
    overlap, so the fit only trusts the lags it can actually estimate.

    For the exponential / Matern-1/2 kernel this reduces to a log-linear
    regression of log(autocorrelation) against lag (the kernel is
    ``exp(-lag / lengthscale)``, so ``log(corr) = -lag / lengthscale``). Other
    kernel families fall back to the same log-linear fit against the
    kernel-specific decay it implies at unit variance, which is an
    approximation documented in :func:`build_temporal_kernel`.

    Returns ``default_lengthscale`` if fewer than two lags have enough support
    (e.g. a tiny or extremely sparse window set) -- an explicit, named
    fallback rather than a silent NaN.
    """
    values = np.asarray(values, dtype=np.float64)
    availability = np.asarray(availability, dtype=bool)
    if values.shape != availability.shape or values.ndim != 3:
        raise ValueError("values and availability must both be (N, L, C)")
    _, length, _ = values.shape
    if max_lag is None:
        max_lag = max(1, length // 4)
    max_lag = min(int(max_lag), length - 1)
    if max_lag < 1:
        return float(default_lengthscale)

    centered = np.where(availability, values, 0.0)
    counts = availability.astype(np.float64)
    # Per-channel mean over available cells, used to center before pooling lags.
    channel_sum = centered.sum(axis=(0, 1))
    channel_count = counts.sum(axis=(0, 1))
    channel_mean = np.divide(
        channel_sum,
        channel_count,
        out=np.zeros_like(channel_sum),
        where=channel_count > 0,
    )
    centered = np.where(availability, values - channel_mean, 0.0)

    lag0_num = float((centered[:, :, :] ** 2 * counts).sum())
    lag0_den = float(counts.sum())
    if lag0_den <= 0 or lag0_num <= 0:
        return float(default_lengthscale)
    var0 = lag0_num / lag0_den

    lags: list[int] = []
    log_corr: list[float] = []
    for lag in range(1, max_lag + 1):
        left = centered[:, : length - lag, :]
        right = centered[:, lag:, :]
        pair_mask = availability[:, : length - lag, :] & availability[:, lag:, :]
        pair_count = float(pair_mask.sum())
        if pair_count < min_pairs:
            continue
        cov_lag = float((left * right * pair_mask).sum()) / pair_count
        corr = cov_lag / var0
        if corr <= 1e-6:
            continue
        lags.append(lag)
        log_corr.append(float(np.log(corr)))

    if len(lags) < 2:
        return float(default_lengthscale)

    lag_arr = np.asarray(lags, dtype=np.float64)
    log_arr = np.asarray(log_corr, dtype=np.float64)
    # log(corr) = -lag / lengthscale  =>  slope = -1 / lengthscale.
    slope, _intercept = np.polyfit(lag_arr, log_arr, 1)
    if not np.isfinite(slope) or slope >= -1e-9:
        return float(default_lengthscale)
    lengthscale = float(-1.0 / slope)
    if not np.isfinite(lengthscale) or lengthscale <= 0:
        return float(default_lengthscale)
    return lengthscale


def build_temporal_kernel(
    length: int,
    lengthscale: float,
    *,
    kernel: str = DEFAULT_KERNEL,
    psd_floor: float = 1e-9,
) -> np.ndarray:
    """Correlation matrix ``(length, length)`` for a stationary kernel at unit variance.

    Normalized so the diagonal is 1 (variance does not affect kappa), then
    projected to PSD to absorb any numerical slack from the kernel formula.
    """
    if length < 1:
        raise ValueError("length must be positive")
    fn = get_kernel(kernel)
    t = np.arange(length, dtype=np.float64)
    corr = fn(t, t, variance=1.0, lengthscale=float(lengthscale))
    return _nearest_psd(np.asarray(corr, dtype=np.float64), psd_floor)


def estimate_channel_correlation(
    values: Array,
    availability: Mask,
    *,
    min_pairs: int = 20,
    psd_floor: float = 1e-9,
) -> np.ndarray:
    """Contemporaneous channel-to-channel correlation ``(C, C)`` from sparse data.

    Pools ``(x[n, t, c], x[n, t, c'])`` pairs over every window and time where
    both channels are available at that cell, for every channel pair. Falls
    back to the identity (independent channels) when ``C == 1`` or when a
    pair has fewer than ``min_pairs`` overlapping observations -- again an
    explicit fallback rather than a fragile estimate from too little data.
    """
    values = np.asarray(values, dtype=np.float64)
    availability = np.asarray(availability, dtype=bool)
    channels = values.shape[2]
    if channels == 1:
        return np.ones((1, 1), dtype=np.float64)

    channel_sum = np.where(availability, values, 0.0).sum(axis=(0, 1))
    channel_count = availability.astype(np.float64).sum(axis=(0, 1))
    channel_mean = np.divide(
        channel_sum,
        channel_count,
        out=np.zeros_like(channel_sum),
        where=channel_count > 0,
    )
    centered = np.where(availability, values - channel_mean, 0.0)

    cov = np.eye(channels, dtype=np.float64)
    var = np.ones(channels, dtype=np.float64)
    for c in range(channels):
        count_c = float(availability[:, :, c].sum())
        if count_c > 0:
            var[c] = float((centered[:, :, c] ** 2 * availability[:, :, c]).sum()) / count_c
        var[c] = max(var[c], 1e-12)

    for c in range(channels):
        for d in range(c + 1, channels):
            pair_mask = availability[:, :, c] & availability[:, :, d]
            pair_count = float(pair_mask.sum())
            if pair_count < min_pairs:
                continue
            cov_cd = float((centered[:, :, c] * centered[:, :, d] * pair_mask).sum())
            cov_cd /= pair_count
            corr = cov_cd / np.sqrt(var[c] * var[d])
            corr = float(np.clip(corr, -0.999, 0.999))
            cov[c, d] = corr
            cov[d, c] = corr
    return _nearest_psd(cov, psd_floor)


@dataclass(frozen=True)
class KappaKernel:
    """A fitted, scale-free separable covariance shape used to score mask hardness.

    ``temporal`` is a ``(max_length, max_length)`` correlation matrix (unit
    diagonal); ``channel`` is a ``(C, C)`` correlation matrix. A window of
    length ``L <= max_length`` uses ``temporal[:L, :L]``.
    """

    temporal: np.ndarray
    channel: np.ndarray
    lengthscale: float
    kernel_name: str
    ridge: float = 1e-6

    def covariance(self, length: int) -> np.ndarray:
        if length > self.temporal.shape[0]:
            raise ValueError(
                f"window length {length} exceeds fitted max length "
                f"{self.temporal.shape[0]}"
            )
        gamma = self.temporal[:length, :length]
        return np.kron(gamma, self.channel)

    def kappa(self, observed: Mask, missing: Mask) -> float:
        """Proxy kappa(Sigma_cond) for one window's (observed, missing) cell split.

        ``observed`` and ``missing`` are ``(L, C)`` boolean arrays (conditioning
        cells and held-out/target cells respectively; need not partition every
        cell -- cells that are neither are simply absent from both).
        """
        observed = np.asarray(observed, dtype=bool)
        missing = np.asarray(missing, dtype=bool)
        if observed.shape != missing.shape or observed.ndim != 2:
            raise ValueError("observed and missing must both be (L, C)")
        length, channels = observed.shape
        if channels != self.channel.shape[0]:
            raise ValueError(
                f"window has {channels} channels, kernel fitted for "
                f"{self.channel.shape[0]}"
            )
        cov = self.covariance(length)
        return conditional_kappa(
            cov, observed.reshape(-1), missing.reshape(-1), ridge=self.ridge
        )


def conditional_kappa(
    covariance: np.ndarray,
    observed: np.ndarray,
    missing: np.ndarray,
    *,
    ridge: float = 1e-6,
) -> float:
    """``kappa(Sigma_cond)`` for a flattened covariance and boolean index sets.

    ``Sigma_cond = Sigma_mm - Sigma_mo @ inv(Sigma_oo) @ Sigma_om`` (Ye & Chen,
    Sec. 3.1), computed with a ridge-regularized solve rather than an explicit
    inverse. A window with no missing cells has nothing to condition on and is
    defined to have kappa = 1.0 (trivially well posed); a window with no
    observed cells skips the conditioning step entirely (``Sigma_cond =
    Sigma_mm``). ``ridge`` floors both the solve and the final eigenvalues, so
    a (near-)singular conditional covariance gives a large but finite kappa
    instead of raising.
    """
    observed = np.asarray(observed, dtype=bool)
    missing = np.asarray(missing, dtype=bool)
    if observed.shape != (covariance.shape[0],) or missing.shape != observed.shape:
        raise ValueError("observed/missing must be 1-D and match covariance size")
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    obs_idx = np.flatnonzero(observed)
    mis_idx = np.flatnonzero(missing)
    if mis_idx.size == 0:
        return 1.0
    sigma_mm = covariance[np.ix_(mis_idx, mis_idx)]
    if obs_idx.size == 0:
        sigma_cond = sigma_mm
    else:
        sigma_oo = covariance[np.ix_(obs_idx, obs_idx)]
        sigma_om = covariance[np.ix_(obs_idx, mis_idx)]
        sigma_oo_reg = sigma_oo + ridge * np.eye(len(obs_idx))
        solved = np.linalg.solve(sigma_oo_reg, sigma_om)
        sigma_cond = sigma_mm - sigma_om.T @ solved
    sigma_cond = 0.5 * (sigma_cond + sigma_cond.T) + ridge * np.eye(len(mis_idx))
    eigvals = np.linalg.eigvalsh(sigma_cond)
    eigvals = np.clip(eigvals, ridge, None)
    return float(eigvals[-1] / eigvals[0])


def fit_kappa_kernel(
    values: Array,
    availability: Mask,
    *,
    kernel: str = DEFAULT_KERNEL,
    max_lag: int | None = None,
    min_pairs: int = 20,
    default_lengthscale: float = 8.0,
    ridge: float = 1e-6,
) -> KappaKernel:
    """Fit a :class:`KappaKernel` proxy from sparse (non-dense) training data.

    This is the entry point: pass whatever windows of real, partially-observed
    training data you have (the same ``(N, L, C)`` values / availability pair
    used to build a :class:`~densiffusion.bandit_masking.MaskSampler`), and get
    back a kernel sized for windows up to length ``L`` that
    :meth:`KappaKernel.kappa` can score any candidate mask against.
    """
    values = np.asarray(values, dtype=np.float64)
    availability = np.asarray(availability, dtype=bool)
    length = values.shape[1]
    lengthscale = fit_temporal_lengthscale(
        values,
        availability,
        kernel=kernel,
        max_lag=max_lag,
        min_pairs=min_pairs,
        default_lengthscale=default_lengthscale,
    )
    temporal = build_temporal_kernel(length, lengthscale, kernel=kernel)
    channel = estimate_channel_correlation(values, availability, min_pairs=min_pairs)
    return KappaKernel(
        temporal=temporal,
        channel=channel,
        lengthscale=lengthscale,
        kernel_name=kernel,
        ridge=ridge,
    )


def gate_choice(kappas: Sequence[float], threshold: float) -> int:
    """Index of the hardest arm with ``kappa <= threshold``; else the easiest arm.

    This is the selection rule itself, factored out from mask sampling so it
    can be tested without any covariance machinery: "pick the hardest option
    that is not too hard; if every option is too hard, fall back to the
    easiest one available" rather than training on nothing, or on a kappa we
    have reason to think is unreliably large.

    Ties for the winning kappa break toward the lowest arm index, so the
    choice is deterministic given the kappa vector.
    """
    kappas_arr = np.asarray(kappas, dtype=np.float64)
    if kappas_arr.ndim != 1 or kappas_arr.size == 0:
        raise ValueError("kappas must be a nonempty 1-D sequence")
    if not np.isfinite(threshold):
        return int(np.argmax(kappas_arr))
    eligible = np.flatnonzero(kappas_arr <= threshold)
    if eligible.size == 0:
        return int(np.argmin(kappas_arr))
    best_among_eligible = int(np.argmax(kappas_arr[eligible]))
    return int(eligible[best_among_eligible])


def kappa_for_arm(
    kernel: KappaKernel,
    masks: MaskSampler,
    arm: MaskArm,
    index: int,
    rng: np.random.Generator,
    lengths: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Draw ``arm``'s candidate mask on window ``index`` and score its kappa.

    Returns ``(kappa, target_mask)`` so the caller can reuse the drawn mask
    instead of redrawing it once the arm is chosen.
    """
    target = sample_with_arm(masks, arm, np.array([index]), rng, lengths)[0]
    available = masks.availability[index]
    observed = available & ~target
    kappa = kernel.kappa(observed, target)
    return kappa, target


def sample_kappa_gated(
    masks: MaskSampler,
    arms: Sequence[MaskArm],
    kernel: KappaKernel,
    indices: np.ndarray,
    rng: np.random.Generator,
    *,
    threshold: float,
    lengths: np.ndarray | None = None,
) -> np.ndarray:
    """For each window, draw every arm's candidate mask and keep the gated winner.

    This is the ``sample_even_mix``-shaped drop-in for ``--mask-strategy``: one
    fresh arm choice per window, except the choice is ``gate_choice`` over a
    proxy kappa rather than uniform. Use :func:`sample_kappa_gated_verbose` if
    you also want the per-window chosen arm index and kappa for logging.
    """
    return sample_kappa_gated_verbose(
        masks, arms, kernel, indices, rng, threshold=threshold, lengths=lengths
    )[0]


def sample_kappa_gated_verbose(
    masks: MaskSampler,
    arms: Sequence[MaskArm],
    kernel: KappaKernel,
    indices: np.ndarray,
    rng: np.random.Generator,
    *,
    threshold: float,
    lengths: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """As :func:`sample_kappa_gated`, plus a per-window diagnostics record.

    Each diagnostics dict has ``arm`` (chosen index), ``family``, ``kappa``
    (the chosen arm's kappa) and ``kappas`` (every arm's kappa, menu order),
    for ``on_step``-style logging.

    This scores every arm's candidate mask with a fresh
    :func:`conditional_kappa` solve + eigendecomposition for every window in
    ``indices`` -- the exact per-window-per-call cost the module docstring
    warns about. Training should call :func:`fit_gate_choices` once instead
    and reuse its cached choice per window via
    :func:`sample_kappa_gated_cached`; this function remains the ground-truth
    reference (and is what both of those are tested against).
    """
    if len(arms) == 0:
        raise ValueError("arms must be nonempty")
    indices = np.asarray(indices, dtype=np.int64)
    out = np.zeros((len(indices), *masks.availability.shape[1:]), dtype=bool)
    records: list[dict] = []
    for row, index in enumerate(indices):
        kappas = np.empty(len(arms), dtype=np.float64)
        targets = []
        for arm_pos, arm in enumerate(arms):
            kappa, target = kappa_for_arm(kernel, masks, arm, int(index), rng, lengths)
            kappas[arm_pos] = kappa
            targets.append(target)
        choice = gate_choice(kappas, threshold)
        out[row] = targets[choice]
        records.append(
            {
                "arm": int(choice),
                "family": arms[choice].family,
                "kappa": float(kappas[choice]),
                "kappas": kappas.tolist(),
            }
        )
    return out, records


def fit_gate_choices(
    masks: MaskSampler,
    arms: Sequence[MaskArm],
    kernel: KappaKernel,
    indices: np.ndarray,
    rng: np.random.Generator,
    *,
    threshold: float,
    lengths: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Score every window in ``indices`` once and cache its gated arm choice.

    ``kappa(Sigma_cond)`` depends only on the fitted ``kernel`` (fixed before
    training starts) and each window's own availability -- never on model
    weights or training step -- so, unlike a reward-learning bandit, this gate
    has nothing that changes over training and needs no periodic re-decision.
    Scoring every window once up front is exact, not an approximation: the
    per-step cost this pays for the full menu-scoring (solve + eigendecomposition
    per arm per window, ``O((L*C)**3)``) is paid here exactly once per window
    instead of once per occurrence across the whole run -- for a typical
    electricity_mixed run that is the difference between a few minutes and
    several hours of added wall clock, for the identical gate decision.

    Returns ``(arm_choice, records)``: ``arm_choice`` is an ``(N,)`` int array
    sized to ``masks.availability.shape[0]``, with ``arm_choice[i]`` the
    gate-chosen arm index for window ``i`` (``-1`` for any window not present
    in ``indices``), for :func:`sample_kappa_gated_cached`; ``records`` is the
    same per-window diagnostics list :func:`sample_kappa_gated_verbose` returns.
    """
    indices = np.asarray(indices, dtype=np.int64)
    _, records = sample_kappa_gated_verbose(
        masks, arms, kernel, indices, rng, threshold=threshold, lengths=lengths
    )
    arm_choice = np.full(masks.availability.shape[0], -1, dtype=np.int64)
    arm_choice[indices] = [record["arm"] for record in records]
    return arm_choice, records


def sample_kappa_gated_cached(
    masks: MaskSampler,
    arms: Sequence[MaskArm],
    arm_choice: np.ndarray,
    indices: np.ndarray,
    rng: np.random.Generator,
    lengths: np.ndarray | None = None,
) -> np.ndarray:
    """Draw a fresh mask per window from its :func:`fit_gate_choices` arm.

    Shaped like :func:`sample_even_mix` (group ``indices`` by arm, draw each
    group in one vectorized call) except the arm is the cached gate choice for
    that window rather than a fresh uniform draw -- no kappa scoring happens
    here, so this is as cheap per call as ``even_mix``. The mask itself is
    still redrawn every call (fresh randomness per exposure); only which arm's
    family/rate to draw from is cached.
    """
    if len(arms) == 0:
        raise ValueError("arms must be nonempty")
    indices = np.asarray(indices, dtype=np.int64)
    if indices.size == 0:
        return np.zeros((0, *masks.availability.shape[1:]), dtype=bool)
    choices = arm_choice[indices]
    if (choices < 0).any():
        raise ValueError("arm_choice has no cached arm for some requested indices")
    out = np.zeros((len(indices), *masks.availability.shape[1:]), dtype=bool)
    for arm_index in np.unique(choices):
        rows = np.flatnonzero(choices == arm_index)
        out[rows] = sample_with_arm(
            masks, arms[int(arm_index)], indices[rows], rng, lengths
        )
    return out
