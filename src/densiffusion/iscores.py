"""Imputation-score (DR I-Score) loss for the bandit mask controller.

Implements the doubly-robust imputation score of Näf, Spohn, Michel and
Meinshausen, "Imputation Scores" (arXiv:2106.03742), Section 4 and Algorithm 1.

Inputs are an incomplete sample ``X_na`` (``NaN`` at base-missing cells) and
``m`` multiple imputations ``X_imp`` that equal ``X_na`` on recorded cells. For
random variable subsets ``A`` a probability forest separates complete rows
(the recorded distribution of ``A``) from imputed rows; its log-odds on held-out
imputed rows estimate the density ratio behind the score. The score is
``-E[KL(h_{M_A} || p_A(. | M_A = 0))]`` (higher is better, at most 0), and the
loss returned here is its negation (lower is better).

Non-circularity: the score reads only ``X_na`` (recorded cells) and the
imputer's draws. It never reads dense ground truth, and it never hides recorded
cells to build an evaluation mask. The scored cells are exactly the base holes.

``IScoreProbe`` holds only the recorded validation series, with ``NaN`` at base
holes. Dense truth is never passed in, so it cannot be read here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from torch import nn

from densiffusion.chronos_probe import fill_context_draws
from densiffusion.samplers import DDPMSampler
from densiffusion.training import TrainingConfig

_EPS = 1e-6


def _pattern_groups(
    X_na: np.ndarray, max_patterns: int | None
) -> tuple[np.ndarray, list[np.ndarray], bool]:
    """Missingness patterns of the incomplete rows and the rows that have each.

    Rare patterns are pooled when there are more than ``max_patterns`` of them,
    and singleton patterns are pooled when there are several. Returns
    ``(patterns, groups, pooled)``; ``pooled`` is True when the last group is a
    pooled pattern that matches no other group (scored without cross-fitting).
    """
    n_var = X_na.shape[1]
    missing = np.isnan(X_na)
    incomplete = np.flatnonzero(missing.any(axis=1))
    if incomplete.size == 0:
        return np.zeros((0, n_var), dtype=bool), [], False
    patterns, inverse = np.unique(missing[incomplete], axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    groups = [incomplete[inverse == k] for k in range(len(patterns))]
    lengths = np.array([len(g) for g in groups])

    merge: list[int] = []
    if max_patterns is not None and len(groups) > max_patterns:
        order = np.argsort(-lengths, kind="stable")
        keep = set(order[: max(1, max_patterns - 1)].tolist())
        merge = [k for k in range(len(groups)) if k not in keep]
    else:
        singles = [k for k in range(len(groups)) if lengths[k] == 1]
        if len(singles) > 1:
            merge = singles
    if len(merge) <= 1:
        return patterns, groups, False

    pooled_rows = np.sort(np.concatenate([groups[k] for k in merge]))
    pooled_pattern = patterns[merge].any(axis=0)
    kept = [k for k in range(len(groups)) if k not in merge]
    kept_patterns = [patterns[k] for k in kept]
    kept_groups = [groups[k] for k in kept]
    same = [i for i, p in enumerate(kept_patterns) if np.array_equal(p, pooled_pattern)]
    if same:
        kept_groups[same[0]] = np.union1d(kept_groups[same[0]], pooled_rows)
        pooled = False
    else:
        kept_patterns.append(pooled_pattern)
        kept_groups.append(pooled_rows)
        pooled = True
    stacked = np.array(kept_patterns, dtype=bool).reshape(-1, n_var)
    return stacked, kept_groups, pooled


def _sample_projection(
    missing_vars: np.ndarray,
    n_var: int,
    rng: np.random.Generator,
    *,
    normal: bool,
    max_dim: int | None,
) -> np.ndarray:
    """Random variable subset: some of the pattern's missing variables, then
    (for cross-fitted patterns) some of its recorded variables."""
    cap = len(missing_vars)
    if max_dim is not None:
        if normal and len(missing_vars) < n_var:
            cap = min(cap, max(1, max_dim // 2))
        else:
            cap = min(cap, max_dim)
    size = int(rng.integers(1, cap + 1))
    chosen = np.sort(rng.choice(missing_vars, size=size, replace=False))
    if not normal:
        return chosen
    recorded = np.setdiff1d(np.arange(n_var), chosen)
    if recorded.size == 0:
        return chosen
    room = recorded.size
    if max_dim is not None:
        room = min(room, max(1, max_dim - len(chosen)))
    extra_size = int(rng.integers(1, room + 1))
    extra = rng.choice(recorded, size=extra_size, replace=False)
    return np.sort(np.concatenate([chosen, extra]))


def _balance(
    X_comp: np.ndarray,
    Y: np.ndarray,
    draw_a: np.ndarray,
    Y_pool: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample so the two classes have comparable size (prior near 1/2)."""
    n_comp, n_y = len(X_comp), len(Y)
    if n_y >= n_comp:
        return X_comp[rng.integers(0, n_comp, size=n_y)], Y
    other = np.ones(len(Y_pool), dtype=bool)
    if len(draw_a):
        other[draw_a] = False
    Y_other = Y_pool[other]
    if n_y < 0.75 * n_comp and len(Y_other) > 0:
        extra = Y_other[rng.integers(0, len(Y_other), size=n_comp - n_y)]
        Y = np.vstack([Y, extra]) if n_y > 0 else extra
    elif n_y > 0:
        Y = Y[rng.integers(0, n_y, size=n_comp)]
    return X_comp, Y


def _projection_probability(
    X_tr: np.ndarray,
    M_tr: np.ndarray,
    X_imp_tr: np.ndarray,
    Z_test: np.ndarray,
    variables: np.ndarray,
    pattern: np.ndarray,
    *,
    normal: bool,
    n_trees: int,
    min_node_size: int,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """P(complete | Z_A) on the test rows for one projection, or None if the
    projection has no complete or no imputed rows to separate."""
    M_sub = M_tr[:, variables]
    miss_any = M_sub.any(axis=1)
    X_comp = X_tr[~miss_any][:, variables]
    ids_miss = np.flatnonzero(miss_any)
    if len(X_comp) <= 2 or ids_miss.size == 0:
        return None
    X_imp_miss = X_imp_tr[ids_miss][:, variables]
    if normal:
        draw_a = np.flatnonzero((M_sub[ids_miss] == pattern[variables]).all(axis=1))
        Y = X_imp_miss[draw_a]
    else:
        draw_a = np.empty(0, dtype=np.int64)
        Y = X_imp_miss
    X_bal, Y_bal = _balance(X_comp, Y, draw_a, X_imp_miss, rng)
    if len(Y_bal) == 0:
        return None
    X_clf = np.vstack([X_bal, Y_bal])
    y_clf = np.r_[np.ones(len(X_bal), dtype=np.int64), np.zeros(len(Y_bal), np.int64)]
    forest = RandomForestClassifier(
        n_estimators=n_trees,
        max_features=None,
        min_samples_leaf=min_node_size,
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    forest.fit(X_clf, y_clf)
    return forest.predict_proba(Z_test[:, variables])[:, 1]


def _splits(
    group: np.ndarray,
    n_rows: int,
    rng: np.random.Generator,
    blocks: np.ndarray | None,
    *,
    two_way: bool,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(train_rows, test_rows)`` pairs for one pattern group."""
    if blocks is not None:
        splits = []
        for block in (0, 1):
            test = group[blocks[group] == block]
            if test.size:
                splits.append((np.flatnonzero(blocks != block), test))
        return splits
    if not two_way:
        return [(np.arange(n_rows), group)]
    shuffled = rng.permutation(group)
    half = len(shuffled) // 2
    splits = []
    for test in (shuffled[:half], shuffled[half:]):
        if test.size == 0:
            continue
        train_mask = np.ones(n_rows, dtype=bool)
        train_mask[test] = False
        splits.append((np.flatnonzero(train_mask), test))
    return splits


def dr_iscore(
    X_na: np.ndarray,
    X_imp: np.ndarray,
    *,
    n_proj: int = 20,
    n_trees_per_proj: int = 5,
    min_node_size: int = 10,
    max_proj_dim: int | None = 6,
    max_patterns: int | None = 8,
    blocks: np.ndarray | None = None,
    seed: int = 0,
) -> float:
    """DR I-Score of ``X_imp`` for ``X_na`` (higher is better, at most 0).

    ``X_na`` is ``(n, d)`` with ``NaN`` at base-missing cells. ``X_imp`` is
    ``(m, n, d)``: ``m >= 1`` imputations matching ``X_na`` on recorded cells.
    ``blocks`` optionally gives a 0/1 fold per row (for example, first and
    second half of a time series). Test rows then come from one fold and the
    forests train on the other, so temporally adjacent rows never cross folds.
    Without ``blocks``, each pattern's rows are split at random in two.
    """
    X_na = np.asarray(X_na, dtype=np.float64)
    X_imp = np.asarray(X_imp, dtype=np.float64)
    if X_na.ndim != 2:
        raise ValueError("X_na must be (n, d)")
    if X_imp.ndim != 3 or X_imp.shape[1:] != X_na.shape or len(X_imp) < 1:
        raise ValueError("X_imp must be (m, n, d) with m >= 1 and X_na's shape")
    if not np.isfinite(X_imp).all():
        raise ValueError("X_imp must be finite")
    recorded = ~np.isnan(X_na)
    # Compare with plain equality, not np.array_equal: the per-row recorded
    # mask has no draws axis, and np.where only broadcasts it against X_imp's
    # (m, n, d), not the other way — np.array_equal then sees an (m, n, d) vs
    # (1, n, d) shape mismatch and fails even when every value matches.
    if not np.all(
        np.where(recorded[None], X_imp, 0.0)
        == np.where(recorded, np.nan_to_num(X_na), 0.0)
    ):
        raise ValueError("X_imp must equal X_na on recorded cells")
    if n_proj < 1 or n_trees_per_proj < 1 or min_node_size < 1:
        raise ValueError("n_proj, n_trees_per_proj and min_node_size must be positive")
    if max_proj_dim is not None and max_proj_dim < 1:
        raise ValueError("max_proj_dim must be positive")
    n_rows, n_var = X_na.shape
    if blocks is not None:
        blocks = np.asarray(blocks, dtype=np.int64)
        if blocks.shape != (n_rows,) or not np.isin(blocks, (0, 1)).all():
            raise ValueError("blocks must be a 0/1 fold per row")

    rng = np.random.default_rng(seed)
    missing = ~recorded
    patterns, groups, pooled = _pattern_groups(X_na, max_patterns)
    if not groups:
        raise ValueError("X_na has no base-missing cells to score")

    pattern_scores: list[float] = []
    for j, group in enumerate(groups):
        last_pooled = pooled and j == len(groups) - 1
        normal = not last_pooled and len(group) > 1
        missing_vars = np.flatnonzero(patterns[j])
        projections = [
            _sample_projection(
                missing_vars, n_var, rng, normal=normal, max_dim=max_proj_dim
            )
            for _ in range(n_proj)
        ]
        two_way = blocks is not None or (normal and len(group) > 1)
        part_scores: list[float] = []
        for train, test in _splits(
            group, n_rows, rng, blocks, two_way=two_way
        ):
            X_tr, M_tr = X_na[train], missing[train]
            draw_scores: list[float] = []
            for m in range(len(X_imp)):
                X_imp_tr = X_imp[m, train]
                Z_test = X_imp[m, test]
                probs = []
                for variables in projections:
                    p = _projection_probability(
                        X_tr,
                        M_tr,
                        X_imp_tr,
                        Z_test,
                        variables,
                        patterns[j],
                        normal=normal,
                        n_trees=n_trees_per_proj,
                        min_node_size=min_node_size,
                        rng=rng,
                    )
                    if p is not None:
                        probs.append(p)
                if not probs:
                    continue
                p_bar = np.clip(np.mean(probs, axis=0), _EPS, 1.0 - _EPS)
                draw_scores.append(float(np.mean(np.log(p_bar / (1.0 - p_bar)))))
            if draw_scores:
                part_scores.append(float(np.mean(draw_scores)))
        if part_scores:
            pattern_scores.append(float(np.mean(part_scores)))
    if not pattern_scores:
        raise RuntimeError("no projection had both complete and imputed rows")
    return float(np.mean(pattern_scores))


def dr_iscore_loss(X_na: np.ndarray, X_imp: np.ndarray, **kwargs) -> float:
    """Negated DR I-Score (lower is better, at least 0)."""
    return -dr_iscore(X_na, X_imp, **kwargs)


def _patches(series: np.ndarray, lags: np.ndarray, stride: int) -> np.ndarray:
    """Lagged spatiotemporal patches ``(n_patches, len(lags) * channels)``.

    Patch ``s`` takes hours ``s + lags`` on every channel, so a patch spans
    ``max(lags) + 1`` hours and holds the recorded/imputed cells exactly.
    """
    span = int(lags.max())
    starts = np.arange(0, series.shape[0] - span, stride)
    idx = starts[:, None] + lags[None, :]
    return series[idx].reshape(len(starts), -1)


def _blocked_patches(
    series: np.ndarray, draws: np.ndarray, lags: np.ndarray, stride: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Patches of ``series`` and ``draws`` in two contiguous time halves.

    Patches that straddle the midpoint are dropped, so no patch shares an hour
    with a patch in the other fold.
    """
    length = series.shape[0]
    mid = length // 2
    span = int(lags.max())
    starts = np.arange(0, length - span, stride)
    keep = (starts + span <= mid) | (starts >= mid)
    starts = starts[keep]
    X_na = _patches(series, lags, stride)[keep]
    X_imp = np.stack([_patches(draw, lags, stride)[keep] for draw in draws])
    blocks = (starts >= mid).astype(np.int64)
    return X_na, X_imp, blocks


@dataclass(frozen=True)
class IScoreProbe:
    """Recorded validation series scored by the DR I-Score.

    ``sparse`` is ``(1, T, C)``: recorded values with ``NaN`` at base-missing
    cells. Only recorded cells are scored, and the imputer sees only this
    series, so the probe is never circular.

    ``channels`` optionally restricts the probe to a subset of channels.
    ``lags`` sets the patch geometry (hours relative to each patch start).
    ``n_draws`` is the number of CSDI draws per cell, at least 2, so the
    score sees the spread of the imputed distribution, not a single sample.
    ``offset`` is the absolute hour of the series' first row and ``grid`` the
    training stride: CSDI reads the time of day from an hour's position in its
    window, so fill windows start on that grid, as in training. ``grid=None``
    starts them at the series' first row (only right if that is on the grid).
    """

    sparse: np.ndarray
    window: int
    lags: tuple[int, ...] = (0, 1, 3, 6)
    stride: int = 2
    channels: tuple[int, ...] | None = None
    n_draws: int = 4
    n_proj: int = 20
    n_trees_per_proj: int = 5
    min_node_size: int = 10
    max_proj_dim: int | None = 6
    max_patterns: int | None = 8
    offset: int = 0
    grid: int | None = None

    def __post_init__(self) -> None:
        sparse = np.asarray(self.sparse, dtype=np.float64)
        if sparse.ndim != 3 or sparse.shape[0] != 1:
            raise ValueError("sparse must be (1, T, C)")
        if not np.isfinite(sparse[~np.isnan(sparse)]).all():
            raise ValueError("sparse recorded cells must be finite")
        if not np.isnan(sparse).any():
            raise ValueError("sparse must contain base-missing (NaN) cells")
        if self.window < 1 or self.window > sparse.shape[1]:
            raise ValueError("window must be in [1, T]")
        if self.n_draws < 2:
            raise ValueError("n_draws must be at least 2")
        if self.stride < 1 or not self.lags or min(self.lags) < 0:
            raise ValueError("lags must be nonnegative and stride positive")
        if max(self.lags) >= sparse.shape[1]:
            raise ValueError("lags must be shorter than the series")
        if self.channels is not None:
            if not self.channels or any(
                not 0 <= int(c) < sparse.shape[2] for c in self.channels
            ):
                raise ValueError("channels out of range")
        if self.n_proj < 1 or self.n_trees_per_proj < 1 or self.min_node_size < 1:
            raise ValueError("n_proj, n_trees_per_proj and min_node_size must be > 0")
        if self.max_proj_dim is not None and self.max_proj_dim < 1:
            raise ValueError("max_proj_dim must be positive")
        if self.max_patterns is not None and self.max_patterns < 1:
            raise ValueError("max_patterns must be positive")
        if self.offset < 0:
            raise ValueError("offset must be nonnegative")
        if self.grid is not None and self.grid < 1:
            raise ValueError("grid must be positive")

    def series(self) -> np.ndarray:
        """``(T, C')`` recorded series on the probe's channels."""
        values = np.asarray(self.sparse, dtype=np.float64)[0]
        if self.channels is None:
            return values
        return values[:, np.asarray(self.channels, dtype=np.int64)]


def iscore_probe_loss(
    model: nn.Module,
    config: TrainingConfig,
    probe: IScoreProbe,
    *,
    seed: int = 0,
) -> float:
    """Negated DR I-Score of the model's imputations of the probe series.

    The imputer fills each base hole from its own recorded window (see
    ``fill_context_draws``) and nothing else is read. Returns a loss, so lower
    is better and the value is at least 0.
    """
    series = probe.series()
    hidden = np.isnan(series)
    training = model.training
    model.eval()
    try:
        sampler = DDPMSampler(
            model, replace(config, batch_size=max(1, config.batch_size))
        )
        draws = fill_context_draws(
            sampler,
            series,
            hidden,
            window=probe.window,
            n_samples=probe.n_draws,
            seed=int(seed),
            offset=int(probe.offset),
            grid=probe.grid,
        )
    finally:
        model.train(training)
    lags = np.asarray(probe.lags, dtype=np.int64)
    X_na, X_imp, blocks = _blocked_patches(series, draws, lags, probe.stride)
    if X_na.shape[0] == 0:
        raise ValueError("probe series is too short for its lag geometry")
    return dr_iscore_loss(
        X_na,
        X_imp,
        n_proj=probe.n_proj,
        n_trees_per_proj=probe.n_trees_per_proj,
        min_node_size=probe.min_node_size,
        max_proj_dim=probe.max_proj_dim,
        max_patterns=probe.max_patterns,
        blocks=blocks,
        seed=int(seed),
    )
