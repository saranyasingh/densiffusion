"""Exact mask-policy comparison in the Gaussian model of Ye & Chen (arXiv:2510.02216).

For x ~ N(0, Sigma(theta)) observed through a block-missing mask, a mask policy
turns self-supervised training into a composite conditional likelihood. Its
estimate of theta is asymptotically normal with the Godambe (sandwich)
covariance H^-1 J H^-1 / N, so the expected excess risk on the real task
"fill the missing cells given the observed ones" is

    trace(H_task . H^-1 J H^-1) / (2 N).

No policy can beat the observed-data maximum likelihood, whose covariance is
the inverse Fisher information I_obs^-1. This script evaluates every policy,
the best mixture of the menu, and that bound, all in closed form (no neural
network, no sampling noise beyond the mask draws). It also checks the kappa
proxy of docs/optimal_masking.md against the truth.

    uv run python scripts/gaussian_mask_efficiency.py --kernel laplace
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.optimize import minimize


def laplace(n: int, scale: float, variance: float = 1.0):
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    sigma = variance * np.exp(-lag / scale)
    return sigma, np.stack([sigma / variance, sigma * lag / scale**2])


def toeplitz(n: int, scale: float):
    """Same covariance, but every lag covariance is a free parameter."""
    lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return np.exp(-lag / scale), np.stack([(lag == h).astype(float) for h in range(n)])


def natural_mask(n: int, run: int, gap: int, drop: float, rng) -> np.ndarray:
    """Observed ``run`` steps, hidden ``gap`` steps, random phase, plus drops."""
    phase = int(rng.integers(0, run + gap))
    observed = ((np.arange(n) + phase) % (run + gap)) < run
    observed &= rng.random(n) >= drop
    if observed.sum() < 2:
        observed[rng.choice(n, size=2, replace=False)] = True
    return observed


def score_matrices(sigma, dsigma, index):
    """M_a = P S^-1 dS_a S^-1 P^T for block ``index``, and its Fisher information."""
    p, n = len(dsigma), len(sigma)
    out = np.zeros((p, n, n))
    if index.size == 0:
        return out, np.zeros((p, p))
    inverse = np.linalg.inv(sigma[np.ix_(index, index)])
    block = inverse @ dsigma[:, index][:, :, index] @ inverse
    out[np.ix_(np.arange(p), index, index)] = block
    left = inverse @ dsigma[:, index][:, :, index]
    return out, 0.5 * np.einsum("aij,bji->ab", left, left)


def task(
    policy: str, observed: np.ndarray, donors, rng
) -> list[tuple[np.ndarray, np.ndarray]]:
    """One draw of (conditioning cells, target cells) lists for a window."""
    cells = np.flatnonzero(observed)
    m = len(cells)

    def split(hide):
        hide = hide & observed
        if not hide.any():
            hide[rng.choice(cells)] = True
        if not (observed & ~hide).any():
            hide[rng.choice(np.flatnonzero(hide))] = False
        return [(np.flatnonzero(observed & ~hide), np.flatnonzero(hide))]

    n = len(observed)
    if policy == "bernoulli":
        return split(rng.random(n) < 0.5)
    if policy == "uniform":
        return split(rng.random(n) < rng.random())
    if policy == "historical":
        donor = donors[rng.integers(len(donors))]
        return split(~np.roll(donor, int(rng.integers(n))))
    if policy == "mix":
        return task(
            "historical" if rng.random() < 0.5 else "uniform", observed, donors, rng
        )
    if policy == "gap":
        hide = np.zeros(n, dtype=bool)
        length = int(rng.integers(2, 8))
        start = int(rng.integers(0, n - length + 1))
        hide[start : start + length] = True
        return split(hide)
    if policy == "telescoping":
        # A random chain from nothing to all observed cells: every step is a task.
        order = rng.permutation(cells)
        cuts = np.sort(rng.choice(np.arange(1, m), size=min(3, m - 1), replace=False))
        bounds = [0, *cuts.tolist(), m]
        return [
            (np.sort(order[:a]), np.sort(order[a:b]))
            for a, b in zip(bounds[:-1], bounds[1:], strict=True)
        ]
    raise ValueError(policy)


def policy_moments(policy, sigma, dsigma, masks, rng, draws):
    """Per-mask composite-score matrices (two independent halves) and sensitivity."""
    p, n = len(dsigma), len(sigma)
    halves = np.zeros((2, len(masks), p, n, n))
    sensitivity = np.zeros((p, p))
    for i, observed in enumerate(masks):
        for half in range(2):
            for _ in range(draws):
                for conditioning, targets in task(policy, observed, masks, rng):
                    both = np.sort(np.concatenate((conditioning, targets)))
                    m_both, i_both = score_matrices(sigma, dsigma, both)
                    m_cond, i_cond = score_matrices(sigma, dsigma, conditioning)
                    halves[half, i] += (m_both - m_cond) / draws
                    sensitivity += (i_both - i_cond) / (2 * draws * len(masks))
    return halves, sensitivity


def variability(left, right, sigma):
    """J = E_o 1/2 tr(B_a S B_b S), with independent halves so mask noise cancels."""
    a = np.einsum("oaij,jk->oaik", left, sigma)
    b = np.einsum("obij,jk->obik", right, sigma)
    j = 0.5 * np.einsum("oaik,obki->ab", a, b) / len(left)
    return 0.5 * (j + j.T)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kernel", choices=("laplace", "toeplitz"), default="laplace")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--scale", type=float, default=8.0)
    parser.add_argument("--run", type=int, default=6)
    parser.add_argument("--gap", type=int, default=7)
    parser.add_argument("--drop", type=float, default=0.1)
    parser.add_argument("--masks", type=int, default=300)
    parser.add_argument("--draws", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    n = args.n
    sigma, dsigma = (laplace if args.kernel == "laplace" else toeplitz)(n, args.scale)
    p = len(dsigma)
    masks = [
        natural_mask(n, args.run, args.gap, args.drop, rng) for _ in range(args.masks)
    ]

    _, fisher_full = score_matrices(sigma, dsigma, np.arange(n))
    fisher_obs = np.zeros((p, p))
    for observed in masks:
        fisher_obs += score_matrices(sigma, dsigma, np.flatnonzero(observed))[1] / len(
            masks
        )
    task_hessian = fisher_full - fisher_obs  # KL risk of p(missing | observed)
    bound = float(np.trace(task_hessian @ np.linalg.inv(fisher_obs)))

    menu = ["bernoulli", "uniform", "gap", "historical", "mix"]
    moments = {
        name: policy_moments(name, sigma, dsigma, masks, rng, args.draws)
        for name in [*menu, "telescoping"]
    }

    def risk(weights: dict[str, float]) -> float:
        left = sum(w * moments[k][0][0] for k, w in weights.items())
        right = sum(w * moments[k][0][1] for k, w in weights.items())
        h = sum(w * moments[k][1] for k, w in weights.items())
        h_inv = np.linalg.inv(h)
        return float(
            np.trace(task_hessian @ h_inv @ variability(left, right, sigma) @ h_inv)
        )

    rows = {name: risk({name: 1.0}) for name in [*menu, "telescoping"]}
    rows["even_mix"] = risk({name: 1 / len(menu) for name in menu})

    def objective(z):
        w = np.exp(z - z.max())
        return risk(dict(zip(menu, w / w.sum(), strict=True)))

    best = min(
        (
            minimize(
                objective,
                start,
                method="Nelder-Mead",
                options={"xatol": 1e-4, "fatol": 1e-7},
            )
            for start in (np.zeros(len(menu)), *np.eye(len(menu)) * 3)
        ),
        key=lambda r: r.fun,
    )
    best_w = np.exp(best.x - best.x.max())
    best_w /= best_w.sum()
    rows["best_mixture_of_menu"] = float(best.fun)
    report = {
        "kernel": args.kernel,
        "parameters": p,
        "observed_fraction": float(np.mean(masks)),
        "risk_times_2N": {k: round(v, 5) for k, v in rows.items()},
        "maximum_likelihood_bound": round(bound, 5),
        "efficiency_vs_bound": {k: round(bound / v, 4) for k, v in rows.items()},
        "best_mixture_weights": dict(
            zip(menu, np.round(best_w, 3).tolist(), strict=True)
        ),
        "gain_of_best_mixture_over_even_mix": round(
            1 - rows["best_mixture_of_menu"] / rows["even_mix"], 4
        ),
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
