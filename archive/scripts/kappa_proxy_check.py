"""Check the sparse-data kappa proxy against the truth on Ye & Chen's example.

Simulates a stationary Gaussian series with the Laplace kernel
exp(-|i - j| / 128), hides most of it completely at random in blocks, estimates
the covariance by lag from the surviving cells only, and compares the plug-in
condition number of the conditional covariance with the true one, together
with the guaranteed interval of ``densiffusion.mask_design.kappa_interval``.

    uv run python scripts/kappa_proxy_check.py
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from densiffusion.mask_design import (
    conditional_covariance,
    kappa_interval,
    lag_covariance,
)


def patterns(horizon: int = 96) -> dict[str, np.ndarray]:
    """Four ways to miss 16 of 96 steps, from one tail block to scattered cells."""
    out = {"P1 one block of 16 at the tail": np.arange(horizon - 16, horizon)}
    out["P2 two blocks of 8"] = np.concatenate([np.arange(s, s + 8) for s in (28, 60)])
    out["P3 eight blocks of 2"] = np.concatenate(
        [np.arange(s, s + 2) for s in range(6, 96, 11)][:8]
    )
    out["P4 sixteen single cells"] = np.arange(3, 96, 6)[:16]
    return out


def renewal_mask(length: int, rng) -> np.ndarray:
    """Observed runs of 6-18 steps alternating with gaps of 4-20 steps."""
    observed = np.zeros(length, dtype=bool)
    t = 0
    while t < length:
        run = int(rng.integers(6, 19))
        observed[t : t + run] = True
        t += run + int(rng.integers(4, 21))
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scale", type=float, default=128.0)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[20000, 200000, 2000000]
    )
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    h = args.horizon
    lag = np.abs(np.subtract.outer(np.arange(h), np.arange(h)))
    sigma = np.exp(-lag / args.scale)
    rho = np.exp(-1.0 / args.scale)
    report: dict = {"true_kappa": {}, "estimates": []}
    for name, missing in patterns(h).items():
        seen = np.setdiff1d(np.arange(h), missing)
        s, _ = conditional_covariance(sigma, seen, missing)
        eig = np.linalg.eigvalsh(s)
        report["true_kappa"][name] = round(float(eig[-1] / eig[0]), 2)
    for length in args.lengths:
        errors, rows = [], {name: [] for name in patterns(h)}
        for _ in range(args.replicates):
            # Exact AR(1) simulation of the Laplace-kernel process.
            noise = rng.standard_normal(length) * np.sqrt(1 - rho**2)
            series = np.empty(length)
            series[0] = rng.standard_normal()
            for t in range(1, length):
                series[t] = rho * series[t - 1] + noise[t]
            observed = renewal_mask(length, rng)
            gamma, _ = lag_covariance(series[:, None], observed[:, None], h - 1)
            sigma_hat = gamma[lag]
            error = float(np.linalg.norm(sigma_hat - sigma, 2))
            errors.append(error)
            for name, missing in patterns(h).items():
                seen = np.setdiff1d(np.arange(h), missing)
                rows[name].append(kappa_interval(sigma_hat, seen, missing, error))
        entry = {
            "series_length": length,
            "observed_fraction": round(float(observed.mean()), 3),
            "fewest_pairs_at_any_lag": int(
                lag_covariance(series[:, None], observed[:, None], h - 1)[1].min()
            ),
            "covariance_error_norm_median": round(float(np.median(errors)), 4),
            "patterns": {},
        }
        for name, values in rows.items():
            kappas = np.array([v["kappa"] for v in values])
            truth = report["true_kappa"][name]
            entry["patterns"][name] = {
                "kappa_hat_median": round(float(np.median(kappas)), 2),
                "kappa_hat_10_90": [
                    round(float(q), 2) for q in np.quantile(kappas, [0.1, 0.9])
                ],
                "interval_median": [
                    round(float(np.median([v["lower"] for v in values])), 2),
                    round(float(np.median([v["upper"] for v in values])), 2),
                ],
                "interval_contains_truth": float(
                    np.mean([v["lower"] <= truth <= v["upper"] for v in values])
                ),
            }
        report["estimates"].append(entry)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
