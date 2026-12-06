"""Fit kernel parameters by maximizing the Gaussian log marginal likelihood."""

from collections.abc import Callable, Mapping

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize

from densiffusion.contracts import Array

Kernel = Callable[[Array, Array], Array]


def log_marginal_likelihood(kernel: Kernel, times: Array, values: Array) -> float:
    """Sum over rows of log N(row | 0, kernel(times, times)).

    values is (n_series, len(times)): every series observed at the same times.
    Raises numpy.linalg.LinAlgError if the covariance is not positive definite.
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    factor = np.linalg.cholesky(kernel(times, times))
    solved = solve_triangular(factor, values.T, lower=True)
    per_series = np.log(np.diag(factor)).sum() + 0.5 * len(times) * np.log(2 * np.pi)
    return float(-0.5 * np.sum(solved**2) - len(values) * per_series)


def fit_kernel(
    build: Callable[..., Kernel],
    initial: Mapping[str, float],
    times: Array,
    values: Array,
    *,
    max_iterations: int = 400,
) -> dict[str, float]:
    """Positive parameters of build(**parameters) that best explain values.

    values is (n_series, len(times)), zero-mean series all observed at times.
    The search runs on a log scale from initial (Nelder-Mead, which tolerates
    settings whose covariance is not positive definite).
    """
    names = list(initial)
    values = np.atleast_2d(np.asarray(values, dtype=float))

    def objective(logs: Array) -> float:
        parameters = dict(zip(names, np.exp(logs), strict=True))
        try:
            likelihood = log_marginal_likelihood(build(**parameters), times, values)
        except np.linalg.LinAlgError:
            return np.inf
        return -likelihood / values.size

    start = np.log([initial[name] for name in names])
    result = minimize(
        objective,
        start,
        method="Nelder-Mead",
        options={"maxiter": max_iterations, "xatol": 1e-3, "fatol": 1e-6},
    )
    return {
        name: float(value) for name, value in zip(names, np.exp(result.x), strict=True)
    }
