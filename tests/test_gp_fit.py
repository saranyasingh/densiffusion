"""Marginal-likelihood fitting in densiffusion.gp.fit."""

import numpy as np
import pytest

stats = pytest.importorskip("scipy.stats")

from densiffusion.gp.fit import fit_kernel, log_marginal_likelihood  # noqa: E402
from densiffusion.gp.kernels import matern_5_2  # noqa: E402
from densiffusion.gp.sampling import sample_gp  # noqa: E402


def noisy_matern(*, variance, lengthscale, noise):
    def kernel(t, s):
        smooth = matern_5_2(t, s, variance=variance, lengthscale=lengthscale)
        return smooth + noise * np.equal.outer(t, s)

    return kernel


def test_log_marginal_likelihood_matches_the_gaussian_density():
    times = np.arange(6.0)
    values = np.random.default_rng(0).normal(size=(3, 6))
    kernel = noisy_matern(variance=1.3, lengthscale=2.0, noise=0.1)
    density = stats.multivariate_normal(np.zeros(6), kernel(times, times))
    expected = sum(density.logpdf(row) for row in values)
    assert log_marginal_likelihood(kernel, times, values) == pytest.approx(expected)


def test_fit_kernel_recovers_the_parameters_behind_the_data():
    times = np.arange(40.0)
    truth = {"variance": 2.0, "lengthscale": 5.0, "noise": 0.1}
    values = sample_gp(times, noisy_matern(**truth), rng=0, n_samples=300)
    start = {"variance": 0.5, "lengthscale": 1.0, "noise": 1.0}
    fitted = fit_kernel(noisy_matern, start, times, values)
    for name, value in truth.items():
        assert fitted[name] == pytest.approx(value, rel=0.2)
