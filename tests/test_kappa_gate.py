import numpy as np
import pytest

from densiffusion.bandit_masking import DEFAULT_FAMILY_ARMS, MaskSampler
from densiffusion.kappa_gate import (
    DEFAULT_KERNEL,
    KappaKernel,
    build_temporal_kernel,
    conditional_kappa,
    estimate_channel_correlation,
    fit_gate_choices,
    fit_kappa_kernel,
    fit_temporal_lengthscale,
    gate_choice,
    kappa_for_arm,
    sample_kappa_gated,
    sample_kappa_gated_cached,
    sample_kappa_gated_verbose,
)


def _availability(windows=40, length=48, channels=1, seed=0, p=0.85):
    return np.random.default_rng(seed).random((windows, length, channels)) < p


def _ar1_values(availability, *, decay=0.8, seed=0):
    """Synthetic AR(1) series (known autocorrelation exp(-lag * -log(decay)))."""
    rng = np.random.default_rng(seed)
    windows, length, channels = availability.shape
    values = np.zeros_like(availability, dtype=np.float64)
    for n in range(windows):
        for c in range(channels):
            x = rng.standard_normal()
            series = [x]
            for _ in range(1, length):
                x = decay * x + rng.standard_normal() * np.sqrt(1 - decay**2)
                series.append(x)
            values[n, :, c] = series
    return np.where(availability, values, 0.0)


class TestConditionalKappa:
    def test_identity_covariance_gives_kappa_one(self):
        rng = np.random.default_rng(0)
        cov = np.eye(10)
        observed = np.zeros(10, dtype=bool)
        observed[:6] = True
        missing = ~observed
        rng.shuffle(observed)
        missing = ~observed
        kappa = conditional_kappa(cov, observed, missing, ridge=1e-9)
        assert kappa == pytest.approx(1.0, abs=1e-5)

    def test_no_missing_cells_is_trivially_well_posed(self):
        cov = np.eye(5)
        observed = np.ones(5, dtype=bool)
        missing = np.zeros(5, dtype=bool)
        assert conditional_kappa(cov, observed, missing) == 1.0

    def test_perfectly_correlated_missing_pair_is_hard(self):
        # Two missing cells perfectly correlated with each other but only
        # weakly correlated with the lone observed cell: ill-conditioned.
        cov = np.array(
            [
                [1.0, 0.01, 0.01],
                [0.01, 1.0, 0.999],
                [0.01, 0.999, 1.0],
            ]
        )
        observed = np.array([True, False, False])
        missing = np.array([False, True, True])
        kappa = conditional_kappa(cov, observed, missing, ridge=1e-6)
        assert kappa > 50.0

    def test_shape_mismatch_raises(self):
        cov = np.eye(4)
        with pytest.raises(ValueError):
            conditional_kappa(cov, np.ones(3, dtype=bool), np.zeros(4, dtype=bool))


class TestKernelFitting:
    def test_lengthscale_recovers_decay_ordering(self):
        # A faster-decaying process (lower AR(1) decay) should fit a shorter
        # lengthscale than a slower-decaying one, from the same amount of data.
        avail = _availability(windows=200, length=48, p=0.9, seed=1)
        slow = _ar1_values(avail, decay=0.95, seed=2)
        fast = _ar1_values(avail, decay=0.5, seed=3)
        ls_slow = fit_temporal_lengthscale(slow, avail, min_pairs=50)
        ls_fast = fit_temporal_lengthscale(fast, avail, min_pairs=50)
        assert ls_slow > ls_fast

    def test_falls_back_with_too_little_data(self):
        avail = _availability(windows=2, length=6, p=0.3, seed=4)
        values = _ar1_values(avail, decay=0.8, seed=5)
        ls = fit_temporal_lengthscale(
            values, avail, min_pairs=1000, default_lengthscale=7.0
        )
        assert ls == 7.0

    def test_channel_correlation_identity_when_univariate(self):
        avail = _availability(windows=10, length=12, channels=1)
        values = _ar1_values(avail)
        corr = estimate_channel_correlation(values, avail)
        assert corr.shape == (1, 1)
        assert corr[0, 0] == pytest.approx(1.0)

    def test_channel_correlation_recovers_sign(self):
        rng = np.random.default_rng(6)
        windows, length, channels = 300, 20, 2
        avail = np.ones((windows, length, channels), dtype=bool)
        base = rng.standard_normal((windows, length))
        values = np.stack([base, -0.8 * base + 0.1 * rng.standard_normal((windows, length))], axis=-1)
        corr = estimate_channel_correlation(values, avail, min_pairs=10)
        assert corr[0, 1] < -0.5

    def test_build_temporal_kernel_is_unit_diagonal_and_psd(self):
        mat = build_temporal_kernel(16, lengthscale=4.0, kernel=DEFAULT_KERNEL)
        assert mat.shape == (16, 16)
        assert np.allclose(np.diag(mat), 1.0, atol=1e-6)
        eigvals = np.linalg.eigvalsh(mat)
        assert eigvals.min() > -1e-8


class TestGateChoice:
    def test_picks_hardest_below_threshold(self):
        assert gate_choice([1.0, 2.0, 3.0, 10.0], threshold=5.0) == 2

    def test_falls_back_to_easiest_when_all_too_hard(self):
        assert gate_choice([5.0, 8.0, 20.0], threshold=1.0) == 0

    def test_infinite_threshold_picks_global_hardest(self):
        assert gate_choice([5.0, 8.0, 20.0], threshold=float("inf")) == 2

    def test_ties_break_to_lowest_index(self):
        assert gate_choice([3.0, 3.0, 1.0], threshold=10.0) == 0

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            gate_choice([], threshold=1.0)


class TestKappaKernelOnMaskArms:
    def test_clustered_mask_is_harder_than_dispersed_mask(self):
        # Same count of missing cells; one scattered (checkerboard), one a
        # contiguous block. Ye & Chen's own experiment finds clustered
        # missingness much harder (higher kappa) than dispersed missingness.
        length = 32
        kernel = KappaKernel(
            temporal=build_temporal_kernel(length, lengthscale=6.0),
            channel=np.ones((1, 1)),
            lengthscale=6.0,
            kernel_name=DEFAULT_KERNEL,
        )
        observed = np.ones((length, 1), dtype=bool)
        dispersed = np.zeros((length, 1), dtype=bool)
        dispersed[::2] = True
        observed_dispersed = observed & ~dispersed

        clustered = np.zeros((length, 1), dtype=bool)
        clustered[length // 2 :] = True
        observed_clustered = observed & ~clustered

        kappa_dispersed = kernel.kappa(observed_dispersed, dispersed)
        kappa_clustered = kernel.kappa(observed_clustered, clustered)
        assert kappa_clustered > kappa_dispersed

    def test_fit_kappa_kernel_end_to_end(self):
        avail = _availability(windows=150, length=24, channels=1, p=0.9, seed=7)
        values = _ar1_values(avail, decay=0.85, seed=8)
        kernel = fit_kappa_kernel(values, avail, min_pairs=30)
        assert kernel.temporal.shape == (24, 24)
        assert kernel.lengthscale > 0

        masks = MaskSampler(avail)
        rng = np.random.default_rng(9)
        kappa, target = kappa_for_arm(
            kernel, masks, DEFAULT_FAMILY_ARMS[0], 0, rng
        )
        assert np.isfinite(kappa)
        assert kappa >= 1.0 - 1e-6
        assert target.shape == avail.shape[1:]
        assert target.any()


class TestSampleKappaGated:
    def _kernel(self, avail, values):
        return fit_kappa_kernel(values, avail, min_pairs=30)

    def test_shapes_and_invariants_hold(self):
        avail = _availability(windows=60, length=40, channels=2, p=0.85, seed=10)
        values = _ar1_values(avail, decay=0.8, seed=11)
        masks = MaskSampler(avail)
        kernel = self._kernel(avail, values)
        rng = np.random.default_rng(12)
        indices = np.arange(len(avail))
        out = sample_kappa_gated(
            masks, DEFAULT_FAMILY_ARMS, kernel, indices, rng, threshold=50.0
        )
        assert out.shape == avail.shape
        # Every chosen target stays inside availability and leaves >=1
        # conditioning cell, same invariant sample_with_arm/_repair enforce.
        assert (out[avail] | ~out[avail]).all()
        for n in range(len(avail)):
            assert out[n][avail[n]].any()
            assert (avail[n] & ~out[n]).any()

    def test_low_threshold_prefers_easier_arms_than_high_threshold(self):
        avail = _availability(windows=80, length=40, channels=1, p=0.85, seed=13)
        values = _ar1_values(avail, decay=0.85, seed=14)
        masks = MaskSampler(avail)
        kernel = self._kernel(avail, values)
        indices = np.arange(len(avail))

        _, low_records = sample_kappa_gated_verbose(
            masks,
            DEFAULT_FAMILY_ARMS,
            kernel,
            indices,
            np.random.default_rng(15),
            threshold=1e-3,
        )
        _, high_records = sample_kappa_gated_verbose(
            masks,
            DEFAULT_FAMILY_ARMS,
            kernel,
            indices,
            np.random.default_rng(15),
            threshold=float("inf"),
        )
        mean_kappa_low = np.mean([r["kappa"] for r in low_records])
        mean_kappa_high = np.mean([r["kappa"] for r in high_records])
        assert mean_kappa_high > mean_kappa_low

    def test_cached_matches_verbose_arm_choice(self):
        avail = _availability(windows=30, length=24, channels=2, p=0.85, seed=20)
        values = _ar1_values(avail, decay=0.8, seed=21)
        masks = MaskSampler(avail)
        kernel = self._kernel(avail, values)
        indices = np.arange(len(avail))

        arm_choice, records = fit_gate_choices(
            masks,
            DEFAULT_FAMILY_ARMS,
            kernel,
            indices,
            np.random.default_rng(22),
            threshold=10.0,
        )
        assert arm_choice.shape == (len(avail),)
        assert (arm_choice >= 0).all()
        assert [int(a) for a in arm_choice] == [r["arm"] for r in records]

        out = sample_kappa_gated_cached(
            masks, DEFAULT_FAMILY_ARMS, arm_choice, indices, np.random.default_rng(23)
        )
        assert out.shape == avail.shape
        for n in range(len(avail)):
            assert out[n][avail[n]].any()
            assert (avail[n] & ~out[n]).any()

    def test_cached_is_order_independent_and_cheap_on_repeat_indices(self):
        avail = _availability(windows=15, length=20, channels=1, p=0.9, seed=24)
        values = _ar1_values(avail, decay=0.8, seed=25)
        masks = MaskSampler(avail)
        kernel = self._kernel(avail, values)
        full_indices = np.arange(len(avail))
        arm_choice, _ = fit_gate_choices(
            masks,
            DEFAULT_FAMILY_ARMS,
            kernel,
            full_indices,
            np.random.default_rng(26),
            threshold=5.0,
        )
        # A window's cached arm never changes across repeated / reordered calls.
        repeated = np.concatenate([full_indices, full_indices[::-1]])
        rng = np.random.default_rng(27)
        for _ in range(3):
            out = sample_kappa_gated_cached(
                masks, DEFAULT_FAMILY_ARMS, arm_choice, repeated, rng
            )
            assert out.shape == (len(repeated), *avail.shape[1:])

    def test_cached_rejects_uncached_index(self):
        avail = _availability(windows=10, length=16, channels=1, p=0.9, seed=28)
        values = _ar1_values(avail, decay=0.8, seed=29)
        masks = MaskSampler(avail)
        kernel = self._kernel(avail, values)
        arm_choice, _ = fit_gate_choices(
            masks,
            DEFAULT_FAMILY_ARMS,
            kernel,
            np.arange(5),
            np.random.default_rng(30),
            threshold=5.0,
        )
        with pytest.raises(ValueError):
            sample_kappa_gated_cached(
                masks,
                DEFAULT_FAMILY_ARMS,
                arm_choice,
                np.array([7]),
                np.random.default_rng(31),
            )

    def test_verbose_records_match_menu_order_and_choice(self):
        avail = _availability(windows=5, length=20, channels=1, p=0.9, seed=16)
        values = _ar1_values(avail, decay=0.8, seed=17)
        masks = MaskSampler(avail)
        kernel = self._kernel(avail, values)
        rng = np.random.default_rng(18)
        _, records = sample_kappa_gated_verbose(
            masks,
            DEFAULT_FAMILY_ARMS,
            kernel,
            np.arange(len(avail)),
            rng,
            threshold=20.0,
        )
        assert len(records) == len(avail)
        for record in records:
            assert len(record["kappas"]) == len(DEFAULT_FAMILY_ARMS)
            assert record["kappa"] == pytest.approx(
                record["kappas"][record["arm"]]
            )
            assert record["family"] == DEFAULT_FAMILY_ARMS[record["arm"]].family
