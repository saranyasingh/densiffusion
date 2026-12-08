import numpy as np
import pytest

from densiffusion.mask_design import (
    N_CODES,
    anchor_distances,
    compare,
    conditional_covariance,
    fit_mask_design,
    histogram,
    kappa_interval,
    lag_covariance,
    local_density,
    optimal_mixture,
    positivity_audit,
    slot_coverage,
    task_codes,
    telescoping_tasks,
)


def test_anchor_distances_count_steps_to_the_nearest_conditioning_cell():
    conditioning = np.array([1, 0, 0, 0, 1, 0, 0], dtype=bool)[None, :, None]
    left, right = anchor_distances(conditioning)
    assert left[0, :, 0].tolist() == [0, 1, 2, 3, 0, 1, 2]
    # No conditioning cell to the right of the last two cells: distance is the length.
    assert right[0, :, 0].tolist() == [0, 3, 2, 1, 0, 7, 7]


def test_task_codes_separate_gap_position_cross_channel_and_density():
    conditioning = np.ones((1, 40, 2), dtype=bool)
    conditioning[0, 10:20, 0] = False  # gap in channel 0 only
    conditioning[0, 30:33, :] = False  # short gap in both channels
    codes = task_codes(conditioning)
    assert codes[0, 10, 0] != codes[0, 14, 0]  # edge versus middle of a gap
    assert codes[0, 10, 0] == codes[0, 19, 0]  # the two edges look alike
    assert codes[0, 31, 0] != codes[0, 14, 0]
    assert codes.max() < N_CODES
    density = local_density(conditioning)
    assert density[0, 0, 1] == pytest.approx(1.0)
    assert density[0, 14, 0] < density[0, 31, 0]


def test_compare_is_exact_for_identical_and_flags_uncovered_geometry():
    q = np.zeros(N_CODES)
    q[[3, 7, 11]] = [0.5, 0.3, 0.2]
    same = compare(q, q)
    assert same.renyi2 == pytest.approx(1.0)
    assert same.max_ratio == pytest.approx(1.0)
    assert same.coverage == pytest.approx(1.0)
    assert same.uncovered == 0.0
    train = np.zeros(N_CODES)
    train[[3, 7]] = [0.5, 0.5]
    shifted = compare(q, train)
    assert shifted.uncovered == pytest.approx(0.2)
    assert shifted.renyi2 > 1.0


@pytest.mark.parametrize("objective", ["coverage", "renyi2", "max"])
def test_optimal_mixture_recovers_the_mixture_that_made_the_task(objective):
    rng = np.random.default_rng(0)
    arms = rng.dirichlet(np.full(12, 0.3), size=4)
    cells = np.array([10.0, 40.0, 20.0, 5.0])
    share = np.array([0.6, 0.0, 0.1, 0.3])
    probs = optimal_mixture(share @ arms, arms, cells, objective=objective, cap=1.0)
    expected = (share / cells) / (share / cells).sum()
    assert probs == pytest.approx(expected, abs=2e-3)
    mix = (probs * cells / (probs * cells).sum()) @ arms
    assert compare(share @ arms, mix).renyi2 == pytest.approx(1.0, abs=1e-4)


def test_renyi2_mixture_satisfies_its_optimality_conditions():
    rng = np.random.default_rng(1)
    arms = rng.dirichlet(np.full(30, 0.5), size=5)
    target = rng.dirichlet(np.full(30, 0.5))
    probs = optimal_mixture(target, arms, np.ones(5), objective="renyi2")
    mix = probs @ arms
    gradient = (arms * (target / mix) ** 2).sum(axis=1)
    active = probs > 1e-6
    # At the optimum the gradient is equal on the support and no larger off it.
    assert gradient[active] == pytest.approx(gradient[active].mean(), rel=1e-3)
    assert (gradient[~active] <= gradient[active].mean() * (1 + 1e-3)).all()


def _availability(rng, windows=60, length=48, channels=3):
    hidden = np.zeros((windows, length, channels), dtype=bool)
    for w in range(windows):
        start = int(rng.integers(0, length - 8))
        hidden[w, start : start + 6] = True
    return ~hidden


def test_fit_mask_design_prefers_the_arm_that_looks_like_the_real_task():
    rng = np.random.default_rng(0)
    availability = _availability(rng)

    def sample_arm(arm, indices, rng):
        avail = availability[indices]
        if arm == 0:  # scattered cells: nothing like a six-step gap in every channel
            return avail & (rng.random(avail.shape) < 0.5)
        out = np.zeros_like(avail)
        for i in range(len(avail)):
            start = int(rng.integers(0, avail.shape[1] - 8))
            out[i, start : start + 6] = True
        return out & avail

    design = fit_mask_design(sample_arm, 2, availability, draws=6)
    assert design.arm_probs[1] > 0.9
    assert design.shift_design.coverage > design.shift_even.coverage
    targets = sample_arm(1, np.arange(len(availability)), rng)
    weights = design.cell_weights(availability & ~targets, targets)
    assert (weights[~targets] == 0).all()
    assert weights[targets].mean() == pytest.approx(1.0, abs=0.35)


def test_fit_mask_design_rejects_targets_without_a_value():
    availability = _availability(np.random.default_rng(0))
    with pytest.raises(ValueError, match="not available"):
        fit_mask_design(lambda *_: ~availability, 1, availability, draws=1)


def test_telescoping_tasks_use_every_available_cell_exactly_once():
    rng = np.random.default_rng(0)
    availability = _availability(rng, windows=7)
    hides = rng.random((3, *availability.shape)) < 0.5
    targets, visible = telescoping_tasks(availability, hides)
    assert targets.shape == visible.shape == (4, *availability.shape)
    # The targets of the steps partition the available cells ...
    assert (targets.sum(axis=0) == availability).all()
    # ... each step conditions on exactly the cells the later steps predict ...
    for step in range(4):
        conditioning = visible[step] & ~targets[step]
        assert (conditioning == targets[step + 1 :].any(axis=0)).all()
    # ... and the last step predicts what is left from nothing.
    assert (targets[-1] == visible[-1]).all()
    with pytest.raises(ValueError, match="hides"):
        telescoping_tasks(availability, hides[:, :1])


def test_positivity_audit_finds_hours_that_are_never_observed():
    steps, channels = 24 * 40, 3
    hour = np.arange(steps) % 24
    observed = np.repeat((hour < 12)[:, None], channels, axis=1)
    observed[5::7, 0] = False  # a few ordinary gaps in observed hours
    audit = positivity_audit(observed, period=24)
    assert audit["dead_phases_all_channels"] == list(range(12, 24))
    assert audit["unlearnable_missing_cells"] == 12 * 40 * channels
    assert audit["unlearnable_share_of_missing"] > 0.95
    assert audit["learnable"].sum() == (~observed).sum() - 12 * 40 * channels
    # A block length that drifts against the day leaves no dead hour.
    drifting = np.repeat(((np.arange(steps) % 25) < 12)[:, None], channels, axis=1)
    assert positivity_audit(drifting, period=24)["dead_slots"] == 0
    assert slot_coverage(drifting, 24).shape == (24, channels)


def test_lag_covariance_is_unbiased_under_random_missingness():
    rng = np.random.default_rng(0)
    rho, steps = 0.7, 200_000
    series = np.empty(steps)
    series[0] = rng.standard_normal()
    noise = rng.standard_normal(steps) * np.sqrt(1 - rho**2)
    for t in range(1, steps):
        series[t] = rho * series[t - 1] + noise[t]
    observed = rng.random(steps) < 0.4
    gamma, counts = lag_covariance(series[:, None], observed[:, None], 5)
    assert gamma == pytest.approx(rho ** np.arange(6), abs=0.03)
    assert (counts > 0.1 * steps).all()


def test_lag_covariance_reports_lags_that_are_never_seen():
    observed = (np.arange(500) % 25) < 12
    _, counts = lag_covariance(np.zeros((500, 1)), observed[:, None], 14)
    assert counts[12] == 0 and counts[13] == 0 and counts[11] > 0 and counts[14] > 0


def test_kappa_interval_always_contains_the_truth():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(6, 14))
        root = rng.standard_normal((n, n))
        sigma = root @ root.T + 0.5 * np.eye(n)
        noise = rng.standard_normal((n, n)) * rng.uniform(1e-4, 5e-2)
        error = 0.5 * (noise + noise.T)
        targets = rng.choice(n, size=int(rng.integers(2, n - 2)), replace=False)
        conditioning = np.setdiff1d(np.arange(n), targets)
        truth = np.linalg.eigvalsh(
            conditional_covariance(sigma, conditioning, targets)[0]
        )
        bound = kappa_interval(
            sigma + error, conditioning, targets, np.linalg.norm(error, 2)
        )
        kappa = truth[-1] / truth[0]
        assert bound["lower"] <= kappa * (1 + 1e-9)
        assert kappa <= bound["upper"] * (1 + 1e-9)


def test_histogram_needs_a_target():
    with pytest.raises(ValueError, match="at least one target"):
        histogram(np.ones((1, 5, 1), dtype=bool), np.zeros((1, 5, 1), dtype=bool))


@pytest.mark.parametrize("module", ["training", "bandit_masking"])
@pytest.mark.parametrize("fill", ["zeros", "noise"])
def test_unavailable_fill_never_shows_a_value_that_does_not_exist(module, fill):
    import importlib

    import torch

    from densiffusion.objectives import noise_mse

    loss = importlib.import_module(f"densiffusion.{module}")._loss
    seen = {}

    def model(noisy, steps, *, observed, mask, dt):
        seen.update(noisy=noisy, observed=observed, mask=mask)
        return torch.zeros_like(noisy)

    torch.manual_seed(0)
    target = torch.full((2, 6, 3), 7.0)  # 7.0 stands for values that must stay hidden
    availability = torch.rand(2, 6, 3) < 0.6
    availability[:, 0] = True
    targets = availability & (torch.rand(2, 6, 3) < 0.5)
    targets[:, 0, 0], targets[:, 0, 1] = True, False
    alpha_bar = torch.tensor([0.9, 0.5, 0.1])
    loss(
        model,
        target,
        targets,
        alpha_bar,
        torch.Generator().manual_seed(1),
        1.0,
        noise_mse,
        availability=availability,
        unavailable_fill=fill,
    )
    gaps = ~availability
    assert (seen["observed"][gaps] == 0).all()
    assert seen["mask"][gaps].all()
    if fill == "zeros":
        assert (seen["noisy"][gaps] == 0).all()
    else:
        # Scaled noise only: nothing near the hidden value 7.0, and not all zero.
        assert seen["noisy"][gaps].abs().max() < 4.0
        assert seen["noisy"][gaps].abs().min() > 0
    conditioning = availability & ~targets
    assert (seen["noisy"][conditioning] == 7.0).all()


def test_training_config_rejects_an_unknown_fill():
    from densiffusion.training import TrainingConfig

    assert TrainingConfig().unavailable_fill == "zeros"
    with pytest.raises(ValueError, match="unavailable_fill"):
        TrainingConfig(unavailable_fill="truth")
