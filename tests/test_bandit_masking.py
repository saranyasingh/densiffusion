import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from densiffusion.bandit_masking import (  # noqa: E402
    DEFAULT_COMBINED_ARMS,
    DEFAULT_FAMILY_ARMS,
    DEFAULT_PRISTI_ARMS,
    BanditMaskController,
    CurriculumSampler,
    DiscountedGPThompson,
    DiscreteMaskBandit,
    DiscreteRateBandit,
    ForecastProbe,
    MaskArm,
    MaskPolicySpace,
    MaskSampler,
    Probe,
    SparseSSLProbe,
    _cosine,
    _flat_grads,
    arm_menu,
    arm_theta,
    build_sparse_ssl_probe,
    cap_targets_to_rate,
    causal_linear_trend,
    load_replay_schedule,
    make_policy,
    only_families,
    pick_arm,
    sample_capped_historical_ssl,
    sample_even_mix,
    sample_with_arm,
    scale_lengths,
    ssl_probe_loss,
    train_with_bandit,
)
from densiffusion.ssl_masks import gap_lengths  # noqa: E402
from densiffusion.training import TrainingConfig  # noqa: E402


def _availability(windows=40, length=48, channels=3, seed=0):
    return np.random.default_rng(seed).random((windows, length, channels)) < 0.7


@pytest.mark.parametrize("historical_prob", [0.0, 0.5, 1.0])
def test_targets_stay_available_and_leave_conditioning(historical_prob):
    available = _availability()
    masks = MaskSampler(available)
    rng = np.random.default_rng(1)
    for _ in range(5):
        indices = rng.choice(len(available), size=8, replace=False)
        targets = masks.sample(
            indices,
            rng,
            rate=0.3,
            lengths=np.array([4, 8]),
            historical_prob=historical_prob,
        )
        assert targets.shape == (8, 48, 3)
        assert not (targets & ~available[indices]).any()
        assert targets.any(axis=(1, 2)).all()
        assert (available[indices] & ~targets).any(axis=(1, 2)).all()


def test_bernoulli_rate_matches_requested():
    masks = MaskSampler(np.ones((500, 64, 1), dtype=bool))
    targets = masks.bernoulli(np.arange(500), np.random.default_rng(0), rate=0.3)
    assert targets.mean() == pytest.approx(0.3, abs=0.03)


@pytest.mark.parametrize("method", ["point", "block", "pristi_hybrid"])
def test_pristi_paper_masks_stay_available(method):
    available = _availability(windows=30, length=64, channels=4, seed=2)
    masks = MaskSampler(available)
    rng = np.random.default_rng(4)
    indices = np.arange(16)
    if method == "point":
        targets = masks.point(indices, rng)
    elif method == "block":
        targets = masks.block(indices, rng)
    else:
        targets = masks.pristi_hybrid(indices, rng, historical_prob=0.5)
    assert targets.shape == available[indices].shape
    assert not (targets & ~available[indices]).any()
    assert targets.any(axis=(1, 2)).all()
    assert (available[indices] & ~targets).any(axis=(1, 2)).all()


def test_pristi_bandit_controller_samples_paper_arms():
    available = _availability()
    masks = MaskSampler(available)
    targets = (np.arange(8 * 48 * 3) % 3 == 0).reshape(8, 48, 3)
    avail = np.ones((8, 48, 3), dtype=bool)
    probe = Probe(np.zeros((8, 48, 3)), targets & avail, avail)
    policy = DiscreteMaskBandit(
        DEFAULT_PRISTI_ARMS,
        prefer_uniform=True,
        preferred_family="pristi_hybrid",
        floor=0.0,
    )
    controller = BanditMaskController(
        masks,
        probe,
        burst_batches=2,
        arms=DEFAULT_PRISTI_ARMS,
        policy=policy,
        seed=0,
    )
    assert controller.theta["family"] == "pristi_hybrid"
    sampled = controller.sampler(np.arange(4), np.random.default_rng(0))
    assert sampled.shape == (4, 48, 3)
    assert sampled.any()


def test_combined_arms_include_family_and_pristi():
    families = {arm.family for arm in DEFAULT_COMBINED_ARMS}
    assert {"bernoulli", "uniform", "gap", "historical", "mix"} <= families
    assert {"point", "block", "pristi_hybrid"} <= families
    assert len(DEFAULT_COMBINED_ARMS) == len(DEFAULT_FAMILY_ARMS) + len(
        DEFAULT_PRISTI_ARMS
    )
    policy = DiscreteMaskBandit(
        DEFAULT_COMBINED_ARMS,
        prefer_uniform=True,
        preferred_family="pristi_hybrid",
        floor=0.0,
    )
    assert policy.arms[policy.best()].family == "pristi_hybrid"


def test_arm_menu_matches_bandit_defaults():
    assert arm_menu("family") == DEFAULT_FAMILY_ARMS
    assert arm_menu("pristi") == DEFAULT_PRISTI_ARMS
    assert arm_menu("combined") == DEFAULT_COMBINED_ARMS
    rates = arm_menu("rates", rates=(0.2, 0.8), include_uniform=True)
    assert [arm.family for arm in rates] == ["bernoulli", "bernoulli", "uniform"]
    assert [arm.rate for arm in rates[:2]] == [0.2, 0.8]


def test_only_families_keeps_the_named_arms_in_menu_order():
    arms = arm_menu("family")
    assert only_families(arms, ["gap"]) == (MaskArm("gap", rate=0.5),)
    picked = only_families(arms, ["mix", "bernoulli"])
    assert [arm.family for arm in picked] == ["bernoulli", "mix"]
    with pytest.raises(ValueError, match="block"):
        only_families(arms, ["block"])  # a real family, but not on this menu
    with pytest.raises(ValueError):
        only_families(arms, [])


def test_even_mix_pick_is_seeded_and_covers_menu():
    arms = arm_menu("family")
    first = pick_arm(arms, 0)
    again = pick_arm(arms, 0)
    assert first == again
    assert first != pick_arm(arms, 1)
    drawn = {pick_arm(arms, seed)[0] for seed in range(200)}
    assert drawn == set(range(len(arms)))


def test_sample_even_mix_picks_per_window():
    available = np.ones((40, 24, 2), dtype=bool)
    masks = MaskSampler(available)
    arms = arm_menu("family")
    indices = np.arange(40)
    # Deterministic: with 5 arms and 40 windows, all arms should appear.
    targets = sample_even_mix(
        masks, arms, indices, np.random.default_rng(0), np.array([4])
    )
    assert targets.shape == (40, 24, 2)
    assert targets.dtype == bool
    assert not (targets & ~available[indices]).any()
    assert targets.any()
    # Same seed → same masks; different seed → different draw.
    again = sample_even_mix(
        masks, arms, indices, np.random.default_rng(0), np.array([4])
    )
    other = sample_even_mix(
        masks, arms, indices, np.random.default_rng(1), np.array([4])
    )
    np.testing.assert_array_equal(targets, again)
    assert not np.array_equal(targets, other)


def test_sample_with_arm_matches_controller_sampler():
    available = _availability(windows=12, length=32, channels=2)
    masks = MaskSampler(available)
    lengths = np.array([4], dtype=np.int64)
    arm = MaskArm("mix", rate=0.5, historical_prob=0.5)
    theta = arm_theta(arm, index=4)
    controller = BanditMaskController(
        masks,
        Probe(
            np.zeros((4, 32, 2)),
            masks.bernoulli(np.arange(4), np.random.default_rng(0), rate=0.3),
            available[:4],
        ),
        burst_batches=1,
        warmup_steps=0,
        arms=DEFAULT_FAMILY_ARMS,
        lengths=lengths,
        policy=DiscreteMaskBandit(DEFAULT_FAMILY_ARMS, floor=0.0),
        seed=0,
    )
    controller._set_theta(theta, explored=False)
    indices = np.arange(4)
    via_helper = sample_with_arm(
        masks, arm, indices, np.random.default_rng(9), lengths
    )
    via_controller = controller.sampler(indices, np.random.default_rng(9))
    assert via_helper.shape == via_controller.shape
    np.testing.assert_array_equal(via_helper, via_controller)


def test_cap_targets_enforces_conditioning_floor():
    available = np.ones((1, 200, 2), dtype=bool)
    targets = available.copy()
    capped, info = cap_targets_to_rate(
        targets,
        available,
        rate=0.25,
        rng=0,
        min_conditioning_frac=0.75,
    )
    assert info["capped"] is True
    assert info["frac_after"] == pytest.approx(0.25, abs=0.02)
    assert info["conditioning_frac"] >= 0.75 - 1e-6
    assert (available & ~capped).mean() >= 0.75 - 1e-6


def test_sample_capped_historical_ssl_respects_floor():
    # Shared-block-like availability with dense donor holes → raw historical
    # can over-mask; capped sampler must leave conditioning.
    available = np.ones((8, 64, 2), dtype=bool)
    available[:, 16:48] = False
    donors = np.ones((8, 64, 2), dtype=bool)
    donors[:, :32] = False
    masks = MaskSampler(available, donors=donors)
    targets, info = sample_capped_historical_ssl(
        masks,
        np.arange(8),
        rate=0.25,
        lengths=np.array([8], dtype=np.int64),
        rng=np.random.default_rng(1),
        min_conditioning_frac=0.75,
        max_draws=8,
    )
    assert targets.shape == available.shape
    assert info["frac_after"] <= 0.25 + 1e-6
    assert info["conditioning_frac"] >= 0.75 - 1e-6
    assert (available & ~targets).sum() > 0


def test_mix_arm_is_csdi_random_or_historical():
    # Dense availability so historical donors are all-observed → empty hist hides
    # get repaired to a single cell; random/uniform hides a U(0,1) fraction.
    available = np.ones((60, 32, 2), dtype=bool)
    donors = np.ones((60, 32, 2), dtype=bool)
    donors[:, 8:16] = False  # structured donor holes
    masks = MaskSampler(available, donors=donors)
    indices = np.arange(40)

    pure_hist = sample_with_arm(
        masks,
        MaskArm("mix", rate=0.5, historical_prob=1.0),
        indices,
        np.random.default_rng(0),
    )
    pure_rand = sample_with_arm(
        masks,
        MaskArm("mix", rate=0.5, historical_prob=0.0),
        indices,
        np.random.default_rng(0),
    )
    # Historical from donors with an 8-step hole → ~8 targets/channel after ∩ avail.
    assert (pure_hist.sum(axis=(1, 2)) == 16).all()
    # Random side should not all look like that fixed 8-step block pattern.
    assert not (pure_rand.sum(axis=(1, 2)) == 16).all()

    mixed = sample_with_arm(
        masks,
        MaskArm("mix", rate=0.5, historical_prob=0.5),
        indices,
        np.random.default_rng(1),
    )
    hist_like = mixed.sum(axis=(1, 2)) == 16
    assert hist_like.any() and (~hist_like).any()


def test_gap_rate_and_run_lengths():
    masks = MaskSampler(np.ones((400, 96, 1), dtype=bool))
    targets = masks.sample(
        np.arange(400),
        np.random.default_rng(3),
        rate=0.25,
        lengths=np.array([12]),
        historical_prob=0.0,
    )
    assert targets.mean() == pytest.approx(0.25, abs=0.03)
    assert np.median(gap_lengths(targets[:, 12:-12])) >= 12


def test_historical_targets_come_from_donor_pool():
    available = np.ones((6, 20, 1), dtype=bool)
    donors = np.ones((3, 20, 1), dtype=bool)
    donors[:, 5:10] = False
    masks = MaskSampler(available, donors=donors)
    targets = masks.sample(
        np.arange(6),
        np.random.default_rng(0),
        rate=0.5,
        lengths=np.array([1]),
        historical_prob=1.0,
    )
    assert (targets.sum(axis=(1, 2)) == 5).all()


def test_donors_must_match_window_shape():
    with pytest.raises(ValueError, match="donors"):
        MaskSampler(np.ones((2, 10, 2), dtype=bool), donors=np.ones((2, 9, 2), bool))


def test_uniform_baseline_spreads_rates():
    masks = MaskSampler(np.ones((300, 200, 1), dtype=bool))
    rates = masks.uniform(np.arange(300), np.random.default_rng(0)).mean(axis=(1, 2))
    assert rates.min() < 0.1 and rates.max() > 0.9
    assert rates.mean() == pytest.approx(0.5, abs=0.05)


def test_shared_channels_hide_whole_time_steps():
    masks = MaskSampler(np.ones((10, 32, 4), dtype=bool), shared_channels=True)
    rng = np.random.default_rng(0)
    for targets in (
        masks.bernoulli(np.arange(10), rng, rate=0.3),
        masks.uniform(np.arange(10), rng),
    ):
        mixed_steps = (targets.any(axis=2) & ~targets.all(axis=2)).sum(axis=1)
        assert (mixed_steps <= 1).all()


def test_space_maps_corners_to_rate_bounds():
    space = MaskPolicySpace(rate_min=0.1, rate_max=0.8)
    assert space.theta(np.zeros(1)) == pytest.approx({"rate": 0.1})
    assert space.theta(np.ones(1)) == pytest.approx({"rate": 0.8})
    np.testing.assert_array_equal(
        scale_lengths(np.array([1, 4, 10]), 2.5, 12), [2, 10, 12]
    )


def _fit(policy, reward, n=60, seed=0):
    rng = np.random.default_rng(seed)
    for u in rng.random((n, policy.dims)):
        policy.update(u, reward(u) + 0.01 * rng.standard_normal())


def test_gp_posterior_finds_peak_in_1d_and_3d():
    one = DiscountedGPThompson(dims=1, discount=1.0, noise=0.01)
    _fit(one, lambda u: -((u[0] - 0.3) ** 2))
    assert one.best()[0] == pytest.approx(0.3, abs=0.05)
    peak = np.array([0.2, 0.7, 0.5])
    three = DiscountedGPThompson(dims=3, discount=1.0, noise=0.01)
    _fit(three, lambda u: -((u - peak) ** 2).sum(), n=150)
    np.testing.assert_allclose(three.best(), peak, atol=0.12)


def test_discounting_follows_a_moving_optimum():
    policy = DiscountedGPThompson(dims=1, discount=0.8, noise=0.05, floor=0.0)
    _fit(policy, lambda u: -((u[0] - 0.2) ** 2), n=40)
    assert policy.best()[0] < 0.35
    _fit(policy, lambda u: -((u[0] - 0.8) ** 2), n=20, seed=1)
    assert policy.best()[0] > 0.65


def test_floor_fraction_matches_epsilon():
    policy = DiscountedGPThompson(dims=1, floor=0.3, n_candidates=64)
    _fit(policy, lambda u: -u[0], n=10)
    rng = np.random.default_rng(0)
    explored = np.mean([policy.propose(rng)[1] for _ in range(1000)])
    assert explored == pytest.approx(0.3, abs=0.05)


def test_discrete_bandit_prefers_high_reward_arm():
    policy = DiscreteRateBandit(
        (0.1, 0.5, 0.9), include_uniform=False, discount=1.0, floor=0.0, noise=0.01
    )
    rng = np.random.default_rng(0)
    for _ in range(40):
        arm, _ = policy.propose(rng)
        reward = -((policy.rates[arm] - 0.9) ** 2)
        policy.update(arm, reward)
    assert policy.rates[policy.best()] == pytest.approx(0.9)
    assert policy.theta(policy.best())["uniform"] is False


def test_discrete_bandit_includes_uniform_arm():
    policy = DiscreteRateBandit((0.25, 0.5), include_uniform=True)
    assert None in policy.rates
    assert policy.theta(len(policy) - 1)["uniform"] is True


def test_family_bandit_prefers_historical_arm():
    policy = DiscreteMaskBandit(
        DEFAULT_FAMILY_ARMS,
        discount=1.0,
        floor=0.0,
        noise=0.01,
        prefer_uniform=False,
    )
    rng = np.random.default_rng(0)
    for _ in range(60):
        arm, _ = policy.propose(rng)
        reward = 1.0 if policy.arms[arm].family == "historical" else 0.0
        policy.update(arm, reward)
    assert policy.arms[policy.best()].family == "historical"
    assert policy.theta(policy.best())["historical_prob"] == pytest.approx(1.0)


def test_informed_uniform_prior_starts_on_csdi_arm():
    policy = DiscreteMaskBandit(
        DEFAULT_FAMILY_ARMS,
        discount=1.0,
        floor=0.0,
        noise=0.01,
        prefer_uniform=True,
        uniform_prior_strength=8.0,
        uniform_prior_advantage=0.2,
    )
    assert policy.arms[policy.best()].family == "uniform"
    rng = np.random.default_rng(0)
    picks = [policy.propose(rng)[0] for _ in range(200)]
    assert np.mean([policy.arms[i].family == "uniform" for i in picks]) > 0.5
    for _ in range(40):
        policy.update(3, 1.0)  # historical
        policy.update(1, -0.5)  # uniform
    assert policy.arms[policy.best()].family == "historical"


def test_mask_arm_rejects_bad_family():
    with pytest.raises(ValueError, match="family"):
        MaskArm("nope", rate=0.5)


class Denoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, noisy, steps, **conditions):
        return torch.where(conditions["mask"], self.scale * noisy, 0.0)


def _setup(burst=2, warmup=0, reward_mode="probe_loss"):
    rng = np.random.default_rng(0)
    available = rng.random((12, 16, 2)) < 0.8
    values = np.where(available, rng.standard_normal(available.shape), 0.0)
    masks = MaskSampler(available)
    probe = Probe(
        values[:4],
        masks.bernoulli(np.arange(4), rng, rate=0.3),
        available[:4],
    )
    controller = BanditMaskController(
        masks,
        probe,
        burst_batches=burst,
        warmup_steps=warmup,
        reward_mode=reward_mode,
        rates=(0.25, 0.5, 0.75),
        include_uniform_arm=True,
        policy=DiscreteRateBandit(
            (0.25, 0.5, 0.75), include_uniform=True, floor=0.2, discount=0.95
        ),
        seed=0,
    )
    validation_mask = masks.bernoulli(np.arange(4), rng, rate=0.3)
    return values, available, validation_mask, controller


def _train(controller, values, available, validation_mask, epochs=3):
    config = TrainingConfig(
        epochs=epochs,
        batch_size=4,
        diffusion_steps=1,
        beta_start=0.5,
        beta_end=0.5,
        learning_rate=0.1,
    )
    return train_with_bandit(
        Denoiser(),
        values,
        values[:4],
        train_availability=available,
        validation_availability=available[:4],
        validation_mask=validation_mask,
        train_mask_sampler=controller.sampler,
        controller=controller,
        config=config,
        seed=3,
    )


def test_end_to_end_absolute_probe_loss_learns(tmp_path):
    values, available, validation_mask, controller = _setup(burst=2)
    model = _train(controller, values, available, validation_mask, epochs=4)
    assert len(controller.history) == 6
    assert all(row["reward"] is not None for row in controller.history)
    assert len(controller.policy.rewards) == 6
    assert controller.history[-1]["probe_loss"] < controller.history[0]["probe_loss"]
    assert model.scale.item() > 0.3
    best = controller.best_theta()
    assert "rate" in best and "uniform" in best
    for row in controller.history:
        assert row["reward"] == pytest.approx(
            -row["probe_loss"] - controller.easiness_penalty * row["easiness"]
        )


def test_reward_is_negative_probe_loss():
    _, _, _, controller = _setup(burst=2, reward_mode="probe_loss")
    controller._set(0, explored=False)
    controller._last_loss = 1.0

    def evaluate(_probe):
        return 0.4

    controller.on_step(2, evaluate)
    assert controller.history[0]["reward"] == pytest.approx(-0.4)
    assert controller.history[0]["progress"] == pytest.approx(0.6)


def _forecast_controller(reward_mode, *, forecast_weight=0.5, forecast_mae=0.8):
    rng = np.random.default_rng(0)
    available = rng.random((12, 16, 2)) < 0.8
    values = np.where(available, rng.standard_normal(available.shape), 0.0)
    masks = MaskSampler(available)
    probe = Probe(
        values[:4],
        masks.bernoulli(np.arange(4), rng, rate=0.3),
        available[:4],
    )
    # Geometry: window=16, horizon=4, season=4 → origin=12 fits in T=20.
    series = rng.standard_normal((1, 20, 3))
    observed = np.ones_like(series, dtype=bool)
    observed[:, 8:12] = False
    forecast = ForecastProbe(
        values=series,
        observed=observed,
        origins=(12,),
        channels=(0, 1),
        horizon=4,
        season=4,
        window=16,
    )
    controller = BanditMaskController(
        masks,
        probe,
        burst_batches=2,
        reward_mode=reward_mode,
        forecast_probe=forecast,
        forecast_weight=forecast_weight,
        forecast_evaluate=lambda: forecast_mae,
        rates=(0.25, 0.5),
        include_uniform_arm=False,
        policy=DiscreteRateBandit((0.25, 0.5), include_uniform=False, floor=0.0),
        seed=0,
    )
    controller._set(0, explored=False)
    controller._last_loss = 1.0
    return controller


def test_forecast_probe_reward_mixes_impute_and_forecast():
    controller = _forecast_controller("forecast_probe", forecast_weight=0.25)

    def evaluate(_probe):
        return 0.4

    controller.on_step(2, evaluate)
    # -(0.75*0.4 + 0.25*0.8) = -0.5
    assert controller.history[0]["reward"] == pytest.approx(-0.5)
    assert controller.history[0]["forecast_loss"] == pytest.approx(0.8)
    assert controller.history[0]["probe_loss"] == pytest.approx(0.4)


def test_forecast_loss_reward_ignores_ssl_probe_loss():
    controller = _forecast_controller("forecast_loss", forecast_mae=0.8)

    def evaluate(_probe):
        return 0.4

    controller.on_step(2, evaluate)
    assert controller.history[0]["reward"] == pytest.approx(-0.8)
    assert controller.history[0]["forecast_loss"] == pytest.approx(0.8)
    assert controller.history[0]["probe_loss"] == pytest.approx(0.4)


def test_forecast_probe_rejects_short_window():
    series = np.zeros((1, 30, 2))
    observed = np.ones_like(series, dtype=bool)
    with pytest.raises(ValueError, match="window must cover"):
        ForecastProbe(
            values=series,
            observed=observed,
            origins=(20,),
            channels=(0,),
            horizon=8,
            season=8,
            window=10,
        )


def test_probe_progress_reward_mode():
    _, _, _, controller = _setup(burst=2, reward_mode="probe_progress")
    controller._set(0, explored=False)
    controller._last_loss = 1.0

    def evaluate(_probe):
        return 0.4

    controller.on_step(2, evaluate)
    assert controller.history[0]["reward"] == pytest.approx(0.6)


def test_uniform_arm_uses_uniform_sampler():
    _, _, _, controller = _setup(burst=2)
    uniform_arm = len(controller.policy) - 1
    controller._set(uniform_arm, explored=False)
    assert controller.theta["uniform"] is True
    targets = controller.sampler(np.arange(4), np.random.default_rng(0))
    assert targets.shape == (4, 16, 2)


def test_family_controller_dispatches_samplers():
    rng = np.random.default_rng(0)
    available = np.ones((12, 16, 2), dtype=bool)
    masks = MaskSampler(available, donors=available)
    probe = Probe(
        np.zeros((4, 16, 2)),
        masks.bernoulli(np.arange(4), rng, rate=0.3),
        available[:4],
    )
    controller = BanditMaskController(
        masks,
        probe,
        burst_batches=2,
        arms=DEFAULT_FAMILY_ARMS,
        lengths=np.array([4, 8], dtype=np.int64),
        policy=DiscreteMaskBandit(DEFAULT_FAMILY_ARMS, floor=0.0),
        seed=0,
    )
    for arm, family in enumerate(("bernoulli", "uniform", "gap", "historical", "mix")):
        controller._set(arm, explored=False)
        assert controller.theta["family"] == family
        targets = controller.sampler(np.arange(4), rng)
        assert targets.shape == (4, 16, 2)
        assert targets.any(axis=(1, 2)).all()
        assert (available[:4] & ~targets).any(axis=(1, 2)).all()


def test_warmup_records_no_rewards():
    values, available, validation_mask, controller = _setup(burst=3, warmup=6)
    _train(controller, values, available, validation_mask, epochs=3)
    rewards = [row["reward"] for row in controller.history]
    assert rewards[:2] == [None, None]
    assert all(r is not None for r in rewards[2:])


def test_cosine_helper_and_flat_grads():
    left = torch.tensor([1.0, 0.0, 0.0])
    right = torch.tensor([1.0, 1.0, 0.0])
    assert float(_cosine(left, right)) == pytest.approx(0.5**0.5)
    param = torch.nn.Parameter(torch.zeros(2, 2))
    param.grad = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    assert torch.equal(_flat_grads([param]), torch.arange(4, dtype=torch.float32))


def test_grad_alignment_requires_alignment_value():
    _, _, _, controller = _setup(burst=2, reward_mode="grad_alignment")
    controller._last_loss = 1.0

    def evaluate(_probe):
        return 0.5

    with pytest.raises(RuntimeError, match="alignment"):
        controller.on_step(2, evaluate)


def test_probe_loss_is_deterministic_for_a_fixed_model():
    values, available, validation_mask, controller = _setup()
    seen = []

    class Recorder(BanditMaskController):
        def on_step(self, step, evaluate, *, alignment=None):
            seen.append((evaluate(self.probe), evaluate(self.probe)))

    recorder = Recorder(
        controller.masks,
        controller.probe,
        rates=(0.25, 0.5),
        include_uniform_arm=False,
        policy=DiscreteRateBandit((0.25, 0.5), include_uniform=False),
    )
    _train(recorder, values, available, validation_mask, epochs=1)
    assert seen and all(a == b for a, b in seen)


def test_load_replay_schedule_reads_bandit_history(tmp_path):
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            {
                "ssl_masks": {
                    "history": [
                        {
                            "arm": 1,
                            "family": "uniform",
                            "rate": None,
                            "historical_prob": 0.0,
                            "uniform": True,
                        },
                        {
                            "arm": 0,
                            "family": "bernoulli",
                            "rate": 0.5,
                            "historical_prob": 0.0,
                            "uniform": False,
                        },
                        {
                            "arm": 4,
                            "family": "mix",
                            "rate": 0.5,
                            "historical_prob": 0.5,
                            "uniform": False,
                        },
                    ]
                }
            }
        )
    )
    schedule = load_replay_schedule(path)
    assert len(schedule) == 3
    assert schedule[0]["family"] == "uniform" and schedule[0]["rate"] is None
    assert schedule[1]["family"] == "bernoulli" and schedule[1]["rate"] == 0.5
    assert schedule[2]["family"] == "mix" and schedule[2]["historical_prob"] == 0.5


def test_replay_schedule_follows_history_without_thompson_updates():
    values, available, validation_mask, controller = _setup(burst=2)
    schedule = (
        {
            "arm": 1,
            "family": "uniform",
            "rate": None,
            "historical_prob": 0.0,
            "uniform": True,
        },
        {
            "arm": 0,
            "family": "bernoulli",
            "rate": 0.25,
            "historical_prob": 0.0,
            "uniform": False,
        },
        {
            "arm": 2,
            "family": "bernoulli",
            "rate": 0.75,
            "historical_prob": 0.0,
            "uniform": False,
        },
    )
    replay = BanditMaskController(
        controller.masks,
        controller.probe,
        burst_batches=2,
        warmup_steps=0,
        reward_mode="probe_loss",
        rates=(0.25, 0.5, 0.75),
        include_uniform_arm=True,
        policy=DiscreteRateBandit(
            (0.25, 0.5, 0.75), include_uniform=True, floor=0.0, discount=0.95
        ),
        seed=0,
        replay_schedule=schedule,
    )
    assert replay.theta["family"] == "uniform"
    _train(replay, values, available, validation_mask, epochs=2)
    # 12 windows / batch 4 → 3 steps/epoch × 2 epochs = 6 steps → 3 bursts.
    assert [row["family"] for row in replay.history] == [
        "uniform",
        "bernoulli",
        "bernoulli",
    ]
    assert [row["rate"] for row in replay.history] == [None, 0.25, 0.75]
    assert all(row["reward"] is None for row in replay.history)
    assert len(replay.policy.rewards) == 0
    assert replay.theta["rate"] == 0.75


# ------------------------------------------------ flat prior, noise, delta reward
def test_flat_prior_does_not_favor_less_pulled_arms():
    """With rewards far below 0, a 0-mean prior makes unpulled arms look best;
    the empirical prior centres every arm on the pooled reward instead."""
    arms = DEFAULT_FAMILY_ARMS
    flat = make_policy(arms, prior_mode="flat", flat_prior_strength=1.0)
    zero = DiscreteMaskBandit(arms, prefer_uniform=False, prior_strength=1.0)
    # Arm 0 is clearly best (-0.25); arms 1-3 are worse (-0.30); arm 4 unpulled.
    for policy in (flat, zero):
        for _ in range(4):
            policy.update(0, -0.25)
            for arm in (1, 2, 3):
                policy.update(arm, -0.30)
    assert int(np.argmax(zero.means())) == 4  # the unpulled arm "wins"
    assert flat.best() == 0  # the best-rewarded arm wins
    pooled = flat.current_prior_mean()
    assert np.allclose(pooled, pooled[0])
    assert -0.30 < pooled[0] < -0.25
    # Unpulled arm sits at the pooled mean, i.e. "average", not optimistic.
    assert flat.means()[4] == pytest.approx(pooled[4])


def test_informed_prior_is_still_available():
    policy = make_policy(DEFAULT_FAMILY_ARMS, prior_mode="informed")
    uniform = [a.family for a in DEFAULT_FAMILY_ARMS].index("uniform")
    assert policy.best() == uniform
    with pytest.raises(ValueError):
        make_policy(DEFAULT_FAMILY_ARMS, prior_mode="nope")


def test_auto_noise_tracks_reward_variance():
    policy = make_policy(DEFAULT_FAMILY_ARMS, prior_mode="flat", auto_noise=True)
    assert policy.current_noise() == pytest.approx(0.05)  # no data yet
    rng = np.random.default_rng(0)
    rewards = -0.3 + 0.01 * rng.standard_normal(200)
    for i, reward in enumerate(rewards):
        policy.update(i % len(DEFAULT_FAMILY_ARMS), float(reward))
    # Discounted variance of N(-0.3, 0.01^2) rewards: ~1e-4, far below 0.05.
    assert 2e-5 < policy.current_noise() < 5e-4
    fixed = make_policy(DEFAULT_FAMILY_ARMS, prior_mode="flat", auto_noise=False)
    fixed.update(0, -0.3)
    fixed.update(1, -0.2)
    assert fixed.current_noise() == pytest.approx(0.05)


def test_warmup_rewards_feed_the_pooled_prior_but_credit_no_arm():
    values, available, validation_mask, _ = _setup(burst=2)
    masks = MaskSampler(available)
    rng = np.random.default_rng(1)
    probe = Probe(
        values[:4], masks.bernoulli(np.arange(4), rng, rate=0.3), available[:4]
    )
    controller = BanditMaskController(
        masks,
        probe,
        burst_batches=2,
        warmup_steps=4,
        arms=DEFAULT_FAMILY_ARMS,
        prior_mode="flat",
        seed=0,
    )
    controller.begin(lambda _probe: 1.0)
    controller.on_step(2, lambda _probe: 0.5)
    assert controller.history[0]["reward"] is None
    assert controller.history[0]["warmup_reward"] == pytest.approx(-0.5)
    assert controller.policy.weight.sum() == 0  # no arm credited
    assert controller.policy.current_prior_mean()[0] == pytest.approx(-0.5)


def test_delta_transform_rewards_change_in_score():
    _, available, _, _ = _setup(burst=2)
    rng = np.random.default_rng(0)
    values = np.where(available, rng.standard_normal(available.shape), 0.0)
    masks = MaskSampler(available)
    probe = Probe(
        values[:4], masks.bernoulli(np.arange(4), rng, rate=0.3), available[:4]
    )
    controller = BanditMaskController(
        masks,
        probe,
        burst_batches=2,
        arms=DEFAULT_FAMILY_ARMS,
        prior_mode="flat",
        reward_transform="delta",
        seed=0,
    )
    losses = iter([1.0, 0.7, 0.65])
    controller.begin(lambda _probe: next(losses))  # score -1.0 at start
    controller.on_step(2, lambda _probe: next(losses))  # -0.7: delta +0.3
    controller.on_step(4, lambda _probe: next(losses))  # -0.65: delta +0.05
    rewards = [row["reward"] for row in controller.history]
    assert rewards == pytest.approx([0.3, 0.05])
    assert [row["score"] for row in controller.history] == pytest.approx(
        [-0.7, -0.65]
    )


def _level_controller(**kwargs):
    _, available, _, _ = _setup(burst=2)
    rng = np.random.default_rng(0)
    values = np.where(available, rng.standard_normal(available.shape), 0.0)
    masks = MaskSampler(available)
    probe = Probe(
        values[:4], masks.bernoulli(np.arange(4), rng, rate=0.3), available[:4]
    )
    return BanditMaskController(
        masks,
        probe,
        burst_batches=2,
        arms=DEFAULT_FAMILY_ARMS,
        prior_mode="flat",
        seed=0,
        **kwargs,
    )


def test_causal_linear_trend_uses_last_window_points_only():
    steps = [1, 2, 3, 4, 5]
    values = [100.0, 100.0, 3.0, 4.0, 5.0]  # last 3 points lie on y = x
    assert causal_linear_trend(steps, values, 6, window=3) == pytest.approx(6.0)
    assert causal_linear_trend([1], [1.0], 2) is None
    assert causal_linear_trend([2, 2], [1.0, 3.0], 3) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        causal_linear_trend(steps, values, 6, window=1)


def test_level_transform_rewards_score_against_earlier_trend():
    controller = _level_controller(reward_transform="level", trend_window=8)
    losses = iter([2.0, 1.0, 0.9, 0.8, 0.5])
    controller.begin(lambda _probe: next(losses))  # start score is not a trend point
    for step in (2, 4, 6, 8):
        controller.on_step(step, lambda _probe: next(losses))
    rows = controller.history
    # Scores -1.0, -0.9, -0.8, -0.5. Two earlier points needed before a reward.
    assert rows[0]["reward"] is None and rows[1]["reward"] is None
    # Trend through (2,-1.0),(4,-0.9) predicts -0.8 at step 6: on trend.
    assert rows[2]["reward"] == pytest.approx(0.0, abs=1e-12)
    # Trend through the three earlier points predicts -0.7 at 8; score -0.5.
    assert rows[3]["reward"] == pytest.approx(0.2)


def test_level_transform_never_uses_the_current_burst_in_its_trend():
    # An outlier score at the current burst must not pull its own trend.
    a = _level_controller(reward_transform="level")
    b = _level_controller(reward_transform="level")
    for ctrl, last in ((a, 0.6), (b, 0.1)):
        losses = iter([1.0, 0.9, 0.8, 0.7, last])
        ctrl.begin(lambda _probe, it=losses: next(it))
        for step in (2, 4, 6, 8):
            ctrl.on_step(step, lambda _probe, it=losses: next(it))
    # Same earlier points, so the trend is the same; the rewards differ by
    # exactly the difference in the last score.
    diff = b.history[-1]["reward"] - a.history[-1]["reward"]
    assert diff == pytest.approx(0.5)


def test_pool_after_warmup_keeps_warmup_rewards_out_of_noise_and_prior():
    legacy = _level_controller(warmup_steps=4, auto_noise=True)
    fixed = _level_controller(warmup_steps=4, auto_noise=True, pool_after_warmup=True)
    for ctrl in (legacy, fixed):
        losses = iter([5.0, 0.5, 0.45, 0.40, 0.42, 0.41])
        ctrl.begin(lambda _probe, it=losses: next(it))
        for step in (2, 4, 6, 8, 10):
            ctrl.on_step(step, lambda _probe, it=losses: next(it))
    # Warmup bursts (start < 4) are still logged as warmup rewards in both.
    assert legacy.history[0]["warmup_reward"] == pytest.approx(-0.5)
    assert fixed.history[0]["warmup_reward"] == pytest.approx(-0.5)
    learned = [row["reward"] for row in fixed.history if row["reward"] is not None]
    assert len(learned) == 3
    # The fixed pool holds only the learned rewards; legacy also holds -0.5.
    assert fixed.policy._pool_count == len(learned)
    assert legacy.policy._pool_count == len(learned) + 2
    assert fixed.policy.current_noise() < legacy.policy.current_noise()
    assert fixed.policy.current_prior_mean()[0] == pytest.approx(
        np.average(learned, weights=[0.95**2, 0.95, 1.0])
    )


def test_delta_transform_rejects_progress_style_rewards():
    _, available, _, _ = _setup()
    masks = MaskSampler(available)
    rng = np.random.default_rng(0)
    probe = Probe(
        np.zeros((4, 16, 2)), masks.bernoulli(np.arange(4), rng, rate=0.3),
        available[:4],
    )
    for mode in ("probe_progress", "grad_alignment"):
        for transform in ("delta", "level"):
            with pytest.raises(ValueError, match=transform):
                BanditMaskController(
                    masks, probe, reward_mode=mode, reward_transform=transform
                )


def test_flat_controller_end_to_end_records_prior_and_noise():
    values, available, validation_mask, _ = _setup(burst=2)
    masks = MaskSampler(available)
    rng = np.random.default_rng(2)
    probe = Probe(
        values[:4], masks.bernoulli(np.arange(4), rng, rate=0.3), available[:4]
    )
    controller = BanditMaskController(
        masks,
        probe,
        burst_batches=2,
        warmup_steps=2,
        arms=DEFAULT_FAMILY_ARMS,
        prior_mode="flat",
        auto_noise=True,
        reward_transform="delta",
        seed=0,
    )
    _train(controller, values, available, validation_mask, epochs=4)
    rows = controller.history
    assert len(rows) == 6
    assert rows[0]["reward"] is None and rows[0]["warmup_reward"] is not None
    assert all(row["reward"] is not None for row in rows[1:])
    assert all(np.isfinite(row["prior_mean"]) for row in rows)
    assert all(row["noise"] > 0 for row in rows)


def _sparse_input(windows=12, length=16, channels=2, seed=0):
    """Sparse model input: a dense series, hidden at base holes, zero there."""
    rng = np.random.default_rng(seed)
    available = rng.random((windows, length, channels)) < 0.75
    dense = rng.standard_normal(available.shape) + 5.0  # nonzero everywhere
    return np.where(available, dense, 0.0), available, dense


def _build_sparse_probe(sparse, available, **overrides):
    kwargs = dict(
        donors=available,
        rate=0.4,
        lengths=np.array([2, 4]),
        rng=np.random.default_rng(1),
        max_windows=6,
        n_draws=2,
    )
    kwargs.update(overrides)
    return build_sparse_ssl_probe(sparse, available, **kwargs)


def test_sparse_ssl_probe_hides_a_further_historical_mask_on_sparse_input():
    sparse, available, _ = _sparse_input()
    probe, info = _build_sparse_probe(sparse, available)
    assert len(probe.values) == 6 == info["windows_used"]
    # Targets sit on cells the sparse input recorded, with conditioning left.
    assert not (probe.targets & ~probe.availability).any()
    assert probe.targets.any(axis=(1, 2)).all()
    assert probe.conditioning.any(axis=(1, 2)).all()
    # The probe only holds the sparse input's own values.
    assert (probe.values[~probe.availability] == 0).all()
    assert info["probe_target_frac"] <= 0.4 + 1e-9
    # Hidden mask is a further hide: some recorded cells are now targets.
    assert probe.targets.sum() > 0


def test_sparse_ssl_probe_rejects_dense_values_at_base_holes():
    sparse, available, dense = _sparse_input()
    assert (~available).any()
    with pytest.raises(ValueError, match="zero at base-hidden"):
        _build_sparse_probe(dense, available)  # dense series, not the input
    targets = MaskSampler(available).bernoulli(
        np.arange(len(available)), np.random.default_rng(0), rate=0.3
    )
    with pytest.raises(ValueError, match="dense data must never"):
        SparseSSLProbe(dense, available, targets)


def test_sparse_ssl_probe_is_independent_of_dense_truth():
    sparse, available, dense = _sparse_input(seed=3)
    other_dense = dense + np.where(available, 0.0, 100.0)  # differs only at holes
    assert np.array_equal(np.where(available, other_dense, 0.0), sparse)
    a, _ = _build_sparse_probe(sparse, available)
    b, _ = _build_sparse_probe(np.where(available, other_dense, 0.0), available)
    assert np.array_equal(a.values, b.values)
    assert np.array_equal(a.targets, b.targets)


class _Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.0))
        self.seen = []

    def forward(self, noisy, steps, **conditions):
        self.seen.append(
            (conditions["observed"].clone(), conditions["mask"].clone())
        )
        return torch.where(conditions["mask"], self.scale * noisy, 0.0)


def test_ssl_probe_loss_imputes_targets_from_conditioning_only():
    sparse, available, _ = _sparse_input()
    probe, _ = _build_sparse_probe(sparse, available)
    config = TrainingConfig(
        batch_size=4, diffusion_steps=2, beta_start=0.3, beta_end=0.3
    )
    model = _Recorder()
    loss = ssl_probe_loss(model, config, probe, seed=5)
    assert np.isfinite(loss) and loss > 0
    assert model.seen
    # Targets and base holes are hidden from the model; recorded cells aren't.
    hidden = torch.as_tensor(~probe.conditioning)
    for observed, mask in model.seen:
        assert (observed[mask] == 0).all()
    first_observed, first_mask = model.seen[0]
    windows = torch.arange(len(first_mask)) // probe.n_draws  # draws are batched
    assert torch.equal(first_mask, hidden[windows])
    # Recorded conditioning cells carry the sparse input's own values.
    cond = torch.as_tensor(probe.conditioning)[windows]
    values = torch.as_tensor(probe.values)[windows].to(first_observed.dtype)
    assert torch.allclose(first_observed[cond], values[cond])
    # Same seed, same loss.
    assert ssl_probe_loss(_Recorder(), config, probe, seed=5) == pytest.approx(loss)


def test_ssl_impute_loss_controller_takes_no_dense_probe_and_needs_evaluator():
    values, available, _, _ = _setup()
    masks = MaskSampler(available)
    dense_probe = Probe(
        values[:4], masks.bernoulli(np.arange(4), np.random.default_rng(0), rate=0.3),
        available[:4],
    )
    with pytest.raises(ValueError, match="takes no Probe"):
        BanditMaskController(
            masks, dense_probe, reward_mode="ssl_impute_loss", ssl_evaluate=lambda: 1.0
        )
    with pytest.raises(ValueError, match="ssl evaluator"):
        BanditMaskController(masks, None, reward_mode="ssl_impute_loss")


def test_ssl_impute_loss_reward_is_negative_absolute_loss_end_to_end():
    values, available, validation_mask, _ = _setup()
    sparse = np.where(available, values, 0.0)
    probe, _ = _build_sparse_probe(
        sparse, available, rate=0.3, max_windows=4, n_draws=1
    )
    calls = []
    config_seen = []

    def factory(model, config):
        config_seen.append(config)

        def evaluate():
            loss = ssl_probe_loss(model, config, probe, seed=7)
            calls.append(loss)
            return loss

        return evaluate

    masks = MaskSampler(available)
    controller = BanditMaskController(
        masks,
        None,
        burst_batches=2,
        reward_mode="ssl_impute_loss",
        ssl_evaluator_factory=factory,
        arms=DEFAULT_FAMILY_ARMS,
        lengths=np.array([2, 3]),
        seed=0,
    )
    _train(controller, values, available, validation_mask, epochs=3)
    assert config_seen and len(calls) == len(controller.history) + 1  # + begin()
    for row, loss in zip(controller.history, calls[1:], strict=True):
        assert row["probe_loss"] == pytest.approx(loss)
        assert row["reward"] == pytest.approx(-loss - 0.0)


def _train_plain(monitor_factory=None, monitor_log=None, epoch_log=None, epochs=3):
    values, available, validation_mask, _ = _setup(burst=2)
    masks = MaskSampler(available)
    config = TrainingConfig(
        epochs=epochs,
        batch_size=4,
        diffusion_steps=1,
        beta_start=0.5,
        beta_end=0.5,
        learning_rate=0.1,
        validation_interval=2,
    )
    return train_with_bandit(
        Denoiser(),
        values,
        values[:4],
        train_availability=available,
        validation_availability=available[:4],
        validation_mask=validation_mask,
        train_mask_sampler=lambda idx, rng: masks.bernoulli(idx, rng, rate=0.4),
        config=config,
        seed=3,
        monitor_factory=monitor_factory,
        monitor_every=2,
        monitor_log=monitor_log,
        epoch_log=epoch_log,
    )


def test_monitor_records_on_schedule_without_changing_training():
    import torch

    def noisy_monitor(model, config):
        def row():
            # Consume every global random stream: training must not notice.
            torch.rand(7)
            np.random.rand(7)
            return {"scale": float(model.scale.item())}

        return row

    plain = _train_plain()
    log, epochs = [], []
    monitored = _train_plain(noisy_monitor, log, epochs)
    pairs = zip(
        plain.state_dict().values(), monitored.state_dict().values(), strict=True
    )
    for a, b in pairs:
        assert torch.equal(a, b)
    # 12 windows / batch 4 = 3 steps per epoch, 9 steps; logged at 0, 2, 4, 6, 8.
    assert [r["step"] for r in log] == [0, 2, 4, 6, 8]
    assert all("scale" in r for r in log)
    assert [e["epoch"] for e in epochs] == [1, 2, 3]
    assert "validation_loss" in epochs[1] and "validation_loss" not in epochs[0]
    assert epochs[-1]["step"] == 9


def test_failing_monitor_is_recorded_not_fatal():
    def broken(model, config):
        def row():
            raise RuntimeError("probe down")

        return row

    log = []
    _train_plain(broken, log, epochs=1)
    assert log and all(r["error"] == "RuntimeError: probe down" for r in log)
    with pytest.raises(ValueError, match="monitor_log"):
        _train_plain(broken, None, epochs=1)


def test_curriculum_sampler_switches_menus_at_the_switch_step():
    available = np.ones((40, 24, 2), dtype=bool)
    masks = MaskSampler(available)
    arms = arm_menu("family")
    early = only_families(arms, ["bernoulli", "uniform"])
    late = only_families(arms, ["historical", "mix"])
    sampler = CurriculumSampler(masks, early, late, switch_step=3)
    rng = np.random.default_rng(0)
    seen = []
    for _ in range(6):
        seen.append({arm.family for arm in sampler.arms_now()})
        targets = sampler(np.arange(8), rng)
        assert targets.shape == (8, 24, 2)
    assert seen[:3] == [{"bernoulli", "uniform"}] * 3
    assert seen[3:] == [{"historical", "mix"}] * 3
    assert sampler.step == 6


def test_curriculum_sampler_matches_even_mix_within_a_phase():
    available = np.ones((40, 24, 2), dtype=bool)
    masks = MaskSampler(available)
    arms = arm_menu("family")
    early = only_families(arms, ["bernoulli", "uniform"])
    late = only_families(arms, ["historical", "mix"])
    sampler = CurriculumSampler(masks, early, late, switch_step=1)
    indices = np.arange(10)
    first = sampler(indices, np.random.default_rng(5))
    second = sampler(indices, np.random.default_rng(6))
    np.testing.assert_array_equal(
        first, sample_even_mix(masks, early, indices, np.random.default_rng(5))
    )
    np.testing.assert_array_equal(
        second, sample_even_mix(masks, late, indices, np.random.default_rng(6))
    )
    with pytest.raises(ValueError):
        CurriculumSampler(masks, (), late, switch_step=1)
