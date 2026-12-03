import numpy as np
import pytest

torch = pytest.importorskip("torch")

from densiffusion.bandit_masking import (  # noqa: E402
    BanditMaskController,
    DiscountedGPThompson,
    MaskPolicySpace,
    MaskSampler,
    Probe,
    _cosine,
    _flat_grads,
    scale_lengths,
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
    run_starts = targets & ~np.roll(targets, 1, axis=1)
    assert (run_starts.sum(axis=(1, 2)) == 1).all()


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
    mid = space.theta(np.array([0.5]))["rate"]
    assert 0.1 < mid < 0.8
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
    rng = np.random.default_rng(2)
    proposals = np.array([policy.propose(rng)[0][0] for _ in range(50)])
    assert np.median(proposals) > 0.6


def test_floor_fraction_matches_epsilon():
    policy = DiscountedGPThompson(dims=1, floor=0.3, n_candidates=64)
    _fit(policy, lambda u: -u[0], n=10)
    rng = np.random.default_rng(0)
    explored = np.mean([policy.propose(rng)[1] for _ in range(1000)])
    assert explored == pytest.approx(0.3, abs=0.05)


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
        policy=DiscountedGPThompson(dims=1, n_candidates=64),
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


def test_end_to_end_probe_progress_learns(tmp_path):
    values, available, validation_mask, controller = _setup(burst=2)
    model = _train(controller, values, available, validation_mask, epochs=4)
    assert len(controller.history) == 6
    assert [row["step"] for row in controller.history] == [2, 4, 6, 8, 10, 12]
    assert all(row["reward"] is not None for row in controller.history)
    assert len(controller.policy.rewards) == 6
    assert controller.history[-1]["probe_loss"] < controller.history[0]["probe_loss"]
    assert model.scale.item() > 0.3
    assert set(controller.best_theta()) == {"rate"}
    for row in controller.history:
        assert row["reward"] == pytest.approx(
            row["progress"] - controller.easiness_penalty * row["easiness"]
        )


def test_reward_is_relative_probe_progress():
    _, _, _, controller = _setup(burst=2, reward_mode="probe_loss")
    controller._set(np.array([0.5]), explored=False)
    controller._last_loss = 1.0

    def evaluate(_probe):
        return 0.4

    controller.on_step(2, evaluate)
    assert controller.history[0]["progress"] == pytest.approx(0.6)
    assert controller.history[0]["reward"] == pytest.approx(0.6)


def test_easiness_penalty_still_optional():
    _, _, _, soft = _setup(burst=2, reward_mode="probe_loss")
    _, _, _, hard = _setup(burst=2, reward_mode="probe_loss")
    soft.easiness_penalty = 0.0
    hard.easiness_penalty = 1.0
    soft._set(np.array([0.0]), explored=False)
    hard._set(np.array([0.0]), explored=False)
    soft._last_loss = hard._last_loss = 1.0

    def evaluate(_probe):
        return 0.9

    soft.on_step(2, evaluate)
    hard.on_step(2, evaluate)
    assert soft.history[0]["progress"] == pytest.approx(0.1)
    assert soft.history[0]["reward"] == pytest.approx(0.1)
    assert hard.history[0]["reward"] == pytest.approx(
        0.1 - (1.0 - hard.history[0]["rate"])
    )
    assert soft.history[0]["reward"] > hard.history[0]["reward"]


def test_end_to_end_grad_alignment_optional(tmp_path):
    values, available, validation_mask, controller = _setup(
        burst=2, reward_mode="grad_alignment"
    )
    model = _train(controller, values, available, validation_mask, epochs=4)
    assert all(row["alignment"] is not None for row in controller.history)
    assert all(
        row["reward"]
        == pytest.approx(
            row["alignment"] - controller.easiness_penalty * row["easiness"]
        )
        for row in controller.history
    )
    assert model.scale.item() > 0.3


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


def test_warmup_records_no_rewards():
    values, available, validation_mask, controller = _setup(burst=3, warmup=6)
    _train(controller, values, available, validation_mask, epochs=3)
    rewards = [row["reward"] for row in controller.history]
    assert rewards[:2] == [None, None]
    assert all(r is not None for r in rewards[2:])
    assert len(controller.policy.rewards) == len(rewards) - 2


def test_probe_loss_is_deterministic_for_a_fixed_model():
    values, available, validation_mask, controller = _setup()
    seen = []

    class Recorder(BanditMaskController):
        def on_step(self, step, evaluate, *, alignment=None):
            seen.append((evaluate(self.probe), evaluate(self.probe)))

    recorder = Recorder(
        controller.masks,
        controller.probe,
        policy=DiscountedGPThompson(dims=1, n_candidates=64),
    )
    _train(recorder, values, available, validation_mask, epochs=1)
    assert seen and all(a == b for a, b in seen)
