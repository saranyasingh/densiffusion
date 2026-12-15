import numpy as np
import pytest

torch = pytest.importorskip("torch")

from densiffusion.bandit_masking import (  # noqa: E402
    BanditMaskController,
    DiscreteRateBandit,
    MaskSampler,
    Probe,
    train_with_bandit,
)
from densiffusion.chronos_probe import (  # noqa: E402
    ChronosProbe,
    chronos_probe_mae,
    chronos_sparse_mae,
    impute_context,
)
from densiffusion.training import TrainingConfig  # noqa: E402

CONTEXT, HORIZON, WINDOW, LENGTH, CHANNELS = 12, 4, 8, 40, 3


class StubDenoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, noisy, steps, **conditions):
        return torch.where(conditions["mask"], self.scale * noisy, 0.0)


@pytest.fixture
def config():
    return TrainingConfig(
        epochs=2,
        batch_size=4,
        diffusion_steps=1,
        beta_start=0.5,
        beta_end=0.5,
        learning_rate=0.1,
    )


def _probe(forecaster, *, fully_hidden_origin=False):
    rng = np.random.default_rng(0)
    values = rng.standard_normal((1, LENGTH, CHANNELS))
    observed = np.ones_like(values, dtype=bool)
    observed[:, 18:24, :] = False  # holes inside the context of origin 26
    observed[:, 30:33, 1] = False
    origins = (26, 34)
    if fully_hidden_origin:
        observed[:, 34 - CONTEXT : 34, :] = False
    probe = ChronosProbe(
        values=values,
        observed=observed,
        origins=origins,
        channels=(0, 2),
        context=CONTEXT,
        horizon=HORIZON,
        window=WINDOW,
        forecaster=forecaster,
    )
    return probe, values, observed


def test_sparse_context_has_nan_exactly_at_base_holes():
    seen = []

    def forecaster(context, origin):
        seen.append((origin, context.copy()))
        return np.zeros((HORIZON, CHANNELS))

    probe, values, observed = _probe(forecaster)
    chronos_sparse_mae(probe)
    assert [origin for origin, _ in seen] == [26, 34]
    for origin, context in seen:
        start = origin - CONTEXT
        hidden = ~observed[0, start:origin]
        assert np.array_equal(np.isnan(context), hidden)  # no extra masking
        np.testing.assert_array_equal(
            context[~hidden], values[0, start:origin][~hidden]
        )


def test_imputed_context_adds_values_without_touching_observed(config):
    seen = []

    def forecaster(context, origin):
        seen.append((origin, context.copy()))
        return np.zeros((HORIZON, CHANNELS))

    probe, values, observed = _probe(forecaster)
    chronos_probe_mae(StubDenoiser(), config, probe, seed=3)
    assert [origin for origin, _ in seen] == [26, 34]
    for origin, context in seen:
        start = origin - CONTEXT
        hidden = ~observed[0, start:origin]
        assert np.isfinite(context).all()
        np.testing.assert_array_equal(
            context[~hidden], values[0, start:origin][~hidden]
        )
    # Origin 26 has holes, so the imputations are extra information over NaN.
    assert (~observed[0, 26 - CONTEXT : 26]).any()


def test_mae_scores_actual_future_on_probe_channels(config):
    probe, values, _ = _probe(lambda context, origin: np.zeros((HORIZON, CHANNELS)))
    expected = np.mean(
        [
            np.abs(values[0, o : o + HORIZON][:, [0, 2]]).mean()
            for o in probe.origins
        ]
    )
    assert chronos_sparse_mae(probe) == pytest.approx(expected)
    assert chronos_probe_mae(StubDenoiser(), config, probe) == pytest.approx(expected)


def test_reward_never_scores_future_hours_that_were_not_recorded(config):
    # The probe steers training, so it may only grade forecasts on future hours
    # that were actually recorded; the complete series is for final tests only.
    probe, values, observed = _probe(lambda c, o: np.zeros((HORIZON, CHANNELS)))
    observed[0, 27:29, 0] = False  # unrecorded future hours of origin 26
    observed[0, 35, 2] = False  # and one of origin 34
    values[0, 27:29, 0] = 1e6  # their true values would dominate if scored
    values[0, 35, 2] = 1e6
    probe = ChronosProbe(**{**probe.__dict__, "values": values, "observed": observed})
    expected = np.mean(
        [
            np.abs(values[0, o : o + HORIZON][:, [0, 2]])[
                observed[0, o : o + HORIZON][:, [0, 2]]
            ].mean()
            for o in probe.origins
        ]
    )
    assert expected < 10
    assert chronos_sparse_mae(probe) == pytest.approx(expected)
    assert chronos_probe_mae(StubDenoiser(), config, probe) == pytest.approx(expected)


def test_origin_with_no_recorded_future_is_skipped(config):
    probe, values, observed = _probe(lambda c, o: np.zeros((HORIZON, CHANNELS)))
    observed[0, 34 : 34 + HORIZON, :] = False  # nothing to grade at origin 34
    probe = ChronosProbe(**{**probe.__dict__, "observed": observed})
    only_first = ChronosProbe(**{**probe.__dict__, "origins": (26,)})
    assert chronos_sparse_mae(probe) == pytest.approx(chronos_sparse_mae(only_first))
    assert chronos_probe_mae(StubDenoiser(), config, probe) == pytest.approx(
        chronos_probe_mae(StubDenoiser(), config, only_first)
    )


def test_imputed_context_makes_nan_sensitive_forecaster_scoreable(config):
    # A last-value forecaster propagates NaN from a sparse context but is
    # finite once holes are filled, so only the imputed score is usable here.
    def last_value(context, origin):
        return np.broadcast_to(context[-1], (HORIZON, CHANNELS)).copy()

    probe, _, _ = _probe(last_value)
    assert np.isfinite(chronos_probe_mae(StubDenoiser(), config, probe))


def test_fully_hidden_context_is_skipped_consistently(config):
    probe, _, _ = _probe(
        lambda context, origin: np.zeros((HORIZON, CHANNELS)),
        fully_hidden_origin=True,
    )
    # Hiding origin 34's whole context also hides origin 26's future, which
    # leaves 26 nothing recorded to grade; origin 14's future stays recorded.
    probe = ChronosProbe(**{**probe.__dict__, "origins": (14, 34)})
    only_first = ChronosProbe(**{**probe.__dict__, "origins": (14,)})
    assert chronos_sparse_mae(probe) == pytest.approx(chronos_sparse_mae(only_first))
    assert chronos_probe_mae(StubDenoiser(), config, probe) == pytest.approx(
        chronos_probe_mae(StubDenoiser(), config, only_first)
    )


def test_impute_context_falls_back_to_linear_when_window_uncovered(config):
    probe, values, observed = _probe(lambda c, o: np.zeros((HORIZON, CHANNELS)))
    filled = impute_context(StubDenoiser(), config, probe, 26, seed=0)
    assert filled.shape == (CONTEXT, CHANNELS)
    assert np.isfinite(filled).all()


def test_probe_validation():
    values = np.zeros((1, LENGTH, CHANNELS))
    observed = np.ones_like(values, dtype=bool)

    def forecaster(context, origin):
        return np.zeros((HORIZON, CHANNELS))

    common = dict(
        values=values,
        observed=observed,
        channels=(0,),
        horizon=HORIZON,
        forecaster=forecaster,
    )
    with pytest.raises(ValueError, match="window must not exceed context"):
        ChronosProbe(origins=(20,), context=6, window=8, **common)
    with pytest.raises(ValueError, match="needs"):
        ChronosProbe(origins=(LENGTH,), context=CONTEXT, window=WINDOW, **common)
    with pytest.raises(ValueError, match="channels out of range"):
        ChronosProbe(
            origins=(20,),
            context=CONTEXT,
            window=WINDOW,
            **{**common, "channels": (CHANNELS,)},
        )


def test_wrong_forecast_shape_raises(config):
    probe, _, _ = _probe(lambda context, origin: np.zeros((HORIZON, 1)))
    with pytest.raises(ValueError, match="forecaster must return"):
        chronos_sparse_mae(probe)


def test_controller_reward_is_gain_over_sparse_baseline():
    rng = np.random.default_rng(0)
    available = rng.random((12, 16, 2)) < 0.8
    values = np.where(available, rng.standard_normal(available.shape), 0.0)
    masks = MaskSampler(available)
    probe = Probe(
        values[:4], masks.bernoulli(np.arange(4), rng, rate=0.3), available[:4]
    )
    controller = BanditMaskController(
        masks,
        probe,
        burst_batches=2,
        reward_mode="forecast_loss",
        forecast_evaluator_factory=lambda model, config: (lambda: 0.8),
        forecast_evaluate=lambda: 0.8,
        forecast_baseline=1.0,
        rates=(0.25, 0.5),
        include_uniform_arm=False,
        policy=DiscreteRateBandit((0.25, 0.5), include_uniform=False, floor=0.0),
        seed=0,
    )
    controller._set(0, explored=False)
    controller._last_loss = 1.0
    controller.on_step(2, lambda _probe: 0.4)
    row = controller.history[0]
    assert row["reward"] == pytest.approx(0.2)  # 1.0 - 0.8, SSL loss ignored
    assert row["forecast_loss"] == pytest.approx(0.8)
    assert row["forecast_baseline"] == pytest.approx(1.0)
    assert row["probe_loss"] == pytest.approx(0.4)


def test_train_with_bandit_uses_factory_evaluator(config):
    rng = np.random.default_rng(0)
    available = rng.random((12, 16, 2)) < 0.8
    values = np.where(available, rng.standard_normal(available.shape), 0.0)
    masks = MaskSampler(available)
    probe = Probe(
        values[:4], masks.bernoulli(np.arange(4), rng, rate=0.3), available[:4]
    )
    calls = []

    def factory(model, cfg):
        def evaluate():
            calls.append(model)
            return 0.5

        return evaluate

    controller = BanditMaskController(
        masks,
        probe,
        burst_batches=2,
        reward_mode="forecast_loss",
        forecast_evaluator_factory=factory,  # no ForecastProbe needed
        forecast_baseline=0.75,
        rates=(0.25, 0.5),
        include_uniform_arm=False,
        policy=DiscreteRateBandit((0.25, 0.5), include_uniform=False, floor=0.0),
        seed=0,
    )
    validation_mask = masks.bernoulli(np.arange(4), rng, rate=0.3)
    model = StubDenoiser()
    train_with_bandit(
        model,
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
    assert calls and all(m is model for m in calls)
    assert all(row["reward"] == pytest.approx(0.25) for row in controller.history)


def test_forecast_loss_without_probe_or_factory_is_rejected():
    rng = np.random.default_rng(0)
    available = rng.random((12, 16, 2)) < 0.8
    values = np.where(available, rng.standard_normal(available.shape), 0.0)
    masks = MaskSampler(available)
    probe = Probe(
        values[:4], masks.bernoulli(np.arange(4), rng, rate=0.3), available[:4]
    )
    with pytest.raises(ValueError, match="requires a ForecastProbe"):
        BanditMaskController(
            masks,
            probe,
            reward_mode="forecast_loss",
            rates=(0.25, 0.5),
            include_uniform_arm=False,
            policy=DiscreteRateBandit(
                (0.25, 0.5), include_uniform=False, floor=0.0
            ),
        )


def test_multiple_draws_are_combined_and_seeded(config):
    probe, values, observed = _probe(lambda ctx, origin: np.zeros((HORIZON, CHANNELS)))
    model = StubDenoiser()
    with torch.no_grad():
        model.scale.fill_(0.5)
    one = impute_context(model, config, probe, 26, seed=5)
    many_probe = ChronosProbe(**{**probe.__dict__, "n_draws": 4})
    many = impute_context(model, config, many_probe, 26, seed=5)
    again = impute_context(model, config, many_probe, 26, seed=5)
    hidden = ~observed[0, 26 - CONTEXT : 26]
    np.testing.assert_array_equal(many, again)  # deterministic given the seed
    np.testing.assert_array_equal(many[~hidden], one[~hidden])  # observed kept
    assert np.isfinite(many).all()
    with pytest.raises(ValueError, match="n_draws"):
        ChronosProbe(**{**probe.__dict__, "n_draws": 0})
