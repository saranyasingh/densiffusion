import numpy as np
import pytest

torch = pytest.importorskip("torch")

from divide_and_impute.grouped_sampling import (  # noqa: E402
    GroupedDDPMSampler,
    group_labels,
    paired_score_change,
)
from divide_and_impute.pipeline import impute  # noqa: E402
from divide_and_impute.training import TrainingConfig  # noqa: E402


class Recorder(torch.nn.Module):
    """Predicts a small multiple of its input and keeps what it was shown."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float64))
        self.calls = []

    def forward(self, noisy, steps, *, observed, mask, dt):
        self.calls.append((noisy.clone(), steps.clone(), mask.clone()))
        return self.scale * noisy


def _problem(seed=0, batch=5, length=30, channels=3):
    rng = np.random.default_rng(seed)
    hidden = np.zeros((batch, length, channels), dtype=bool)
    hidden[:, 4:9] = True  # a block hidden in every channel
    hidden[:, 15:18, 0] = True  # gaps in single channels
    hidden[:, 20:26, 1] = True
    hidden[:, 28, 2] = True
    values = rng.uniform(1.0, 2.0, size=hidden.shape)
    return values, hidden


def test_group_labels_keep_every_gap_in_one_group():
    _, hidden = _problem()
    labels = group_labels(hidden, 4, np.random.default_rng(1))
    assert labels.shape == hidden.shape
    assert labels.min() >= 0 and labels.max() < 4
    for row in range(len(hidden)):
        assert len(np.unique(labels[row, 4:9])) == 1  # shared block, all channels
        assert len(np.unique(labels[row, 15:18, 0])) == 1
        assert len(np.unique(labels[row, 20:26, 1])) == 1
    cells = group_labels(hidden, 4, np.random.default_rng(1), mode="cells")
    assert len(np.unique(cells[0, 4:9])) > 1
    with pytest.raises(ValueError, match="mode"):
        group_labels(hidden, 4, np.random.default_rng(1), mode="rows")
    with pytest.raises(ValueError, match="hidden"):
        group_labels(hidden[0], 4, np.random.default_rng(1))


def test_span_labels_never_split_a_time_step():
    _, hidden = _problem(batch=40)
    hidden[:, 2:9, 0] = True  # a gap of one channel that runs into the block
    rng = np.random.default_rng(3)
    runs = group_labels(hidden, 3, rng, mode="runs")
    # The gap starts two steps before the block, so "runs" may part them.
    assert any(len(np.unique(runs[row, 4:9])) > 1 for row in range(len(hidden)))
    spans = group_labels(hidden, 3, np.random.default_rng(3), mode="spans")
    assert spans.shape == hidden.shape
    assert spans.min() >= 0 and spans.max() < 3
    for row in range(len(hidden)):
        for step in range(hidden.shape[1]):
            assert len(np.unique(spans[row, step][hidden[row, step]])) <= 1
        assert len(np.unique(spans[row, 2:9])) == 1  # one stretch, one group
        assert len(np.unique(spans[row, 20:26, 1])) == 1
    # Stretches with a fully observed step between them are separate units.
    assert any(spans[row, 4, 0] != spans[row, 20, 1] for row in range(len(hidden)))
    # A mask with no fully observed step is a single unit.
    crowded = hidden.copy()
    crowded[:, ::2, 0] = True
    crowded[:, 1::2, 1] = True
    one = group_labels(crowded, 3, np.random.default_rng(3), mode="spans")
    assert all(len(np.unique(one[row])) == 1 for row in range(len(hidden)))


def test_step_labels_keep_a_time_step_together_and_part_a_gap():
    _, hidden = _problem(batch=40)
    labels = group_labels(hidden, 3, np.random.default_rng(5), mode="steps")
    assert labels.shape == hidden.shape
    assert labels.min() >= 0 and labels.max() < 3
    assert (labels == labels[:, :, :1]).all()  # one group per time step
    # The block of five steps is not kept in one piece.
    assert any(len(np.unique(labels[row, 4:9])) > 1 for row in range(len(hidden)))


@pytest.mark.parametrize("fill", ["zeros", "noise"])
@pytest.mark.parametrize("mode", ["runs", "spans", "steps", "cells"])
def test_grouped_sampler_shows_one_group_and_training_style_inputs(fill, mode):
    values, hidden = _problem()
    model = Recorder()
    config = TrainingConfig(
        batch_size=6,
        diffusion_steps=4,
        beta_start=0.05,
        beta_end=0.3,
        unavailable_fill=fill,
    )
    sampler = GroupedDDPMSampler(model, config, groups=3, mode=mode)
    assert sampler.unavailable_fill == fill
    torch_state = torch.random.get_rng_state().clone()
    samples = impute(
        np.where(hidden, 0.0, values),
        sampler,
        factor=1,
        n_samples=2,
        dt=1.0,
        seed=5,
        mask=hidden,
    )
    torch.testing.assert_close(torch.random.get_rng_state(), torch_state)
    assert samples.shape == (5, 2, 30, 3)
    kept = np.repeat(~hidden[:, None], 2, axis=1)
    np.testing.assert_array_equal(
        samples[kept], np.repeat(values[:, None], 2, axis=1)[kept]
    )
    filled = samples[np.repeat(hidden[:, None], 2, axis=1)]
    assert np.isfinite(filled).all() and (filled != 0).all()
    assert not np.array_equal(samples[:, 0], samples[:, 1])

    # Replay the passes: windows in chunks of batch_size // n_samples, then groups.
    labels = group_labels(hidden, 3, np.random.default_rng(5), mode=mode)
    alpha_bar = (1 - config.betas(dtype=torch.float64, device="cpu")).cumprod(0)
    calls = iter(model.calls)
    for start in range(0, 5, 3):
        rows = slice(start, start + 3)
        for group in range(3):
            active = hidden[rows] & (labels[rows] == group)
            if not active.any():
                continue
            others = torch.as_tensor(np.repeat(hidden[rows] & ~active, 2, axis=0))
            for _ in range(config.diffusion_steps):
                noisy, steps, mask = next(calls)
                # Conditioning cells keep their values (all lie between 1 and 2).
                assert ((noisy[~mask] >= 1) & (noisy[~mask] <= 2)).all()
                if fill == "zeros":
                    assert (noisy[others] == 0).all()
                else:
                    scale = (1 - alpha_bar[steps]).sqrt()[:, None, None]
                    unit = (noisy / scale)[others]
                    assert (unit != 0).all() and float(unit.abs().max()) < 6
                    assert 0.7 < float(unit.std()) < 1.3
    assert next(calls, None) is None

    again = impute(
        np.where(hidden, 0.0, values),
        sampler,
        factor=1,
        n_samples=2,
        dt=1.0,
        seed=5,
        mask=hidden,
    )
    np.testing.assert_array_equal(samples, again)


def test_grouped_sampler_never_shows_a_hidden_value():
    values, hidden = _problem()
    values = np.where(hidden, 1e6, values)  # a hidden value would stand out
    model = Recorder()
    config = TrainingConfig(
        batch_size=4, diffusion_steps=3, beta_start=0.05, beta_end=0.3
    )
    sampler = GroupedDDPMSampler(model, config, groups=2, unavailable_fill="noise")
    samples = sampler.sample(
        values,
        factor=1,
        n_samples=1,
        dt=1.0,
        rng=np.random.default_rng(0),
        mask=hidden,
    )
    assert np.abs(samples[np.repeat(hidden[:, None], 1, axis=1)]).max() < 1e3
    assert all(float(noisy.abs().max()) < 1e3 for noisy, _, _ in model.calls)


def test_grouped_sampler_keeps_the_labels_of_its_last_call():
    values, hidden = _problem()
    config = TrainingConfig(
        batch_size=4, diffusion_steps=2, beta_start=0.05, beta_end=0.3
    )
    sampler = GroupedDDPMSampler(Recorder(), config, groups=3)
    assert sampler.last_labels is None
    sampler.sample(
        np.where(hidden, 0.0, values),
        factor=1,
        n_samples=2,
        dt=1.0,
        rng=np.random.default_rng(5),
        mask=hidden,
    )
    # The labels are the first thing drawn from the generator of the call.
    expected = group_labels(hidden, 3, np.random.default_rng(5))
    np.testing.assert_array_equal(sampler.last_labels, expected)


def test_group_below_groups_only_the_low_noise_steps():
    values, hidden = _problem()
    model = Recorder()
    config = TrainingConfig(
        batch_size=6, diffusion_steps=4, beta_start=0.05, beta_end=0.3
    )
    sampler = GroupedDDPMSampler(model, config, groups=2, group_below=2)
    sampler.sample(
        np.where(hidden, 0.0, values),
        factor=1,
        n_samples=1,
        dt=1.0,
        rng=np.random.default_rng(3),
        mask=hidden,
    )
    # One call per step above the switch, one call per group below it.
    assert [int(steps[0]) for _, steps, _ in model.calls] == [3, 2, 1, 1, 0, 0]
    for noisy, steps, mask in model.calls:
        filled = bool((noisy[mask] == 0).any())  # the zero fill of the other group
        assert filled == (int(steps[0]) < 2)
    with pytest.raises(ValueError, match="group_below"):
        GroupedDDPMSampler(Recorder(), config, group_below=0)


class ExactGaussianDenoiser(torch.nn.Module):
    """Noise prediction for a zero-mean Gaussian window with known covariance.

    A marked cell that holds an exact zero is fill and carries no information;
    every other marked cell is a noised target.
    """

    def __init__(self, covariance, config):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.covariance = torch.as_tensor(covariance, dtype=torch.float64)
        beta = config.betas(dtype=torch.float64, device="cpu")
        self.alpha_bar = (1 - beta).cumprod(0)

    def forward(self, noisy, steps, *, observed, mask, dt):
        flat = noisy.reshape(len(noisy), -1)
        marked = mask.reshape(len(noisy), -1)
        target = marked & (flat != 0)
        assert (target == target[0]).all() and (steps == steps[0]).all()
        t, c = target[0], ~marked[0]
        a = self.alpha_bar[steps[0]]
        cov = self.covariance
        gain = cov[t][:, c] @ torch.linalg.inv(cov[c][:, c])
        mean = flat[:, c] @ gain.T
        cond = cov[t][:, t] - gain @ cov[c][:, t]
        eye = torch.eye(int(t.sum()), dtype=torch.float64)
        shrink = a.sqrt() * cond @ torch.linalg.inv(a * cond + (1 - a) * eye)
        z = flat[:, t]
        clean = mean + (z - a.sqrt() * mean) @ shrink.T
        out = torch.zeros_like(flat)
        out[:, t] = (z - a.sqrt() * clean) / (1 - a).sqrt()
        return out.reshape(noisy.shape)


@pytest.mark.parametrize("group_below", [None, 60])
def test_grouped_sampler_is_exact_per_cell_with_an_exact_denoiser(group_below):
    # Proposition 5(b) of archive/docs/optimal_masking.md on a Gaussian window.
    length, channels, n_samples = 10, 2, 4000
    lag = np.abs(np.subtract.outer(np.arange(length), np.arange(length)))
    cov = np.kron(np.exp(-lag / 4.0), np.array([[1.0, 0.6], [0.6, 1.0]]))
    hidden = np.zeros((1, length, channels), dtype=bool)
    hidden[0, 3:7] = True
    values = np.linalg.cholesky(cov) @ np.random.default_rng(0).standard_normal(
        length * channels
    )
    values = values.reshape(1, length, channels)
    config = TrainingConfig(
        batch_size=n_samples, diffusion_steps=150, beta_start=1e-4, beta_end=0.1
    )
    sampler = GroupedDDPMSampler(
        ExactGaussianDenoiser(cov, config),
        config,
        groups=2,
        mode="cells",
        group_below=group_below,
    )
    draws = sampler.sample(
        np.where(hidden, 0.0, values),
        factor=1,
        n_samples=n_samples,
        dt=1.0,
        rng=np.random.default_rng(1),
        mask=hidden,
    )

    m = hidden.reshape(-1)
    labels = group_labels(hidden, 2, np.random.default_rng(1), mode="cells")
    labels = labels.reshape(-1)[m]
    same = labels[:, None] == labels[None, :]
    assert same.any() and not same.all()
    gain = cov[m][:, ~m] @ np.linalg.inv(cov[~m][:, ~m])
    mean = gain @ values.reshape(-1)[~m]
    cond = cov[m][:, m] - gain @ cov[~m][:, m]
    sd = np.sqrt(np.diag(cond))
    corr = cond / np.outer(sd, sd)
    assert np.abs(corr[~same]).max() > 0.5  # the groups do depend on each other

    filled = draws[0].reshape(n_samples, -1)[:, m]
    # Every cell has the law it has given the observed cells ...
    assert np.abs((filled.mean(axis=0) - mean) / sd).max() < 0.08
    ratio = filled.std(axis=0) / sd
    assert 0.9 < ratio.min() and ratio.max() < 1.05
    # ... and cells of one group move together as they should. Groups that never
    # share a pass do not; a shared high-noise phase leaves them a little.
    sampled = np.corrcoef(filled.T)
    off_diagonal = ~np.eye(len(labels), dtype=bool)
    assert np.abs(sampled - corr)[same & off_diagonal].max() < 0.08
    assert np.abs(sampled[~same]).max() < (0.08 if group_below is None else 0.2)


def test_grouped_sampler_rejects_what_it_cannot_do():
    values, hidden = _problem()
    config = TrainingConfig(batch_size=4, diffusion_steps=3)
    with pytest.raises(ValueError, match="groups"):
        GroupedDDPMSampler(Recorder(), config, groups=0)
    with pytest.raises(ValueError, match="mode"):
        GroupedDDPMSampler(Recorder(), config, mode="rows")
    with pytest.raises(ValueError, match="unavailable_fill"):
        GroupedDDPMSampler(Recorder(), config, unavailable_fill="line")
    sampler = GroupedDDPMSampler(Recorder(), config)
    with pytest.raises(ValueError, match="factor=1"):
        sampler.sample(
            values, factor=2, n_samples=1, dt=1.0, rng=np.random.default_rng(0)
        )


def test_paired_score_change_is_the_ratio_of_the_totals():
    rng = np.random.default_rng(0)
    first = rng.gamma(4.0, 1.0, size=40)
    second = first * 0.9 + rng.normal(0.0, 0.3, size=40)
    out = paired_score_change(first, second)
    assert out["change"] == pytest.approx(second.sum() / first.sum() - 1)
    assert out["n_windows"] == 40
    assert out["z"] == pytest.approx(out["change"] / out["standard_error"])

    # An exact ratio leaves no residual, and windows without a scored cell
    # do not count.
    exact = paired_score_change(
        np.concatenate((first, np.zeros(5))), np.concatenate((0.8 * first, np.zeros(5)))
    )
    assert exact["change"] == pytest.approx(-0.2)
    assert exact["standard_error"] == pytest.approx(0.0, abs=1e-12)
    assert exact["n_windows"] == 40


def test_paired_score_change_interval_covers_the_true_change():
    rng = np.random.default_rng(1)
    trials, hits = 400, 0
    for _ in range(trials):
        first = rng.gamma(4.0, 1.0, size=60)
        second = first * 0.95 + rng.normal(0.0, 0.5, size=60)
        out = paired_score_change(first, second)
        hits += abs(out["change"] + 0.05) < 1.96 * out["standard_error"]
    assert 0.91 < hits / trials < 0.99


def test_paired_score_change_rejects_what_it_cannot_compare():
    with pytest.raises(ValueError, match="one total per window"):
        paired_score_change(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="two or more scored windows"):
        paired_score_change(np.array([1.0, 0.0]), np.array([2.0, 0.0]))
