"""Unit tests for FX sparsification / Chronos helper utilities."""

import json
from pathlib import Path

import numpy as np
import pytest

from densiffusion.fx import (
    ARTIFICIAL_PATTERN_MODES,
    FX_CURRENCIES,
    artificial_observation_mask,
    block_observation_mask,
    build_observation_mask,
    burst_observation_mask,
    channel_observation_mask,
    expand_mask,
    fit_normalizer,
    forecast_metrics,
    linear_fill,
    load_multivariate_dataset,
    longgap_observation_mask,
    mixed_observation_mask,
    point_metrics,
    quantile_loss,
    sample_ssl_target_mask,
    seasonal_naive_forecast,
    seasonal_observation_mask,
    seasonal_scale,
    sparse_observation_mask,
    weighted_quantile_loss,
)


def test_sparse_observation_mask_keeps_endpoints_and_grid():
    hidden = sparse_observation_mask(9, step=2, offset=0)
    assert hidden.tolist() == [
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
    ]
    hidden4 = sparse_observation_mask(9, step=4, offset=0)
    assert not hidden4[0] and not hidden4[-1]
    assert hidden4[1:4].all()


def test_block_and_dispatch_masks():
    hidden = block_observation_mask(48, block_length=12, observe_length=12)
    assert not hidden[0] and not hidden[-1]
    assert hidden[12:24].all()
    assert not hidden[24:36].any()
    assert build_observation_mask(20, mode="grid", sparse_step=2).sum() > 0
    assert build_observation_mask(40, mode="random", keep_probability=0.3, seed=0).any()


def test_mixed_observation_mask_has_blocks_and_channel_variation():
    observed = mixed_observation_mask(
        240,
        8,
        block_length=12,
        observe_length=12,
        gap_rate=0.25,
        channel_specific=1.0,
        seed=0,
    )
    assert observed.shape == (1, 240, 8)
    assert observed[:, 0].all() and observed[:, -1].all()
    hidden = ~observed
    assert hidden.any() and observed.any()
    # Channel-specific dropouts should make channels disagree somewhere.
    assert not np.array_equal(hidden[0, :, 0], hidden[0, :, 1]) or hidden.mean() > 0.2
    again = mixed_observation_mask(
        240,
        8,
        block_length=12,
        observe_length=12,
        gap_rate=0.25,
        channel_specific=1.0,
        seed=0,
    )
    np.testing.assert_array_equal(observed, again)


def test_mixed_observation_mask_can_match_target_density():
    target = 0.43633477798053527
    observed0 = mixed_observation_mask(
        240,
        8,
        block_length=12,
        observe_length=12,
        gap_rate=0.25,
        channel_specific=1.0,
        observed_fraction_target=target,
        seed=0,
    )
    observed1 = mixed_observation_mask(
        240,
        8,
        block_length=12,
        observe_length=12,
        gap_rate=0.25,
        channel_specific=1.0,
        observed_fraction_target=target,
        seed=1,
    )
    assert observed0.mean() == pytest.approx(target, abs=1 / observed0.size)
    assert observed1.mean() == pytest.approx(target, abs=1 / observed1.size)
    assert not np.array_equal(observed0, observed1)


def _assert_pattern_mask(observed: np.ndarray, length: int, channels: int) -> None:
    assert observed.shape == (1, length, channels)
    assert observed.dtype == bool
    assert observed[:, 0].all() and observed[:, -1].all()
    hidden = ~observed
    assert hidden.any() and observed.any()
    assert int(observed.sum()) >= 2


@pytest.mark.parametrize("mode", sorted(ARTIFICIAL_PATTERN_MODES))
def test_artificial_pattern_masks_shape_endpoints_and_seed(mode):
    length, channels = 336, 6
    kwargs = dict(
        block_length=12,
        observe_length=12,
        gap_rate=0.2,
        channel_specific=0.8,
        n_gaps=6,
        min_gap=24,
        max_gap=72,
        period=24,
        hide_weekends=True,
        burst_rate=0.2,
        seed=7,
    )
    observed = artificial_observation_mask(length, channels, mode=mode, **kwargs)
    _assert_pattern_mask(observed, length, channels)
    again = artificial_observation_mask(length, channels, mode=mode, **kwargs)
    np.testing.assert_array_equal(observed, again)


def test_artificial_pattern_can_fix_density_across_seeds():
    target = 0.43633477798053527
    kwargs = dict(
        mode="mixed",
        block_length=12,
        observe_length=12,
        gap_rate=0.1,
        channel_specific=0.35,
        observed_fraction_target=target,
    )
    observed0 = artificial_observation_mask(336, 6, seed=0, **kwargs)
    observed1 = artificial_observation_mask(336, 6, seed=1, **kwargs)
    _assert_pattern_mask(observed0, 336, 6)
    _assert_pattern_mask(observed1, 336, 6)
    assert observed0.mean() == pytest.approx(target, abs=1 / observed0.size)
    assert observed1.mean() == pytest.approx(target, abs=1 / observed1.size)
    assert not np.array_equal(observed0, observed1)


def test_channel_mask_varies_across_channels():
    observed = channel_observation_mask(480, 8, gap_rate=0.3, seed=1)
    _assert_pattern_mask(observed, 480, 8)
    hidden = ~observed
    assert not np.array_equal(hidden[0, :, 0], hidden[0, :, 1])


def test_longgap_mask_has_long_shared_runs():
    observed = longgap_observation_mask(
        1000, 4, n_gaps=5, min_gap=48, max_gap=96, seed=2
    )
    _assert_pattern_mask(observed, 1000, 4)
    hidden = ~observed
    # Shared across channels.
    assert np.array_equal(hidden[0, :, 0], hidden[0, :, 1])
    # At least one contiguous shared run near the requested scale.
    runs = np.diff(np.r_[False, hidden[0, :, 0], False].astype(int))
    starts = np.flatnonzero(runs == 1)
    ends = np.flatnonzero(runs == -1)
    assert max(ends - starts) >= 48


def test_seasonal_mask_hides_configured_hours_and_weekends():
    observed = seasonal_observation_mask(
        24 * 14,
        3,
        period=24,
        hide_hours=[0, 1, 2],
        hide_weekends=True,
        seed=0,
    )
    _assert_pattern_mask(observed, 24 * 14, 3)
    hidden = ~observed
    hour = np.arange(24 * 14) % 24
    day = (np.arange(24 * 14) // 24) % 7
    # Interior night hours on weekdays should be hidden.
    weekday_night = (hour == 1) & (day < 5)
    assert hidden[0, weekday_night, 0].all()
    # Saturday noon should be hidden when weekends are off.
    sat_noon = (day == 5) & (hour == 12)
    assert hidden[0, sat_noon, 0].all()


def test_burst_mask_is_deterministic_and_sparse():
    observed = burst_observation_mask(
        500, 5, burst_rate=0.15, channel_specific=1.0, seed=3
    )
    _assert_pattern_mask(observed, 500, 5)
    assert 0.02 < (~observed).mean() < 0.5


def test_composite_mask_unions_hidden_cells():
    combo = artificial_observation_mask(
        336,
        4,
        mode="seasonal_burst",
        period=24,
        hide_hours=[0, 1],
        hide_weekends=False,
        burst_rate=0.1,
        combo_drop_rate=0.0,
        combo_noise_rate=0.0,
        combo_part_prob=1.0,
        seed=0,
    )
    _assert_pattern_mask(combo, 336, 4)
    seasonal_again = artificial_observation_mask(
        336,
        4,
        mode="seasonal",
        period=24,
        hide_hours=[0, 1],
        hide_weekends=False,
        seed=0,
    )
    assert ((~combo) | (~seasonal_again) == (~combo)).all()
    assert (~combo).sum() >= (~seasonal_again).sum()


def test_combo_jitter_adds_seeded_randomness():
    base = artificial_observation_mask(
        480,
        4,
        mode="seasonal_burst",
        combo_drop_rate=0.0,
        combo_noise_rate=0.0,
        combo_part_prob=1.0,
        seed=0,
    )
    jittered = artificial_observation_mask(
        480,
        4,
        mode="seasonal_burst",
        combo_drop_rate=0.2,
        combo_noise_rate=0.08,
        combo_part_prob=1.0,
        seed=0,
    )
    again = artificial_observation_mask(
        480,
        4,
        mode="seasonal_burst",
        combo_drop_rate=0.2,
        combo_noise_rate=0.08,
        combo_part_prob=1.0,
        seed=0,
    )
    _assert_pattern_mask(jittered, 480, 4)
    assert not np.array_equal(base, jittered)
    np.testing.assert_array_equal(jittered, again)


def test_sample_ssl_target_mask_stays_inside_available():
    available = np.zeros((3, 9, 2), dtype=bool)
    available[:, ::2] = True
    targets = sample_ssl_target_mask(available, rate=0.4, seed=1)
    assert targets.shape == available.shape
    assert not (targets & ~available).any()
    assert targets.any()
    # Endpoints that are available should remain conditioning when possible.
    assert not targets[:, 0].any() and not targets[:, -1].any()
    # Same seed is deterministic.
    again = sample_ssl_target_mask(available, rate=0.4, seed=1)
    np.testing.assert_array_equal(targets, again)
    with pytest.raises(ValueError, match="rate"):
        sample_ssl_target_mask(available, rate=0.0)
    with pytest.raises(ValueError, match="rate"):
        sample_ssl_target_mask(available, rate=1.0)


def test_sample_ssl_target_mask_skips_empty_batches():
    available = np.zeros((3, 9, 2), dtype=bool)
    available[0, ::2] = True
    available[2, 1::2] = True
    # Batch 1 is entirely missing — should not raise; targets stay False.
    targets = sample_ssl_target_mask(available, rate=0.4, seed=2)
    assert targets.shape == available.shape
    assert not targets[1].any()
    assert targets[0].any() and targets[2].any()
    assert not (targets & ~available).any()


def test_select_densest_ssl_region_picks_contiguous_dense_block():
    import importlib.util

    path = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_csdi_chronos2_selfsup.py"
    )
    spec = importlib.util.spec_from_file_location("run_csdi_chronos2_selfsup_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    n_windows, length, channels = 10, 8, 2
    values = np.zeros((n_windows, length, channels))
    availability = np.zeros((n_windows, length, channels), dtype=bool)
    # Windows 5–8 are dense; earlier ones are sparse.
    availability[:5, ::4] = True
    availability[5:9] = True
    availability[9, ::4] = True
    kept_v, kept_a, stats = mod.select_densest_ssl_region(
        values, availability, keep_fraction=0.4
    )
    assert stats["n_windows_kept"] == 4
    assert stats["window_start"] == 5
    assert stats["window_stop"] == 9
    assert kept_v.shape[0] == 4
    assert stats["mean_density_selected"] > stats["mean_density_all"]


def test_seasonal_metrics_and_naive():
    times = np.arange(48)
    history = np.stack([np.sin(2 * np.pi * times / 24), times / 10], axis=1)
    scale = seasonal_scale(history, season=24)
    assert scale > 0
    pred = seasonal_naive_forecast(history, horizon=12, season=24)
    assert pred.shape == (12, 2)
    assert np.allclose(pred[0], history[-24])
    truth = history[-12:]
    scores = forecast_metrics(
        truth,
        pred,
        scale=scale,
        quantile_forecasts={0.5: pred},
    )
    assert "mase" in scores and "sql" in scores and scores["mase"] >= 0


def test_fit_normalizer_uses_observed_only():
    values = np.arange(24, dtype=np.float64).reshape(1, 8, 3)
    observed = np.zeros_like(values, dtype=bool)
    observed[:, ::2] = True
    normalizer = fit_normalizer(values, observed=observed)
    transformed = normalizer.transform(values)
    known = transformed[:, ::2]
    assert np.allclose(known.mean(axis=(0, 1)), 0.0, atol=1e-7)
    restored = normalizer.inverse(transformed)
    assert np.allclose(restored, values)


def test_linear_fill_recovers_midpoints():
    values = np.linspace(0, 1, 5)[None, :, None]
    hidden = np.array([False, True, False, True, False])
    mask = expand_mask(hidden, batch=1, channels=1)
    filled = linear_fill(np.where(mask, 0.0, values), mask)
    assert np.allclose(filled, values)


def test_point_and_quantile_metrics():
    truth = np.ones((4, 2))
    pred = np.full((4, 2), 1.5)
    scores = point_metrics(truth, pred)
    assert scores["mae"] == pytest.approx(0.5)
    assert scores["rmse"] == pytest.approx(0.5)
    assert quantile_loss(truth, pred, 0.5) == pytest.approx(0.25)
    wql = weighted_quantile_loss(truth, {0.1: pred - 0.1, 0.5: pred, 0.9: pred + 0.1})
    assert wql > 0


def test_load_multivariate_dataset_roundtrip(tmp_path: Path):
    path = tmp_path / "elec.npz"
    names = [f"client_{i:03d}" for i in range(4)]
    values = np.random.default_rng(0).normal(size=(1, 20, 4))
    np.savez_compressed(
        path,
        values=values,
        times=np.arange(20, dtype=np.float64),
        channels=np.asarray(names),
        config=json.dumps(
            {"dt": 1.0, "dataset": "toy", "freq": "h", "start": "2012-01-01T00"}
        ),
    )
    loaded, times, meta = load_multivariate_dataset(path)
    assert loaded.shape == values.shape
    assert times.shape == (20,)
    assert meta["channels"] == names
    assert meta["freq"] == "h"


def test_legacy_currencies_key_still_loads(tmp_path: Path):
    path = tmp_path / "fx.npz"
    values = np.random.default_rng(0).normal(size=(1, 20, len(FX_CURRENCIES)))
    np.savez_compressed(
        path,
        values=values,
        times=np.arange(20, dtype=np.float64),
        currencies=np.asarray(FX_CURRENCIES),
        config=json.dumps({"dt": 1.0, "dataset": "toy", "freq": "D"}),
    )
    _, _, meta = load_multivariate_dataset(path)
    assert meta["channels"] == list(FX_CURRENCIES)


def _load_csdi_chronos2_runner():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_csdi_chronos2.py"
    spec = importlib.util.spec_from_file_location("run_csdi_chronos2_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_impute_series_skips_fully_missing_windows(monkeypatch):
    mod = _load_csdi_chronos2_runner()
    length, channels, window = 20, 2, 5
    series = np.linspace(0, 1, length * channels).reshape(1, length, channels)
    hidden = np.zeros((1, length, channels), dtype=bool)
    # Contiguous all-channel gap that fully covers two windows.
    hidden[:, 5:15, :] = True
    calls = []

    def fake_impute(values, sampler, **kwargs):
        mask = np.asarray(kwargs["mask"], dtype=bool)
        assert not mask.all(), "fully-missing windows must be skipped"
        n_samples = int(kwargs["n_samples"])
        calls.append(int(mask.sum()))
        # pipeline.impute returns (batch, n_samples, time, channels).
        filled = np.where(mask, 0.5, values)
        return np.repeat(filled[:, None], n_samples, axis=1)

    monkeypatch.setattr(mod, "impute", fake_impute)
    draws, stats = mod.impute_series(
        series,
        sampler=object(),
        hidden_time=hidden,
        window=window,
        stride=window,
        n_samples=1,
        seed=0,
    )
    assert draws.shape == (1, length, channels)
    assert stats["n_windows_skipped_fully_missing"] >= 1
    assert stats["n_hidden_cells_linear_fallback"] > 0
    assert np.isfinite(draws).all()
    # Observed cells unchanged.
    np.testing.assert_allclose(draws[0, ~hidden[0]], series[0, ~hidden[0]])
    summary = mod.imputation_skip_summary(stats)
    assert summary["policy"] == "skip_fully_missing_windows_linear_fallback"
    assert (
        summary["n_windows_skipped_fully_missing"]
        == stats["n_windows_skipped_fully_missing"]
    )
    assert calls, "at least one partial window should still run CSDI"


def _window_id_impute(values, sampler, **kwargs):
    """Fake pipeline.impute: fill every hidden cell with the window's seed."""
    mask = np.asarray(kwargs["mask"], dtype=bool)
    filled = np.where(mask, float(kwargs["seed"]), values)
    return np.repeat(filled[:, None], int(kwargs["n_samples"]), axis=1)


def test_impute_series_takes_each_hidden_cell_from_its_most_central_window(
    monkeypatch,
):
    mod = _load_csdi_chronos2_runner()
    monkeypatch.setattr(mod, "impute", _window_id_impute)
    length, window, stride = 12, 8, 4
    series = np.ones((1, length, 1))
    hidden = np.zeros((1, length, 1), dtype=bool)
    hidden[0, [1, 5, 6, 9], 0] = True
    draws, _ = mod.impute_series(
        series,
        sampler=object(),
        hidden_time=hidden,
        window=window,
        stride=stride,
        n_samples=2,
        seed=0,
    )
    # Windows start at 0 and 4 (seeds 0 and 1), centres 4 and 8: hours 1 and 5
    # come from window 0, hours 6 and 9 from window 1; never an average (0.5).
    np.testing.assert_array_equal(draws[:, [1, 5, 6, 9], 0], [[0, 0, 1, 1]] * 2)


def test_impute_series_average_combine_keeps_the_old_behaviour(monkeypatch):
    mod = _load_csdi_chronos2_runner()
    monkeypatch.setattr(mod, "impute", _window_id_impute)
    series = np.ones((1, 12, 1))
    hidden = np.zeros((1, 12, 1), dtype=bool)
    hidden[0, [1, 5, 6, 9], 0] = True
    draws, _ = mod.impute_series(
        series,
        sampler=object(),
        hidden_time=hidden,
        window=8,
        stride=4,
        n_samples=1,
        seed=0,
        combine="average",
    )
    np.testing.assert_array_equal(draws[0, [1, 5, 6, 9], 0], [0, 0.5, 0.5, 1])
