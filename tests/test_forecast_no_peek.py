"""The Chronos forecast test fills each context from the past alone (no peek)."""

import importlib.util
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from densiffusion.fx import fit_normalizer  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
_spec = importlib.util.spec_from_file_location(
    "selfsup_no_peek", SCRIPTS / "run_csdi_chronos2_selfsup.py"
)
selfsup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(selfsup)


class PositionSampler:
    """Fills hidden cells with their position in the window (a fake CSDI)."""

    def sample(self, conditioning, *, factor, n_samples, dt, rng, mask):
        batch, length, channels = conditioning.shape
        position = np.arange(length, dtype=float)[None, None, :, None]
        filled = np.broadcast_to(position, (batch, n_samples, length, channels))
        return np.where(mask[:, None], filled, conditioning[:, None]).copy()


def _series(length=60, channels=2, seed=0):
    rng = np.random.default_rng(seed)
    values = 10.0 + rng.standard_normal((1, length, channels))
    observed = rng.random((1, length, channels)) < 0.6
    return values, observed


def test_week_only_contexts_ignore_everything_from_the_origin_on():
    values, observed = _series()
    full_n = np.where(observed, values, 0.0)
    kwargs = dict(context=12, history=16, window=8, n_samples=3, seed=5)
    first = selfsup.week_only_contexts(
        PositionSampler(), full_n, observed, 40, **kwargs
    )
    later_observed = observed.copy()
    later_observed[:, 40:] = ~later_observed[:, 40:]
    later_values = values.copy()
    later_values[:, 40:] += 100.0
    second = selfsup.week_only_contexts(
        PositionSampler(),
        np.where(later_observed, later_values, 0.0),
        later_observed,
        40,
        **kwargs,
    )
    assert first["csdi"].shape == first["linear"].shape == (12, 2)
    assert first["history"].shape == (16, 2)
    for key in ("csdi", "linear", "history"):
        np.testing.assert_array_equal(first[key], second[key])
    recorded = observed[0, 28:40]
    np.testing.assert_array_equal(first["csdi"][recorded], values[0, 28:40][recorded])


def _forecast_args(**overrides):
    args = dict(
        n_samples=3,
        window_length=8,
        stride=4,
        impute_stride=4,
        seed=0,
        aggregate="median",
        context=8,
        horizon=4,
        season=4,
        forecast_stride=4,
        max_origins=None,
        chronos_model="fake",
        device="cpu",
        skip_finetune=True,
        window_combine="central",
        ssl_mask_rate=0.25,
    )
    args.update(overrides)
    return Namespace(**args)


def _run_forecast(tmp_path, monkeypatch, values, observed):
    seen = []

    def fake_forecast(pipeline, context_vals, *, prediction_length, **_):
        seen.append(np.array(context_vals, dtype=float))
        last = np.nan_to_num(np.asarray(context_vals, dtype=float)[0, -1])
        point = np.broadcast_to(last, (prediction_length, last.shape[0])).copy()
        return {0.1: point - 1.0, 0.5: point, 0.9: point + 1.0}

    monkeypatch.setattr(selfsup, "load_chronos", lambda name, device: "pipeline")
    monkeypatch.setattr(selfsup, "chronos_forecast", fake_forecast)
    n_train, n_val = 30, 10
    normalizer = fit_normalizer(values[:, :n_train], observed=observed[:, :n_train])
    full_n = np.where(observed, normalizer.transform(values), 0.0)
    results = selfsup.run_imputation_and_forecast(
        args=_forecast_args(),
        output=tmp_path,
        values=values,
        full_n=full_n,
        train_v=values[:, :n_train],
        n_train=n_train,
        n_val=n_val,
        hidden_time=~observed,
        observed=observed,
        normalizer=normalizer,
        channels=["a", "b"],
        series_start=np.datetime64("2020-01-01T00:00"),
        series_freq="h",
        item_id="series",
        meta={},
        usable=values.shape[1],
        sampler=PositionSampler(),
        protocol="selfsup",
    )
    return results, seen, normalizer, full_n


def test_forecast_test_reports_week_only_fills_and_the_old_peeking_ones(
    tmp_path, monkeypatch
):
    values, observed = _series()
    results, seen, normalizer, full_n = _run_forecast(
        tmp_path, monkeypatch, values, observed
    )
    for name in (
        "zeroshot_sparse",
        "zeroshot_csdi",
        "zeroshot_linear",
        "zeroshot_csdi_peek",
        "zeroshot_linear_peek",
        "dense_oracle",
        "seasonal_naive",
        "last_value",
        "oracle_seasonal_naive",
        "oracle_last_value",
    ):
        assert name in results["forecast"], name
    assert results["forecast_protocol"]["fill"] == "week_only"
    assert results["forecast_protocol"]["window_grid"] == 4
    origins = [row["origin"] for row in results["forecast_per_origin"]]
    assert origins == [48, 52, 56]
    # The CSDI context Chronos saw at each origin is exactly the week-only fill.
    for origin in origins:
        week = selfsup.week_only_contexts(
            PositionSampler(),
            full_n,
            observed,
            origin,
            context=8,
            history=8,
            window=8,
            n_samples=3,
            seed=0,
            grid=4,
        )
        expected = normalizer.inverse(week["csdi"][None])
        assert any(np.allclose(context, expected) for context in seen), origin


def test_per_origin_rows_record_how_recorded_the_recent_past_was(tmp_path, monkeypatch):
    values, observed = _series()
    observed[:, 44:48, :] = False  # the last season before origin 48 is a gap
    results, _, _, _ = _run_forecast(tmp_path, monkeypatch, values, observed)
    first = results["forecast_per_origin"][0]
    assert first["origin"] == 48
    assert first["last_season_observed_share"] == 0.0
    assert first["context_observed_share"] == pytest.approx(observed[0, 40:48].mean())
    assert set(first["mae"]) >= {"zeroshot_csdi", "zeroshot_sparse", "last_value"}


def test_simple_baselines_use_the_gappy_past_and_oracle_ones_the_complete_past(
    tmp_path, monkeypatch
):
    values, observed = _series()
    observed[:, 47, :] = False  # last hour before origin 48 unrecorded
    results, _, _, _ = _run_forecast(tmp_path, monkeypatch, values, observed)
    row = results["forecast_per_origin"][0]
    truth = values[0, 48:52]
    held = []
    for channel in range(values.shape[2]):
        recorded = np.flatnonzero(observed[0, 40:48, channel])
        assert recorded.size, "test series needs a recording in the week"
        held.append(values[0, 40 + recorded[-1], channel])
    # Gappy-past last value: the last *recorded* value, held flat.
    assert row["mae"]["last_value"] == pytest.approx(np.abs(truth - held).mean())
    # Oracle last value: the true value at hour 47, which the gappy past lacks.
    assert row["mae"]["oracle_last_value"] == pytest.approx(
        np.abs(truth - values[0, 47]).mean()
    )
