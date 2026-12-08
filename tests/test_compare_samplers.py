import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load():
    spec = importlib.util.spec_from_file_location(
        "compare_samplers", SCRIPTS / "compare_samplers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(seed, spread, steps=1440, channels=3, draws=4):
    """A saved run whose draws miss the truth by ``spread``."""
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(1, steps, channels))
    observed = np.ones((1, steps, channels), dtype=bool)
    observed[:, (np.arange(steps) % 25) >= 12] = False
    targets = observed & (rng.random(observed.shape) < 0.25)
    noise = np.random.default_rng(seed).normal(size=(2, draws, steps, channels))
    return {
        "draws_norm": truth[0] + spread * noise[0],
        "ssl_draws_norm": truth[0] + spread * noise[1],
        "target_norm": truth,
        "observed": observed,
        "ssl_targets": targets,
    }


def test_compare_finds_the_better_sampler_from_observed_cells_only(tmp_path):
    module = _load()
    first, second = _run(1, 1.0), _run(2, 0.8)
    held = module.compare(first, second, block=72)
    assert held["n_cells"] == int(first["ssl_targets"].sum())
    assert held["n_windows"] == 20
    assert held["change"] == pytest.approx(-0.2, abs=0.03)
    assert held["z"] < -2
    assert held["second"] / held["first"] - 1 == pytest.approx(held["change"])

    # No value outside the hidden observed cells is read.
    elsewhere = ~first["ssl_targets"]
    for run in (first, second):
        run["target_norm"] = np.where(elsewhere, 1e6, run["target_norm"])
    assert module.compare(first, second, block=72) == held

    # The saved files give the same answer as the arrays.
    for name, run in (("a", first), ("b", second)):
        (tmp_path / name).mkdir()
        np.savez_compressed(tmp_path / name / "imputed.npz", **run)
    loaded = module.compare(
        module.load(tmp_path / "a"), module.load(tmp_path / "b" / "imputed.npz")
    )
    assert loaded == held
    assert "better by more than two standard errors" in module.describe("x", held)


def test_compare_with_the_dense_series_scores_the_missing_cells():
    module = _load()
    first, second = _run(1, 1.0), _run(2, 1.0)
    dense = module.compare(first, second, block=72, dense=True)
    assert dense["n_cells"] == int((~first["observed"]).sum())
    assert abs(dense["z"]) < 3
    assert "no difference" in module.describe("x", {**dense, "z": 0.5})


def test_compare_rejects_runs_that_hide_different_cells():
    module = _load()
    first, second = _run(1, 1.0), _run(2, 1.0)
    second["ssl_targets"] = np.roll(second["ssl_targets"], 1, axis=1)
    with pytest.raises(ValueError, match="differ in ssl_targets"):
        module.compare(first, second)
