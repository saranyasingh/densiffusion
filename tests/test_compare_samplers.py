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


def test_paper_scores_of_two_runs_on_the_missing_cells():
    module = _load()
    first, second = _run(1, 1.0, draws=16), _run(2, 0.8, draws=16)
    plain = module.compare_paper(first, second, block=72)
    cells = int((~first["observed"]).sum())
    assert plain["first"]["n_cells"] == plain["second"]["n_cells"] == cells
    assert plain["first"]["n_windows"] == 20
    changes = plain["changes"]
    # Every error of the second run is 0.8 times that of the first.
    for name in ("crps", "crps_sum", "abs_error", "rmse", "energy"):
        assert changes[name]["change"] == pytest.approx(-0.2, abs=0.03), name
    assert changes["squared_error"]["change"] == pytest.approx(-0.36, abs=0.05)
    assert "variogram_cross" not in changes
    assert not [key for key in plain["first"] if key.endswith(("_cross", "_within"))]
    # The errors of two cells are unrelated, in the draws and for the truth.
    for run in ("first", "second"):
        assert plain[run]["same_side_predicted_same_time"] == pytest.approx(
            0.5, abs=0.02
        )
        assert plain[run]["same_side_realised_same_time"] == pytest.approx(
            0.5, abs=0.02
        )

    # With the scale of the data the errors are in its units.
    for run in (first, second):
        run["mean"], run["std"] = np.zeros(3), np.full(3, 2.0)
    scaled = module.compare_paper(first, second, block=72)
    assert scaled["first"]["mae"] == pytest.approx(2 * plain["first"]["mae"])
    assert scaled["first"]["mse"] == pytest.approx(4 * plain["first"]["mse"])
    assert scaled["first"]["crps"] == pytest.approx(plain["first"]["crps"])
    assert scaled["first"]["energy"] == pytest.approx(plain["first"]["energy"])
    assert scaled["changes"]["crps"] == pytest.approx(changes["crps"])

    # No value at an observed cell is read.
    for run in (first, second):
        run["target_norm"] = np.where(run["observed"], 1e6, run["target_norm"])
        run["draws_norm"] = np.where(run["observed"][0], -1e6, run["draws_norm"])
    assert module.compare_paper(first, second, block=72) == scaled
    text = module.describe_paper(scaled)
    assert "CRPS-sum (Eq. 19)" in text and "16 draws" in text


def test_paper_scores_see_draws_that_do_not_move_together():
    module = _load()
    rng = np.random.default_rng(3)
    steps, channels, draws = 1440, 8, 16
    observed = np.ones((1, steps, channels), dtype=bool)
    observed[:, (np.arange(steps) % 25) >= 12] = False
    # The channels rise and fall together. The first run draws them together,
    # the second gives every cell a value of its own from the same distribution.
    truth = np.repeat(rng.normal(size=(1, steps, 1)), channels, axis=2)
    together = np.repeat(rng.normal(size=(draws, steps, 1)), channels, axis=2)
    apart = rng.normal(size=(draws, steps, channels))
    base = {
        "target_norm": truth,
        "observed": observed,
        "ssl_targets": np.zeros_like(observed),
        "ssl_draws_norm": np.zeros((draws, steps, channels)),
    }
    result = module.compare_paper(
        {**base, "draws_norm": together}, {**base, "draws_norm": apart}, block=72
    )
    changes = result["changes"]
    assert abs(changes["crps"]["change"]) < 0.05  # cell by cell they are alike
    # For the sum of 8 channels the exact ratio of the two scores is
    # (12 - sqrt(8)) / 8 = 1.146: both runs know nothing about the truth, so
    # most of the error is not about how the cells move together.
    assert changes["crps_sum"]["change"] == pytest.approx(0.146, abs=0.06)
    assert changes["crps_sum"]["change"] > 3 * changes["crps_sum"]["standard_error"]
    # The energy score of a long vector hardly sees it (Pinson and Tastu 2013).
    assert abs(changes["energy"]["change"]) < 0.02
    assert changes["variogram_all"]["change"] > 0
    assert result["first"]["same_side_predicted_same_time"] == pytest.approx(1.0)
    assert result["second"]["same_side_predicted_same_time"] == pytest.approx(
        0.5, abs=0.02
    )
    assert result["first"]["same_side_realised_same_time"] == pytest.approx(1.0)
    # The second run says one half where the truth is on one side far more
    # often (not always: every cell has a median draw of its own).
    assert result["second"]["same_side_realised_same_time"] > 0.8


def test_paper_scores_reject_runs_on_different_series():
    module = _load()
    first, second = _run(1, 1.0), _run(2, 1.0)
    second["observed"] = np.roll(second["observed"], 1, axis=1)
    with pytest.raises(ValueError, match="differ in observed"):
        module.compare_paper(first, second)
