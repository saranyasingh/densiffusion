"""The fixed suite: rank re-pairing, the tests on real gaps, and its settings."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from densiffusion.joint_scores import paper_scores, rank_repair

torch = pytest.importorskip("torch")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lab = load("run_mask_design_lab")
suite = load("run_grouped_suite")


def test_rank_repair_keeps_values_and_takes_the_order():
    rng = np.random.default_rng(0)
    grouped = rng.normal(size=(3, 6, 5, 4))
    one_shot = rng.normal(size=(3, 6, 5, 4))
    repaired = rank_repair(grouped, one_shot)
    # Every cell keeps its set of values.
    assert np.array_equal(np.sort(repaired, axis=1), np.sort(grouped, axis=1))
    # The ranks over the draws are those of the one-shot draws.
    ranks = lambda x: np.argsort(np.argsort(x, axis=1), axis=1)  # noqa: E731
    assert np.array_equal(ranks(repaired), ranks(one_shot))
    # The snippet the method was specified with, on one window.
    a, b = one_shot[0].reshape(6, -1), grouped[0].reshape(6, -1)
    order = np.argsort(a, axis=0, kind="stable")
    expected = np.take_along_axis(np.sort(b, axis=0), np.argsort(order, axis=0), 0)
    assert np.array_equal(repaired[0].reshape(6, -1), expected)


def test_rank_repair_leaves_cell_scores_and_restores_the_link():
    rng = np.random.default_rng(1)
    shared = rng.normal(size=(40, 8, 1, 1))
    # One-shot: two channels that move together. Grouped: independent.
    one_shot = np.broadcast_to(shared, (40, 8, 1, 2)) + 0.01 * rng.normal(
        size=(40, 8, 1, 2)
    )
    grouped = rng.normal(size=(40, 8, 1, 2))
    truth = rng.normal(size=(40, 1, 2))
    cells = np.ones(truth.shape, dtype=bool)
    repaired = rank_repair(grouped, one_shot)
    before, after = (paper_scores(d, truth, cells) for d in (grouped, repaired))
    assert after["crps"] == pytest.approx(before["crps"], rel=1e-12)
    assert after["mae"] == pytest.approx(before["mae"], rel=1e-12)

    def together(draws):
        side = np.sign(draws - np.median(draws, axis=1, keepdims=True))
        return float((side[..., 0] == side[..., 1]).mean())

    assert together(grouped) < 0.6
    assert together(repaired) > 0.95


def test_rank_repair_rejects_other_shapes():
    with pytest.raises(ValueError):
        rank_repair(np.zeros((2, 3, 4, 5)), np.zeros((2, 3, 4, 6)))


def test_month_windows_do_not_score_a_cell_twice():
    test_steps = np.zeros(200, dtype=bool)
    test_steps[50:95] = True  # 45 steps: two windows of 20 and five steps left
    test_steps[150:190] = True  # exactly two windows
    starts, scored = lab.month_windows(test_steps, 20, 1, 10)
    assert starts["test"].tolist() == [50, 70, 75, 150, 170]
    count = np.zeros(200, dtype=int)
    for start, mask in zip(starts["test"], scored["test"], strict=True):
        count[start : start + 20] += mask
    assert np.array_equal(count, test_steps.astype(int))
    # Training windows never touch a test step.
    for start in starts["train"]:
        assert not test_steps[start : start + 20].any()
    assert len(starts["val"]) < len(starts["train"])


def arguments(*extra):
    """The lab's own defaults with ``extra`` on top."""
    caught = {}

    class Stop(Exception):
        pass

    def fake(args):
        caught["args"] = args
        raise Stop

    real, argv = lab.Lab, sys.argv
    lab.Lab, sys.argv = fake, ["lab", *extra]
    try:
        lab.main()
    except Stop:
        pass
    finally:
        lab.Lab, sys.argv = real, argv
    return caught["args"]


def gappy_file(path, *, steps=24 * 80, channels=4, start="2014-05-01T01"):
    rng = np.random.default_rng(3)
    values = rng.normal(size=(1, steps, channels)).cumsum(axis=1)
    recorded = rng.random((1, steps, channels)) > 0.2
    held = recorded & (rng.random((1, steps, channels)) < 0.15)
    np.savez(
        path,
        values=np.where(recorded, values, 0.0).astype(np.float64),
        observed=recorded & ~held,
        eval_mask=held,
        times=np.arange(steps, dtype=np.float64),
        channels=np.asarray([f"c{i}" for i in range(channels)]),
        config=json.dumps({"start": start, "freq": "h"}),
    )
    return recorded[0], held[0], values[0]


def test_file_test_cells_by_month(tmp_path):
    path = tmp_path / "gappy.npz"
    recorded, held, values = gappy_file(path)
    made = lab.Lab(
        arguments(
            "--data",
            str(path),
            "--n-channels",
            "4",
            "--file-test-cells",
            "--train-on-recorded",
            "--test-months",
            "6",
            "--window",
            "36",
            "--period",
            "36",
            "--stride",
            "1",
            "--eval-stride",
            "36",
        )  # fmt: skip
    )
    month = (np.datetime64("2014-05-01T01", "h") + np.arange(len(recorded))).astype(
        "datetime64[M]"
    ).astype(int) % 12 + 1
    june = month == 6
    # Training months keep every reading; the test month hides the file's cells.
    assert np.array_equal(made.observed[~june], recorded[~june])
    assert np.array_equal(made.observed[june], (recorded & ~held)[june])
    # The scored cells are exactly the file's test cells of the test month.
    scored = np.zeros(recorded.shape, dtype=bool)
    for start, cells in zip(made.starts["test"], made.cells("test"), strict=True):
        assert not (scored[start : start + 36] & cells).any()
        scored[start : start + 36] |= cells
    assert np.array_equal(scored, held & june[:, None])
    # The truth at the scored cells is the file's value, back in its units.
    for start, cells, truth in zip(
        made.starts["test"], made.cells("test"), made.z["test"], strict=True
    ):
        there = values[start : start + 36]
        assert np.allclose(
            (truth * made.scale + made.shift)[cells], there[cells], atol=1e-4
        )
    for start in made.starts["train"]:
        assert not june[start : start + 36].any()


def test_random_test_cells_of_recorded_readings(tmp_path):
    path = tmp_path / "gappy.npz"
    recorded, held, _ = gappy_file(path, steps=48 * 100)
    recorded = recorded & ~held  # the file's ``observed``
    made = lab.Lab(
        arguments(
            "--data",
            str(path),
            "--n-channels",
            "4",
            "--missing-rate",
            "0.5",
            "--train-on-recorded",
            "--window",
            "48",
            "--period",
            "48",
            "--stride",
            "48",
            "--eval-stride",
            "48",
        )  # fmt: skip
    )
    stop = int(0.7 * len(recorded))
    assert stop % 48 == 0
    assert np.array_equal(made.observed[:stop], recorded[:stop])
    hidden = recorded[stop:] & ~made.observed[stop:]
    assert 0.45 < hidden.sum() / recorded[stop:].sum() < 0.55
    # Only recorded readings are scored, and a window is one whole series.
    assert (made.starts["test"] % 48 == 0).all()
    cells = made.cells("test")
    for start, window in zip(made.starts["test"], cells, strict=True):
        assert np.array_equal(window, hidden[start - stop : start - stop + 48])


def test_suite_fixes_everything_but_data_set_and_model():
    assert suite.SEEDS == (0, 1, 2)
    parser = argparse.ArgumentParser()
    for name in suite.DATASETS:
        for model in suite.MODELS:
            given = suite.lab_arguments(name, model, Path("data"))

            def value(flag, given=given):
                assert given.count(flag) == 1, flag
                return given[given.index(flag) + 1]

            assert value("--policy") == "even_mix"
            assert value("--fill") == "noise"
            assert value("--n-samples") == "4"
            assert value("--groups") == "3"
            assert value("--group-mode") == "runs"
            assert value("--mask-seed") == "0"
            assert (value("--hidden"), value("--layers")) == ("32", "2")
            assert "--joint" in given and "--seed" not in given
            # No flag is given twice, so no setting silently overrides another.
            flags = [item for item in given if item.startswith("--")]
            assert len(flags) == len(set(flags))
            assert len(suite.settings_id(name, model)) == 12
    del parser


def test_suite_command_line_takes_only_data_set_and_model():
    # The lab accepts every argument the suite passes.
    for name in suite.DATASETS:
        for model in suite.MODELS:
            made = arguments(*suite.lab_arguments(name, model, Path("data")))
            assert made.policy == "even_mix" and made.n_samples == 4
            assert made.arch == model


def test_even_mix_is_over_five_arms(tmp_path):
    path = tmp_path / "gappy.npz"
    gappy_file(path)
    made = lab.Lab(arguments("--data", str(path), "--n-channels", "4"))
    probs, _ = lab.policy_probs(made, "even_mix")
    assert len(made.arm_names()) == 5
    assert np.allclose(probs, 0.2)


def test_respaced_chain_has_the_full_chains_noise_levels():
    config = lab.TrainingConfig(
        diffusion_steps=50, beta_start=1e-4, beta_end=0.5, schedule="quadratic"
    )
    seen = []

    class Recorder(torch.nn.Linear):
        def forward(self, noisy, steps, **_):
            seen.append(steps)
            return noisy

    model = Recorder(1, 1)
    wrapped, short = lab.respace(model, config, 10)
    assert short.diffusion_steps == 10
    assert short.keep[0] == 0 and short.keep[-1] == 49
    full = (1 - config.betas(dtype=torch.float64, device="cpu")).cumprod(0)
    kept = (1 - short.betas(dtype=torch.float64, device="cpu")).cumprod(0)
    assert torch.allclose(kept, full[list(short.keep)])
    # The denoiser is called with the full chain's step index.
    wrapped(torch.zeros(2, 1), torch.tensor([0, 9]))
    assert seen[0].tolist() == [0, 49]
    # All steps kept: the schedule is the original one.
    _, same = lab.respace(model, config, 50)
    assert torch.allclose(
        same.betas(dtype=torch.float64, device="cpu"),
        config.betas(dtype=torch.float64, device="cpu"),
    )
