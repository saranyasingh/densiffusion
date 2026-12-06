"""Job matrix, result loading and paired statistics for the forecast suite."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


suite = _load("forecast_suite")
pytest.importorskip("matplotlib")
analysis = _load("analyze_forecast_suite")


def fake_results(arm: str, seed: int, *, crps: float, mae: float, history=True) -> dict:
    args = {"seed": seed, "preset": suite.PRESET}
    args.update(dict(suite.ARMS[arm].expect))
    rows = []
    if arm == suite.TREATMENT and history:
        families = ["bernoulli", "uniform", "gap", "historical", "mix"]
        rows = [
            {
                "step": 200 * (i + 1),
                "family": families[i % 5],
                "forecast_loss": 1.0 - i / 100,
            }
            for i in range(20)
        ]
    return {
        "args": args,
        "observed_fraction": 0.43,
        "n_origins": 158,
        "imputation": {
            # csdi_crps is the legacy zero-truth value; it must be ignored.
            "csdi_crps": 99.0,
            "base_all_csdi_crps": crps,
            "base_test_csdi_crps": crps * 1.1,
            "base_all_linear_crps": 1.03,
            "ssl_crps": 0.15,
        },
        "forecast": {
            "zeroshot_csdi": {"mae": mae, "mase": 2.0},
            "zeroshot_sparse": {"mae": 7000.0},
            "zeroshot_linear": {"mae": 6700.0},
            "dense_oracle": {"mae": 1500.0},
            "seasonal_naive": {"mae": 1900.0},
        },
        "ssl_masks": {"history": rows},
    }


def write_suite(root: Path, values: dict[tuple[str, int], tuple[float, float]], **kw):
    for (arm, seed), (crps, mae) in values.items():
        run_dir = root / f"{arm}_seed{seed}"
        run_dir.mkdir(parents=True)
        run_dir.joinpath("results.json").write_text(
            json.dumps(fake_results(arm, seed, crps=crps, mae=mae, **kw))
        )


# ------------------------------------------------------------------ job matrix
def test_default_suite_is_eighteen_unique_jobs_six_seeds_per_arm():
    jobs = suite.build_jobs()
    assert set(suite.ARMS) == {suite.TREATMENT, suite.CONTROL, suite.REFERENCE}
    assert len(jobs) == 18
    assert len({j.run_id for j in jobs}) == 18
    for arm in suite.ARMS:
        assert sorted(j.seed for j in jobs if j.arm == arm) == [0, 1, 2, 3, 4, 5]


def test_arms_use_the_requested_masking_and_reward():
    bandit = suite.Job(suite.TREATMENT, 3).argv("out")
    even = suite.Job(suite.CONTROL, 3).argv("out")

    def flag(argv, name):
        return argv[argv.index(name) + 1]

    assert flag(bandit, "--mask-strategy") == "bandit"
    assert flag(bandit, "--reward-mode") == "forecast_loss"
    assert flag(bandit, "--prior-mode") == "flat"
    assert flag(bandit, "--reward-transform") == "delta"
    assert "--auto-noise" in bandit
    assert flag(even, "--mask-strategy") == "even_mix"
    assert "--reward-mode" not in even
    uniform = suite.Job(suite.REFERENCE, 3).argv("out")
    assert flag(uniform, "--mask-strategy") == "uniform"
    for argv in (bandit, even):
        assert flag(argv, "--seed") == "3"
        assert flag(argv, "--preset") == "electricity_mixed"
        assert "--impute-only" not in argv  # forecasting is part of the suite


def test_job_argv_roundtrips_through_the_real_runner_parser():
    pytest.importorskip("torch")
    runner = _load("run_csdi_chronos2_bandit")
    for arm in suite.ARMS:
        args = runner.parse_args(suite.Job(arm, 2).argv("out", device="cpu"))
        assert args.seed == 2
        assert args.preset == "electricity_mixed"
        assert args.impute_only is False
        for key, want in suite.ARMS[arm].expect:
            assert getattr(args, key) == want


def test_quick_flag_and_seed_parsing():
    assert "--quick" in suite.Job(suite.CONTROL, 0).argv("o", quick=True)
    assert "--quick" not in suite.Job(suite.CONTROL, 0).argv("o")
    assert suite.parse_seeds("0-2,5") == [0, 1, 2, 5]
    assert suite.parse_seeds("4") == [4]
    with pytest.raises(ValueError):
        suite.parse_seeds(" , ")
    with pytest.raises(ValueError):
        suite.build_jobs([1, 1])
    with pytest.raises(ValueError):
        suite.build_jobs(arms=["nope"])


# ------------------------------------------------------------ result loading
def test_extract_metrics_pulls_headline_and_references():
    metrics = suite.extract_metrics(
        fake_results(suite.TREATMENT, 0, crps=0.5, mae=6000.0)
    )
    assert metrics["base_crps"] == 0.5  # not the legacy csdi_crps=99
    assert metrics["base_crps_test"] == pytest.approx(0.55)
    assert metrics["linear_crps"] == 1.03
    assert metrics["forecast_mae"] == 6000.0
    assert metrics["sparse_mae"] == 7000.0
    assert metrics["oracle_mae"] == 1500.0


def test_extract_metrics_rejects_impute_only_results():
    with pytest.raises(KeyError, match="impute-only"):
        suite.extract_metrics({"imputation": {"base_all_csdi_crps": 0.5}})
    # Old full-pipeline results only carry the zero-truth csdi_crps: refuse them.
    old = fake_results(suite.CONTROL, 0, crps=0.5, mae=6000.0)
    del old["imputation"]["base_all_csdi_crps"]
    with pytest.raises(KeyError, match="base_all_csdi_crps"):
        suite.extract_metrics(old)


def test_add_base_crps_scores_hidden_cells_against_dense_truth(tmp_path):
    pytest.importorskip("torch")
    runner = _load("run_csdi_chronos2_bandit")
    rng = np.random.default_rng(0)
    truth = rng.standard_normal((1, 40, 3))
    observed = rng.random(truth.shape) < 0.5
    # Perfect draws on hidden cells -> CRPS 0 vs dense truth. Scoring against a
    # zero-filled series (the legacy path) could not reach 0 here.
    draws = np.repeat(truth, 4, axis=0)  # (n_samples, T, C) like impute_series
    linear = np.zeros_like(truth)
    path = tmp_path / "imputed.npz"
    np.savez(path, draws_norm=draws, linear_norm=linear)

    results = {"imputation": {}}
    added = runner.add_base_crps(
        results, path, dense_n=truth, observed=observed, test_start=30
    )
    assert added["base_all_csdi_crps"] == pytest.approx(0.0, abs=1e-9)
    assert added["base_all_linear_crps"] > 0.1  # all-zero fill is wrong
    assert added["base_all_n_cells"] == int((~observed).sum())
    assert added["base_test_n_cells"] == int((~observed[:, 30:]).sum())
    assert results["imputation"] == added


def test_load_runs_sorts_and_validates_arm_config(tmp_path):
    write_suite(
        tmp_path,
        {
            (suite.CONTROL, 1): (0.6, 7000.0),
            (suite.TREATMENT, 1): (0.5, 6500.0),
            (suite.TREATMENT, 0): (0.55, 6600.0),
        },
    )
    (tmp_path / "unrelated_dir").mkdir()
    runs = suite.load_runs(tmp_path)
    assert [r.run_id for r in runs] == [
        "bandit_forecast_seed0",
        "bandit_forecast_seed1",
        "csdi_even_mix_seed1",
    ]

    # A bandit run that was actually launched with the wrong reward is rejected.
    bad = json.loads((tmp_path / "bandit_forecast_seed0/results.json").read_text())
    bad["args"]["reward_mode"] = "probe_loss"
    (tmp_path / "bandit_forecast_seed0/results.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="reward_mode"):
        suite.load_runs(tmp_path)
    assert len(suite.load_runs(tmp_path, validate=False)) == 3


# ----------------------------------------------------------------- statistics
def test_paired_stats_all_seeds_better_gives_smallest_exact_p():
    control = np.array([1.0, 1.1, 0.9, 1.2, 1.0, 1.05])
    treatment = control - 0.1
    s = analysis.paired_stats(treatment, control)
    assert s["n"] == 6 and s["wins"] == 6
    assert s["mean_diff"] == pytest.approx(-0.1)
    assert s["p_signflip"] == pytest.approx(2 / 2**6)
    assert s["t_ci_high"] < 0 and s["boot_ci_high"] < 0


def test_paired_stats_symmetric_differences_are_not_significant():
    control = np.full(6, 10.0)
    treatment = control + np.array([1.0, -1.0, 2.0, -2.0, 3.0, -3.0])
    s = analysis.paired_stats(treatment, control)
    assert s["mean_diff"] == pytest.approx(0.0)
    assert s["p_signflip"] == pytest.approx(1.0)
    assert s["wins"] == 3


def test_paired_stats_single_pair_is_defined_but_uninformative():
    s = analysis.paired_stats([0.5], [1.0])
    assert s["n"] == 1 and s["mean_diff"] == -0.5
    assert np.isnan(s["t_ci_low"]) and np.isnan(s["effect_size_dz"])


def test_paired_stats_validates_shapes():
    with pytest.raises(ValueError):
        analysis.paired_stats([1, 2], [1])


def test_unpaired_seeds_are_excluded_from_paired_arrays(tmp_path):
    write_suite(
        tmp_path,
        {
            (suite.CONTROL, 0): (0.6, 7000.0),
            (suite.TREATMENT, 0): (0.5, 6500.0),
            (suite.TREATMENT, 1): (0.5, 6400.0),  # no control for seed 1
        },
    )
    seeds, treat, control = analysis.paired_arrays(
        suite.load_runs(tmp_path), "base_crps"
    )
    assert seeds == [0]
    assert treat.tolist() == [0.5] and control.tolist() == [0.6]


# ---------------------------------------------------------------- end to end
def test_analyze_writes_report_tables_and_figures(tmp_path):
    rng = np.random.default_rng(0)
    values = {}
    for seed in suite.SEEDS:
        base = 0.6 + 0.02 * rng.standard_normal()
        mae = 6800 + 200 * rng.standard_normal()
        values[(suite.CONTROL, seed)] = (base, mae)
        values[(suite.TREATMENT, seed)] = (base * 0.97, mae - 150)
    write_suite(tmp_path, values)

    stats = analysis.analyze(tmp_path)
    out = tmp_path / "analysis"
    for name in (
        "report.md",
        "per_run.csv",
        "paired_stats.json",
        "fig_paired.png",
        "fig_delta.png",
        "fig_context.png",
        "fig_tradeoff.png",
        "fig_bandit.png",
    ):
        assert (out / name).stat().st_size > 0, name
    assert stats["metrics"]["forecast_mae"]["wins"] == 6
    assert stats["data_check"]["sparse_mae_max_abs_gap"] == 0.0
    report = (out / "report.md").read_text()
    assert "Base CRPS" in report and "Forecast MAE" in report
    assert len((out / "per_run.csv").read_text().splitlines()) == 13


def test_analyze_handles_partial_results_without_bandit_history(tmp_path):
    write_suite(
        tmp_path,
        {(suite.TREATMENT, 0): (0.5, 6500.0), (suite.CONTROL, 0): (0.6, 7000.0)},
        history=False,
    )
    analysis.analyze(tmp_path)
    assert (tmp_path / "analysis/report.md").is_file()
    assert not (tmp_path / "analysis/fig_bandit.png").exists()


def test_reference_arm_gets_its_own_paired_comparison(tmp_path):
    values = {}
    for seed in range(3):
        values[(suite.REFERENCE, seed)] = (0.7, 7200.0)
        values[(suite.CONTROL, seed)] = (0.6, 7000.0)
        values[(suite.TREATMENT, seed)] = (0.5, 6500.0)
    write_suite(tmp_path, values)
    stats = analysis.compute_stats(suite.load_runs(tmp_path))
    vs_ref = stats["vs_reference"][suite.TREATMENT]["base_crps"]
    assert vs_ref["n"] == 3
    assert vs_ref["mean_diff"] == pytest.approx(-0.2)
    assert stats["metrics"]["base_crps"]["mean_diff"] == pytest.approx(-0.1)
    assert "forecast_mase" in stats["metrics"]
    report = analysis.build_report(suite.load_runs(tmp_path), stats)
    assert "Against standard CSDI" in report
