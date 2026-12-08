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


def fake_per_origin(mae: float) -> list[dict]:
    """Four origins: two with a gappy last day (big errors), two well recorded."""
    rows = []
    for i, share in enumerate((0.0, 0.1, 0.9, 1.0)):
        scale = 4.0 if share < 0.5 else 1.0
        rows.append(
            {
                "origin": 100 + 24 * i,
                "context_observed_share": 0.4 + 0.1 * i,
                "last_season_observed_share": share,
                "mae": {
                    "zeroshot_csdi": mae * scale / 2.5,
                    "zeroshot_sparse": 7000.0 * scale / 2.5,
                    "dense_oracle": 1500.0,
                },
            }
        )
    return rows


def fake_results(arm: str, seed: int, *, crps: float, mae: float, history=True) -> dict:
    args = {"seed": seed, "preset": suite.PRESET}
    args.update(dict(suite.ALL_ARMS[arm].expect))
    rows = []
    if arm == suite.TREATMENT and history:
        families = ["bernoulli", "uniform", "gap", "historical", "mix"]
        rows = [
            {
                "step": 200 * (i + 1),
                "family": families[i % 5],
                "forecast_loss": 1.0 - i / 100,
                "score": 1.0 - i / 100,
                "reward": 0.01,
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
            "zeroshot_csdi_peek": {"mae": mae * 0.5},
            "zeroshot_linear_peek": {"mae": 3000.0},
            "dense_oracle": {"mae": 1500.0},
            "seasonal_naive": {"mae": 1900.0},
            "last_value": {"mae": 2500.0},
            "oracle_seasonal_naive": {"mae": 1800.0},
            "oracle_last_value": {"mae": 2400.0},
        },
        "forecast_protocol": {
            "fill": "week_only",
            "window_combine": "central",
            "window_grid": 48,
        },
        "forecast_per_origin": fake_per_origin(mae),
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
def test_default_suite_is_twelve_unique_jobs_six_seeds_per_arm():
    jobs = suite.build_jobs()
    # Bandit vs even mix only; no standard-CSDI arm.
    assert set(suite.ARMS) == {suite.TREATMENT, suite.CONTROL}
    assert len(jobs) == 12
    assert len({j.run_id for j in jobs}) == 12
    for arm in suite.ARMS:
        assert sorted(j.seed for j in jobs if j.arm == arm) == [0, 1, 2, 3, 4, 5]


def test_arms_use_the_requested_masking_and_reward():
    bandit = suite.Job(suite.TREATMENT, 3).argv("out")
    even = suite.Job(suite.CONTROL, 3).argv("out")

    def flag(argv, name):
        return argv[argv.index(name) + 1]

    assert flag(bandit, "--mask-strategy") == "bandit"
    # Reward = change in the coach's forecast gain over each burst, flat prior.
    assert flag(bandit, "--reward-mode") == "forecast_loss"
    assert flag(bandit, "--prior-mode") == "flat"
    assert flag(bandit, "--reward-transform") == "delta"
    assert "--auto-noise" in bandit
    assert flag(bandit, "--burst-batches") == "100"
    assert flag(bandit, "--forecast-probe-origins") == "10"
    assert flag(bandit, "--forecast-probe-channels") == "20"
    assert flag(bandit, "--forecast-probe-draws") == "4"
    # The coach follows the final judge (zero-shot) without a flag.
    assert "--skip-finetune" not in bandit
    assert flag(even, "--mask-strategy") == "even_mix"
    assert "--reward-mode" not in even
    for argv in (bandit, even):
        assert flag(argv, "--seed") == "3"
        assert flag(argv, "--preset") == "electricity_mixed"
        assert "--impute-only" not in argv  # forecasting is part of the suite


def test_job_argv_roundtrips_through_the_real_runner_parser():
    pytest.importorskip("torch")
    runner = _load("run_csdi_chronos2_bandit")
    for arm in suite.ALL_ARMS:
        args = runner.parse_args(suite.Job(arm, 2).argv("out", device="cpu"))
        assert args.seed == 2
        assert args.preset == "electricity_mixed"
        assert args.impute_only is False
        for key, want in suite.ALL_ARMS[arm].expect:
            assert getattr(args, key) == want
        if arm in suite.FAMILY_ARMS:
            menu = runner.even_mix_menu(args)
            assert [a.family for a in menu] == [arm.removeprefix("family_")]


def test_family_arms_train_on_one_family_each_outside_the_default_suite():
    families = ("bernoulli", "uniform", "gap", "historical", "mix")
    assert list(suite.FAMILY_ARMS) == [f"family_{f}" for f in families]
    assert len(suite.build_jobs()) == 12  # the bandit suite is unchanged
    argv = suite.Job("family_gap", 1).argv("out")
    assert argv[argv.index("--mask-strategy") + 1] == "even_mix"
    assert argv[argv.index("--menu-families") + 1] == "gap"
    assert "--menu-families" not in suite.Job(suite.CONTROL, 1).argv("out")


def test_iscore_bandit_differs_from_the_forecast_bandit_only_in_its_reward():
    forecast = suite.Job(suite.TREATMENT, 0).argv("out")
    iscore = suite.Job("bandit_iscore", 0).argv("out")

    def flag(argv, name):
        return argv[argv.index(name) + 1]

    assert flag(iscore, "--mask-strategy") == "bandit"
    assert flag(iscore, "--reward-mode") == "iscore_loss"
    for name in ("--prior-mode", "--reward-transform", "--burst-batches"):
        assert flag(iscore, name) == flag(forecast, name)
    assert "--auto-noise" in iscore
    assert not any(a.startswith("--forecast-probe") for a in iscore)
    assert "bandit_iscore" not in suite.ARMS  # not in the default suite


def test_extra_jobs_run_first_and_are_not_repeated():
    extra = suite.parse_job_ids("csdi_even_mix_seed0, family_gap_seed2")
    assert extra == [suite.Job(suite.CONTROL, 0), suite.Job("family_gap", 2)]
    jobs = suite.build_jobs([0, 1, 2], list(suite.FAMILY_ARMS), extra=extra[:1])
    assert len(jobs) == 16
    assert jobs[0] == suite.Job(suite.CONTROL, 0)
    jobs = suite.build_jobs([0, 1, 2], list(suite.FAMILY_ARMS), extra=extra)
    assert len(jobs) == 16 and len(set(jobs)) == 16
    assert jobs[:2] == extra
    with pytest.raises(ValueError):
        suite.parse_job_ids("nope_seed1")
    with pytest.raises(ValueError):
        suite.parse_job_ids(" , ")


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
    assert metrics["peek_mae"] == 3000.0  # CSDI fill of the whole series
    assert metrics["linear_peek_mae"] == 3000.0
    assert metrics["last_value_mae"] == 2500.0
    assert metrics["oracle_seasonal_naive_mae"] == 1800.0
    # Week-only CSDI context vs the gappy context: (6000 - 7000) / 7000.
    assert metrics["gain_vs_sparse_pct"] == pytest.approx(-100 / 7)


def test_extract_metrics_rejects_results_whose_forecasts_peeked():
    old = fake_results(suite.CONTROL, 0, crps=0.5, mae=6000.0)
    del old["forecast_protocol"]  # pre-fix runs filled contexts from the future
    with pytest.raises(ValueError, match="week_only"):
        suite.extract_metrics(old)


def test_extract_metrics_rejects_fills_made_off_the_training_clock():
    old = fake_results(suite.CONTROL, 0, crps=0.5, mae=6000.0)
    # The first v2 pilot filled each week with windows started at any hour,
    # which scrambles the time of day CSDI learned from window position.
    del old["forecast_protocol"]["window_grid"]
    with pytest.raises(ValueError, match="clock"):
        suite.extract_metrics(old)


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


def test_load_runs_tells_single_family_runs_from_the_even_mix_control(tmp_path):
    write_suite(
        tmp_path,
        {("family_gap", 0): (0.5, 6000.0), (suite.CONTROL, 0): (0.6, 7000.0)},
    )
    runs = suite.load_runs(tmp_path)
    assert [r.run_id for r in runs] == ["csdi_even_mix_seed0", "family_gap_seed0"]

    # A full even-mix run filed as a single-family run is rejected, and vice versa.
    path = tmp_path / "family_gap_seed0/results.json"
    bad = json.loads(path.read_text())
    bad["args"]["menu_families"] = None
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="menu_families"):
        suite.load_runs(tmp_path)
    path = tmp_path / "csdi_even_mix_seed0/results.json"
    path.write_text(json.dumps(fake_results("family_gap", 0, crps=0.6, mae=7000.0)))
    (tmp_path / "family_gap_seed0").rename(tmp_path / "unused")
    with pytest.raises(ValueError, match="menu_families"):
        suite.load_runs(tmp_path)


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


def test_team_rule_needs_two_percent_in_every_seed():
    control = np.array([100.0, 200.0, 50.0])
    assert analysis.team_rule(control * 0.97, control) == "win"
    assert analysis.team_rule(control * 1.03, control) == "loss"
    # One seed only 1% better: the average is fine but the rule says tie.
    mixed = control * np.array([0.97, 0.97, 0.99])
    assert analysis.team_rule(mixed, control) == "tie"
    assert analysis.team_rule(control * 0.98, control) == "win"  # exactly 2%


def _history(rng, effect: dict[str, float], n=200, warmup=20):
    families = ["bernoulli", "gap", "historical", "mix"]
    rows = []
    for i in range(n):
        family = families[i % 4]
        trend = 1.0 - i / n  # rewards shrink as training goes on
        reward = 0.1 * trend + effect.get(family, 0.0) + 0.01 * rng.standard_normal()
        # Warm-up bursts are not credited to an arm but still earn a reward.
        warm = i < warmup
        rows.append(
            {
                "step": 10 * i,
                "family": family,
                "score": -float(i),  # the raw level; must not be what is tested
                "reward": None if warm else reward,
                "warmup_reward": reward if warm else None,
            }
        )
    return rows


def test_reward_separability_finds_a_family_that_really_pays_more():
    rng = np.random.default_rng(0)
    runs = [
        suite.Run(suite.TREATMENT, s, Path("."), {}, _history(rng, {"gap": 0.05}))
        for s in range(2)
    ]
    sep = analysis.reward_separability(runs)
    assert sep["p_value"] < 0.001
    assert max(sep["families"], key=lambda f: sep["families"][f]["mean"]) == "gap"


def test_reward_separability_sees_no_difference_when_there_is_none():
    rng = np.random.default_rng(1)
    runs = [
        suite.Run(suite.TREATMENT, s, Path("."), {}, _history(rng, {}))
        for s in range(2)
    ]
    sep = analysis.reward_separability(runs)
    assert sep["p_value"] > 0.05  # the time trend alone must not look like a signal
    assert sep["n_rounds"] == 400  # warm-up rounds included


def test_error_by_recent_coverage_splits_origins_by_how_recorded_the_last_day_was(
    tmp_path,
):
    write_suite(
        tmp_path,
        {(suite.CONTROL, 0): (0.6, 5000.0), (suite.TREATMENT, 0): (0.5, 5000.0)},
    )
    table = analysis.error_by_recent_coverage(suite.load_runs(tmp_path), suite.CONTROL)
    low, high = table[0], table[-1]
    assert low["n_origins"] == 2 and high["n_origins"] == 2
    assert low["mae"]["zeroshot_csdi"] == pytest.approx(8000.0)
    assert high["mae"]["zeroshot_csdi"] == pytest.approx(2000.0)
    assert low["mae"]["dense_oracle"] == pytest.approx(1500.0)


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
        # Forecast 3% better in five seeds but only 1% in seed 5.
        values[(suite.TREATMENT, seed)] = (
            base * 0.97,
            mae * (0.99 if seed == 5 else 0.97),
        )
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
    # Better in all six seeds, but not by 2% in seed 5, so the team rule says tie.
    assert stats["metrics"]["forecast_mae"]["team_rule"] == "tie"
    assert stats["metrics"]["base_crps"]["team_rule"] == "win"  # 3% every seed
    assert "forecast_mase" in stats["metrics"]
    assert stats["data_check"]["sparse_mae_max_abs_gap"] == 0.0
    report = (out / "report.md").read_text()
    assert "Base CRPS" in report and "Forecast MAE" in report
    for section in (
        "Team rule",
        "Do fills help without the peek?",
        "How big was the peek?",
        "Error by how recorded the last day was",
        "Can the reward tell mask families apart?",
    ):
        assert section in report, section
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


def test_family_and_probed_even_mix_arms_log_the_bandit_probe():
    def flag(argv, name):
        return argv[argv.index(name) + 1]

    bandit = suite.Job(suite.TREATMENT, 0).argv("out")
    for arm in [*suite.FAMILY_ARMS, "csdi_even_mix_probed"]:
        argv = suite.Job(arm, 0).argv("out")
        assert flag(argv, "--probe-log-every") == str(suite.PROBE_LOG_EVERY)
        for name in (
            "--forecast-probe-origins",
            "--forecast-probe-channels",
            "--forecast-probe-draws",
        ):
            assert flag(argv, name) == flag(bandit, name)
    # The plain control stays unlogged so it can replicate earlier runs.
    assert "--probe-log-every" not in suite.Job(suite.CONTROL, 0).argv("out")
    assert "csdi_even_mix_probed" not in suite.FAMILY_ARMS


def test_level_bandit_differs_from_the_forecast_bandit_in_reward_and_pooling():
    def flag(argv, name):
        return argv[argv.index(name) + 1]

    old = suite.Job(suite.TREATMENT, 0).argv("out")
    new = suite.Job("bandit_level", 0).argv("out")
    assert flag(new, "--reward-transform") == "level"
    assert "--pool-after-warmup" in new and "--pool-after-warmup" not in old
    for name in ("--reward-mode", "--prior-mode", "--burst-batches",
                 "--forecast-probe-origins", "--forecast-probe-draws"):
        assert flag(new, name) == flag(old, name)


def test_curriculum_test_arms_all_reseed_and_the_adaptive_bandit_only_retunes():
    for name, arm in suite.CURRICULUM_ARMS.items():
        assert "--reseed-before-model" in arm.flags, name
        assert ("reseed_before_model", True) in arm.expect, name
    level = suite.REWARD_ARMS["bandit_level"].flags
    adaptive = suite.CURRICULUM_ARMS["bandit_adaptive"].flags
    def opts(flags):
        out, key = {}, None
        for f in flags:
            if f.startswith("--"):
                key = f
                out[key] = True
            else:
                out[key] = f
        return out
    diff = {
        k for k in set(opts(level)) | set(opts(adaptive))
        if opts(level).get(k) != opts(adaptive).get(k)
    }
    assert diff == {"--discount", "--floor", "--reseed-before-model"}
    cur = suite.CURRICULUM_ARMS["csdi_curriculum"].flags
    assert "--curriculum-late-families" in cur and "--menu-families" in cur
