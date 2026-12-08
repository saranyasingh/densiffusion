"""Checkpoint fingerprint guard and probe/eval Chronos matching in the bandit runner."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runner = _load("run_csdi_chronos2_bandit")

BASE = [
    "--preset",
    "electricity_mixed",
    "--data",
    "data/electricity.npz",
    "--device",
    "cpu",
    "--seed",
    "1",
]


def _args(tmp_path, *extra):
    return runner.parse_args([*BASE, "--output", str(tmp_path), *extra])


def test_fingerprint_ignores_output_and_device_but_not_training_args(tmp_path):
    a = runner.checkpoint_fingerprint(_args(tmp_path / "a"))
    b = runner.checkpoint_fingerprint(_args(tmp_path / "b"))
    assert a["config_hash"] == b["config_hash"]
    c = runner.checkpoint_fingerprint(_args(tmp_path, "--reward-mode", "probe_loss"))
    d = runner.checkpoint_fingerprint(_args(tmp_path, "--reward-mode", "forecast_loss"))
    assert c["config_hash"] != d["config_hash"]
    assert a["code_hash"] == c["code_hash"]


def test_checkpoint_without_fingerprint_is_refused(tmp_path):
    checkpoint = tmp_path / "csdi.pt"
    checkpoint.write_bytes(b"weights")
    fp = runner.checkpoint_fingerprint(_args(tmp_path))
    with pytest.raises(RuntimeError, match="fingerprints"):
        runner.check_checkpoint(checkpoint, fp, allow_stale=False)
    runner.check_checkpoint(checkpoint, fp, allow_stale=True)  # warns only


def test_checkpoint_from_other_settings_is_refused_and_names_the_change(tmp_path):
    checkpoint = tmp_path / "csdi.pt"
    checkpoint.write_bytes(b"weights")
    old = runner.checkpoint_fingerprint(_args(tmp_path, "--reward-mode", "probe_loss"))
    runner.write_checkpoint_meta(checkpoint, old)
    new = runner.checkpoint_fingerprint(
        _args(tmp_path, "--reward-mode", "forecast_loss")
    )
    with pytest.raises(RuntimeError, match="reward_mode"):
        runner.check_checkpoint(checkpoint, new, allow_stale=False)
    # Same settings (e.g. a retry of the same job) are accepted.
    runner.check_checkpoint(checkpoint, old, allow_stale=False)


def test_checkpoint_from_other_code_is_refused(tmp_path):
    checkpoint = tmp_path / "csdi.pt"
    checkpoint.write_bytes(b"weights")
    fp = runner.checkpoint_fingerprint(_args(tmp_path))
    runner.write_checkpoint_meta(checkpoint, {**fp, "code_hash": "0" * 16})
    with pytest.raises(RuntimeError, match="training code differs"):
        runner.check_checkpoint(checkpoint, fp, allow_stale=False)


def test_probe_finetune_follows_final_eval_by_default(tmp_path, monkeypatch):
    args = _args(tmp_path)
    monkeypatch.setattr(runner, "ENABLE_CHRONOS_FINETUNE", False)
    assert runner.final_eval_finetuned(args) is False
    assert runner.probe_finetune_enabled(args) is False
    monkeypatch.setattr(runner, "ENABLE_CHRONOS_FINETUNE", True)
    assert runner.probe_finetune_enabled(args) is True
    assert runner.probe_finetune_enabled(_args(tmp_path, "--skip-finetune")) is False
    # Explicit choices override the match.
    monkeypatch.setattr(runner, "ENABLE_CHRONOS_FINETUNE", False)
    assert runner.probe_finetune_enabled(_args(tmp_path, "--probe-finetune", "yes"))
    monkeypatch.setattr(runner, "ENABLE_CHRONOS_FINETUNE", True)
    assert not runner.probe_finetune_enabled(_args(tmp_path, "--probe-finetune", "no"))


def test_new_bandit_flags_parse_and_validate(tmp_path):
    args = _args(
        tmp_path,
        "--prior-mode",
        "flat",
        "--auto-noise",
        "--reward-transform",
        "delta",
        "--forecast-probe-draws",
        "4",
    )
    assert args.prior_mode == "flat"
    assert args.auto_noise is True
    assert args.reward_transform == "delta"
    assert args.forecast_probe_draws == 4
    for bad in (
        ("--forecast-probe-draws", "0"),
        ("--bandit-noise", "0"),
        ("--reward-mode", "probe_progress", "--reward-transform", "delta"),
    ):
        with pytest.raises(SystemExit):
            _args(tmp_path, *bad)


def test_menu_families_restricts_the_even_mix_menu(tmp_path):
    args = _args(tmp_path, "--mask-strategy", "even_mix", "--menu-families", "gap")
    assert args.menu_families == ["gap"]
    assert [arm.family for arm in runner.even_mix_menu(args)] == ["gap"]
    full = _args(tmp_path, "--mask-strategy", "even_mix")
    assert full.menu_families is None
    assert len(runner.even_mix_menu(full)) == 5
    for bad in (
        ("--mask-strategy", "bandit", "--menu-families", "gap"),
        ("--mask-strategy", "even_mix", "--menu-families", "nope"),
        ("--mask-strategy", "even_mix", "--menu-families", "block"),
    ):
        with pytest.raises(SystemExit):
            _args(tmp_path, *bad)


def test_iscore_probe_is_built_on_the_training_clock(tmp_path):
    args = _args(tmp_path, "--mask-strategy", "bandit", "--reward-mode", "iscore_loss")
    val = np.full((1, 200, 3), 1.0)
    val[0, ::7, 0] = np.nan
    probe = runner.build_iscore_probe(args, val_sparse=val, n_channels=3, offset=18412)
    assert probe.offset == 18412
    assert probe.grid == args.stride


def test_curriculum_flags_parse_and_validate(tmp_path):
    args = _args(
        tmp_path,
        "--mask-strategy", "even_mix",
        "--menu-families", "bernoulli", "uniform",
        "--curriculum-late-families", "historical", "mix",
        "--curriculum-switch", "0.5",
    )
    assert [a.family for a in runner.even_mix_menu(args)] == ["bernoulli", "uniform"]
    late = runner.curriculum_late_menu(args)
    assert [a.family for a in late] == ["historical", "mix"]
    off = _args(tmp_path, "--mask-strategy", "even_mix")
    assert off.curriculum_late_families is None and off.reseed_before_model is False
    for bad in (
        ("--mask-strategy", "bandit", "--curriculum-late-families", "mix"),
        ("--mask-strategy", "even_mix", "--curriculum-late-families", "mix",
         "--curriculum-switch", "1.0"),
        ("--mask-strategy", "even_mix", "--curriculum-late-families", "block"),
    ):
        with pytest.raises(SystemExit):
            _args(tmp_path, *bad)


def test_reseed_before_model_gives_probed_and_unprobed_runs_the_same_weights(
    tmp_path,
):
    import torch

    def weights(reseed: bool, draws_before: int):
        extra = ("--reseed-before-model",) if reseed else ()
        args = _args(tmp_path, "--mask-strategy", "even_mix", *extra)
        torch.manual_seed(args.seed)
        # Stand-in for building the Chronos probe, which draws from torch's
        # global generator in probed runs only.
        torch.rand(draws_before)
        model = runner.build_seeded_imputer(4, args)
        return [p.detach().clone() for p in model.parameters()]

    same_a, same_b = weights(True, 0), weights(True, 1000)
    assert all(torch.equal(a, b) for a, b in zip(same_a, same_b, strict=True))
    old_a, old_b = weights(False, 0), weights(False, 1000)
    assert not all(torch.equal(a, b) for a, b in zip(old_a, old_b, strict=True))
