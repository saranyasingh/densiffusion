import numpy as np
import pytest
import torch
from torch import nn

from densiffusion.bandit_masking import DEFAULT_FAMILY_ARMS, MaskArm, MaskSampler
from densiffusion.pbt_masking import (
    PBTConfig,
    _merge_segments,
    initial_mixes,
    mix_logits,
    perturb_mix,
    sample_weighted_mix,
    softmax,
    train_with_pbt,
)
from densiffusion.training import TrainingConfig


class TinyDenoiser(nn.Module):
    def __init__(self, channels: int = 2) -> None:
        super().__init__()
        self.net = nn.Linear(2 * channels + 1, channels)

    def forward(self, noisy, steps, *, observed, mask, dt):
        t = steps.to(noisy.dtype)[:, None, None].expand(*noisy.shape[:2], 1) / 10.0
        return self.net(torch.cat([noisy, observed, t], dim=-1))


def _data(n=12, length=16, channels=2, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((n, length, channels))
    availability = rng.random((n, length, channels)) > 0.2
    values = np.where(availability, values, 0.0)
    return values, availability


def test_config_validation():
    with pytest.raises(ValueError):
        PBTConfig(population=1)
    with pytest.raises(ValueError):
        PBTConfig(truncation=0.6)
    with pytest.raises(ValueError):
        PBTConfig(init="nope")
    assert PBTConfig(population=6, truncation=0.25).n_swap == 1
    assert PBTConfig(population=8, truncation=0.25).n_swap == 2


def test_initial_mixes_focused_cover_every_arm():
    mixes = initial_mixes(5, PBTConfig(population=6), np.random.default_rng(0))
    assert len(mixes) == 6
    for index in range(5):
        assert np.argmax(mixes[index]) == index
        assert mixes[index][index] == pytest.approx(0.6)
    assert np.allclose(mixes[5], 0.2)
    assert all(np.isclose(m.sum(), 1.0) for m in mixes)


def test_perturb_mix_stays_a_distribution():
    rng = np.random.default_rng(0)
    config = PBTConfig(perturb_sigma=0.5, resample_prob=0.0)
    weights = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
    new, how = perturb_mix(weights, config, rng)
    assert how == "perturb"
    assert new.sum() == pytest.approx(1.0) and (new > 0).all()
    assert not np.allclose(new, weights)
    same, _ = perturb_mix(weights, PBTConfig(perturb_sigma=0.0, resample_prob=0.0), rng)
    assert np.allclose(same, weights)
    _, how = perturb_mix(weights, PBTConfig(resample_prob=1.0), rng)
    assert how == "resample"
    assert np.allclose(softmax(mix_logits(weights)), weights)


def test_sample_weighted_mix_one_hot_matches_single_arm():
    _, availability = _data()
    masks = MaskSampler(availability)
    arms = (MaskArm("bernoulli", rate=0.5), MaskArm("uniform", rate=None))
    indices = np.arange(len(availability))
    out = sample_weighted_mix(
        masks, arms, np.array([1.0, 0.0]), indices, np.random.default_rng(3)
    )
    assert out.shape == availability.shape
    assert not (out & ~availability).any()
    assert out.any(axis=(1, 2)).all()
    assert (availability & ~out).any(axis=(1, 2)).all()
    with pytest.raises(ValueError):
        sample_weighted_mix(
            masks, arms, np.array([1.0]), indices, np.random.default_rng(0)
        )
    with pytest.raises(ValueError):
        sample_weighted_mix(
            masks, arms, np.array([0.0, 0.0]), indices, np.random.default_rng(0)
        )


def test_merge_segments_joins_unchanged_mix():
    lineage = [
        {"start": 0, "end": 5, "member": 0, "weights": [0.5, 0.5]},
        {"start": 5, "end": 10, "member": 0, "weights": [0.5, 0.5]},
        {"start": 10, "end": 15, "member": 2, "weights": [0.9, 0.1]},
    ]
    merged = _merge_segments(lineage)
    assert [(s["start"], s["end"]) for s in merged] == [(0, 10), (10, 15)]


def _run(tmp_path=None, *, seed=0, scores=None, population=4, epochs=4):
    values, availability = _data()
    val_values, val_availability = _data(n=6, seed=1)
    masks = MaskSampler(availability)
    val_mask = MaskSampler(val_availability).bernoulli(
        np.arange(len(val_values)), np.random.default_rng(5), rate=0.3
    )
    built = []

    def factory():
        return TinyDenoiser()

    def fitness_factory(model, config):
        member = len(built)
        built.append(model)
        if scores is not None:
            return lambda: float(scores[member])
        # Deterministic stand-in: weight norm (differs once members diverge).
        return lambda: float(sum(p.detach().abs().sum() for p in model.parameters()))

    config = TrainingConfig(epochs=epochs, batch_size=4, diffusion_steps=10)
    model, record = train_with_pbt(
        factory,
        values,
        val_values,
        train_availability=availability,
        validation_availability=val_availability,
        validation_mask=val_mask,
        masks=masks,
        arms=DEFAULT_FAMILY_ARMS,
        fitness_factory=fitness_factory,
        pbt=PBTConfig(population=population, interval=3, truncation=0.25),
        config=config,
        seed=seed,
        checkpoint=None if tmp_path is None else tmp_path / "csdi.pt",
    )
    return model, record, built


def test_train_with_pbt_copies_best_into_worst(tmp_path):
    # Member 2 is always best, member 1 always worst: 1 must copy 2 each round.
    model, record, built = _run(tmp_path, scores=[0.5, 0.9, 0.1, 0.4])
    assert record["total_steps"] == 12  # 4 epochs x ceil(12 / 4)
    assert [r["step"] for r in record["rounds"]] == [3, 6, 9]
    for round_ in record["rounds"]:
        assert round_["ranking"][0] == 2
        assert [(a["member"], a["copied_from"]) for a in round_["actions"]] == [(1, 2)]
    assert record["best_member"] == 2
    assert model is built[2]
    # The winner never copied anyone: one unbroken segment with its own mix.
    schedule = record["schedule"]
    assert [(s["start"], s["end"]) for s in schedule] == [(0, 12)]
    assert schedule[0]["weights"] == record["initial"][2]["weights"]
    state = torch.load(tmp_path / "csdi.pt", weights_only=False)
    assert state["mask_policy"] == "pbt"
    assert state["pbt"]["best_member"] == 2


def test_copier_inherits_lineage_and_weights():
    # Member 3 wins at the end only; member 1 copies member 2 along the way.
    values, availability = _data()
    val_values, val_availability = _data(n=6, seed=1)
    val_mask = MaskSampler(val_availability).bernoulli(
        np.arange(len(val_values)), np.random.default_rng(5), rate=0.3
    )
    calls = {"n": 0}
    models = []

    def fitness_factory(model, config):
        member = len(models)
        models.append(model)

        def score():
            calls["n"] += 1
            round_index = (calls["n"] - 1) // 4
            table = [0.5, 0.9, 0.1, 0.4]
            if round_index >= 3:  # final scoring: the copier wins
                table = [0.5, 0.0, 0.1, 0.4]
            return table[member]

        return score

    _, record = train_with_pbt(
        TinyDenoiser,
        values,
        val_values,
        train_availability=availability,
        validation_availability=val_availability,
        validation_mask=val_mask,
        masks=MaskSampler(availability),
        arms=DEFAULT_FAMILY_ARMS,
        fitness_factory=fitness_factory,
        pbt=PBTConfig(population=4, interval=3, resample_prob=0.0),
        config=TrainingConfig(epochs=4, batch_size=4, diffusion_steps=10),
        seed=1,
    )
    assert record["best_member"] == 1
    # Its weights descend from member 2 (which never copied anyone).
    assert record["best_ancestors"] == [2]
    schedule = record["schedule"]
    assert schedule[0]["start"] == 0 and schedule[-1]["end"] == 12
    # Steps 0-9 were trained by member 2 (inherited), the last stretch by 1.
    assert [s["member"] for s in schedule] == [2, 1]
    assert schedule[0]["weights"] == record["initial"][2]["weights"]
    assert schedule[1]["weights"] == record["rounds"][-1]["actions"][0]["new_weights"]
    for a, b in zip(schedule, schedule[1:], strict=False):
        assert a["end"] == b["start"]


def test_train_with_pbt_is_deterministic():
    _, first, _ = _run(seed=3)
    _, second, _ = _run(seed=3)
    assert first["rounds"] == second["rounds"]
    assert first["schedule"] == second["schedule"]
    assert first["final_fitness"] == second["final_fitness"]


def test_copy_makes_weights_identical():
    values, availability = _data()
    val_values, val_availability = _data(n=6, seed=1)
    val_mask = MaskSampler(val_availability).bernoulli(
        np.arange(len(val_values)), np.random.default_rng(5), rate=0.3
    )
    models = []

    def fitness_factory(model, config):
        member = len(models)
        models.append(model)
        return lambda: [0.5, 0.9, 0.1, 0.4][member]

    # One round at the very last opportunity, then 1 more step each.
    train_with_pbt(
        TinyDenoiser,
        values,
        val_values,
        train_availability=availability,
        validation_availability=val_availability,
        validation_mask=val_mask,
        masks=MaskSampler(availability),
        arms=DEFAULT_FAMILY_ARMS,
        fitness_factory=fitness_factory,
        pbt=PBTConfig(population=4, interval=11, perturb_sigma=0.0, resample_prob=0.0),
        config=TrainingConfig(
            epochs=4, batch_size=4, diffusion_steps=10, learning_rate=1e-12
        ),
        seed=0,
    )
    for a, b in zip(models[1].parameters(), models[2].parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-8)


def _load_script(name):
    import importlib.util
    import sys
    from pathlib import Path

    scripts = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_parses_pbt_flags():
    runner = _load_script("run_csdi_chronos2_bandit")
    args = runner.parse_args(
        [
            "--preset", "electricity_mixed", "--data", "d.npz", "--output", "o",
            "--mask-strategy", "pbt", "--pbt-population", "4",
            "--pbt-interval", "100", "--pbt-fitness", "probe_loss",
        ]
    )  # fmt: skip
    assert args.mask_strategy == "pbt"
    assert (args.pbt_population, args.pbt_interval) == (4, 100)
    assert args.pbt_fitness == "probe_loss"
    assert args.arm_set == "family"
    with pytest.raises(SystemExit):
        runner.parse_args(
            ["--preset", "electricity_mixed", "--data", "d.npz", "--output", "o",
             "--mask-strategy", "pbt", "--pbt-population", "1"]
        )  # fmt: skip


def test_modal_pbt_argv_roundtrips_through_the_runner_parser():
    pytest.importorskip("modal")
    launcher = _load_script("modal_pbt")
    runner = _load_script("run_csdi_chronos2_bandit")
    spec = {"seed": 2, "population": 6, "interval": 400, "fitness": "ssl_impute_loss"}
    args = runner.parse_args(launcher.job_argv(spec, "out", device="cpu"))
    assert args.mask_strategy == "pbt" and args.seed == 2
    assert args.preset == "electricity_mixed"
    assert (args.pbt_population, args.pbt_interval) == (6, 400)
    assert args.impute_only is False
    assert launcher.run_id(2) == "csdi_pbt_seed2"
    assert launcher.parse_seeds("0-2,5") == [0, 1, 2, 5]
