"""Population-based training (PBT) of the SSL mask mix for CSDI / PriSTI.

Why not a bandit: a mask arm trains the model, so every later reward depends on
the arms chosen before it. A bandit averages each arm's rewards across model
states that are not comparable. PBT never averages across states. It trains a
population of models in lockstep, each with its own *mask mix* (a probability
over the arm menu, drawn per training window), and every ``interval`` optimizer
steps compares all members **at the same step**:

- **exploit**: each member in the bottom ``truncation`` fraction copies the
  weights, optimizer and LR-scheduler state, and mask mix of a random member in
  the top fraction. The copied weights carry that member's whole training
  history.
- **explore**: the copier perturbs the copied mix (Gaussian noise on its
  logits; with ``resample_prob`` it draws a fresh mix instead).

Every member records the mix it trained with in each interval. Copying takes
over the source's record, so the final best member's record is the *schedule*
that produced it: the mix used for each stretch of training, inherited across
copies.

Fitness is a zero-argument callable bound to a member's model, lower is better
(by default the sparse-input SSL imputation CRPS, ``ssl_probe_loss``). All
members are scored with the same evaluation seed (common random numbers) so
differences reflect the models, not evaluation noise.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from densiffusion.bandit_masking import (
    MaskArm,
    MaskSampler,
    Probe,
    _loss,
    _save_checkpoint,
    sample_with_arm,
)
from densiffusion.conditioning import prepare_availability
from densiffusion.contracts import Array, Mask, validate_array
from densiffusion.objectives import Objective, noise_mse
from densiffusion.training import TrainingConfig

logger = logging.getLogger(__name__)

PBT_INITS = ("focused", "dirichlet", "even")
# Builds a zero-arg fitness scorer (lower is better) bound to one member's model.
type FitnessFactory = Callable[[nn.Module, TrainingConfig], Callable[[], float]]


@dataclass(frozen=True)
class PBTConfig:
    """PBT settings. ``interval`` is in optimizer steps (per member)."""

    population: int = 6
    interval: int = 400
    truncation: float = 0.25
    perturb_sigma: float = 0.5
    resample_prob: float = 0.1
    warmup_steps: int = 0
    init: str = "focused"
    focus: float = 0.6
    dirichlet_alpha: float = 1.0

    def __post_init__(self) -> None:
        if self.population < 2:
            raise ValueError("population must be at least 2")
        if self.interval < 1:
            raise ValueError("interval must be positive")
        if not 0.0 < self.truncation <= 0.5:
            raise ValueError("truncation must be in (0, 0.5]")
        if not np.isfinite(self.perturb_sigma) or self.perturb_sigma < 0:
            raise ValueError("perturb_sigma must be finite and nonnegative")
        if not 0.0 <= self.resample_prob <= 1.0:
            raise ValueError("resample_prob must be in [0, 1]")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be nonnegative")
        if self.init not in PBT_INITS:
            raise ValueError(f"init must be one of {PBT_INITS}")
        if not 0.0 < self.focus < 1.0:
            raise ValueError("focus must be in (0, 1)")
        if self.dirichlet_alpha <= 0:
            raise ValueError("dirichlet_alpha must be positive")

    @property
    def n_swap(self) -> int:
        """Members replaced (and sources drawn from) each round."""
        return max(1, int(np.floor(self.truncation * self.population)))


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    z = np.exp(logits - logits.max())
    return z / z.sum()


def mix_logits(weights: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """Log of a mix (floored so no arm is impossible), centred at mean zero."""
    weights = np.clip(np.asarray(weights, dtype=np.float64), floor, None)
    logits = np.log(weights / weights.sum())
    return logits - logits.mean()


def initial_mixes(
    n_arms: int, config: PBTConfig, rng: np.random.Generator
) -> list[np.ndarray]:
    """Starting mask mixes, one per member.

    ``focused``: member ``i`` puts ``focus`` on arm ``i mod n_arms`` and spreads
    the rest evenly, so early training tests every arm; members past the first
    ``n_arms`` start even. ``dirichlet``: random mixes. ``even``: all uniform
    (PBT then only moves mixes by exploration).
    """
    if n_arms < 1:
        raise ValueError("need at least one arm")
    mixes: list[np.ndarray] = []
    for index in range(config.population):
        if config.init == "even" or n_arms == 1:
            mix = np.full(n_arms, 1.0 / n_arms)
        elif config.init == "dirichlet":
            mix = rng.dirichlet(np.full(n_arms, config.dirichlet_alpha))
        elif index < n_arms:
            mix = np.full(n_arms, (1.0 - config.focus) / (n_arms - 1))
            mix[index] = config.focus
        else:
            mix = np.full(n_arms, 1.0 / n_arms)
        mixes.append(mix)
    return mixes


def perturb_mix(
    weights: np.ndarray, config: PBTConfig, rng: np.random.Generator
) -> tuple[np.ndarray, str]:
    """PBT explore step on a mix. Returns the new mix and what was done."""
    n = len(weights)
    if rng.random() < config.resample_prob:
        return rng.dirichlet(np.full(n, config.dirichlet_alpha)), "resample"
    logits = mix_logits(weights) + config.perturb_sigma * rng.standard_normal(n)
    return softmax(logits), "perturb"


def sample_weighted_mix(
    masks: MaskSampler,
    arms: Sequence[MaskArm],
    weights: np.ndarray,
    indices: np.ndarray,
    rng: np.random.Generator,
    lengths: np.ndarray | None = None,
) -> np.ndarray:
    """SSL targets where each window draws its arm from ``weights``.

    The weighted generalisation of ``sample_even_mix``.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if len(arms) == 0 or weights.shape != (len(arms),):
        raise ValueError("weights must have one entry per arm")
    if (weights < 0).any() or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("weights must be finite, nonnegative, and not all zero")
    weights = weights / weights.sum()
    indices = np.asarray(indices, dtype=np.int64)
    out = np.zeros((len(indices), *masks.availability.shape[1:]), dtype=bool)
    if indices.size == 0:
        return out
    choices = rng.choice(len(arms), size=len(indices), p=weights)
    for arm_index in np.unique(choices):
        rows = np.flatnonzero(choices == arm_index)
        out[rows] = sample_with_arm(
            masks, arms[int(arm_index)], indices[rows], rng, lengths
        )
    return out


@dataclass
class _Member:
    index: int
    model: nn.Module
    optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LRScheduler
    weights: np.ndarray
    order_rng: np.random.Generator
    mask_rng: np.random.Generator
    noise: torch.Generator
    fitness_fn: Callable[[], float]
    # Inherited record of the mix used per interval (the schedule).
    lineage: list[dict] = field(default_factory=list)
    segment_start: int = 0
    ancestors: list[int] = field(default_factory=list)
    order: np.ndarray | None = None
    cursor: int = 0
    train_total: float = 0.0
    train_count: float = 0.0


def denoising_probe_loss(
    model: nn.Module,
    config: TrainingConfig,
    probe: Probe,
    *,
    seed: int = 0,
    dt: float = 1.0,
    objective: Objective = noise_mse,
) -> float:
    """Fixed-noise denoising loss on a ``Probe`` (densify / SSL-heldout).

    Same as the bandit's ``probe_loss`` reward: one fixed torch generator, so
    every member is scored on identical noise and timesteps.
    """
    parameters = [p for p in model.parameters()]
    dtype, device = parameters[0].dtype, parameters[0].device
    alpha_bar = (1 - config.betas(dtype=dtype, device=device)).cumprod(0)
    training = model.training
    model.eval()
    rng = torch.Generator().manual_seed(int(seed))
    total = count = 0.0
    with torch.no_grad():
        for start in range(0, len(probe.values), config.batch_size):
            idx = np.arange(start, min(start + config.batch_size, len(probe.values)))
            values, mask, avail = prepare_availability(
                probe.values[idx], probe.targets[idx], probe.availability[idx]
            )
            loss = _loss(
                model,
                torch.as_tensor(values, dtype=dtype, device=device),
                torch.as_tensor(mask, device=device),
                alpha_bar,
                rng,
                dt,
                objective,
                availability=torch.as_tensor(avail, device=device),
            )
            n = int(mask.sum())
            total += float(loss) * n
            count += n
    model.train(training)
    return total / count


def train_with_pbt(
    model_factory: Callable[[], nn.Module],
    train: Array,
    validation: Array,
    *,
    train_availability: Mask,
    validation_availability: Mask,
    validation_mask: Mask,
    masks: MaskSampler,
    arms: Sequence[MaskArm],
    fitness_factory: FitnessFactory,
    pbt: PBTConfig | None = None,
    lengths: np.ndarray | None = None,
    config: TrainingConfig | None = None,
    objective: Objective = noise_mse,
    dt: float = 1.0,
    seed: int = 0,
    checkpoint: Path | None = None,
) -> tuple[nn.Module, dict]:
    """Train a PBT population over mask mixes; return the best model and a record.

    Every member gets the same epochs, optimizer, LR schedule and batch size as
    ``train_with_bandit`` (reference CSDI: train all epochs, keep final
    weights). Members step in lockstep, so a copy at step ``s`` hands over a
    model with exactly ``s`` steps of training. The returned model is the
    member with the best fitness after the last step; ``record["schedule"]`` is
    its inherited per-interval mix.
    """
    pbt = pbt or PBTConfig()
    config = config or TrainingConfig()
    arms = tuple(arms)
    if not arms:
        raise ValueError("arms must be nonempty")
    train = validate_array(train, (None, None, None))
    validation = validate_array(validation, (None, *train.shape[1:]))
    validation, validation_mask, validation_availability = prepare_availability(
        validation, validation_mask, validation_availability
    )
    train_availability = np.asarray(train_availability, dtype=bool)
    if train_availability.shape != train.shape:
        raise ValueError("train_availability must match train")
    if masks.availability.shape != train.shape:
        raise ValueError("masks must be built on train_availability")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if checkpoint is not None and checkpoint.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint}")

    pbt_rng = np.random.default_rng([seed, 31])
    steps_per_epoch = int(np.ceil(len(train) / config.batch_size))
    total_steps = config.epochs * steps_per_epoch
    milestones = [max(1, int(f * config.epochs)) for f in config.lr_decay_fractions]
    mixes = initial_mixes(len(arms), pbt, pbt_rng)

    torch.manual_seed(seed)
    members: list[_Member] = []
    for index in range(pbt.population):
        model = model_factory().to(config.device)
        if index > 0:
            # Same initial weights for every member: differences come from the
            # mask mix (and later copies), not from initialisation luck.
            model.load_state_dict(members[0].model.state_dict())
        parameters = [p for p in model.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError("Model must have trainable parameters")
        optimizer = torch.optim.Adam(
            parameters, lr=config.learning_rate, weight_decay=config.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=config.lr_decay_factor
        )
        states = np.random.SeedSequence([seed, index]).generate_state(
            2, dtype=np.uint64
        )
        members.append(
            _Member(
                index=index,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                weights=mixes[index],
                order_rng=np.random.default_rng(states[0]),
                mask_rng=np.random.default_rng([seed, index, 1]),
                noise=torch.Generator().manual_seed(int(states[1])),
                fitness_fn=fitness_factory(model, config),
            )
        )

    dtype = next(members[0].model.parameters()).dtype
    device = next(members[0].model.parameters()).device
    alpha_bar = (1 - config.betas(dtype=dtype, device=device)).cumprod(0)

    def batch_loss(member, data, batch_mask, availability, indices, rng):
        _, batch_mask, _ = prepare_availability(
            data[indices], batch_mask, availability[indices]
        )
        loss = _loss(
            member.model,
            torch.as_tensor(data[indices], dtype=dtype, device=device),
            torch.as_tensor(batch_mask, device=device),
            alpha_bar,
            rng,
            dt,
            objective,
            availability=torch.as_tensor(availability[indices], device=device),
        )
        if not isinstance(loss, Tensor) or loss.ndim != 0:
            raise ValueError("Objective must return a scalar tensor")
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite objective loss (member {member.index})"
            )
        return loss, int(batch_mask.sum())

    def step(member: _Member) -> None:
        if member.order is None or member.cursor >= len(member.order):
            member.order = member.order_rng.permutation(len(train))
            member.cursor = 0
        indices = member.order[member.cursor : member.cursor + config.batch_size]
        member.cursor += config.batch_size
        targets = sample_weighted_mix(
            masks, arms, member.weights, indices, member.mask_rng, lengths
        )
        member.model.train()
        member.optimizer.zero_grad(set_to_none=True)
        loss, n = batch_loss(
            member, train, targets, train_availability, indices, member.noise
        )
        loss.backward()
        nn.utils.clip_grad_norm_(
            [p for p in member.model.parameters() if p.requires_grad],
            config.max_grad_norm,
            error_if_nonfinite=True,
        )
        member.optimizer.step()
        member.train_total += loss.item() * n
        member.train_count += n

    def close_segment(member: _Member, end: int) -> None:
        member.lineage.append(
            {
                "start": int(member.segment_start),
                "end": int(end),
                "member": int(member.index),
                "weights": [float(w) for w in member.weights],
            }
        )
        member.segment_start = end

    def score_all() -> np.ndarray:
        return np.array([float(m.fitness_fn()) for m in members], dtype=np.float64)

    rounds: list[dict] = []
    initial = [
        {"member": m.index, "weights": [float(w) for w in m.weights]} for m in members
    ]
    logger.info(
        "pbt population=%d interval=%d truncation=%.2f (swap %d) sigma=%.2f "
        "resample=%.2f warmup=%d steps=%d arms=%s",
        pbt.population,
        pbt.interval,
        pbt.truncation,
        pbt.n_swap,
        pbt.perturb_sigma,
        pbt.resample_prob,
        pbt.warmup_steps,
        total_steps,
        ",".join(a.family for a in arms),
    )

    global_step = 0
    for epoch in range(1, config.epochs + 1):
        for _ in range(steps_per_epoch):
            for member in members:
                step(member)
            global_step += 1
            if global_step % pbt.interval or global_step >= total_steps:
                continue
            fitness = score_all()
            ranked = np.argsort(fitness)  # ascending loss: best first
            entry = {
                "step": int(global_step),
                "fitness": [float(f) for f in fitness],
                "weights": [[float(w) for w in m.weights] for m in members],
                "ranking": [int(i) for i in ranked],
                "actions": [],
            }
            mixes_text = " ".join(
                f"m{m.index}:[{','.join(f'{w:.2f}' for w in m.weights)}]"
                for m in members
            )
            for member in members:
                close_segment(member, global_step)
            if global_step >= pbt.warmup_steps:
                top = ranked[: pbt.n_swap]
                bottom = ranked[::-1][: pbt.n_swap]
                for loser in bottom:
                    if loser in top:
                        continue
                    source = int(pbt_rng.choice(top))
                    dst, src = members[int(loser)], members[source]
                    dst.model.load_state_dict(src.model.state_dict())
                    dst.optimizer.load_state_dict(deepcopy(src.optimizer.state_dict()))
                    dst.scheduler.load_state_dict(deepcopy(src.scheduler.state_dict()))
                    dst.lineage = deepcopy(src.lineage)
                    dst.ancestors = [*src.ancestors, source]
                    new_weights, how = perturb_mix(src.weights, pbt, pbt_rng)
                    dst.weights = new_weights
                    entry["actions"].append(
                        {
                            "member": int(loser),
                            "copied_from": source,
                            "explore": how,
                            "loser_fitness": float(fitness[loser]),
                            "source_fitness": float(fitness[source]),
                            "new_weights": [float(w) for w in new_weights],
                        }
                    )
            rounds.append(entry)
            logger.info(
                "pbt step=%d best=m%d %.5g worst=m%d %.5g mixes=%s copies=%s",
                global_step,
                int(ranked[0]),
                float(fitness[ranked[0]]),
                int(ranked[-1]),
                float(fitness[ranked[-1]]),
                mixes_text,
                ", ".join(
                    f"m{a['member']}<-m{a['copied_from']}" for a in entry["actions"]
                )
                or "none",
            )
        for member in members:
            member.scheduler.step()
        if epoch % config.validation_interval == 0 or epoch == config.epochs:
            logger.info(
                "epoch=%d train_loss=%s lr=%.6g",
                epoch,
                " ".join(
                    f"m{m.index}:{m.train_total / max(m.train_count, 1):.5g}"
                    for m in members
                ),
                members[0].optimizer.param_groups[0]["lr"],
            )
            for member in members:
                member.train_total = member.train_count = 0.0

    for member in members:
        close_segment(member, global_step)
    final_fitness = score_all()
    best = int(np.argmin(final_fitness))
    best_member = members[best]

    validation_loss = denoising_probe_loss(
        best_member.model,
        config,
        Probe(
            values=validation,
            targets=validation_mask,
            availability=validation_availability,
        ),
        seed=seed + 5,
        dt=dt,
        objective=objective,
    )
    schedule = _merge_segments(best_member.lineage)
    record = {
        "config": asdict(pbt),
        "arms": [
            {"family": a.family, "rate": a.rate, "historical_prob": a.historical_prob}
            for a in arms
        ],
        "total_steps": int(total_steps),
        "initial": initial,
        "rounds": rounds,
        "final_fitness": [float(f) for f in final_fitness],
        "best_member": best,
        "best_fitness": float(final_fitness[best]),
        "best_ancestors": [int(a) for a in best_member.ancestors],
        "best_final_weights": [float(w) for w in best_member.weights],
        "schedule": schedule,
        "validation_loss": float(validation_loss),
    }
    logger.info(
        "pbt done: best=m%d fitness=%.5g validation_loss=%.5g schedule:\n%s",
        best,
        final_fitness[best],
        validation_loss,
        format_schedule(schedule, arms),
    )
    if checkpoint is not None:
        _save_checkpoint(
            checkpoint,
            {
                "model_state_dict": best_member.model.state_dict(),
                "config": asdict(config),
                "objective": getattr(
                    objective, "__qualname__", type(objective).__qualname__
                ),
                "stage": "densifier",
                "factor": None,
                "target_dt": dt,
                "seed": seed,
                "epoch": config.epochs,
                "validation_loss": float(validation_loss),
                "mask_policy": "pbt",
                "pbt": record,
            },
        )
    best_member.model.eval()
    return best_member.model, record


def _merge_segments(lineage: list[dict]) -> list[dict]:
    """Join consecutive segments that used the same mix (no copy in between)."""
    merged: list[dict] = []
    for seg in lineage:
        if (
            merged
            and merged[-1]["weights"] == seg["weights"]
            and merged[-1]["end"] == seg["start"]
        ):
            merged[-1] = {**merged[-1], "end": seg["end"]}
        else:
            merged.append(dict(seg))
    return merged


def format_schedule(schedule: list[dict], arms: Sequence[MaskArm]) -> str:
    names = [a.family for a in arms]
    lines = []
    for seg in schedule:
        pairs = sorted(
            zip(names, seg["weights"], strict=True), key=lambda pair: -pair[1]
        )
        mix = ", ".join(f"{name} {w:.0%}" for name, w in pairs)
        span = f"{seg['start']:>6}-{seg['end']:<6}"
        lines.append(f"  steps {span} (m{seg['member']}): {mix}")
    return "\n".join(lines)
