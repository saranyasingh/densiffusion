import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn

from divide_and_impute.conditioning import prepare_availability, prepare_targets
from divide_and_impute.contracts import (
    Array,
    Densifier,
    Mask,
    positive_int,
    validate_array,
)
from divide_and_impute.objectives import DenoisingBatch, Objective, noise_mse

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-3
    diffusion_steps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    max_grad_norm: float = 1.0
    device: str = "cpu"
    schedule: Literal["linear", "quadratic"] = "linear"
    weight_decay: float = 0.0
    lr_decay_fractions: tuple[float, ...] = ()
    lr_decay_factor: float = 0.1
    validation_steps: Literal["sampled", "all"] = "sampled"
    validation_interval: int = 1
    # Noisy-plane input at cells with no value (natural gaps) during training.
    # "zeros" is the historical behaviour; "noise" puts sqrt(1 - alpha_bar) * noise
    # there, as CSDI does, so training inputs look like sampling inputs
    # (archive/docs/optimal_masking.md, section 2). Neither reads a hidden value.
    unavailable_fill: Literal["zeros", "noise"] = "zeros"

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "diffusion_steps", "validation_interval"):
            positive_int(name, getattr(self, name))
        for name in ("learning_rate", "max_grad_norm"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.beta_start <= self.beta_end < 1:
            raise ValueError("Require 0 < beta_start <= beta_end < 1")
        if self.schedule not in ("linear", "quadratic"):
            raise ValueError("schedule must be 'linear' or 'quadratic'")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if not 0 < self.lr_decay_factor <= 1:
            raise ValueError("lr_decay_factor must be in (0, 1]")
        if any(not 0 < f < 1 for f in self.lr_decay_fractions) or any(
            a >= b
            for a, b in zip(
                self.lr_decay_fractions, self.lr_decay_fractions[1:], strict=False
            )
        ):
            raise ValueError("lr_decay_fractions must increase strictly within (0, 1)")
        if self.validation_steps not in ("sampled", "all"):
            raise ValueError("validation_steps must be 'sampled' or 'all'")
        if self.unavailable_fill not in ("zeros", "noise"):
            raise ValueError("unavailable_fill must be 'zeros' or 'noise'")

    def betas(self, *, dtype: torch.dtype, device: torch.device | str) -> Tensor:
        """The single schedule definition used by training and sampling."""
        if self.schedule == "quadratic":
            return torch.linspace(
                self.beta_start**0.5,
                self.beta_end**0.5,
                self.diffusion_steps,
                dtype=dtype,
                device=device,
            ).square()
        return torch.linspace(
            self.beta_start,
            self.beta_end,
            self.diffusion_steps,
            dtype=dtype,
            device=device,
        )


def train_densifier[T: nn.Module](
    model: T,
    train: Array,
    validation: Array,
    *,
    config: TrainingConfig | None = None,
    objective: Objective = noise_mse,
    dt: float = 1.0,
    seed: int = 0,
    checkpoint: Path | None = None,
    train_mask: Mask | None = None,
    validation_mask: Mask | None = None,
    train_availability: Mask | None = None,
    validation_availability: Mask | None = None,
    train_mask_sampler: Callable[[np.ndarray, np.random.Generator], Mask] | None = None,
) -> T:
    """Fit masked imputation and return the final-epoch weights.

    Matches reference CSDI: all epochs are trained and the last weights are kept
    (and checkpointed once at the end). Validation loss is logged only.

    forward(noisy, steps, *, observed, mask, dt) returns objective predictions.
    Value tensors are (batch, time, channels); mask is True at hidden points.
    Without masks, use alternate interior points, cropping even-length series.

    With ``train_availability`` / ``validation_availability`` (True = value
    exists), ``train_mask`` is the SSL target set: loss only there, and
    unavailable positions never enter conditioning or the noisy target channel.

    ``train_mask_sampler(indices, rng)`` replaces ``train_mask`` with a fresh
    SSL target mask for every training batch; validation keeps its fixed mask.
    """
    train = validate_array(train, (None, None, None))
    validation = validate_array(validation, (None, *train.shape[1:]))
    if (train_availability is None) != (validation_availability is None):
        raise ValueError(
            "train_availability and validation_availability must both be set "
            "or both omitted"
        )
    mask_rng = np.random.default_rng([seed, 1])
    if train_mask_sampler is not None:
        if train_availability is None:
            raise ValueError("train_mask_sampler requires availability masks")
        if train_mask is not None:
            raise ValueError("pass either train_mask or train_mask_sampler, not both")
        train_mask = train_mask_sampler(np.arange(len(train)), mask_rng)
    if train_availability is not None:
        if train_mask is None or validation_mask is None:
            raise ValueError(
                "availability masks require explicit train/validation masks"
            )
        train, train_mask, train_availability = prepare_availability(
            train, train_mask, train_availability
        )
        validation, validation_mask, validation_availability = prepare_availability(
            validation, validation_mask, validation_availability
        )
        factor = None
    else:
        factor = 2 if train_mask is None else None
        train, train_mask = prepare_targets(train, train_mask)
        validation, validation_mask = prepare_targets(validation, validation_mask)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if checkpoint is not None and checkpoint.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint}")
    config = config or TrainingConfig()
    model.to(config.device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("Model must have trainable parameters")
    dtype, device = parameters[0].dtype, parameters[0].device
    optimizer = torch.optim.Adam(
        parameters, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[max(1, int(f * config.epochs)) for f in config.lr_decay_fractions],
        gamma=config.lr_decay_factor,
    )
    beta = config.betas(dtype=dtype, device=device)
    alpha_bar = (1 - beta).cumprod(0)
    seeds = np.random.SeedSequence(seed).generate_state(3, dtype=np.uint64)
    order_rng = np.random.default_rng(seeds[0])
    train_noise = torch.Generator().manual_seed(int(seeds[1]))
    torch.manual_seed(seed)
    final: dict = {}

    for epoch in range(1, config.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        validate = epoch % config.validation_interval == 0 or epoch == config.epochs
        losses = []
        splits = (
            (True, train, train_mask, train_availability),
            (False, validation, validation_mask, validation_availability),
        )
        for training, data, masks, availability in splits:
            if not training and not validate:
                continue
            model.train(training)
            size = len(data)
            order = order_rng.permutation(size) if training else np.arange(size)
            noise_rng = (
                train_noise
                if training
                else torch.Generator().manual_seed(int(seeds[2]))
            )
            total = 0.0
            count = 0
            for start in range(0, size, config.batch_size):
                indices = order[start : start + config.batch_size]
                batch_mask = masks[indices]
                if training and train_mask_sampler is not None:
                    _, batch_mask, _ = prepare_availability(
                        data[indices],
                        train_mask_sampler(indices, mask_rng),
                        availability[indices],
                    )
                target = torch.as_tensor(data[indices], dtype=dtype, device=device)
                mask = torch.as_tensor(batch_mask, device=device)
                available = (
                    None
                    if availability is None
                    else torch.as_tensor(availability[indices], device=device)
                )
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training):
                    if not training and config.validation_steps == "all":
                        loss = (
                            sum(
                                _loss(
                                    model,
                                    target,
                                    mask,
                                    alpha_bar,
                                    noise_rng,
                                    dt,
                                    objective,
                                    step=step,
                                    availability=available,
                                    unavailable_fill=config.unavailable_fill,
                                )
                                for step in range(config.diffusion_steps)
                            )
                            / config.diffusion_steps
                        )
                    else:
                        loss = _loss(
                            model,
                            target,
                            mask,
                            alpha_bar,
                            noise_rng,
                            dt,
                            objective,
                            availability=available,
                            unavailable_fill=config.unavailable_fill,
                        )
                if not isinstance(loss, Tensor) or loss.ndim != 0:
                    raise ValueError("Objective must return a scalar tensor")
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite objective loss")
                if training:
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        parameters, config.max_grad_norm, error_if_nonfinite=True
                    )
                    optimizer.step()
                total += loss.item() * int(batch_mask.sum())
                count += int(batch_mask.sum())
            losses.append(total / count)

        scheduler.step()
        if not validate:
            logger.info(
                "epoch=%d train_loss=%.6g lr=%.6g", epoch, losses[0], learning_rate
            )
            continue
        logger.info(
            "epoch=%d train_loss=%.6g validation_loss=%.6g lr=%.6g",
            epoch,
            *losses,
            learning_rate,
        )
        final = {
            "epoch": epoch,
            "train_loss": losses[0],
            "validation_loss": losses[1],
            "learning_rate": learning_rate,
        }
    # Reference CSDI behaviour: train every epoch and keep the final weights.
    # Validation loss is only logged; it never selects or restores a checkpoint.
    if checkpoint is not None:
        _save_checkpoint(
            checkpoint,
            {
                "model_state_dict": model.state_dict(),
                "config": asdict(config),
                "objective": getattr(
                    objective, "__qualname__", type(objective).__qualname__
                ),
                "stage": "densifier",
                "factor": factor,
                "target_dt": dt,
                "seed": seed,
                **final,
            },
        )
    model.eval()
    return model


def train_forecaster[T: nn.Module](
    model: T,
    densifier: Densifier,
    train: tuple[Array, Array],
    validation: tuple[Array, Array],
    *,
    config: TrainingConfig | None = None,
    objective: Objective = noise_mse,
    factor: int = 2,
    dt: float = 1.0,
    seed: int = 0,
    checkpoint: Path | None = None,
) -> T:
    """Train on (history, future) windows with the trained densifier fixed."""
    raise NotImplementedError("Forecaster training is not implemented yet.")


def _loss(
    model,
    target,
    mask,
    alpha_bar,
    rng,
    dt,
    objective,
    *,
    step=None,
    availability=None,
    unavailable_fill="zeros",
):
    """Build a denoising batch and score ``objective``.

    ``mask`` is the loss/target set. With ``availability``, conditioning uses
    only ``availability & ~mask``; unavailable entries are zeroed in the
    observed plane and, in the noisy channel, hold zeros or scaled noise
    (``unavailable_fill``). Neither choice reads a dense value.
    """
    steps = (
        torch.randint(len(alpha_bar), (len(target),), generator=rng, device="cpu")
        if step is None
        else torch.full((len(target),), step, dtype=torch.long)
    )
    noise = torch.randn(
        target.shape, generator=rng, dtype=target.dtype, device="cpu"
    ).to(target.device)
    steps = steps.to(target.device)
    alpha = alpha_bar[steps, None, None]
    loss_mask = mask
    if availability is None:
        hidden = mask
        observed = target.masked_fill(hidden, 0)
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        noisy = torch.where(hidden, noisy, target)
    else:
        conditioning = availability & ~mask
        hidden = ~conditioning
        observed = torch.where(conditioning, target, torch.zeros_like(target))
        noised = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        unavailable = (
            (1 - alpha).sqrt() * noise
            if unavailable_fill == "noise"
            else torch.zeros_like(target)
        )
        noisy = torch.where(
            mask, noised, torch.where(conditioning, target, unavailable)
        )
    prediction = model(noisy, steps, observed=observed, mask=hidden, dt=dt)
    batch = DenoisingBatch(
        clean=target,
        noisy=noisy,
        noise=noise,
        observed=observed,
        mask=hidden,
        steps=steps,
        alpha_bar=alpha,
        dt=dt,
        loss_mask=loss_mask,
    )
    return objective(prediction, batch)


def _save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(state, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
