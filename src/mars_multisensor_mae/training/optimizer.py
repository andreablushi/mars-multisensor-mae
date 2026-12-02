"""The optimizer and learning rate schedule pretraining steps with."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from functools import partial

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.configs.schema import TrainingConfig


def cosine_warmup_share(step: int, warmup_steps: int, num_steps: int) -> float:
    """Return the share of the peak rate one step runs at, a linear warmup then cosine.

    Args:
        step: The step, from 0.
        warmup_steps: How many steps the rate climbs before the cosine decay.
        num_steps: How many steps the schedule runs for.

    Returns:
        share: The step's rate over the peak rate.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(num_steps - warmup_steps, 1)
    return 0.5 * (1 + math.cos(math.pi * progress))


def layer_decay_groups(
    layers: Sequence[Iterable[nn.Parameter]],
    learning_rate: float,
    weight_decay: float,
    layer_decay: float = 1.0,
) -> list[dict[str, object]]:
    """Return AdamW's groups over some layers, each layer's rate decayed from the last.

    Args:
        layers: Each layer's parameters, from the input to the output.
        learning_rate: The last layer's peak learning rate.
        weight_decay: The AdamW weight decay of every matrix.
        layer_decay: What each layer's rate is multiplied by against the next one's.

    Returns:
        groups: Each layer's matrices and the rest, each a group when it holds a
            parameter.
    """
    groups = []
    for depth, parameters in enumerate(layers):
        held = list(parameters)
        rate = learning_rate * layer_decay ** (len(layers) - 1 - depth)
        # Biases, norms and learned vectors are not decayed, as MAE leaves them
        groups += [
            {
                "params": [one for one in held if one.ndim > 1],
                "lr": rate,
                "weight_decay": weight_decay,
            },
            {
                "params": [one for one in held if one.ndim <= 1],
                "lr": rate,
                "weight_decay": 0.0,
            },
        ]
    return [group for group in groups if group["params"]]


def grouped_optimizer_and_schedule(
    groups: Sequence[Mapping[str, object]],
    betas: tuple[float, float],
    fused: bool | None,
    warmup_steps: int,
    num_steps: int,
) -> tuple[torch.optim.AdamW, LambdaLR]:
    """Return AdamW over some parameter groups, and the schedule all their rates follow.

    Args:
        groups: Each group's parameters, peak learning rate and weight decay.
        betas: AdamW's moment decays.
        fused: Whether AdamW runs its fused kernel, or None for torch's choice.
        warmup_steps: How many steps the rate climbs before the cosine decay.
        num_steps: How many steps the schedule runs for.

    Returns:
        optimizer: AdamW over the groups.
        scheduler: The warmup and cosine decay every group's rate follows.
    """
    optimizer = torch.optim.AdamW(
        [dict(group) for group in groups], betas=betas, fused=fused
    )
    return optimizer, LambdaLR(
        optimizer,
        partial(cosine_warmup_share, warmup_steps=warmup_steps, num_steps=num_steps),
    )


def optimizer_and_schedule(
    model: CrossSensorMAE, training_config: TrainingConfig, num_steps: int
) -> tuple[torch.optim.AdamW, LambdaLR]:
    """Return AdamW over the model, its vectors undecayed, and the rate's schedule.

    Args:
        model: The model trained.
        training_config: The peak rate, the weight decay of every matrix and the
            warmup steps.
        num_steps: How many steps the schedule runs for.

    Returns:
        optimizer: AdamW with MAE's betas, matrices decayed and the rest not.
        scheduler: The warmup and cosine decay the optimizer's rate follows.
    """
    return grouped_optimizer_and_schedule(
        layer_decay_groups(
            [model.parameters()],
            training_config.learning_rate,
            training_config.weight_decay,
        ),
        (0.9, 0.95),
        True,
        training_config.warmup_steps,
        num_steps,
    )
