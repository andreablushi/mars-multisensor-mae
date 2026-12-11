"""One step on the model device: patches hidden, then predicted."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor
from torch.nn import functional

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.architecture.models.context import Pooling
from mars_multisensor_mae.architecture.models.tokens import Tokens
from mars_multisensor_mae.configs.schema import TrainingConfig
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.training.loss import (
    mutual_information_maximization_losses,
    reconstruction_error,
    terms_with_total_loss,
)


def masking_random_correspondence(
    batch: dict[str, Tokens],
    mask_ratio: float,
    generators: Mapping[str, torch.Generator],
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Return which patches are read and which hidden, each instrument drawn alone.

    Args:
        batch: Each instrument's patches over the batch, on the device.
        mask_ratio: The share of each instrument's patches hidden from its encoder.
        generators: What fixes each instrument's mask, on the device.

    Returns:
        visible: Which patches each encoder reads, drawn for each on its own. (B, K)
        hidden: Which patches are predicted, none of them padding. (B, K)
    """
    visible, hidden = {}, {}
    for name, tokens in batch.items():
        present = tokens.present  # (B, K)
        noise = torch.rand(
            present.shape, generator=generators[name], device=present.device
        )
        # Padding is given the highest noise, so only present patches are hidden.
        order = noise.masked_fill(~present, 2.0).argsort(dim=1)  # (B, K)
        rank = order.argsort(dim=1)  # (B, K)
        drawn = rank < (mask_ratio * present.sum(1, keepdim=True)).floor()  # (B, K)
        visible[name], hidden[name] = present & ~drawn, present & drawn
    return visible, hidden


def area_resized_targets(
    batch: Mapping[str, Tokens], shapes: Mapping[str, Sequence[int]]
) -> dict[str, Tokens]:
    """Return each instrument's patches brought to the shape its decoder writes.

    Args:
        batch: Each instrument's patches over the batch, at the batch's patch scale.
        shapes: The patch shape each decoder writes, its first two axes resized.

    Returns:
        targets: Values averaged over measured samples, measured where any is.
    """
    targets = {}
    for name, tokens in batch.items():
        size = shapes[name][:2]
        if tuple(tokens.values.shape[2:4]) == tuple(size):
            targets[name] = tokens
            continue
        measured = tokens.measured.float()
        weight = area_resized(measured.expand_as(tokens.values), size)
        kept = [
            1 if held < whole else length
            for held, whole, length in zip(
                tokens.measured.shape[2:4], tokens.values.shape[2:4], size, strict=True
            )
        ]
        targets[name] = tokens._replace(
            values=area_resized(tokens.values * measured, size)
            / weight.clamp(min=torch.finfo(weight.dtype).tiny),
            measured=area_resized(measured, kept) > 0,
        )
    return targets


def area_resized(array: Tensor, size: Sequence[int]) -> Tensor:
    """Return each patch with its first two axes area-resized, its other axes kept.

    Args:
        array: Each patch's samples. (B, K, H, W, *C)
        size: The length its first two axes are brought to.

    Returns:
        resized: Block means down, repeats up. (B, K, *size, *C)
    """
    grid = array.reshape(-1, *array.shape[2:4], math.prod(array.shape[4:]))
    resized = functional.interpolate(
        grid.permute(0, 3, 1, 2).float(), size=tuple(size), mode="area"
    )
    return resized.permute(0, 2, 3, 1).reshape(
        *array.shape[:2], *size, *array.shape[4:]
    )


def batch_step(
    model: CrossSensorMAE,
    batch: dict[str, Tokens],
    build: DatasetBuild,
    training_config: TrainingConfig,
    generators: Mapping[str, torch.Generator],
    device: torch.device,
) -> dict[str, Tensor]:
    """Return one batch's loss terms, its patches hidden and predicted.

    Args:
        model: The model, on the device.
        batch: Each instrument's patches over the batch, as stored.
        build: The build they were read from, whose constants normalise them.
        training_config: The share of patches hidden, and what MIM aligns and how.
        generators: What fixes each instrument's masks, on the device.
        device: Where the model runs.

    Returns:
        terms: Every loss term over the batch, and the loss.
    """
    batch = {name: tokens.to(device) for name, tokens in batch.items()}
    for name, held in batch.items():
        values, condition = build.normalised_patches(
            name, held.values, held.measured, held.condition
        )
        batch[name] = held._replace(values=values, condition=condition)
    contrastive = training_config.contrastive
    visible, hidden = masking_random_correspondence(
        batch, training_config.masking.mask_ratio, generators
    )
    with torch.autocast(device.type, dtype=torch.float16):
        predictions, pooled = model(
            batch, visible, hidden, Pooling(contrastive.pooling)
        )
    targets = area_resized_targets(
        batch, {name: decoder.shape for name, decoder in model.decoders.items()}
    )
    terms = {
        f"{kind}/{name}": reconstruction_error(
            predictions[kind][name], targets[name], hidden[name]
        )
        for kind in ("umr", "cmr")
        for name in batch
    }
    return terms_with_total_loss(
        terms,
        mutual_information_maximization_losses(
            pooled, contrastive.instruments, contrastive.temperature
        )
        if contrastive.enabled
        else {},
    )
