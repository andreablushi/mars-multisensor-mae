"""One step on the model device: patches hidden, then predicted."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.architecture.models.context import Pooling
from mars_multisensor_mae.architecture.models.tokens import Tokens
from mars_multisensor_mae.configs.schema import TrainingConfig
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


def batch_with_acquisition_dropped(
    batch: dict[str, Tokens],
    share: float,
    generators: Mapping[str, torch.Generator],
) -> dict[str, Tokens]:
    """Return the batch with a random share of tiles' angles hidden, per instrument.

    Args:
        batch: Each instrument's patches over the batch, on the device.
        share: The chance that one tile's angles of one instrument are hidden.
        generators: What fixes each instrument's draw, on the device.

    Returns:
        batch: The same patches, the hidden angles NaN, as a missing angle reads.
    """
    dropped = {}
    for name, tokens in batch.items():
        hidden = (
            torch.rand(
                len(tokens.acquisition),
                generator=generators[name],
                device=tokens.acquisition.device,
            )
            < share
        )  # (B)
        dropped[name] = tokens._replace(
            acquisition=tokens.acquisition.masked_fill(hidden[:, None, None], torch.nan)
        )
    return dropped


def batch_step(
    model: CrossSensorMAE,
    batch: dict[str, Tokens],
    training_config: TrainingConfig,
    generators: Mapping[str, torch.Generator],
    dropout_generators: Mapping[str, torch.Generator],
    device: torch.device,
) -> dict[str, Tensor]:
    """Return one batch's loss terms, its patches hidden and predicted.

    Args:
        model: The model, on the device.
        batch: Each instrument's patches over the batch, as the loader hands it.
        training_config: The share of patches hidden, and what MIM aligns and how.
        generators: What fixes each instrument's masks, on the device.
        dropout_generators: What fixes each instrument's hidden angles, on the
            device, none for no angle hidden.
        device: Where the model runs.

    Returns:
        terms: Every loss term over the batch, and the loss.
    """
    batch = {name: tokens.to(device) for name, tokens in batch.items()}
    contrastive = training_config.contrastive
    visible, hidden = masking_random_correspondence(
        batch, training_config.masking.mask_ratio, generators
    )
    if dropout_generators and training_config.acquisition_dropout:
        batch = batch_with_acquisition_dropped(
            batch, training_config.acquisition_dropout, dropout_generators
        )
    with torch.autocast(device.type, dtype=torch.float16):
        predictions, pooled = model(
            batch, visible, hidden, Pooling(contrastive.pooling)
        )
    terms = {
        f"{kind}/{name}": reconstruction_error(
            predictions[kind][name], batch[name], hidden[name]
        )
        for kind in ("umr", "cmr")
        for name in batch
    }
    return terms_with_total_loss(
        terms,
        mutual_information_maximization_losses(
            pooled, contrastive.instruments, contrastive.temperature
        ),
    )
