"""Measuring a model over one split."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.utils.data import DataLoader

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.configs.schema import TrainingConfig
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.training.step import batch_step


def validation_terms(
    model: CrossSensorMAE,
    loader: DataLoader,
    build: DatasetBuild,
    training_config: TrainingConfig,
    generators: Mapping[str, torch.Generator],
    device: torch.device,
) -> dict[str, float]:
    """Return the loss terms over one split.

    Args:
        model: The model, on the device.
        loader: The split, in batches as stored.
        build: The build it is read from.
        training_config: The share of patches hidden, and what MIM aligns and how.
        generators: What fixes each instrument's masks, on the device.
        device: Where the model runs.

    Returns:
        metrics: Every loss term, averaged over the split's batches.
    """
    with torch.no_grad():
        terms = [
            batch_step(model, batch, build, training_config, generators, device)
            for batch, _ in loader
        ]
    return {
        name: float(torch.stack([one[name] for one in terms]).mean())
        for name in terms[0]
    }
