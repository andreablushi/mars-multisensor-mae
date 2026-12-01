"""The cross-sensor MAE as its seed draws it, the evaluation's untrained baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.logs.evaluation import PART_STEPS


@dataclass(frozen=True, slots=True)
class RandomBaseline:
    """The cross-sensor MAE with the weights its seed draws, never trained.

    Attributes:
        name: What `--baseline` calls it.
        parts: The evaluation parts it runs, every one.
        model: The model, on its device.
        device: Where it runs.
        layout: How each instrument is cut into patches, and the shape the model
            reads one in.
    """

    name: ClassVar[str] = "random"
    parts: ClassVar[frozenset[str]] = frozenset(PART_STEPS)
    model: CrossSensorMAE
    device: torch.device
    layout: PatchLayout
