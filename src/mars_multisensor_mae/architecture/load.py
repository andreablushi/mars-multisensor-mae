"""Building the model a build's patch layout settles, and loading its logged weights."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import torch
from mars_multisensor_dataset.building.configs import sharad
from wandb.sdk.wandb_run import Run

from mars_multisensor_mae.architecture.components.acquisition_conditioning import (
    AcquisitionEncoding,
)
from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.configs.schema import ModelConfig
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.logs.tracker import console_logger, logged_checkpoint

log = console_logger(__name__)


def built_cross_sensor_mae(
    build: DatasetBuild,
    model_config: ModelConfig,
    patchsize: Mapping[str, Mapping[str, int]],
    acquisition_in_encoders: bool,
    acquisition_encoding: AcquisitionEncoding,
    acquisition_frequencies: int,
    seed: int,
) -> tuple[CrossSensorMAE, torch.device, PatchLayout]:
    """Return the model a build's patch layout settles, on the GPU when there is one.

    Args:
        build: The build whose instruments settle the patch layout.
        model_config: The instruments whose patches become tokens, and how wide and
            deep each part is.
        patchsize: A patch's extent per axis, keyed by instrument.
        acquisition_in_encoders: Whether the encoders read the acquisition angles.
        acquisition_encoding: How the angles become the offset added to a token.
        acquisition_frequencies: How many multiples of each angle a Fourier encoding
            reads.
        seed: What fixes every part's initial weights.

    Returns:
        model: The model, on its device.
        device: Where it runs.
        layout: How each instrument is cut into patches, and the shape the model
            reads one in.
    """
    layout = PatchLayout.from_index(
        build.read_observation_metadata(),
        {name: patchsize[name] for name in model_config.instruments},
    )
    shapes = layout.shapes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    model = CrossSensorMAE(
        shapes,
        {
            name: math.prod(shape) if name == sharad.LAYOUT.instrument else 0
            for name, shape in shapes.items()
        },
        {name: len(build.acquisition[name]) for name in shapes},
        acquisition_in_encoders,
        acquisition_encoding,
        acquisition_frequencies,
        model_config,
        seed,
    ).to(device)
    return model, device, layout


def cross_sensor_mae_with_logged_weights(
    model: CrossSensorMAE, run: Run, run_name: str, artifacts_root: Path
) -> CrossSensorMAE:
    """Return the model with a logged run's latest weights.

    Args:
        model: The model, as built.
        run: The tracked run that reads the weights.
        run_name: What the trained run is called, which names its model.
        artifacts_root: Where downloaded artifacts are kept on this machine.

    Returns:
        model: The same model, its weights loaded.
    """
    path = logged_checkpoint(run, run_name, artifacts_root)
    held = torch.load(path, map_location="cpu")
    model.load_state_dict(held["model"])
    log.info("%s trained for %d steps", run_name, held["step"])
    return model
