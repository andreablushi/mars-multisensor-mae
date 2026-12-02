"""Building the model a config and a build settle."""

from __future__ import annotations

import torch
from mars_multisensor_dataset.building.configs import ctx

from mars_multisensor_mae.architecture.components.acquisition_conditioning import (
    AcquisitionEncoding,
)
from mars_multisensor_mae.architecture.load import built_cross_sensor_mae
from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.configs.paths import ARTIFACTS_ROOT
from mars_multisensor_mae.configs.schema import Config
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.evaluation.baselines import MOMOBaseline, RandomBaseline


def built_pretrained_model(
    config: Config, build: DatasetBuild
) -> tuple[CrossSensorMAE, torch.device, PatchLayout]:
    """Return the model a config and a build's patch layout settle, on its device.

    Args:
        config: What the run reads and the model it builds.
        build: The build whose instruments settle the patch layout.

    Returns:
        model: The model, on its device.
        device: Where it runs.
        layout: How each instrument is cut into patches, and the shape the model
            reads one in.
    """
    return built_cross_sensor_mae(
        build,
        config.model,
        config.dataset.patchsize,
        config.training.acquisition_in_encoders,
        AcquisitionEncoding(config.training.acquisition_encoding),
        config.training.acquisition_frequencies,
        config.training.seed,
    )


def built_baseline(
    config: Config, build: DatasetBuild, name: str
) -> RandomBaseline | MOMOBaseline:
    """Return one baseline the evaluation scores in place of a trained model.

    Args:
        config: What the run reads, the MAE it builds and the MOMO checkpoint.
        build: The build whose instruments settle the patch layout.
        name: Which baseline, as `--baseline` calls it.

    Returns:
        baseline: Its model on its device, and the layout it reads.
    """
    if name == RandomBaseline.name:
        return RandomBaseline(*built_pretrained_model(config, build))
    instrument = ctx.LAYOUT.instrument
    layout = PatchLayout.from_index(
        build.read_observation_metadata(),
        {instrument: config.dataset.patchsize[instrument]},
    )
    return MOMOBaseline.fetch_checkpoint(
        ARTIFACTS_ROOT,
        config.evaluation.momo,
        layout,
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
