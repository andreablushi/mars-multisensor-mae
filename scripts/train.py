"""Training one run: run here by default, or submitted with --dh."""

from __future__ import annotations

import os
from dataclasses import asdict

import hydra
from dhub.submit import run_stage, stage_flags_parser, stripped_script_flags
from digitalhub_runtime_python import handler
from evaluate import run_evaluation
from omegaconf import DictConfig
from torch.utils.data import random_split
from utils.models import built_pretrained_model

from mars_multisensor_mae.configs.load import load_config, named_generator
from mars_multisensor_mae.logs.tracker import (
    TRAINING,
    console_logger,
    log_checkpoint,
    start_logging,
)
from mars_multisensor_mae.training.train import train

if "SLURM_JOB_ID" in os.environ:
    from leonardo.store import published_dataset_build
    from leonardo.submit import requested_read_workers
else:
    from dhub.store import published_dataset_build
    from dhub.submit import requested_read_workers

log = console_logger(__name__)


PARSER = stage_flags_parser(
    __doc__, "what the run is called, <group>/<name>, naming its model and results"
)
PARSER.add_argument(
    "--evaluate", action="store_true", help="evaluate the model once trained"
)


@handler()
def run_training(
    run_name: str,
    overrides: list[str] | None = None,
    evaluate: bool = False,
) -> None:
    """Train one run, log its last checkpoint, then evaluate it if asked.

    Args:
        run_name: What the run is called, which names the model it saves and the
            tracked run it logs to, the part before a slash grouping it.
        overrides: What to change in the configs, as dotted keys.
        evaluate: Whether to evaluate the checkpoint once trained.
    """
    config = load_config(overrides or [])
    build = published_dataset_build(config, config.dataset.build)
    model, device, layout = built_pretrained_model(config, build)
    workers = requested_read_workers(config, TRAINING)
    qualitative_tiles = {
        drawn.tile for drawn in config.evaluation.reconstruction.tiles.values()
    }
    tiles = sorted(set(build.read_observation_metadata()) - qualitative_tiles)
    training, validation = random_split(
        tiles, config.dataset.split, named_generator(config.dataset.seed, "split")
    )
    log.info("training on %s", device)
    run = start_logging(
        asdict(config),
        run_name,
        TRAINING,
        {
            "device": str(device),
            "parameters": sum(one.numel() for one in model.parameters()),
            "shapes": layout.shapes,
            "tiles": {"training": len(training), "validation": len(validation)},
        },
    )
    last = train(
        model,
        build,
        training,
        validation,
        layout,
        config.dataset,
        config.training,
        workers,
        device,
        run,
        asdict(config),
    )
    log_checkpoint(run, last, run_name)
    run.finish()
    if evaluate:
        run_evaluation.__wrapped__(run_name, overrides)


@hydra.main(config_path="../configs", config_name="scripts/train", version_base="1.3")
def main(composed: DictConfig) -> None:
    """Run the stage here or submit it, as its flags ask.

    Args:
        composed: Every section, overrides applied, checked before the stage runs.
    """
    run_stage(TRAINING, run_training, FLAGS)


if __name__ == "__main__":
    FLAGS = stripped_script_flags(PARSER)
    main()
