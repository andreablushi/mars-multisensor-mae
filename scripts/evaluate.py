"""Evaluating one logged model: run here by default, or submitted with --dh."""

from __future__ import annotations

import os
from dataclasses import asdict

import hydra
import torch
from dhub.submit import run_stage, stage_flags_parser, stripped_script_flags
from digitalhub_runtime_python import handler
from omegaconf import DictConfig
from utils.models import built_pretrained_model

from mars_multisensor_mae.architecture.load import cross_sensor_mae_with_logged_weights
from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.configs.load import load_config, named_sample
from mars_multisensor_mae.configs.paths import ARTIFACTS_ROOT, results_directory
from mars_multisensor_mae.configs.schema import Config
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.evaluation.baselines import BASELINES
from mars_multisensor_mae.evaluation.baselines.momo import MOMOBaseline
from mars_multisensor_mae.evaluation.evaluate import evaluate
from mars_multisensor_mae.evaluation.reconstruct import evaluate_reconstruction
from mars_multisensor_mae.logs.evaluation import (
    EVALUATION,
    PART_STEPS,
    RECONSTRUCTION,
    kept_evaluation_values,
    log_kept_part,
)
from mars_multisensor_mae.logs.tracker import (
    console_logger,
    retire_run,
    start_logging,
    tracked_run,
)

if "SLURM_JOB_ID" in os.environ:
    from leonardo.store import published_dataset_build
    from leonardo.submit import requested_read_workers
else:
    from dhub.store import published_dataset_build
    from dhub.submit import requested_read_workers

log = console_logger(__name__)


PARSER = stage_flags_parser(
    __doc__, "the logged model evaluated, <group>/<name>, naming its results"
)
PARSER.add_argument(
    "--reconstruction",
    action="store_true",
    help="rebuild and draw the tiles alone; every part when not given",
)


@handler()
def run_evaluation(
    run_name: str,
    overrides: list[str] | None = None,
    reconstruction: bool = False,
) -> None:
    """Measure one logged model's latent space and rebuild some tiles.

    Args:
        run_name: What the run is called, which names the model read and the
            tracked run.
        overrides: What to change in the configs, as dotted keys.
        reconstruction: Whether to rebuild and draw the tiles alone, which rebuilds
            the model's evaluation run, the scores copied from the old one, which is
            then deleted.
    """
    config = load_config(overrides or [])
    build = published_dataset_build(config, config.evaluation.build)
    model, device, layout = built_pretrained_model(config, build)
    evaluate_model(config, build, run_name, model, device, layout, reconstruction)


def evaluate_model(
    config: Config,
    build: DatasetBuild,
    run_name: str,
    model: CrossSensorMAE | MOMOBaseline,
    device: torch.device,
    layout: PatchLayout,
    reconstruction: bool,
    baseline: str | None = None,
) -> None:
    """Measure one model's latent space and rebuild some tiles.

    Args:
        config: What the run reads and how it is measured.
        build: The build the labelled tiles are read from.
        run_name: What the run is called, which names the model read and the
            tracked run.
        model: The model as built, on its device.
        device: Where it runs.
        layout: How each instrument it reads is cut into patches.
        reconstruction: Whether to rebuild and draw the tiles alone, which rebuilds
            the run's evaluation run, the scores copied from the old one, which is
            then deleted.
        baseline: Which baseline the model is, as BASELINES names it, kept as built
            and run on its own parts; None for a logged model, its weights loaded.
    """
    whole = not reconstruction
    runs = set(PART_STEPS) if baseline is None else BASELINES[baseline].parts
    alone = {RECONSTRUCTION: reconstruction}
    if refused := [part for part, on in alone.items() if on and part not in runs]:
        raise ValueError(f"the {baseline} baseline cannot run {refused}")
    workers = requested_read_workers(config, EVALUATION)
    asked = [
        part
        for part, on in (
            (EVALUATION, whole),
            (RECONSTRUCTION, whole or reconstruction),
        )
        if on and part in runs
    ]
    old = None if whole else tracked_run(run_name, EVALUATION)
    kept = (
        {}
        if old is None
        else kept_evaluation_values(old, asked, results_directory(run_name, "kept"))
    )
    run = start_logging(
        asdict(config),
        run_name,
        EVALUATION,
        {"device": str(device), "baseline": baseline},
        spared=old and old.id,
    )
    log.info("evaluating %s on %s", run_name, device)
    if baseline is None:
        model = cross_sensor_mae_with_logged_weights(
            model, run, run_name, ARTIFACTS_ROOT
        )
    model = model.eval()
    if EVALUATION in kept:
        log_kept_part(run, *kept[EVALUATION], PART_STEPS[EVALUATION])
    if whole:
        rank_build = published_dataset_build(config, config.dataset.build)
        rank_tiles = named_sample(
            sorted(rank_build.read_observation_metadata()),
            config.evaluation.rank_tiles,
            config.dataset.seed,
            "rankme",
        )
        evaluate(
            model,
            build,
            layout,
            config.evaluation,
            rank_build,
            rank_tiles,
            config.dataset.budget,
            config.training.batch_size,
            config.dataset.seed,
            workers,
            device,
            run,
            run_name,
        )
    if RECONSTRUCTION in kept:
        log_kept_part(run, *kept[RECONSTRUCTION], PART_STEPS[RECONSTRUCTION])
    if RECONSTRUCTION in asked:
        evaluate_reconstruction(
            model,
            build,
            config.evaluation.reconstruction,
            layout,
            config.training.masking.mask_ratio,
            config.dataset.seed,
            device,
            run,
            run_name,
        )
    run.finish()
    if old is not None:
        retire_run(old, asked)


@hydra.main(
    config_path="../configs", config_name="scripts/evaluate", version_base="1.3"
)
def main(composed: DictConfig) -> None:
    """Run the stage here or submit it, as its flags ask.

    Args:
        composed: Every section, overrides applied, checked before the stage runs.
    """
    run_stage(EVALUATION, run_evaluation, FLAGS)


if __name__ == "__main__":
    FLAGS = stripped_script_flags(PARSER)
    main()
