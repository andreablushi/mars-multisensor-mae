"""Evaluating the baselines in place of a logged model: run here, or with --dh."""

from __future__ import annotations

import os

import hydra
from dhub.submit import run_stage, stage_flags_parser, stripped_script_flags
from digitalhub_runtime_python import handler
from evaluate import evaluate_model
from omegaconf import DictConfig
from utils.models import built_baseline

from mars_multisensor_mae.configs.load import load_config
from mars_multisensor_mae.evaluation.baselines import BASELINES
from mars_multisensor_mae.logs.evaluation import RECONSTRUCTION
from mars_multisensor_mae.logs.tracker import console_logger

if "SLURM_JOB_ID" in os.environ:
    from leonardo.store import published_dataset_build
else:
    from dhub.store import published_dataset_build

log = console_logger(__name__)

STAGE = "baselines"


PARSER = stage_flags_parser(
    __doc__, "the group the baselines' runs sit in, each run <group>/<baseline>"
)
PARSER.add_argument(
    "--reconstruction",
    action="store_true",
    help="rebuild and draw the tiles alone, for the baselines that can",
)
PARSER.add_argument(
    "--baseline",
    choices=list(BASELINES),
    help="the one baseline, every one when not given",
)


@handler()
def run_baseline_evaluation(
    run_name: str,
    overrides: list[str] | None = None,
    reconstruction: bool = False,
    baseline: str | None = None,
) -> None:
    """Measure every baseline, or one, as `scripts/evaluate.py` measures a model.

    Args:
        run_name: The group the baselines' runs sit in, each run <group>/<baseline>.
        overrides: What to change in the configs, as dotted keys.
        reconstruction: Whether to rebuild and draw the tiles alone, for the
            baselines that can.
        baseline: Which baseline alone, as BASELINES names it, every one when None.
    """
    config = load_config(overrides or [])
    build = published_dataset_build(config, config.evaluation.build)
    alone = {RECONSTRUCTION} if reconstruction else set()
    for name in [baseline] if baseline else BASELINES:
        if baseline is None and not alone <= BASELINES[name].parts:
            log.info("%s skipped: it cannot run %s", name, sorted(alone))
            continue
        chosen = built_baseline(config, build, name)
        evaluate_model(
            config,
            build,
            f"{run_name}/{name}",
            chosen.model,
            chosen.device,
            chosen.layout,
            reconstruction,
            name,
        )


@hydra.main(
    config_path="../configs",
    config_name="scripts/evaluate_baselines",
    version_base="1.3",
)
def main(composed: DictConfig) -> None:
    """Run the stage here or submit it, as its flags ask.

    Args:
        composed: Every section, overrides applied, checked before the stage runs.
    """
    run_stage(STAGE, run_baseline_evaluation, FLAGS)


if __name__ == "__main__":
    FLAGS = stripped_script_flags(PARSER)
    main()
