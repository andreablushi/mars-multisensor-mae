"""Submitting on Leonardo: a job's tile readers, and the model a login node fetches."""

from __future__ import annotations

import os
import sys
from argparse import ArgumentParser

from huggingface_hub import hf_hub_download
from hydra import compose, initialize_config_dir

from mars_multisensor_mae.configs.paths import ARTIFACTS_ROOT, CONFIGS_ROOT
from mars_multisensor_mae.configs.schema import Config
from mars_multisensor_mae.evaluation.baselines import MOMOBaseline
from mars_multisensor_mae.evaluation.baselines.momo import CHECKPOINT_FOLDER
from mars_multisensor_mae.logs.tracker import downloaded_artifact


def requested_read_workers(config: Config, stage: str) -> int:
    """Return how many processes read tiles beside a stage in a SLURM job.

    Args:
        config: The run's config.
        stage: Which stage.

    Returns:
        workers: Twice the cores SLURM gave the job.
    """
    return 2 * int(os.environ["SLURM_CPUS_PER_TASK"])


if __name__ == "__main__":
    stage = sys.argv[1]
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--baseline")
    flags, rest = parser.parse_known_args(sys.argv[2:])
    overrides = [one for one in rest if not one.startswith("--")]
    with initialize_config_dir(str(CONFIGS_ROOT), version_base="1.3"):
        composed = compose(f"scripts/{stage}", overrides=overrides)
    if stage == "evaluate":
        downloaded_artifact(flags.run_name, ARTIFACTS_ROOT, "model")
    elif flags.baseline in (None, MOMOBaseline.name):
        settings = composed.evaluation.momo
        hf_hub_download(
            settings.repository,
            settings.checkpoint,
            local_dir=ARTIFACTS_ROOT / CHECKPOINT_FOLDER,
        )
