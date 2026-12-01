"""Submitting on Leonardo: a job's tile readers, and the model a login node fetches."""

from __future__ import annotations

import argparse
import os

from huggingface_hub import hf_hub_download

from mars_multisensor_mae.configs.load import load_config
from mars_multisensor_mae.configs.paths import ARTIFACTS_ROOT
from mars_multisensor_mae.configs.schema import Config
from mars_multisensor_mae.evaluation.baselines import BASELINES, MOMOBaseline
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
    parsed = argparse.ArgumentParser(
        description="Download what an offline evaluation reads, on a login node."
    )
    parsed.add_argument(
        "stage", choices=["evaluate", "evaluate_baselines"], help="which evaluation"
    )
    parsed.add_argument("run_name", help="the evaluated run, or the baselines' group")
    parsed.add_argument(
        "--baseline", choices=list(BASELINES), help="the one baseline evaluated"
    )
    parsed.add_argument("overrides", nargs="*", help="what the evaluation changes")
    arguments = parsed.parse_intermixed_args()
    if arguments.stage == "evaluate":
        downloaded_artifact(arguments.run_name, ARTIFACTS_ROOT, "model")
    elif arguments.baseline in (None, MOMOBaseline.name):
        settings = load_config(arguments.overrides).evaluation.momo
        hf_hub_download(
            settings.repository,
            settings.checkpoint,
            local_dir=ARTIFACTS_ROOT / CHECKPOINT_FOLDER,
        )
