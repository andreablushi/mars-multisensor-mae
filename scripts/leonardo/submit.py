"""Submitting on Leonardo: a job's tile readers, and the model a login node fetches."""

from __future__ import annotations

import argparse
import os

from mars_multisensor_mae.architecture.load import trained_run
from mars_multisensor_mae.configs.paths import ARTIFACTS_ROOT
from mars_multisensor_mae.configs.schema import Config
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
        description="Download the model an offline evaluation reads, on a login node."
    )
    parsed.add_argument("run_name", help="what the evaluated run is called")
    run_name = parsed.parse_args().run_name
    if trained_run(run_name):
        downloaded_artifact(run_name, ARTIFACTS_ROOT, "model")
