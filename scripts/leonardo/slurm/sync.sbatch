#!/bin/bash
# Syncs one job's offline runs to W&B on the free serial partition, which has internet,
# then removes the job's folder:
#   sbatch scripts/leonardo/slurm/sync.sbatch <job folder>
# submitted by submit.sh to start once the GPU job succeeds.
#SBATCH --partition=lrd_all_serial
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
set -euo pipefail
for run in "$1"/wandb/offline-run-*; do
    "$UV_PROJECT_ENVIRONMENT/bin/python" -c 'import sys; from pathlib import Path; from mars_multisensor_mae.logs.tracker import sync_offline_run; sync_offline_run(Path(sys.argv[1]))' "$run"
done
rm -rf "$1"
