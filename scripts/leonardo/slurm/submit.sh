#!/bin/bash
# Submits one stage from a Leonardo login node:
#   scripts/leonardo/slurm/submit.sh <train|evaluate> --run-name <group>/<name> [--evaluate] [key=value ...]
#   scripts/leonardo/slurm/submit.sh evaluate_baselines --run-name <group> [--baseline x] [key=value ...]
# Downloads here the model an evaluation reads, or MOMO's checkpoint, queues the offline GPU job, then the
# sync job on lrd_all_serial once it succeeds. Everything the jobs write sits in one
# folder under $WORK/jobs, removed by the sync; SLURM logs go to $WORK/logs.
set -euo pipefail
cd "$(dirname "$0")/../../.."
set -a
source .env
set +a
stage=$1
run_name=$(printf '%s\n' "${@:2}" | sed -n -e 's/^--run-name=//p' -e '/^--run-name$/{n;p;}')
test -n "$run_name" -a -f "scripts/leonardo/slurm/$stage.sbatch"
if [[ " ${*:2} " == *" --reconstruction "* ]]; then
    echo "a part asked alone reopens the W&B evaluation run, which no offline job can" >&2
    exit 1
fi
mkdir -p "$WORK/jobs" "$WORK/logs"
export UV_PROJECT_ENVIRONMENT=$WORK/envs/mars-multisensor-mae
flat=${run_name//\//.}
MAE_OUTPUT_ROOT=$(mktemp -d "$WORK/jobs/$flat.XXXXXX")
export MAE_OUTPUT_ROOT
export WANDB_DIR=$MAE_OUTPUT_ROOT
export WANDB_DATA_DIR=$MAE_OUTPUT_ROOT/wandb-data
export WANDB_CACHE_DIR=$MAE_OUTPUT_ROOT/wandb-cache
trap 'rm -rf "$MAE_OUTPUT_ROOT"' ERR
if [[ $stage == evaluate* ]]; then
    "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/leonardo/submit.py "$stage" "${@:2}"
fi
logs=$WORK/logs/%x-%j.out
job=$(sbatch --parsable --job-name="$stage-$flat" --output="$logs" "scripts/leonardo/slurm/$stage.sbatch" "${@:2}")
trap - ERR
sync=$(sbatch --parsable --job-name="sync-$flat" --output="$logs" --dependency="afterok:$job" --kill-on-invalid-dep=yes scripts/leonardo/slurm/sync.sbatch "$MAE_OUTPUT_ROOT")
echo "$stage $job, sync $sync, folder $MAE_OUTPUT_ROOT"
