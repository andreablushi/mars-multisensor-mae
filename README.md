# Multi-Sensor Masked Autoencoder for Mars

A multimodal, multisensor masked autoencoder for Mars remote sensing, trained on the tiles of
[mars-multisensor-dataset](https://github.com/andreablushi/mars-multisensor-dataset).

## Setup

```bash
git clone https://github.com/andreablushi/mars-multisensor-dataset ../mars-multisensor-dataset
git clone https://github.com/andreablushi/mars-multisensor-benchmark ../mars-multisensor-benchmark
uv sync --group digitalhub
cp .env.example .env                           # then fill it in
git config core.hooksPath .githooks            # ruff runs before a push
```

## Run here or on DigitalHub

```bash
uv run python scripts/train.py <group>/<name> [key=value ...]                 # here
uv run python scripts/train.py --dh --ref main --evaluate <group>/<name>      # on DigitalHub
uv run python scripts/evaluate.py --dh --ref main <group>/<name>              # evaluate a logged model
uv run python scripts/evaluate.py --dh --ref main --lavaflow <group>/<name>   # one part alone
```

- The run name names the W&B run and its model `model-<group>.<name>`; `random` evaluates untrained weights.
- Overrides are dotted keys over `configs/`, such as `training.batch_size=64`.
- DigitalHub needs `dhcli register <endpoint>` and `dhcli login` once, and the project secrets
  `DHCORE_PERSONAL_ACCESS_TOKEN`, `WANDB_ENTITY`, `WANDB_PROJECT`, `WANDB_API_KEY`.

## Run on Leonardo

Once, on a login node, beside the three clones and a `.env` holding `SBATCH_ACCOUNT` and the W&B keys:

```bash
export UV_PYTHON=3.13 UV_CACHE_DIR=$WORK/uv/cache UV_PYTHON_INSTALL_DIR=$WORK/uv/python
export VIRTUAL_ENV=$WORK/envs/mars-multisensor-mae
rm -rf "$VIRTUAL_ENV" && uv venv "$VIRTUAL_ENV"
uv pip install -r requirements.txt
uv pip install --no-deps -e . -e ../mars-multisensor-dataset -e ../mars-multisensor-benchmark
```

Rebuild it after a pull that changes `requirements.txt`. Each build sent to `$WORK/dataset` keeps
its cut tiles on `$FAST`, linked once:

```bash
mkdir -p $FAST/ready/<build> && ln -s $FAST/ready/<build> $WORK/dataset/<build>/ready
```

Then submit from the repo:

```bash
scripts/leonardo/slurm/submit.sh train <group>/<name> [--evaluate] [key=value ...]
scripts/leonardo/slurm/submit.sh evaluate <group>/<name> [key=value ...]
squeue --me                                    # the GPU job, then its W&B sync
```

- Jobs run offline; the sync job uploads their runs to W&B once the GPU job succeeds.
- The first job of a new patch setup cuts its tiles as it reads them; later jobs reuse them.
- A part asked alone (`--reconstruction`, `--lavaflow`) runs on DigitalHub only.
- SLURM logs are in `$WORK/logs`.

## Requirements

Jobs install `requirements.txt`. Export it again whenever `uv.lock` changes:

```bash
uv export --no-hashes --no-dev --group digitalhub --no-emit-project --no-sources -o requirements.txt
uv lock
```
