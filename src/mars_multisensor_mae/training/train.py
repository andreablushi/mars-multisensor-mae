"""Training the model over one split for a fixed schedule, checking it on another."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from itertools import chain, repeat
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from wandb.sdk.wandb_run import Run

from mars_multisensor_mae.architecture.mae import CrossSensorMAE
from mars_multisensor_mae.configs.load import mask_generators
from mars_multisensor_mae.configs.paths import checkpoint_path
from mars_multisensor_mae.configs.schema import DatasetConfig, TrainingConfig
from mars_multisensor_mae.dataset.loader import tile_loader
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild
from mars_multisensor_mae.logs.tracker import (
    TRAIN,
    VALIDATION,
    console_logger,
    log_terms,
)
from mars_multisensor_mae.training.optimizer import optimizer_and_schedule
from mars_multisensor_mae.training.step import batch_step
from mars_multisensor_mae.training.validate import validation_terms

log = console_logger(__name__)

RECOMPILE_LIMIT = 64


def train(
    model: CrossSensorMAE,
    build: DatasetBuild,
    training: Sequence[str],
    validation: Sequence[str],
    layout: PatchLayout,
    dataset_config: DatasetConfig,
    training_config: TrainingConfig,
    workers: int,
    device: torch.device,
    run: Run,
    config: Mapping[str, object],
) -> Path:
    """Return where the last checkpoint was written, after training the model.

    Args:
        model: The model, already on the device.
        build: The build the tiles are read from.
        training: The training tiles.
        validation: The validation tiles.
        layout: How each instrument is cut into patches, and the shape the model
            reads one in, at which validation reads.
        dataset_config: Each tile's budget and its scale, and the seed fixing the
            masks, the order and the validation cuts.
        training_config: The schedule, the optimizer, the patch scales, the masking
            and MIM, and how the model is checkpointed and compiled.
        workers: How many processes read tiles beside the training.
        device: Where the model runs.
        run: The tracked run every metric is logged to.
        config: The run's whole config, saved beside the weights.

    Returns:
        last: The checkpoint the run ended on.

    Raises:
        ValueError: When the model is compiled with its activations checkpointed.
    """
    seed = training_config.seed
    num_epochs, steps_per_epoch = (
        training_config.num_epochs,
        training_config.steps_per_epoch,
    )
    compiled = training_config.compile
    activation_checkpointing = training_config.activation_checkpointing
    decoder_checkpointing = training_config.decoder_checkpointing
    if compiled and (activation_checkpointing or decoder_checkpointing):
        raise ValueError("a compiled model needs every checkpointing off")
    for encoder in model.encoders.values():
        encoder.checkpointed = activation_checkpointing
    for decoder in model.decoders.values():
        decoder.checkpointed = decoder_checkpointing
    if compiled:
        torch._dynamo.config.recompile_limit = RECOMPILE_LIMIT
    stepped = torch.compile(model, dynamic=True) if compiled else model
    training, validation = (
        tile_loader(
            build,
            tiles,
            layout,
            dataset_config.budget,
            dataset_config.budget_scale,
            dataset_config.seed,
            training_config.batch_size,
            workers,
            shuffled,
            patch_scales=scales,
            normalised=False,
        )
        for tiles, shuffled, scales in (
            (training, True, training_config.patch_scales),
            (validation, False, (1.0,)),
        )
    )
    num_steps = num_epochs * steps_per_epoch
    optimizer, scheduler = optimizer_and_schedule(model, training_config, num_steps)
    scaler = torch.amp.GradScaler(device.type)
    generators = mask_generators(model.encoders, seed, device)
    started = time.perf_counter()
    batches = chain.from_iterable(repeat(training))
    for epoch in range(num_epochs):
        model.train()
        for step in range(
            epoch * steps_per_epoch + 1, (epoch + 1) * steps_per_epoch + 1
        ):
            batch, identities = next(batches)
            optimizer.zero_grad()
            terms = batch_step(
                stepped, batch, build, training_config, generators, device
            )
            scaler.scale(terms["loss"]).backward()
            scaler.unscale_(optimizer)
            # Stabilize training against exploding gradients
            norm = clip_grad_norm_(model.parameters(), training_config.max_grad_norm)
            if not scaler.is_enabled() and not torch.isfinite(norm):
                raise FloatingPointError(
                    f"step {step} has a non-finite gradient: {identities}"
                )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            log_terms(run, step, TRAIN, terms | {"grad_norm": norm})
        model.eval()
        metrics = validation_terms(
            model,
            validation,
            build,
            training_config,
            mask_generators(model.encoders, seed, device),
            device,
        )
        log_terms(run, step, VALIDATION, metrics)
        log.info("step %d validation loss %.4f", step, metrics["loss"])
    last = checkpoint_path(training_config.checkpoints, "last")
    last.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "step": num_steps,
            "config": dict(config),
        },
        last,
    )
    run.summary.update(
        {"steps": num_steps, "run_seconds": time.perf_counter() - started}
    )
    return last
