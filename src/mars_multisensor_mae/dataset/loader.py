"""The loaders reading a build's tiles in batches."""

from __future__ import annotations

import gc
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from mars_multisensor_mae.architecture.models.tokens import Tokens
from mars_multisensor_mae.configs.load import named_generator
from mars_multisensor_mae.dataset.models.patch import PatchLayout, TileSample
from mars_multisensor_mae.dataset.patches import read_tile_sample
from mars_multisensor_mae.dataset.store import DatasetBuild


def padded_tokens(samples: Sequence[TileSample]) -> dict[str, Tokens]:
    """Return every instrument's patches over some tiles, padded to one count.

    Args:
        samples: Each tile's patches.

    Returns:
        batch: Each instrument's patches over the tiles, keyed as ODE names it.
    """
    batch = {}
    # Pad each instrument's patches across the batch's tiles
    for name in samples[0].instruments:
        # Every array a model reads padded with zeros to the most patches any tile has
        padded = {
            key: pad_sequence(
                [torch.as_tensor(one.instruments[name].arrays[key]) for one in samples],
                batch_first=True,
            )
            for key in Tokens._fields
        }
        batch[name] = Tokens(**padded)
    return batch


def read_tile_batch(
    identities: Sequence[str],
    build: DatasetBuild,
    layout: PatchLayout,
    budget: Mapping[str, int] | None,
    scale: float,
    seed: int | None,
    patch_scales: Mapping[str, Sequence[float]] | None = None,
    normalised: bool = True,
) -> tuple[dict[str, Tokens], list[str]]:
    """Return one batch of tiles, each instrument at one patch size, cut to the budget.

    Args:
        identities: The tiles of the batch.
        build: The build the tiles are read from.
        layout: How each instrument is cut into patches, and the shape the model
            reads one in.
        budget: How many patches of each instrument a tile keeps, or None to
            read it whole.
        scale: The most the budget is multiplied by, drawn once per batch from 1.
        seed: What fixes each tile's centre, or None to draw a new one each read.
        patch_scales: What each instrument's patch sizes are multiplied by, one drawn
            per batch for each, or None to keep them.
        normalised: Whether the patches are normalised here, or left as stored.

    Returns:
        batch: Each instrument's patches over the batch, keyed as ODE names it.
        identities: The tile each read belongs to, in the batch's own order.
    """
    if budget is not None:
        factor = random.uniform(1.0, scale)
        budget = {name: round(count * factor) for name, count in budget.items()}
    if patch_scales is not None:
        layout = layout.scaled(
            {
                name: scales[int(torch.randint(len(scales), ()))]
                if len(scales) > 1
                else scales[0]
                for name, scales in patch_scales.items()
            }
        )
    by_tile, samples = build.read_observation_metadata(), []
    for identity in identities:
        draw = random.Random(random.random() if seed is None else f"{seed}/{identity}")
        sample = read_tile_sample(by_tile[identity], build, layout, budget, draw)
        samples.append(build.normalised_sample(sample) if normalised else sample)
    return padded_tokens(samples), list(identities)


def tile_loader(
    build: DatasetBuild,
    tiles: Iterable[str],
    layout: PatchLayout,
    budget: Mapping[str, int] | None,
    budget_scale: float,
    seed: int,
    batch_size: int,
    workers: int,
    training: bool,
    drop_last: bool = False,
    patch_scales: Mapping[str, Sequence[float]] | None = None,
    normalised: bool = True,
    read_batch: Callable[..., tuple] | None = None,
) -> DataLoader:
    """Return some tiles of a build in batches, their patches cut as they are read.

    Args:
        build: The build the tiles are read from.
        tiles: The tiles.
        layout: How each instrument is cut into patches, and the shape the model
            reads one in.
        budget: How many patches of each instrument a tile keeps, or None for all.
        budget_scale: The most a training batch's budget is multiplied by.
        seed: What fixes the order, the readers' own draws and each fixed cut.
        batch_size: How many tiles one batch holds.
        workers: How many processes read tiles beside the model.
        training: Whether the tiles are shuffled, scaled and cut anew every pass.
        drop_last: Whether a last batch short of batch_size is left out.
        patch_scales: What each instrument's patch sizes are multiplied by, one drawn
            per batch for each, or None to keep them.
        normalised: Whether the readers normalise the patches, or leave them stored.
        read_batch: What reads one batch from its tiles, the build, the layout and
            the budget, in place of one budget cut a tile, or None.

    Returns:
        loader: The tiles in batches, as the batch reader hands them.
    """
    gc.freeze()
    return DataLoader(
        list(tiles),
        batch_size=batch_size,
        shuffle=training,
        drop_last=drop_last,
        num_workers=workers,
        persistent_workers=workers > 0,
        prefetch_factor=1 if workers else None,
        pin_memory=True,
        generator=named_generator(
            seed, "loader/train" if training else "loader/validation"
        ),
        collate_fn=partial(read_batch, build=build, layout=layout, budget=budget)
        if read_batch
        else partial(
            read_tile_batch,
            build=build,
            layout=layout,
            budget=budget,
            scale=budget_scale if training else 1.0,
            seed=None if training else seed,
            patch_scales=patch_scales,
            normalised=normalised,
        ),
    )
