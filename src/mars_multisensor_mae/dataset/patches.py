"""Reading the patches of one tile, straight out of the images its file holds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from random import Random

import h5py
import numpy as np
from mars_multisensor_dataset.building.common.layout import Axis
from mars_multisensor_dataset.building.common.tile_file import (
    StoredImage,
    image_group_name,
)
from mars_multisensor_dataset.building.configs import sharad
from mars_multisensor_dataset.building.metadata.observation import ObservationMetadata

from mars_multisensor_mae.dataset.models.ground import GroundPatches
from mars_multisensor_mae.dataset.models.patch import InstrumentPatches, PatchLayout
from mars_multisensor_mae.dataset.store import DatasetBuild


def read_tile_patches(
    rows: Mapping[str, Sequence[ObservationMetadata]],
    build: DatasetBuild,
    layout: PatchLayout,
    budget: Mapping[str, int] | None = None,
    draw: Random | None = None,
) -> dict[str, InstrumentPatches]:
    """Return one tile's patches as stored, whole or the nearest to one drawn spot.

    Args:
        rows: The tile's index rows of each instrument, keyed as ODE names it.
        build: The published build the images are read from.
        layout: How each instrument is cut into patches.
        budget: How many patches of each instrument are kept, or None for all.
        draw: What draws the spot every instrument is cut around, under a budget.

    Returns:
        patches: Each instrument's patches holding a measurement.
    """
    records = {name: rows[name] for name in layout.shapes}
    (path,) = {one.path for held in records.values() for one in held}
    with h5py.File(build.local_root(path) / path) as tile:
        images = {
            name: [
                StoredImage(tile[image_group_name(name, one.identifier)])
                for one in held
            ]
            for name, held in records.items()
        }
        ground = {
            name: GroundPatches.placed(
                held,
                records[name],
                layout.shapes[name],
                build.sharad_atmosphere_cropping,
            )
            for name, held in images.items()
        }
        if budget is not None:
            # One patch spot of any instrument is the centre all are cut around
            spots = np.unique(np.concatenate([one.spots for one in ground.values()]))
            centre = spots[draw.randrange(len(spots))]
            ground = {
                name: held.nearest(centre, budget[name])
                for name, held in ground.items()
            }
        return {
            name: read_ground_patches(
                images[name],
                records[name],
                held,
                layout.shapes[name],
                build.acquisition[name],
            )
            for name, held in ground.items()
        }


def split_patches(pixels: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Return a window of whole patches split into them.

    Args:
        pixels: The window, a whole number of patches along every axis.
        shape: The shape of one patch.

    Returns:
        patches: The patches' grid, then the shape of one patch.
    """
    counts = [size // length for size, length in zip(pixels.shape, shape, strict=True)]
    split = [size for pair in zip(counts, shape, strict=True) for size in pair]
    axes = len(counts)
    return pixels.reshape(split).transpose(
        *range(0, 2 * axes, 2), *range(1, 2 * axes, 2)
    )


def read_ground_patches(
    images: Sequence[StoredImage],
    records: Sequence[ObservationMetadata],
    ground: GroundPatches,
    shape: Sequence[int],
    acquisition: Sequence[str],
) -> InstrumentPatches:
    """Return the patches standing on some ground, one window read per image.

    Args:
        images: The tile's images of one instrument, in an open file.
        records: Their index rows, in the same order.
        ground: The ground patches read, with how many stand on each.
        shape: The shape of one patch.
        acquisition: The acquisition angles each patch carries, as the index names
            them.

    Returns:
        patches: The patches as stored, in the order of their ground.
    """
    axes = records[0].axes
    grounded = [at for at, holds in enumerate(axes) if holds == Axis.GROUND]
    standing, cell = ground.standing_cells(axes)
    observation, first = ground.observation[standing], ground.first_row[standing]
    count = len(cell)
    sounder = Axis.DELAY in axes
    delay = axes.index(Axis.DELAY) if sounder else None
    values = np.empty((count, *shape), images[0].values.dtype)
    condition = (
        np.empty((count, np.prod(shape)), values.dtype)
        if sounder
        else np.empty((count, 0), np.float32)
    )
    measured = np.empty(
        (count, *(shape[at] if at in grounded else 1 for at in range(len(axes)))), bool
    )
    angles = np.empty((count, len(acquisition)), np.float32)
    for one in np.unique(observation):
        image, mine = images[one], np.flatnonzero(observation == one)
        low, high = cell[mine].min(0), cell[mine].max(0) + 1
        start, stop = low * shape, high * shape
        if sounder:
            start[delay] += first[mine[0]]
            stop[delay] += first[mine[0]]
        window = tuple(map(slice, start, stop))
        at = tuple((cell[mine] - low).T)
        values[mine] = split_patches(image.values[window], shape)[at]
        if sounder:
            clutter = split_patches(image.clutter[window], shape)[at]
            condition[mine] = clutter.reshape(len(mine), -1)
        held = split_patches(
            image.measured[tuple(window[axis] for axis in grounded)],
            [shape[axis] for axis in grounded],
        )
        measured[mine] = held[tuple(at[axis] for axis in grounded)].reshape(
            -1, *measured.shape[1:]
        )
        angles[mine] = [getattr(records[one].acquisition, name) for name in acquisition]
    spots = ground.spots[standing]
    # Every ground patch sits at the areoid row, so delay only places a sounder
    rows = (
        first + (cell[:, delay] + 0.5) * shape[delay]
        if sounder
        else np.full(count, sharad.AREOID_ROW)
    )
    return InstrumentPatches(
        values=values,
        measured=measured,
        condition=condition,
        acquisition=angles,
        position=np.column_stack([spots.real, spots.imag, rows]).astype(np.float32),
        observation=observation,
        cell=cell,
    )


def drawn_arrays(
    build: DatasetBuild,
    name: str,
    rows: Sequence[ObservationMetadata],
    layout: PatchLayout,
) -> dict[str, np.ndarray]:
    """Return some observations of one instrument as the arrays drawn.

    Args:
        build: The build they are read from.
        name: The instrument, as ODE names it.
        rows: The observations' index rows, all of one tile, in the order they are
            laid.
        layout: How each instrument is cut into patches, the instrument among them.

    Returns:
        arrays: Their patches as InstrumentPatches names them, "observation" counted
            over the rows, plus the z-scores' "clip", "mean" and "std", "spacing" and
            "identifier".
    """
    read = read_tile_patches({name: rows}, build, layout.only([name]))
    patches = build.normalised_patches(read)[name]
    stats = build.read_stats()[name]
    spacing = np.array([row.sample_spacing_m for row in rows])
    return patches._asdict() | {
        "clip": np.array(build.clips[name], dtype=float),
        "mean": np.array(stats["mean"], dtype=float),
        "std": np.array(stats["std"], dtype=float),
        "spacing": spacing[patches.observation],
        "identifier": np.array([row.identifier for row in rows]),
    }
