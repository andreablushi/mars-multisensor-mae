"""Cutting the images of one tile into the patches a transformer reads."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from random import Random

import h5py
import numpy as np
from mars_multisensor_dataset.building.metadata.observation import ObservationMetadata
from mars_multisensor_dataset.building.models.observation import Observation

from mars_multisensor_mae.dataset.models.patch import (
    InstrumentPatches,
    PatchCoordinates,
    PatchLayout,
    TileSample,
)
from mars_multisensor_mae.dataset.store import DatasetBuild


def patch_coordinates(
    observations: Sequence[Observation],
    shape: Sequence[int],
    acquisition: Sequence[str],
) -> PatchCoordinates:
    """Return where every patch holding a measurement sits, no value read.

    Args:
        observations: The tile's observations of one instrument.
        shape: The shape of one patch.
        acquisition: The acquisition angles each patch carries, as the index names
            them.

    Returns:
        coordinates: The patches of each observation in turn, the last axis fastest.
    """
    held = []
    for at, observation in enumerate(observations):
        cell, position = observation.patch_coordinates(shape)
        taken = observation.metadata.acquisition
        angles = [getattr(taken, name) for name in acquisition]
        held.append(
            PatchCoordinates(
                acquisition=np.full((len(cell), len(angles)), angles, np.float32),
                position=position,
                observation=np.full(len(cell), at),
                cell=cell,
            )
        )
    return PatchCoordinates(*map(np.concatenate, zip(*held, strict=True)))


def read_patches(
    observations: Sequence[Observation],
    coordinates: PatchCoordinates,
    shape: Sequence[int],
) -> InstrumentPatches:
    """Return the patches at some coordinates, one window read per observation.

    Args:
        observations: The tile's observations of one instrument.
        coordinates: Where the patches sit.
        shape: The shape of one patch.

    Returns:
        patches: The patches as stored, in the order of their coordinates, which
            run observation by observation.
    """
    held = []
    for at in np.unique(coordinates.observation):
        cell = coordinates.cell[coordinates.observation == at]
        values, measured, clutter = observations[at].read_patches(cell, shape)
        # What the instrument is conditioned on, flattened
        condition = (
            np.empty((len(cell), 0), np.float32)
            if clutter is None
            else clutter.reshape(len(cell), -1)
        )
        held.append((values, measured, condition))
    read = (np.concatenate(arrays) for arrays in zip(*held, strict=True))
    return InstrumentPatches(*read, coordinates)


def drawn_ground_spot(
    coordinates: Iterable[PatchCoordinates], draw: Random
) -> np.ndarray:
    """Return one ground spot drawn among those any patch stands on.

    Args:
        coordinates: The patch coordinates of each instrument of one tile.
        draw: What draws the spot, each one as likely however many patches it holds.

    Returns:
        spot: East and north of the spot in metres. (2,)
    """
    spots = np.concatenate([held.position[:, :2] for held in coordinates])
    # A pair sorts as one complex number far faster than as a row
    single = np.unique(spots.view(np.complex64)).view(np.float32).reshape(-1, 2)
    return single[draw.randrange(len(single))]


def read_tile_sample(
    rows: Mapping[str, Sequence[ObservationMetadata]],
    build: DatasetBuild,
    layout: PatchLayout,
    budget: Mapping[str, int] | None = None,
    draw: Random | None = None,
) -> TileSample:
    """Return one tile's patches as stored, whole or the nearest to one drawn spot.

    Args:
        rows: The tile's index rows of each instrument, keyed as ODE names it.
        build: The published build the images are read from, some instruments from
            their own.
        layout: How each instrument is cut into patches.
        budget: How many patches of each instrument are kept, or None for all.
        draw: What draws the spot every instrument is cut around, under a budget.

    Returns:
        sample: Each instrument's patches holding a measurement.
    """
    (path,) = {one.path for name in layout.shapes for one in rows[name]}
    with ExitStack() as files:
        observations = {}
        for name in layout.shapes:
            source = build.builds.get(name, build)
            tile = files.enter_context(h5py.File(source.local_root(path) / path))
            observations[name] = [
                Observation.opened(one, tile, build.sharad_atmosphere_cropping)
                for one in rows[name]
            ]
        coordinates = {
            name: patch_coordinates(held, layout.shapes[name], build.acquisition[name])
            for name, held in observations.items()
        }
        if budget is not None:
            # The spot is one of the build's own instruments
            own = [
                held for name, held in coordinates.items() if name not in build.builds
            ]
            centre = drawn_ground_spot(own, draw)
            coordinates = {
                name: held.nearest(centre, budget[name])
                for name, held in coordinates.items()
            }
        return TileSample(
            {
                name: read_patches(observations[name], held, layout.shapes[name])
                for name, held in coordinates.items()
            }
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
    sample = read_tile_sample({name: rows}, build, layout.only([name]))
    patches = build.normalised_sample(sample).instruments[name]
    stats = build.read_stats()[name]
    spacing = np.array([row.sample_spacing_m for row in rows])
    return patches.arrays | {
        "clip": np.array(build.clips[name], dtype=float),
        "mean": np.array(stats["mean"], dtype=float),
        "std": np.array(stats["std"], dtype=float),
        "spacing": spacing[patches.coordinates.observation],
        "identifier": np.array([row.identifier for row in rows]),
    }
