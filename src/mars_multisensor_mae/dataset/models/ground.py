"""The ground one instrument's patches stand on, placed before any value is read."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import reduce

import numpy as np
from mars_multisensor_dataset.building.common.layout import Axis
from mars_multisensor_dataset.building.common.tile_file import StoredImage
from mars_multisensor_dataset.building.metadata.observation import ObservationMetadata


def reduced_over_patches(
    join: np.ufunc, pixels: np.ndarray, lengths: Sequence[int]
) -> np.ndarray:
    """Return one value per whole patch, reduced from every pixel it holds.

    Args:
        join: What joins two pixels, such as np.add.
        pixels: One value per ground pixel.
        lengths: How far one patch runs along each ground axis.

    Returns:
        patches: One value per whole patch along every ground axis.
    """
    for axis, length in enumerate(lengths):
        whole = pixels.shape[axis] // length * length
        before = (slice(None),) * axis
        pixels = reduce(
            join, (pixels[(*before, slice(at, whole, length))] for at in range(length))
        )
    return pixels


@dataclass(frozen=True, slots=True)
class GroundPatches:
    """The ground patches of one instrument over one tile.

    Attributes:
        spots: Each centre's metres from the tile's, east plus north times i. (G,)
        observation: Which of the tile's images each is cut from. (G,)
        cell: Where each sits on its image's grid of patches, per ground axis. (G, D)
        first_row: The delay row the patches standing on it start at, 0 without
            delay. (G,)
        depth: How many patches stand on it along the delay, 1 without delay. (G,)
    """

    spots: np.ndarray
    observation: np.ndarray
    cell: np.ndarray
    first_row: np.ndarray
    depth: np.ndarray

    @classmethod
    def placed(
        cls,
        images: Sequence[StoredImage],
        records: Sequence[ObservationMetadata],
        shape: Sequence[int],
        atmosphere_cropping: bool,
    ) -> GroundPatches:
        """Return every ground patch of some images that holds a measured pixel.

        Args:
            images: The tile's images of one instrument, in an open file.
            records: Their index rows, in the same order.
            shape: The shape of one patch.
            atmosphere_cropping: Whether a sounder starts below its atmosphere.

        Returns:
            ground: The ground patches, each at the mean place of its pixels.
        """
        axes = records[0].axes
        lengths = [
            size
            for size, holds in zip(shape, axes, strict=True)
            if holds == Axis.GROUND
        ]
        placed = []
        for observation, (image, record) in enumerate(
            zip(images, records, strict=True)
        ):
            first_row = image.first_row_below_atmosphere if atmosphere_cropping else 0
            depth = 1
            if Axis.DELAY in axes:
                at = axes.index(Axis.DELAY)
                depth = (record.shape[at] - first_row) // shape[at]
            measured = reduced_over_patches(np.logical_or, image.measured[...], lengths)
            cell = np.argwhere(measured)
            east, north = (
                reduced_over_patches(np.add, metres[...], lengths)[measured]
                / np.prod(lengths)
                for metres in (image.east_m, image.north_m)
            )
            held = (observation, first_row, depth)
            placed.append(
                (east + 1j * north, cell, *(np.full(len(cell), one) for one in held))
            )
        spots, cell, observation, first_row, depth = map(
            np.concatenate, zip(*placed, strict=True)
        )
        return cls(spots, observation, cell, first_row, depth)

    def nearest(self, centre: complex, budget: int) -> GroundPatches:
        """Return the ground nearest one spot that holds a budget of patches.

        Args:
            centre: The spot, as the spots are written.
            budget: The most patches kept, over every ground patch together.

        Returns:
            ground: The nearest ground patches, the last one's depth cut to the budget.
        """
        apart = np.abs(self.spots - centre)
        order = np.arange(len(apart))
        if len(apart) > budget:
            order = np.argpartition(apart, budget)[:budget]
        order = order[np.argsort(apart[order], kind="stable")]
        before = np.cumsum(self.depth[order]) - self.depth[order]
        kept = order[before < budget]
        return GroundPatches(
            self.spots[kept],
            self.observation[kept],
            self.cell[kept],
            self.first_row[kept],
            np.minimum(self.depth[kept], budget - before[before < budget]),
        )

    def standing_cells(self, axes: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return every patch standing on the ground, the shallowest of each first.

        Args:
            axes: What each axis of the instrument's values holds.

        Returns:
            standing: Which ground patch each stands on. (N,)
            cell: Where each sits on its image's grid of patches, per axis. (N, A)
        """
        standing = np.repeat(np.arange(len(self.depth)), self.depth)
        level = np.arange(len(standing)) - np.repeat(
            np.cumsum(self.depth) - self.depth, self.depth
        )
        cell = np.zeros((len(standing), len(axes)), int)
        cell[:, [holds == Axis.GROUND for holds in axes]] = self.cell[standing]
        if Axis.DELAY in axes:
            cell[:, axes.index(Axis.DELAY)] = level
        return standing, cell
