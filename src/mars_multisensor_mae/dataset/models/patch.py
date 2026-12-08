"""One instrument's patches over a tile as arrays, and how each one is cut."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from mars_multisensor_dataset.building.metadata.observation import ObservationMetadata


class InstrumentPatches(NamedTuple):
    """One instrument's patches over one tile, as stored or as a model reads them.

    Attributes:
        values: The patches, as stored or normalised. (N, *P)
        measured: Whether each sample is a measurement, broadcasting over the values.
            (N, *P')
        condition: What each patch is conditioned on, flattened, or nothing. (N, C)
        acquisition: The acquisition angles of each patch's observation, in degrees,
            or nothing. (N, A)
        position: The patch centre, east and north in metres, delay in rows. (N, 3)
        observation: Which of the tile's observations each patch is cut from. (N,)
        cell: Where each sits on its observation's grid of patches, per axis. (N, A)
    """

    values: np.ndarray
    measured: np.ndarray
    condition: np.ndarray
    acquisition: np.ndarray
    position: np.ndarray
    observation: np.ndarray
    cell: np.ndarray


@dataclass(frozen=True, slots=True)
class PatchLayout:
    """How each instrument read is cut into patches, and the shape the model reads.

    Attributes:
        sizes: How far a patch of each instrument runs along each axis it is cut on,
            its keys the instruments read.
        shapes: The shape of one patch of each instrument as the model reads it.
    """

    sizes: Mapping[str, Mapping[str, int]]
    shapes: Mapping[str, tuple[int, ...]]

    @classmethod
    def from_index(
        cls,
        by_tile: Mapping[str, Mapping[str, Sequence[ObservationMetadata]]],
        sizes: Mapping[str, Mapping[str, int]],
    ) -> PatchLayout:
        """Return the layout the index settles, an axis a size omits taken whole.

        Args:
            by_tile: The index rows of each instrument of each tile.
            sizes: How far a patch of each instrument runs along each axis it is cut
                on.

        Returns:
            layout: The sizes, and the shape of one patch of each instrument.
        """
        shapes = {}
        for name, size in sizes.items():
            row = next(rows[name][0] for rows in by_tile.values() if name in rows)
            shapes[name] = tuple(
                size.get(holds, length)
                for length, holds in zip(row.shape, row.axes, strict=True)
            )
        return cls(sizes, shapes)

    def only(self, instruments: Iterable[str]) -> PatchLayout:
        """Return the layout of some of the instruments alone.

        Args:
            instruments: The instruments kept.

        Returns:
            layout: Their sizes and shapes alone.
        """
        kept = list(instruments)
        return PatchLayout(
            {name: self.sizes[name] for name in kept},
            {name: self.shapes[name] for name in kept},
        )
