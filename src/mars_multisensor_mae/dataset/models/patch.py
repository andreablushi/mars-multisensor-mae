"""The patches of one tile, where they sit, and how each one is cut."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from mars_multisensor_dataset.building.metadata.observation import ObservationMetadata


class PatchCoordinates(NamedTuple):
    """Where one instrument's patches over one tile sit, and how each was taken.

    Attributes:
        acquisition: The acquisition angles of each patch's observation, in degrees,
            or nothing. (N, A)
        position: The patch centre, east and north in metres, delay in rows. (N, 3)
        observation: Which of the tile's observations each patch is cut from. (N,)
        cell: Where each sits on its observation's grid of patches, per axis. (N, D)
    """

    acquisition: np.ndarray
    position: np.ndarray
    observation: np.ndarray
    cell: np.ndarray

    def nearest(self, centre: np.ndarray, budget: int) -> PatchCoordinates:
        """Return the patches nearest one ground spot.

        Args:
            centre: East and north of the spot, in metres. (2,)
            budget: The most patches kept.

        Returns:
            nearest: Their coordinates, in their stored order.
        """
        apart = np.hypot(*(self.position[:, :2] - centre).T)
        kept = np.sort(np.argsort(apart, kind="stable")[:budget])
        return PatchCoordinates(*(array[kept] for array in self))


class InstrumentPatches(NamedTuple):
    """One instrument's patches over one tile, as stored or as a model reads them.

    Attributes:
        values: The patches, as stored or normalised. (N, *P)
        measured: Whether each sample is a measurement, broadcasting over the values.
            (N, *P')
        condition: What each patch is conditioned on, flattened, or nothing. (N, C)
        coordinates: Where the patches sit.
    """

    values: np.ndarray
    measured: np.ndarray
    condition: np.ndarray
    coordinates: PatchCoordinates

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        """Return every array of the patches by its name, the coordinates' included."""
        held = self._asdict()
        return held | held.pop("coordinates")._asdict()


@dataclass(frozen=True, slots=True)
class TileSample:
    """Every instrument's patches over one tile or one crop of it.

    Attributes:
        instruments: Each instrument's patches, keyed as ODE names it.
    """

    instruments: dict[str, InstrumentPatches]


@dataclass(frozen=True, slots=True)
class PatchLayout:
    """How each instrument read is cut into patches, and the shape of one.

    Attributes:
        sizes: How far a patch of each instrument runs along each axis it is cut on,
            its keys the instruments read.
        shapes: The shape of one patch of each instrument.
        axes: What each axis of each instrument's values holds.
    """

    sizes: Mapping[str, Mapping[str, int]]
    shapes: Mapping[str, tuple[int, ...]]
    axes: Mapping[str, tuple[str, ...]]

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
        shapes, axes = {}, {}
        for name, size in sizes.items():
            row = next(rows[name][0] for rows in by_tile.values() if name in rows)
            axes[name] = tuple(row.axes)
            shapes[name] = tuple(
                size.get(holds, length)
                for length, holds in zip(row.shape, row.axes, strict=True)
            )
        return cls(sizes, shapes, axes)

    def resized(self, sizes: Mapping[str, Mapping[str, int]]) -> PatchLayout:
        """Return the layout cutting the same axes at other sizes.

        Args:
            sizes: Each instrument's patch size along each axis it is cut on.

        Returns:
            layout: The layout at those sizes, its uncut axes whole.
        """
        shapes = {
            name: tuple(
                sizes[name].get(holds, length)
                for length, holds in zip(shape, self.axes[name], strict=True)
            )
            for name, shape in self.shapes.items()
        }
        return PatchLayout({name: sizes[name] for name in shapes}, shapes, self.axes)

    def scaled(self, scales: Mapping[str, float]) -> PatchLayout:
        """Return the layout with each instrument's patch sizes multiplied by its scale.

        Args:
            scales: What each instrument's cut axes are multiplied by, rounded down to
                at least 1, an instrument left out kept.

        Returns:
            layout: The layout at the scaled sizes.
        """
        return self.resized(
            {
                name: {
                    holds: max(1, int(size * scales.get(name, 1.0)))
                    for holds, size in held.items()
                }
                for name, held in self.sizes.items()
            }
        )

    def only(self, instruments: Iterable[str]) -> PatchLayout:
        """Return the layout of some of the instruments alone.

        Args:
            instruments: The instruments kept.

        Returns:
            layout: Their sizes, shapes and axes alone.
        """
        kept = list(instruments)
        return PatchLayout(
            {name: self.sizes[name] for name in kept},
            {name: self.shapes[name] for name in kept},
            {name: self.axes[name] for name in kept},
        )
