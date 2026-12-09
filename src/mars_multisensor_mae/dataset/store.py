"""The published build of the dataset, and what its objects hold."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from mars_multisensor_dataset.analysis import paths as labelled
from mars_multisensor_dataset.analysis.ground_truth.nomenclature.catalogue import LABELS
from mars_multisensor_dataset.analysis.ground_truth.nomenclature.models.label import (
    Label,
)
from mars_multisensor_dataset.building import paths as built
from mars_multisensor_dataset.building.common.normalize import CLUTTER
from mars_multisensor_dataset.building.metadata.dataset import read_normalization
from mars_multisensor_dataset.building.metadata.index import read_observation_metadata
from mars_multisensor_dataset.building.metadata.observation import ObservationMetadata
from mars_multisensor_dataset.building.preprocessing.crism.correction import (
    centre_wavelengths,
)
from mars_multisensor_dataset.common.disk import parquet
from mars_multisensor_dataset.common.disk.files import atomic_path
from torch import Tensor

from mars_multisensor_mae.dataset.models.patch import TileSample


@dataclass(slots=True)
class DatasetBuild:
    """One published build of the dataset, read one object at a time.

    Attributes:
        root: Where the build sits on this machine.
        fetch: How one object is brought down when the root holds none of it.
        clips: The low and high each instrument's normalised values are clipped to,
            None leaving a side open.
        sharad_atmosphere_cropping: Whether SHARAD is cropped to the rows below its
            atmosphere before it is patched.
        acquisition: The acquisition angles each instrument's patches carry, as the
            index names them, none when the run reads no angles.
        records: The rows of each sensor of each tile, once the index is read, else
            None.
        stats: The constants of each instrument, once the manifest is read, else
            None.
        builds: The build some instruments are read from instead, keyed by
            instrument.
    """

    root: Path
    fetch: Callable[[str], bytes]
    clips: Mapping[str, Sequence[float | None]]
    sharad_atmosphere_cropping: bool
    acquisition: Mapping[str, Sequence[str]]
    records: dict[str, dict[str, list[ObservationMetadata]]] | None = None
    stats: dict[str, dict[str, Any]] | None = None
    builds: dict[str, DatasetBuild] = field(default_factory=dict)

    def local_root(self, name: str) -> Path:
        """Return the build root, the named object fetched onto it when missing.

        Args:
            name: The object the dataset repository's own readers open there.

        Returns:
            root: The build root, holding the object.
        """
        held = self.root / name
        if not held.is_file():
            with atomic_path(held) as written:
                written.write_bytes(self.fetch(name))
        return self.root

    def read_observation_metadata(
        self,
    ) -> dict[str, dict[str, list[ObservationMetadata]]]:
        """Return the observations of each tile, by the instrument that took them.

        Returns:
            records: The rows of each sensor of each tile, keyed by tile, some
                instruments' from their own build and a tile it lacks left out.
        """
        if self.records is None:
            root = self.local_root(built.OBSERVATION_METADATA_NAME)
            standing = defaultdict(lambda: defaultdict(list))
            for one in read_observation_metadata(root):
                standing[one.tile][one.instrument].append(one)
            records = {tile: dict(rows) for tile, rows in standing.items()}
            for name, other in self.builds.items():
                held = other.read_observation_metadata()
                records = {
                    tile: rows | {name: held[tile][name]}
                    for tile, rows in records.items()
                    if name in held.get(tile, {})
                }
            self.records = records
        return self.records

    def read_stats(self) -> dict[str, dict[str, Any]]:
        """Return the constants each instrument is normalised by, read once.

        Returns:
            stats: The constants of each instrument, per band where it has bands.
        """
        if self.stats is None:
            self.stats = read_normalization(
                self.local_root(built.DATASET_MANIFEST_NAME)
            )
        return self.stats | {
            name: other.read_stats()[name] for name, other in self.builds.items()
        }

    def read_label_by_tile(self) -> dict[str, str]:
        """Return the class the feature catalogue gave every tile the draw took.

        Returns:
            classes: The class each tile earned, keyed by the tile it was drawn for.
        """
        held = self.local_root(labelled.LABELS_NAME) / labelled.LABELS_NAME
        return {one.tile: one.label for one in parquet.read_rows(Label, LABELS, held)}

    def z_scores(self, name: str, stored: Tensor) -> Tensor:
        """Return some stored values in single precision, z-scored on one's constants.

        Args:
            name: Whose constants, an instrument's or the cluttergram's.
            stored: The values, the last axis the bands where it has bands.

        Returns:
            scores: The z-scores.
        """
        mean, std = (
            torch.tensor(
                self.read_stats()[name][key], dtype=torch.float32, device=stored.device
            )
            for key in ("mean", "std")
        )
        return (stored.float() - mean) / std

    def normalised_patches(
        self, name: str, values: Tensor, measured: Tensor, condition: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return one instrument's stored patches as a model reads them, z-scored.

        Args:
            name: The instrument, as ODE names it.
            values: The patches as stored, padded or not. (..., *P)
            measured: Whether each sample is a measurement. (..., *P')
            condition: What each patch is conditioned on, flattened. (..., C)

        Returns:
            values: The values clipped in single precision, per band constants along
                the last axis, zero over padding and CRISM's unmeasured pixels.
            condition: The same of the condition, zero where unmeasured.
        """
        low, high = self.clips[name]
        clip = {
            "min": -math.inf if low is None else low,
            "max": math.inf if high is None else high,
        }
        leading, kept = condition.ndim - 1, measured
        if name != centre_wavelengths.LAYOUT.instrument:
            # A patch read holds a measurement, so a slot holding none is padding
            axes = tuple(range(leading, measured.ndim))
            kept = measured.any(axes, keepdim=True)
        values = torch.where(kept, self.z_scores(name, values).clamp(**clip), 0.0)
        if condition.shape[-1]:
            # The cluttergram is cut as the values, so it is zeroed where they are
            clutter = self.z_scores(CLUTTER, condition).clamp(**clip)
            condition = (clutter.reshape(values.shape) * measured).flatten(leading)
        return values, condition

    def normalised_sample(self, sample: TileSample) -> TileSample:
        """Return a stored sample as a model reads it, z-scored on its constants.

        Args:
            sample: Every instrument's patches as stored, a tile or a cut of it.

        Returns:
            normalised: The same patches, their values and condition normalised.
        """
        normalised = {}
        for name, held in sample.instruments.items():
            stored = (held.values, held.measured, held.condition)
            values, condition = self.normalised_patches(
                name, *map(torch.from_numpy, stored)
            )
            normalised[name] = held._replace(
                values=values.numpy(), condition=condition.numpy()
            )
        return TileSample(normalised)
