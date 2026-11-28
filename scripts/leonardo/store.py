"""What a run reads on Leonardo: the published builds sent there, held on disk whole."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import NoReturn

from mars_multisensor_mae.configs.paths import build_root
from mars_multisensor_mae.configs.schema import Config
from mars_multisensor_mae.dataset.store import DatasetBuild


def missing_object(root: Path, path: str) -> NoReturn:
    """Fail on an object a build on Leonardo does not hold.

    Args:
        root: Where the build sits.
        path: The object, relative to the build.

    Raises:
        FileNotFoundError: Always, naming the object.
    """
    raise FileNotFoundError(f"{root / path} is missing: send it from DigitalHub")


def published_dataset_build(config: Config, build: str) -> DatasetBuild:
    """Return one published build of the dataset, read off disk.

    Args:
        config: The run's config.
        build: The build to read, published as <version>-dataset-<build>.

    Returns:
        build: The build, every object read off disk, each instrument
            `dataset.builds` names read from its own build.
    """
    held = published_build(config, f"{config.dataset.version}-dataset-{build}")
    own = replace(
        config, dataset=replace(config.dataset, stats_version=config.dataset.version)
    )
    for name, other in config.dataset.builds.items():
        windowed = published_build(own, f"{config.dataset.version}-dataset-{other}")
        windowed.keep_fetched = True
        held.windowed[name] = windowed
    return held


def published_build(config: Config, name: str, subfolder: str = "") -> DatasetBuild:
    """Return one published build, read off disk from a folder of it.

    Args:
        config: The run's config.
        name: The artifact the build is published in.
        subfolder: The folder of the artifact the build sits in, or "" for its top.

    Returns:
        build: The build, every object read off disk, a missing one failing.
    """
    root = build_root(name, config.dataset.root) / subfolder
    held = DatasetBuild(
        root=root,
        fetch=partial(missing_object, root),
        clips=config.dataset.clip,
        sharad_atmosphere_cropping=config.dataset.sharad_atmosphere_cropping,
        acquisition={
            name: tuple(fields) if config.training.acquisition else ()
            for name, fields in config.dataset.acquisition.items()
        },
    )
    if config.dataset.stats_version != config.dataset.version:
        trained = replace(
            config,
            dataset=replace(config.dataset, version=config.dataset.stats_version),
        )
        held.stats = published_dataset_build(trained, config.dataset.build).read_stats()
    return held
