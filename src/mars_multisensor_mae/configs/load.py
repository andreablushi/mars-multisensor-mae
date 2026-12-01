"""Reading the configs of one run under the schema, and the seeds it splits into."""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext

import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from mars_multisensor_mae.configs.paths import CONFIGS_ROOT
from mars_multisensor_mae.configs.schema import Config


def load_config(overrides: Sequence[str] = ()) -> Config:
    """Return what one run is settled from, composed by Hydra under the schema.

    Args:
        overrides: Hydra overrides of the sections: `training.learning_rate=1e-3`.

    Returns:
        config: The run's choices, every key checked against the schema.
    """
    reading = (
        nullcontext()
        if GlobalHydra.instance().is_initialized()
        else initialize_config_dir(str(CONFIGS_ROOT), version_base="1.3")
    )
    with reading:
        composed = compose("config", overrides=list(overrides))
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Config), composed))


def named_seed(seed: int, name: str) -> int:
    """Return the seed of one named draw, the same in every process and setup.

    Args:
        seed: The run's seed.
        name: What is drawn, such as `masks/CTX`.

    Returns:
        seed: That draw's own seed.
    """
    return zlib.crc32(f"{seed}/{name}".encode())


@contextmanager
def named_rng(seed: int, name: str) -> Iterator[None]:
    """Seed torch with one named draw, its state restored on the way out.

    Args:
        seed: The run's seed.
        name: What is drawn, such as `encoders.CTX`.

    Yields:
        None: Torch seeded by that draw, for the draws inside the block.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(named_seed(seed, name))
        yield


def named_generator(
    seed: int, name: str, device: torch.device | str = "cpu"
) -> torch.Generator:
    """Return a generator on one named draw of the seed.

    Args:
        seed: The run's seed.
        name: What is drawn, such as `split`.
        device: Where the generator draws.

    Returns:
        generator: The generator, seeded by that draw.
    """
    return torch.Generator(device=device).manual_seed(named_seed(seed, name))


def named_sample[T](items: Sequence[T], count: int, seed: int, name: str) -> list[T]:
    """Return the first items of one named draw's shuffle, the same for every count.

    Args:
        items: What is drawn from.
        count: How many are kept, all of them when there are fewer.
        seed: The run's seed.
        name: What is drawn, such as `rankme`.

    Returns:
        drawn: The kept items, in the order drawn.
    """
    order = torch.randperm(len(items), generator=named_generator(seed, name))
    return [items[at] for at in order[:count].tolist()]


def mask_generators(
    names: Iterable[str], seed: int, device: torch.device
) -> dict[str, torch.Generator]:
    """Return one mask generator per instrument, each on its own stream.

    Args:
        names: The instruments.
        seed: The run's seed.
        device: Where the masks are drawn.

    Returns:
        generators: Each instrument's generator, so its own draws stay put whatever
            other instruments a setup reads.
    """
    return {name: named_generator(seed, f"masks/{name}", device) for name in names}
