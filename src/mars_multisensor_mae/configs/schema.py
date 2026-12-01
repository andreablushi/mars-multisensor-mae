"""What a config may hold, which is what a composed one is read against."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DatasetConfig:
    """What a run reads of the published dataset, and how it cuts what it reads.

    Attributes:
        version: The dataset version every build is read from.
        build: The build to read, published as <version>-dataset-<build>.
        builds: The build some instruments are read from instead, a window around
            each centre at a time, keyed by instrument.
        stats_version: The version whose training build sets the normalising constants.
        root: Where every build sits on this machine, under a directory of its own name.
        clip: The low and high each instrument's values are clipped to, None for open.
        sharad_atmosphere_cropping: Whether SHARAD is cropped below its atmosphere.
        acquisition: The acquisition angles of each instrument, as the index names them.
        patchsize: A patch's extent per axis and instrument, an omitted axis whole.
        budget: How many patches of each instrument a training or validation read keeps.
        budget_scale: The most a training batch's budget is multiplied by.
        split: The share of the tiles the training and the validation hold.
        seed: The number that fixes which split a tile falls in.
    """

    version: str
    build: str
    builds: dict[str, str]
    stats_version: str
    root: str
    clip: dict[str, list[float | None]]
    sharad_atmosphere_cropping: bool
    acquisition: dict[str, list[str]]
    patchsize: dict[str, dict[str, int]]
    budget: dict[str, int]
    budget_scale: float
    split: list[float]
    seed: int


@dataclass
class ModelConfig:
    """What the model reads, and how wide and deep each of its parts is.

    Attributes:
        instruments: The instruments whose patches become tokens.
        encoder_dim: How wide a token is everywhere but the decoders.
        encoder_heads: How many attention heads every encoder runs.
        encoder_depth: How many blocks each instrument encoder stacks.
        crossencoder_depth: How many blocks the cross-sensor encoder stacks.
        decoder_dim: How wide a token is in the decoders.
        decoder_heads: How many attention heads the decoders run.
        decoder_depth: How many blocks each decoder stacks.
        projector_dim: How wide the vector MIM reads is, out of the projector.
    """

    instruments: list[str]
    encoder_dim: int
    encoder_heads: int
    encoder_depth: int
    crossencoder_depth: int
    decoder_dim: int
    decoder_heads: int
    decoder_depth: int
    projector_dim: int


@dataclass
class ContrastiveConfig:
    """Whether CSMAE's MIM aligns instruments across tiles, and over what.

    Attributes:
        pooling: What each instrument's tile vector is, its GAP or its CLS.
        instruments: The instruments aligned, each pair its own term, none for no MIM.
        temperature: What every cosine is divided by.
    """

    pooling: str
    instruments: list[str]
    temperature: float


@dataclass
class MaskingConfig:
    """Which patches are hidden, each instrument drawn alone (random correspondence).

    Attributes:
        mask_ratio: The share of each instrument's patches hidden.
    """

    mask_ratio: float


@dataclass
class TrainingConfig:
    """How a run trains, validates and stops.

    Attributes:
        num_epochs: How many epochs the run takes, a validation after each.
        steps_per_epoch: How many steps one epoch takes.
        batch_size: How many tiles one step's gradient is averaged over.
        learning_rate: The peak learning rate, reached after the warmup.
        weight_decay: The AdamW weight decay.
        warmup_steps: How many steps the rate climbs before the cosine decay.
        max_grad_norm: The norm every step's gradient is clipped to.
        masking: Which patches are hidden.
        contrastive: Whether MIM aligns instruments across tiles, and over what.
        acquisition: Whether the decoders read the acquisition angles.
        acquisition_in_encoders: Whether the encoders read them too, when the
            decoders do.
        checkpoints: Where checkpoints are written, relative to the repository.
        activation_checkpointing: Whether the encoders and decoders recompute their
            blocks in the backward pass instead of keeping the activations.
        compile: Whether the training steps run the model compiled.
    """

    num_epochs: int
    steps_per_epoch: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_steps: int
    max_grad_norm: float
    masking: MaskingConfig
    contrastive: ContrastiveConfig
    acquisition: bool
    acquisition_in_encoders: bool
    checkpoints: str
    activation_checkpointing: bool = True
    compile: bool = False


@dataclass
class DrawnTile:
    """One tile drawn as reconstructions and attention maps.

    Attributes:
        tile: The tile.
        shown: The observation of each instrument shown, by its identifier.
    """

    tile: str
    shown: dict[str, str]


@dataclass
class ReconstructionConfig:
    """Which tiles are rebuilt and drawn with where CMR looked, and what is ranged.

    Attributes:
        tiles: The tiles drawn as reconstructions and attention maps, by what they show.
        ranging: The two ranging instruments, each also rebuilt from the other alone.
    """

    tiles: dict[str, DrawnTile]
    ranging: list[str]


@dataclass
class LavaFlowQualitativeConfig:
    """Which lava flow queries are drawn beside what they retrieve, read by no score.

    Attributes:
        queries: How many reflector crops are drawn beside what they retrieve.
        top_k: How many crops each drawn query shows it retrieved.
        pooling: What the drawn queries are ranked by, "CLS", "GAP" or "GAP-surface".
    """

    queries: int
    top_k: int
    pooling: str


@dataclass
class LavaFlowConfig:
    """How the SHARAD crops of buried lava flows are retrieved and drawn.

    Attributes:
        build: The benchmark part the crops and verdicts are read from, published
            as <version>-<build>/dataset/, or None to skip the retrieval.
        qualitative: Which queries are drawn beside what they retrieve.
    """

    build: str | None
    qualitative: LavaFlowQualitativeConfig


@dataclass
class MOMOConfig:
    """Which MOMO checkpoint the momo baseline reads, and how it places CTX patches.

    Attributes:
        repository: The Hugging Face repository holding MOMO's checkpoints.
        checkpoint: The checkpoint's path inside it.
        patch_m: How far one CTX patch runs on the ground, in metres.
    """

    repository: str
    checkpoint: str
    patch_m: float


@dataclass
class EvaluationConfig:
    """What a trained model's latent space is measured over, and how.

    Attributes:
        build: The build the labelled tiles are read from, published as
            <version>-dataset-<build>.
        batch_size: How many tiles one batch of the vector pass holds, each read whole.
        neighbours: How many neighbours the kNN vote reads.
        rank_tiles: How many training tiles RankMe reads, each cut to the budget.
        reconstruction: Which tiles are rebuilt and drawn, and what is ranged.
        lavaflow: How the SHARAD crops of buried lava flows are retrieved and drawn.
        momo: Which MOMO checkpoint the momo baseline reads.
    """

    build: str
    batch_size: int
    neighbours: int
    rank_tiles: int
    reconstruction: ReconstructionConfig
    lavaflow: LavaFlowConfig
    momo: MOMOConfig


@dataclass
class StageConfig:
    """Where and with what one stage runs on DigitalHub.

    Attributes:
        function: The function the stage is registered as.
        profile: The platform profile, which sets the GPU and the limits.
        resources: The cores, memory and disk the job requests.
    """

    function: str
    profile: str
    resources: dict[str, str]


@dataclass
class DigitalHubConfig:
    """Where and how each stage runs on DigitalHub.

    Attributes:
        project: The platform project.
        repository: The repository a job clones.
        python_version: The job interpreter.
        base_image: The job base image.
        stages: Each stage's function, profile and resources, keyed by the stage.
    """

    project: str
    repository: str
    python_version: str
    base_image: str
    stages: dict[str, StageConfig]


@dataclass
class Config:
    """One run, composed of the build it reads, the model it trains, and how.

    Attributes:
        dataset: What it reads.
        model: What it trains.
        training: How it trains.
        evaluation: How what it trained is measured.
        digitalhub: Where and how each stage runs on DigitalHub.
    """

    dataset: DatasetConfig
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    digitalhub: DigitalHubConfig
