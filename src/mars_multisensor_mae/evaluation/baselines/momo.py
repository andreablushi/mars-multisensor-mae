"""MOMO (Purohit et al. CVPR 2026), a ViT pretrained on Mars orbital images, on CTX."""

from __future__ import annotations

import math
import shutil
from functools import partial
from pathlib import Path
from typing import ClassVar

import torch
from huggingface_hub import hf_hub_download
from mars_multisensor_dataset.building.configs import ctx
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.models.vision_transformer import VisionTransformer
from torch import Tensor, nn

from mars_multisensor_mae.architecture.models.context import Context, EncodedBatch
from mars_multisensor_mae.architecture.models.tokens import Tokens
from mars_multisensor_mae.dataset.models.patch import PatchLayout
from mars_multisensor_mae.logs.evaluation import EVALUATION

CHECKPOINT_FOLDER = "momo"


class MOMOBaseline(VisionTransformer):
    """MOMO's merged ViT as timm builds it, reading CTX in windows of its own input.

    Attributes:
        name: What `--baseline` calls it.
        parts: The evaluation parts it runs, the scores alone.
        model: The model the evaluation reads, the baseline itself.
        device: Where its weights sit.
        layout: How CTX is cut into patches, one MOMO token each.
        patch_m: How far one patch runs on the ground, in metres.
    """

    name: ClassVar[str] = "momo"
    parts: ClassVar[frozenset[str]] = frozenset({EVALUATION})
    model = property(lambda self: self)
    device = property(lambda self: self.cls_token.device)

    @classmethod
    def fetch_checkpoint(
        cls,
        root: Path,
        repository: str,
        checkpoint: str,
        layout: PatchLayout,
        patch_m: float,
        device: torch.device,
    ) -> MOMOBaseline:
        """Return MOMO's encoder, its checkpoint fetched if missing, deleted once read.

        Args:
            root: Where downloaded artifacts are kept on this machine.
            repository: The Hugging Face repository holding the checkpoints.
            checkpoint: The checkpoint's path inside it, such as vit-b-16/momo.pth.
            layout: How CTX is cut into patches, which must match MOMO's patch.
            patch_m: How far one patch runs on the ground, in metres.
            device: Where it runs.

        Returns:
            baseline: The encoder in evaluation mode on the device, decoder left out.
        """
        folder = root / CHECKPOINT_FOLDER
        if not (folder / checkpoint).is_file():
            hf_hub_download(repository, checkpoint, local_dir=folder)
        weights = torch.load(folder / checkpoint, "cpu", weights_only=False)["model"]
        shutil.rmtree(folder)
        patch = weights["patch_embed.proj.weight"].shape[-1]
        if layout.shapes[ctx.LAYOUT.instrument] != (patch, patch):
            raise ValueError(f"MOMO reads {patch}x{patch} patches, not {layout.shapes}")
        dim = weights["cls_token"].shape[-1]
        model = cls(
            img_size=patch * math.isqrt(weights["pos_embed"].shape[1] - 1),
            patch_size=patch,
            embed_dim=dim,
            depth=len({key.split(".")[1] for key in weights if key[:7] == "blocks."}),
            num_heads=dim // 64,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_classes=0,
        )
        if missing := model.load_state_dict(weights, strict=False).missing_keys:
            raise ValueError(f"MOMO's checkpoint lacks {missing}")
        model.layout, model.patch_m = layout, patch_m
        return model.to(device).eval()

    def cut_image_windows(self, tokens: Tokens) -> tuple[Tensor, Tensor, Tensor]:
        """Return each sample's CTX cut into windows of MOMO's input, as its images.

        Args:
            tokens: The CTX patches over the batch.

        Returns:
            images: Each window's patches in their cells, empty cells black, a cell
                two observations share holding the first one's; grey stretched to
                256 levels by the window's range, as three ImageNet-standardised
                channels. (W, 3, S, S)
            filled: Which cells of each window hold a patch. (W, C)
            owner: The sample each window belongs to. (W,)
        """
        side, patch = self.patch_embed.grid_size[0], self.patch_embed.patch_size[0]
        present = tokens.present  # (B, K)
        # Each patch's row and column from its sample's north-west patch, north up
        spot = torch.stack([-tokens.position[..., 1], tokens.position[..., 0]], -1)
        spot = spot - spot.masked_fill(~present[..., None], torch.inf).amin(1, True)
        spot = (spot / self.patch_m).round().long()[present]  # (T, 2)
        windows, window = torch.unique(
            torch.cat([present.nonzero()[:, :1], spot // side], 1),
            dim=0,
            return_inverse=True,
        )  # (W, 3), (T,)
        cells = len(windows) * side * side
        cell = (window * side + spot[:, 0] % side) * side + spot[:, 1] % side  # (T,)
        # A cell two observations share keeps the first one's patch
        order = torch.arange(len(cell), device=cell.device)
        first = cell.new_full((cells,), len(cell)).scatter_reduce(
            0, cell, order, "amin"
        )
        kept = first[cell] == order
        canvas = torch.full((cells, patch, patch), torch.nan, device=cell.device)
        canvas[cell[kept]] = (
            tokens.values[present][kept]
            .float()
            .where(tokens.measured[present][kept], torch.nan)
        )
        image = canvas.view(-1, side, side, patch, patch).transpose(2, 3)
        image = image.reshape(len(windows), side * patch, side * patch)
        # MOMO's own scaling: each image stretched to 256 grey levels by its range
        low = image.nan_to_num(torch.inf).amin((1, 2), True)
        high = image.nan_to_num(-torch.inf).amax((1, 2), True)
        grey = ((image - low) / (high - low).clamp(min=1e-6) * 255).floor() / 255
        mean, std = (
            grey.new_tensor(held)[:, None, None]
            for held in (IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        )
        return (
            (grey.nan_to_num(0.0).unsqueeze(1) - mean) / std,
            torch.bincount(cell, minlength=cells).view(len(windows), -1) > 0,
            windows[:, 0],
        )

    def embed_tokens(self, batch: dict[str, Tokens]) -> EncodedBatch:
        """Return each tile's CLS and GAP, as `CrossSensorMAE.embed_tokens` hands them.

        Args:
            batch: The CTX patches over the batch, keyed as ODE names it.

        Returns:
            encoded: The tile CLS, and CTX's context: that CLS, then the tile GAP,
                each the mean of its windows', a window's GAP over its filled cells.
        """
        name = ctx.LAYOUT.instrument
        images, filled, owner = self.cut_image_windows(batch[name])
        encoded = self.forward_features(images)  # (W, 1 + C, D)
        gap = (encoded[:, 1:] * filled[..., None]).sum(1) / filled.sum(1, True)
        tiles = len(batch[name].present)
        counts = torch.bincount(owner, minlength=tiles).clamp(min=1).view(-1, 1, 1)
        held = (
            encoded.new_zeros(tiles, 2, encoded.shape[-1]).index_add(
                0, owner, torch.stack([encoded[:, 0], gap], 1)
            )
            / counts
        )  # (B, 2, D)
        position = held.new_zeros(tiles, 2, 3)
        readable = held.new_ones(tiles, 2, dtype=torch.bool)
        return EncodedBatch(held[:, 0], {name: Context(held, position, readable)})
