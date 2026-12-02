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
from mars_multisensor_mae.configs.schema import MOMOConfig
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
        momo_config: MOMOConfig,
        layout: PatchLayout,
        device: torch.device,
    ) -> MOMOBaseline:
        """Return MOMO's encoder, its checkpoint fetched if missing, deleted once read.

        Args:
            root: Where downloaded artifacts are kept on this machine.
            momo_config: The Hugging Face repository, the checkpoint's path inside it
                and how far one patch runs on the ground.
            layout: How CTX is cut into patches.
            device: Where it runs.

        Returns:
            baseline: The encoder in evaluation mode on the device, decoder left out.
        """
        folder = root / CHECKPOINT_FOLDER
        checkpoint = momo_config.checkpoint
        if not (folder / checkpoint).is_file():
            hf_hub_download(momo_config.repository, checkpoint, local_dir=folder)
        weights = torch.load(folder / checkpoint, "cpu", weights_only=False)["model"]
        shutil.rmtree(folder)
        patch = weights["patch_embed.proj.weight"].shape[-1]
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
        model.load_state_dict(weights, strict=False)
        model.layout, model.patch_m = layout, momo_config.patch_m
        return model.to(device).eval()

    def cut_image_windows(self, tokens: Tokens) -> tuple[Tensor, Tensor, Tensor]:
        """Return each observation of each sample cut into windows of MOMO's input.

        Args:
            tokens: The CTX patches over the batch.

        Returns:
            images: Each window's patches of one observation in their cells, empty
                cells black; grey stretched to 256 levels by the window's range, as
                three ImageNet-standardised channels. (W, 3, S, S)
            cell: The cell each present patch sits in, over every window's cells
                in turn. (T,)
            owner: The sample each window belongs to. (W,)
        """
        side, patch = self.patch_embed.grid_size[0], self.patch_embed.patch_size[0]
        present = tokens.present  # (B, K)
        # Each patch's row and column from its sample's north-west patch, north up
        spot = torch.stack([-tokens.position[..., 1], tokens.position[..., 0]], -1)
        spot = spot - spot.masked_fill(~present[..., None], torch.inf).amin(1, True)
        spot = (spot / self.patch_m).round().long()[present]  # (T, 2)
        windows, window = torch.unique(
            torch.cat(
                [
                    present.nonzero()[:, :1],
                    tokens.observation[present, None],
                    spot // side,
                ],
                1,
            ),
            dim=0,
            return_inverse=True,
        )  # (W, 4), (T,)
        cell = (window * side + spot[:, 0] % side) * side + spot[:, 1] % side  # (T,)
        canvas = torch.full(
            (len(windows) * side * side, patch, patch), torch.nan, device=cell.device
        )
        canvas[cell] = (
            tokens.values[present].float().where(tokens.measured[present], torch.nan)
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
        return (grey.nan_to_num(0.0).unsqueeze(1) - mean) / std, cell, windows[:, 0]

    def embed_tokens(self, batch: dict[str, Tokens]) -> EncodedBatch:
        """Return each tile's CLS and patch tokens, as `CrossSensorMAE` hands them.

        Args:
            batch: The CTX patches over the batch, keyed as ODE names it.

        Returns:
            encoded: The tile CLS, the mean of its windows', and CTX's context: that
                CLS, then each patch's cell token at the patch centre.
        """
        name = ctx.LAYOUT.instrument
        tokens = batch[name]
        images, cell, owner = self.cut_image_windows(tokens)
        encoded = self.forward_features(images)  # (W, 1 + C, D)
        present = tokens.present  # (B, K)
        counts = torch.bincount(owner, minlength=len(present)).clamp(min=1)
        cls = encoded.new_zeros(len(present), encoded.shape[-1]).index_add(
            0, owner, encoded[:, 0]
        ) / counts.unsqueeze(-1)  # (B, D)
        patches = encoded.new_zeros(*present.shape, encoded.shape[-1])  # (B, K, D)
        patches[present] = encoded[:, 1:].flatten(0, 1)[cell]
        counted, position = tokens.readable_and_position_with_cls(present)
        held = torch.cat([cls.unsqueeze(1), patches], 1)  # (B, 1 + K, D)
        return EncodedBatch(cls, {name: Context(held, position, counted)})
