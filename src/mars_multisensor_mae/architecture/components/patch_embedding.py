"""Turning a patch of any size into a token, as FlexiViT does."""

from __future__ import annotations

import math

from timm.layers.patch_embed import PatchEmbedResamplerFixedOrigSize
from torch import Tensor, nn
from torch.nn import functional


class PatchEmbedding(nn.Linear):
    """A linear patch embedding whose weights are PI-resized to the patch read.

    Attributes:
        shape: The stored patch shape, its first two axes resized, the rest channels.
        resample: FlexiViT's PI-resize, the pseudo-inverse of a bilinear resize.
    """

    def __init__(self, shape: tuple[int, ...], dim: int, bias: bool = True) -> None:
        """Build the embedding for one stored patch shape.

        Args:
            shape: The patch shape the weights are stored at.
            dim: The token width.
            bias: Whether a bias is added.
        """
        super().__init__(math.prod(shape), dim, bias=bias)
        self.shape = shape
        self.resample = PatchEmbedResamplerFixedOrigSize(
            shape[:2], interpolation="bilinear", antialias=False
        )

    def forward(self, patches: Tensor) -> Tensor:
        """Return one token per patch.

        Args:
            patches: Each patch's samples, its first two axes at any length. (B, K, *P)

        Returns:
            tokens: One token per patch. (B, K, D)
        """
        if tuple(patches.shape[2:]) == self.shape:
            return super().forward(patches.flatten(2))
        stored = self.weight.view(self.out_features, *self.shape[:2], -1)
        stored = stored.permute(0, 3, 1, 2).contiguous()
        resized = self.resample(stored, list(patches.shape[2:4]))
        return functional.linear(
            patches.flatten(2), resized.permute(0, 2, 3, 1).flatten(1), self.bias
        )
