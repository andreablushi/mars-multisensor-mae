"""Telling a SHARAD token what its patch's cluttergram holds."""

from __future__ import annotations

from torch import Tensor, nn

from mars_multisensor_mae.architecture.components.patch_embedding import (
    PatchEmbedding,
)


class CluttergramEncoding(nn.Module):
    """Add each patch's cluttergram, mapped to the token width, to its token.

    Attributes:
        project: From a patch's cluttergram to the token width, started at zero so
            an encoded model starts as one reading no cluttergram.
    """

    def __init__(self, shape: tuple[int, ...], dim: int) -> None:
        """Build the encoding for one token width.

        Args:
            shape: The patch shape the weights are stored at, the cluttergram's own.
            dim: The token width.
        """
        super().__init__()
        self.project = PatchEmbedding(shape, dim, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, tokens: Tensor, cluttergram: Tensor) -> Tensor:
        """Return the tokens told what their patches' cluttergrams hold.

        Args:
            tokens: One token per patch. (B, K, D)
            cluttergram: Each patch's cluttergram, in the patch's shape. (B, K, *P)

        Returns:
            tokens: The same tokens, encoded. (B, K, D)
        """
        return tokens + self.project(cluttergram)
