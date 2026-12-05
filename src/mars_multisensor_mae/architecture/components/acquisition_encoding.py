"""Telling a token how its patch was acquired, from its observation's angles."""

from __future__ import annotations

from enum import StrEnum

import torch
from torch import Tensor, nn

FREQUENCIES = 4


class AcquisitionPart(StrEnum):
    """A part of the model whose tokens can read the acquisition angles."""

    ENCODER = "encoder"
    DECODER = "decoder"


class AcquisitionEncoding(nn.Module):
    """Add each patch's angles, Fourier encoded (Copernicus-FM), to its token.

    Attributes:
        frequencies: The multiples of each angle whose sine and cosine are read. (F)
        project: The 2-layer MLP from the sines and cosines of every angle to the
            token width, its last layer started at zero so an encoded model starts
            as one reading no angles.
    """

    def __init__(self, fields: int, dim: int) -> None:
        """Build the encoding for one token width.

        Args:
            fields: How many angles each patch carries.
            dim: The token width.
        """
        super().__init__()
        self.register_buffer(
            "frequencies",
            torch.arange(1, FREQUENCIES + 1, dtype=torch.float32),
            persistent=False,
        )
        self.project = nn.Sequential(
            nn.Linear(2 * fields * FREQUENCIES, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, tokens: Tensor, degrees: Tensor) -> Tensor:
        """Return the tokens told how their patches were acquired.

        Args:
            tokens: One token per patch. (B, K, D)
            degrees: Each patch's acquisition angles. (B, K, A)

        Returns:
            tokens: The same tokens, encoded. (B, K, D)
        """
        turns = torch.deg2rad(degrees).unsqueeze(-1) * self.frequencies  # (B, K, A, F)
        waves = torch.cat([turns.sin(), turns.cos()], -1)  # (B, K, A, 2F)
        return tokens + self.project(waves.flatten(-2))
