"""Telling a token how the observation its patch belongs to was acquired."""

from __future__ import annotations

from enum import StrEnum

import torch
from torch import Tensor, nn


class AcquisitionEncoding(StrEnum):
    """How a patch's acquisition angles become the offset added to its token."""

    LINEAR = "linear"
    FOURIER = "fourier"


class AcquisitionConditioning(nn.Module):
    """Add each patch's acquisition angles, mapped to the token width, to its token.

    Attributes:
        frequencies: The multiples of each angle whose sine and cosine a Fourier
            encoding reads, or None for a linear one. (F)
        missing: What stands in for a missing angle's sines and cosines in a Fourier
            encoding, learned, or None for a linear one. (A, 2F)
        project: From the sines and cosines of every angle to the token width, its
            last layer started at zero so a conditioned model starts as an
            unconditioned one.
    """

    def __init__(
        self, fields: int, dim: int, encoding: AcquisitionEncoding, frequencies: int
    ) -> None:
        """Build the conditioning for one token width.

        Args:
            fields: How many angles each patch carries.
            dim: The token width.
            encoding: One linear map of each angle's sine and cosine, or the sines
                and cosines of its first multiples through a 2-layer MLP.
            frequencies: How many multiples of each angle a Fourier encoding reads.
        """
        super().__init__()
        if encoding == AcquisitionEncoding.LINEAR:
            self.frequencies, self.missing = None, None
            self.project = nn.Linear(2 * fields, dim, bias=False)
            nn.init.zeros_(self.project.weight)
            return
        self.register_buffer(
            "frequencies",
            torch.arange(1, frequencies + 1, dtype=torch.float32),
            persistent=False,
        )
        self.missing = nn.Parameter(torch.zeros(fields, 2 * frequencies))
        self.project = nn.Sequential(
            nn.Linear(2 * fields * frequencies, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, tokens: Tensor, degrees: Tensor) -> Tensor:
        """Return the tokens told how their patches were acquired.

        Args:
            tokens: One token per patch. (B, K, D)
            degrees: Each patch's acquisition angles, NaN where missing, which reads
                as a zero sine and cosine when linear and as the learned stand-in
                when Fourier. (B, K, A)

        Returns:
            tokens: The same tokens, conditioned. (B, K, D)
        """
        angles = torch.deg2rad(degrees)
        if self.missing is None:
            encoded = torch.cat([angles.sin(), angles.cos()], -1).nan_to_num()
            return tokens + self.project(encoded)
        turns = angles.unsqueeze(-1) * self.frequencies  # (B, K, A, F)
        waves = torch.cat([turns.sin(), turns.cos()], -1)  # (B, K, A, 2F)
        encoded = torch.where(degrees.isnan().unsqueeze(-1), self.missing, waves)
        return tokens + self.project(encoded.flatten(-2))
