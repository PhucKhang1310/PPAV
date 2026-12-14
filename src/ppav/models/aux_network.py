"""Lightweight Ampere auxiliary network for decoupled Phase 1 client training."""

from __future__ import annotations

import torch
from torch import nn


class AmpereAuxHead(nn.Module):
    """Lightweight local classifier head attached to the client feature extractor.

    Allows UAV clients to train `client_net` locally using local cross-entropy loss
    without waiting for backward gradients from the server block.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 10,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
