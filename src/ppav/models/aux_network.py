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
        pool_size: int = 1,
    ) -> None:
        super().__init__()
        p = max(int(pool_size), 1)
        flat_dim = in_channels * p * p
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((p, p)),
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
