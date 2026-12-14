"""Untrusted Aggregation Server role: ciphertext-only aggregation & FedAvg sync."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from ppav.aggregation.base import ActivationAggregator, ClientUpload, EncryptedAggregate
from ppav.crypto.base import ActivationCryptoBackend, PublicContext


def fedavg_state_dicts(
    state_dicts: Sequence[dict[str, torch.Tensor]],
    sample_counts: Sequence[int],
) -> dict[str, torch.Tensor]:
    """Weighted Federated Averaging of model state_dicts across participating UAVs."""
    if not state_dicts:
        raise ValueError("Cannot average empty state_dicts list.")
    total_samples = float(sum(sample_counts))
    weights = [float(cnt) / total_samples for cnt in sample_counts]

    avg_state: dict[str, torch.Tensor] = {}
    for key in state_dicts[0].keys():
        first_tensor = state_dicts[0][key]
        if first_tensor.is_floating_point():
            acc = torch.zeros_like(first_tensor, dtype=torch.float32)
            for sd, w in zip(state_dicts, weights):
                acc += sd[key].to(torch.float32) * w
            avg_state[key] = acc.to(first_tensor.dtype)
        else:
            # Integer buffers such as BatchNorm num_batches_tracked
            avg_state[key] = first_tensor.clone()
    return avg_state


class AggregationServer:
    """Untrusted aggregation server operating strictly on public context & ciphertexts.

    Holds NO private key, NO Shamir shares, and NO access to raw plaintext activations.
    """

    def __init__(
        self,
        crypto: ActivationCryptoBackend,
        pub_ctx: PublicContext,
        aggregator: ActivationAggregator,
    ) -> None:
        self.crypto = crypto
        self.pub_ctx = pub_ctx
        self.aggregator = aggregator

    def aggregate_encrypted_uploads(
        self,
        uploads: Sequence[ClientUpload],
        rng: np.random.Generator,
    ) -> EncryptedAggregate:
        """Homomorphically combine or concatenate encrypted UAV activation uploads."""
        return self.aggregator.server_aggregate(
            uploads=uploads,
            crypto=self.crypto,
            pub_ctx=self.pub_ctx,
            rng=rng,
        )
