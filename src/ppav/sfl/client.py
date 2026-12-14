"""UAV Client role: Phase 1 decoupled local training and Phase 2 encrypted activation upload."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ppav.aggregation.base import ActivationAggregator, ClientUpload
from ppav.config import AmpereConfig
from ppav.crypto.base import ActivationCryptoBackend, PublicContext


class UAVClient:
    """Simulated resource-constrained UAV client holding local data and public key only."""

    def __init__(
        self,
        client_id: str,
        train_loader: DataLoader,
        extract_loader: DataLoader,
        client_net_template: nn.Module,
        aux_head_template: nn.Module,
        auth_key: bytes,
    ) -> None:
        self.client_id = client_id
        self.train_loader = train_loader
        self.extract_loader = extract_loader
        self.client_net = copy.deepcopy(client_net_template)
        self.aux_head = copy.deepcopy(aux_head_template)
        self._auth_key = auth_key

    def train_local(
        self,
        global_client_state: dict[str, torch.Tensor],
        global_aux_state: dict[str, torch.Tensor],
        cfg: AmpereConfig,
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int, float]:
        """Run Ampere Phase 1 decoupled local training on `client_net + aux_head`."""
        self.client_net.load_state_dict(global_client_state)
        self.aux_head.load_state_dict(global_aux_state)

        self.client_net.to(device).train()
        self.aux_head.to(device).train()

        params = list(self.client_net.parameters()) + list(self.aux_head.parameters())
        optimizer = torch.optim.SGD(
            params,
            lr=cfg.client_lr,
            momentum=cfg.client_momentum,
            weight_decay=cfg.client_weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_samples = 0

        for _epoch in range(cfg.client_local_epochs):
            for images, targets in self.train_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad()
                feats = self.client_net(images)
                logits = self.aux_head(feats)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

                batch_size = int(targets.size(0))
                total_loss += float(loss.item()) * batch_size
                total_samples += batch_size

        client_state = {k: v.detach().cpu().clone() for k, v in self.client_net.state_dict().items()}
        aux_state = {k: v.detach().cpu().clone() for k, v in self.aux_head.state_dict().items()}
        avg_loss = total_loss / max(total_samples, 1)
        return client_state, aux_state, len(self.train_loader.dataset), avg_loss

    @torch.no_grad()
    def extract_activations(
        self,
        global_client_state: dict[str, torch.Tensor],
        device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run a single deterministic forward pass over local data using frozen `client_net`."""
        self.client_net.load_state_dict(global_client_state)
        self.client_net.to(device).eval()

        act_batches: list[np.ndarray] = []
        label_batches: list[np.ndarray] = []

        for images, targets in self.extract_loader:
            images = images.to(device, non_blocking=True)
            feats = self.client_net(images).detach().cpu().numpy().astype(np.float32)
            act_batches.append(feats)
            label_batches.append(targets.numpy().astype(np.int64))

        return np.concatenate(act_batches, axis=0), np.concatenate(label_batches, axis=0)

    def prepare_encrypted_upload(
        self,
        activations: np.ndarray,
        labels: np.ndarray,
        aggregator: ActivationAggregator,
        crypto: ActivationCryptoBackend,
        pub_ctx: PublicContext,
        rng: np.random.Generator,
        shared_state: dict[str, Any] | None = None,
    ) -> ClientUpload:
        """Apply the chosen activation aggregation pre-step and encrypt with PublicContext."""
        return aggregator.client_prepare(
            client_id=self.client_id,
            activations=activations,
            labels=labels,
            crypto=crypto,
            pub_ctx=pub_ctx,
            auth_key=self._auth_key,
            rng=rng,
            shared_state=shared_state,
        )
