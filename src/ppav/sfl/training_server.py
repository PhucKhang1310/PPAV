"""Plaintext GPU Training Server role for Ampere Phase 3 server-side training."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ppav.aggregation.base import DecryptedTrainingSet
from ppav.config import AmpereConfig


def apply_aux_fallback(
    logits: torch.Tensor, aux_logits: torch.Tensor, suppressed: list[int]
) -> torch.Tensor:
    """Keep auxiliary probabilities on suppressed classes and rescale the eligible tail."""
    if not suppressed:
        return F.softmax(logits, dim=1)
    probs = F.softmax(aux_logits, dim=1)
    eligible = [c for c in range(logits.size(1)) if c not in suppressed]
    if eligible:
        remaining = 1.0 - probs[:, suppressed].sum(dim=1, keepdim=True)
        probs[:, eligible] = remaining * F.softmax(logits[:, eligible], dim=1)
    return probs


class TrainingServer:
    """Designated training server executing Phase 3 plaintext backpropagation on GPU."""

    def __init__(self, server_net: nn.Module, num_classes: int = 10) -> None:
        self.server_net = server_net
        self.num_classes = num_classes

    def train_on_activations(
        self,
        dataset: DecryptedTrainingSet,
        cfg: AmpereConfig,
        device: torch.device,
        *,
        paper_shuffle: bool = False,
    ) -> list[dict[str, float]]:
        """Train `server_net` in plaintext on decrypted activations (hard or soft labels)."""
        self.server_net.to(device).train()

        x_tensor = torch.from_numpy(dataset.activations.astype(np.float32, copy=False))
        use_soft = dataset.soft_labels is not None

        if use_soft:
            assert dataset.soft_labels is not None
            y_tensor = torch.from_numpy(dataset.soft_labels.astype(np.float32, copy=False))
        else:
            assert dataset.hard_labels is not None
            y_tensor = torch.from_numpy(dataset.hard_labels.astype(np.int64, copy=False))

        num_samples = len(x_tensor)
        batch_size = min(cfg.server_batch_size, max(num_samples, 1))
        drop_last = num_samples > batch_size and (num_samples % batch_size == 1)
        usable_samples = num_samples - int(drop_last)

        def batches():
            if not paper_shuffle:
                yield from DataLoader(
                    TensorDataset(x_tensor, y_tensor),
                    batch_size=batch_size,
                    shuffle=True,
                    drop_last=drop_last,
                )
                return
            # Match the paper's direct randperm minibatches under the Phase 3 seed.
            perm = torch.randperm(num_samples)
            for start in range(0, usable_samples, batch_size):
                batch_idx = perm[start : start + batch_size]
                yield x_tensor[batch_idx], y_tensor[batch_idx]

        optimizer = torch.optim.SGD(
            self.server_net.parameters(),
            lr=cfg.server_lr,
            momentum=cfg.server_momentum,
            weight_decay=cfg.server_weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(cfg.server_epochs, 1)
        )
        hard_criterion = nn.CrossEntropyLoss()

        history: list[dict[str, float]] = []
        for epoch in range(1, cfg.server_epochs + 1):
            epoch_loss = 0.0
            total = 0
            for acts, targets in batches():
                acts = acts.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad()
                logits = self.server_net(acts)
                if use_soft:
                    log_probs = F.log_softmax(logits, dim=1)
                    loss = -(targets * log_probs).sum(dim=1).mean()
                else:
                    loss = hard_criterion(logits, targets)

                loss.backward()
                optimizer.step()

                bs = int(acts.size(0))
                epoch_loss += float(loss.item()) * bs
                total += bs

            scheduler.step()
            history.append({"epoch": float(epoch), "loss": epoch_loss / max(total, 1)})

        return history

    @torch.no_grad()
    def evaluate_end_to_end(
        self,
        client_net: nn.Module,
        test_loader: DataLoader,
        device: torch.device,
        aux_head: nn.Module | None = None,
        suppressed_classes: list[int] | None = None,
    ) -> dict[str, float | dict[str, float]]:
        """Evaluate full split model (`client_net -> server_net`) on the test set."""
        client_net.to(device).eval()
        self.server_net.to(device).eval()
        if aux_head is not None:
            aux_head.to(device).eval()

        criterion = nn.CrossEntropyLoss(reduction="sum")
        total_loss = 0.0
        correct = 0
        total = 0
        class_correct = np.zeros(self.num_classes, dtype=np.int64)
        class_total = np.zeros(self.num_classes, dtype=np.int64)

        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            feats = client_net(images)
            if aux_head is not None and suppressed_classes:
                if len(suppressed_classes) == self.num_classes:
                    probs = F.softmax(aux_head(feats), dim=1)
                else:
                    probs = apply_aux_fallback(self.server_net(feats), aux_head(feats), suppressed_classes)
                log_probs = probs.clamp_min(1e-12).log()
                total_loss += float(F.nll_loss(log_probs, targets, reduction="sum").item())
                preds = probs.argmax(dim=1)
            else:
                logits = self.server_net(feats)
                total_loss += float(criterion(logits, targets).item())
                preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.size(0))

            for cls in range(self.num_classes):
                mask = targets == cls
                if torch.any(mask):
                    class_total[cls] += int(mask.sum().item())
                    class_correct[cls] += int((preds[mask] == targets[mask]).sum().item())

        per_class = {
            str(cls): float(class_correct[cls] / max(class_total[cls], 1))
            for cls in range(self.num_classes)
        }
        per_class_vals = list(per_class.values())
        return {
            "accuracy": float(correct / max(total, 1)),
            "loss": float(total_loss / max(total, 1)),
            "per_class_acc": per_class,
            "per_class_acc_std": float(np.std(per_class_vals)),
        }

    @staticmethod
    @torch.no_grad()
    def evaluate_client_aux(
        client_net: nn.Module,
        aux_head: nn.Module,
        test_loader: DataLoader,
        device: torch.device,
    ) -> float:
        """Evaluate Phase 1 global `client_net + aux_head` accuracy before Phase 2."""
        client_net.to(device).eval()
        aux_head.to(device).eval()
        correct = 0
        total = 0
        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            preds = aux_head(client_net(images)).argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.size(0))
        return float(correct / max(total, 1))
