"""Plaintext GPU Training Server role for Ampere Phase 3 server-side training."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ppav.aggregation.base import DecryptedTrainingSet
from ppav.config import AmpereConfig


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
        gpu_ids: list[int] | None = None,
        teacher_head: nn.Module | None = None,
        kd_alpha: float = 0.0,
        kd_temperature: float = 2.0,
        suppressed_classes: list[int] | None = None,
    ) -> list[dict[str, float]]:
        """Train `server_net` in plaintext on decrypted activations (hard, soft, or aux-KD).

        When `gpu_ids` contains 2+ CUDA devices (e.g. Kaggle T4 x2), wraps `server_net`
        in `nn.DataParallel` for Phase 3 training and cleanly unwraps afterwards.
        """
        base_net = self.server_net.to(device).train()
        use_kd = teacher_head is not None and float(kd_alpha) > 0.0
        kd_w = float(np.clip(kd_alpha, 0.0, 1.0)) if use_kd else 0.0
        kd_temp = max(float(kd_temperature), 1e-3)
        elig_idx_t: torch.Tensor | None = None
        if use_kd and teacher_head is not None:
            teacher_head.to(device).eval()
            if suppressed_classes:
                sup_set = set(int(c) for c in suppressed_classes)
                cov_list = [c for c in range(self.num_classes) if c not in sup_set]
                if cov_list:
                    elig_idx_t = torch.tensor(cov_list, device=device, dtype=torch.long)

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
        # Avoid BatchNorm failure if the final trailing batch has size 1 when dataset > 1
        drop_last = num_samples > batch_size and (num_samples % batch_size == 1)
        usable_samples = (num_samples // batch_size) * batch_size if drop_last else num_samples

        # Wrap with DataParallel only when we have multiple GPUs and enough batch items
        use_dp = (
            gpu_ids is not None
            and len(gpu_ids) > 1
            and device.type == "cuda"
            and batch_size >= len(gpu_ids)
        )
        train_model: nn.Module = (
            nn.DataParallel(base_net, device_ids=gpu_ids) if use_dp else base_net
        )
        if use_dp:
            print(f"[PPAV] Phase 3 using nn.DataParallel across GPUs: {gpu_ids}", flush=True)
        else:
            print(f"[PPAV] Phase 3 training on single device: {device}", flush=True)

        optimizer = torch.optim.SGD(
            base_net.parameters(),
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
            t_epoch = time.perf_counter()
            epoch_loss = 0.0
            total = 0
            perm = torch.randperm(num_samples)
            for start in range(0, usable_samples, batch_size):
                batch_idx = perm[start : start + batch_size]
                acts = x_tensor[batch_idx].to(device, non_blocking=True)
                targets = y_tensor[batch_idx].to(device, non_blocking=True)

                optimizer.zero_grad()
                logits = train_model(acts)
                if use_soft:
                    log_probs = F.log_softmax(logits, dim=1)
                    ce_loss = -(targets * log_probs).sum(dim=1).mean()
                else:
                    ce_loss = hard_criterion(logits, targets)

                if use_kd and teacher_head is not None:
                    with torch.no_grad():
                        t_logits = teacher_head(acts)
                    if elig_idx_t is not None:
                        t_sub = t_logits[:, elig_idx_t]
                        s_sub = logits[:, elig_idx_t]
                    else:
                        t_sub = t_logits
                        s_sub = logits
                    t_probs = F.softmax(t_sub / kd_temp, dim=1)
                    s_log_probs = F.log_softmax(s_sub / kd_temp, dim=1)
                    kd_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (
                        kd_temp * kd_temp
                    )
                    loss = (1.0 - kd_w) * ce_loss + kd_w * kd_loss
                else:
                    loss = ce_loss

                loss.backward()
                optimizer.step()

                bs = int(acts.size(0))
                epoch_loss += float(loss.item()) * bs
                total += bs

            scheduler.step()
            avg_loss = epoch_loss / max(total, 1)
            epoch_sec = time.perf_counter() - t_epoch
            print(
                f"  Server Epoch {epoch}/{cfg.server_epochs} | loss={avg_loss:.4f} | {epoch_sec:.1f}s",
                flush=True,
            )
            history.append({"epoch": float(epoch), "loss": avg_loss})

        self.server_net = base_net
        self.last_train_workload = {
            "server_training_examples": int(num_samples),
            "usable_samples": int(usable_samples),
            "server_batch_size": int(batch_size),
            "server_batches_per_epoch": int((usable_samples + batch_size - 1) // max(batch_size, 1)),
            "server_optimizer_steps": int(
                cfg.server_epochs * ((usable_samples + batch_size - 1) // max(batch_size, 1))
            ),
        }
        return history

    @staticmethod
    def compute_policy_eval_breakdown(
        eval_res: dict[str, float | dict[str, float]],
        suppressed_classes: list[int],
        num_classes: int,
        test_class_counts: dict[int, int] | None = None,
    ) -> dict[str, Any]:
        """Compute coverage, suppressed sample fraction, and eligible/suppressed recall."""
        sup_set = sorted(set(int(c) for c in suppressed_classes))
        elig_set = [c for c in range(int(num_classes)) if c not in sup_set]
        per_cls = eval_res.get("per_class_acc", {})
        assert isinstance(per_cls, dict)

        elig_recalls = [float(per_cls[str(c)]) for c in elig_set if str(c) in per_cls]
        sup_recalls = [float(per_cls[str(c)]) for c in sup_set if str(c) in per_cls]

        sup_sample_frac: float | None = None
        if test_class_counts:
            total_n = sum(int(v) for v in test_class_counts.values())
            sup_n = sum(int(test_class_counts.get(c, 0)) for c in sup_set)
            sup_sample_frac = float(sup_n / max(total_n, 1))

        return {
            "num_classes": int(num_classes),
            "num_eligible_classes": len(elig_set),
            "num_suppressed_classes": len(sup_set),
            "class_coverage_ratio": float(len(elig_set) / max(int(num_classes), 1)),
            "suppressed_classes": sup_set,
            "suppressed_sample_fraction": sup_sample_frac,
            "mean_recall_eligible": float(np.mean(elig_recalls)) if elig_recalls else None,
            # Explicitly None (undefined) when no classes are suppressed
            "mean_recall_suppressed": float(np.mean(sup_recalls)) if sup_recalls else None,
            "accuracy": float(eval_res["accuracy"]),
            "macro_f1": float(eval_res["macro_f1"]),
            "worst_class_acc": float(eval_res["worst_class_acc"]),
        }

    @staticmethod
    def _summarize_predictions(
        all_preds: list[np.ndarray],
        all_targets: list[np.ndarray],
        total_loss: float,
        num_classes: int,
    ) -> dict[str, float | dict[str, float]]:
        """Compute accuracy, loss, macro-F1, per-class accuracy, SD, and worst-class accuracy."""
        preds = np.concatenate(all_preds, axis=0) if all_preds else np.empty(0, dtype=np.int64)
        targets = np.concatenate(all_targets, axis=0) if all_targets else np.empty(0, dtype=np.int64)
        total = int(len(targets))
        correct = int(np.sum(preds == targets)) if total > 0 else 0

        per_class: dict[str, float] = {}
        f1_scores: list[float] = []
        present_accs: list[float] = []
        for cls in range(num_classes):
            t_mask = targets == cls
            p_mask = preds == cls
            support = int(np.sum(t_mask))
            tp = int(np.sum(t_mask & p_mask))
            fp = int(np.sum((~t_mask) & p_mask))
            fn = support - tp
            cls_acc = float(tp / max(support, 1))
            per_class[str(cls)] = cls_acc
            if support > 0:
                present_accs.append(cls_acc)
                denom = 2 * tp + fp + fn
                f1_scores.append(float(2 * tp / denom) if denom > 0 else 0.0)

        per_class_vals = present_accs if present_accs else list(per_class.values())
        return {
            "accuracy": float(correct / max(total, 1)),
            "loss": float(total_loss / max(total, 1)),
            "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
            "per_class_acc": per_class,
            "per_class_acc_std": float(np.std(per_class_vals)) if per_class_vals else 0.0,
            "worst_class_acc": float(np.min(per_class_vals)) if per_class_vals else 0.0,
        }

    @torch.no_grad()
    def evaluate_end_to_end(
        self,
        client_net: nn.Module,
        test_loader: DataLoader,
        device: torch.device,
        aux_head: nn.Module | None = None,
        suppressed_classes: list[int] | None = None,
        fallback_mode: str = "none",
    ) -> dict[str, float | dict[str, float]]:
        """Evaluate full split model (`client_net -> server_net`), with optional aux fallback."""
        client_net.to(device).eval()
        self.server_net.to(device).eval()
        use_fallback = (
            aux_head is not None
            and bool(suppressed_classes)
            and fallback_mode in {"aux_probs", "aux_logits"}
        )
        sup_set = sorted(set(int(c) for c in (suppressed_classes or [])))
        cov_set = [c for c in range(self.num_classes) if c not in sup_set]
        if use_fallback and aux_head is not None:
            aux_head.to(device).eval()

        criterion = nn.CrossEntropyLoss(reduction="sum")
        total_loss = 0.0
        all_preds: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            feats = client_net(images)
            logits = self.server_net(feats)

            if use_fallback and aux_head is not None:
                aux_logits = aux_head(feats)
                if fallback_mode == "aux_probs":
                    p_aux = F.softmax(aux_logits, dim=1)
                    probs = torch.zeros_like(p_aux)
                    sup_idx = torch.tensor(sup_set, device=device, dtype=torch.long)
                    probs[:, sup_idx] = p_aux[:, sup_idx]
                    if cov_set:
                        cov_idx = torch.tensor(cov_set, device=device, dtype=torch.long)
                        p_srv_cov = F.softmax(logits[:, cov_idx], dim=1)
                        sup_mass = p_aux[:, sup_idx].sum(dim=1, keepdim=True)
                        probs[:, cov_idx] = (1.0 - sup_mass) * p_srv_cov
                    log_probs = torch.log(probs.clamp(min=1e-12))
                    total_loss += float(F.nll_loss(log_probs, targets, reduction="sum").item())
                    preds = probs.argmax(dim=1)
                else:
                    # aux_logits: stitch aux_head logits directly for suppressed classes
                    hyb_logits = logits.clone()
                    sup_idx = torch.tensor(sup_set, device=device, dtype=torch.long)
                    hyb_logits[:, sup_idx] = aux_logits[:, sup_idx]
                    total_loss += float(criterion(hyb_logits, targets).item())
                    preds = hyb_logits.argmax(dim=1)
            else:
                total_loss += float(criterion(logits, targets).item())
                preds = logits.argmax(dim=1)

            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())

        return self._summarize_predictions(all_preds, all_targets, total_loss, self.num_classes)

    @staticmethod
    @torch.no_grad()
    def evaluate_client_aux_detailed(
        client_net: nn.Module,
        aux_head: nn.Module,
        test_loader: DataLoader,
        device: torch.device,
        num_classes: int = 10,
    ) -> dict[str, float | dict[str, float]]:
        """Evaluate Phase 1 global `client_net + aux_head` with full per-class & macro-F1 metrics."""
        client_net.to(device).eval()
        aux_head.to(device).eval()
        criterion = nn.CrossEntropyLoss(reduction="sum")
        total_loss = 0.0
        all_preds: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = aux_head(client_net(images))
            total_loss += float(criterion(logits, targets).item())
            all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())

        return TrainingServer._summarize_predictions(all_preds, all_targets, total_loss, num_classes)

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

    @staticmethod
    @torch.no_grad()
    def evaluate_full_model(
        model: nn.Module,
        test_loader: DataLoader,
        device: torch.device,
        num_classes: int = 10,
    ) -> dict[str, float | dict[str, float]]:
        """Evaluate an unsplit model (e.g., standard FedAvg ResNet-18) on the test set."""
        model.to(device).eval()
        criterion = nn.CrossEntropyLoss(reduction="sum")
        total_loss = 0.0
        all_preds: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            total_loss += float(criterion(logits, targets).item())
            all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())

        return TrainingServer._summarize_predictions(all_preds, all_targets, total_loss, num_classes)
