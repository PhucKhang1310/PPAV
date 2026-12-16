"""WP1: Policy-Aware Adaptive Prediction Fusion (Auxiliary + Server Classifier).

Extends PPAV's probability-mass-preserving auxiliary fallback from suppressed classes
alone to all classes while strictly enforcing the contributor suppression policy:
  - For suppressed classes c in S:
      p_final(c | z) = p_aux(c | z),  suppressed mass m_S(z) = sum_{c in S} p_aux(c | z).
  - For eligible classes c in E = {0..M-1} \\ S:
      Normalize calibrated p_aux and p_srv over E -> p_aux_E, p_srv_E,
      fuse via one of three mechanisms:
        1. `fixed`:          p_E = (1 - w) * p_aux_E + w * p_srv_E
        2. `confidence`:     p_E = (1 - w(z)) * p_aux_E + w(z) * p_srv_E, where
                             w(z) = c_srv(z)^gamma / (c_srv(z)^gamma + c_aux(z)^gamma)
                             using calibrated normalized-entropy confidence
        3. `class_specific`: p_raw(c) = (1 - w_c) * p_aux_E(c) + w_c * p_srv_E(c),
                             renormalized over E
      and assign remaining probability mass (1 - m_S(z)) * p_E(c) to E.

All temperatures and fusion weights are calibrated strictly on validation data
(held-out `val_loader` or freshly drawn synthetic validation activations), never on
the evaluation test set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ppav.sfl.training_server import TrainingServer


@dataclass
class FusionParameters:
    """Calibrated parameters for PolicyAwareFusion."""

    mode: str = "fixed"  # "fixed" | "confidence" | "class_specific"
    num_classes: int = 10
    suppressed_classes: list[int] = field(default_factory=list)
    temp_aux: float = 1.0
    temp_srv: float = 1.0
    fixed_weight: float = 0.5
    confidence_gamma: float = 1.0
    class_weights: list[float] = field(default_factory=list)  # length num_classes
    calibration_source: str = "none"
    val_acc_aux: float = 0.0
    val_acc_srv: float = 0.0
    val_acc_fusion: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "temp_aux": float(self.temp_aux),
            "temp_srv": float(self.temp_srv),
            "fixed_weight": float(self.fixed_weight),
            "confidence_gamma": float(self.confidence_gamma),
            "class_weights_mean": (
                float(np.mean(self.class_weights)) if self.class_weights else float(self.fixed_weight)
            ),
            "class_weights_std": (
                float(np.std(self.class_weights)) if self.class_weights else 0.0
            ),
            "calibration_source": self.calibration_source,
            "val_acc_aux": float(self.val_acc_aux),
            "val_acc_srv": float(self.val_acc_srv),
            "val_acc_fusion": float(self.val_acc_fusion),
        }


def _normalized_entropy_confidence(probs: torch.Tensor) -> torch.Tensor:
    """Return calibrated confidence in [0, 1]: 1 - H(p) / log(K)."""
    k = int(probs.shape[1])
    if k <= 1:
        return torch.ones(probs.shape[0], 1, device=probs.device, dtype=probs.dtype)
    p_safe = probs.clamp(min=1e-12)
    entropy = -(p_safe * torch.log(p_safe)).sum(dim=1, keepdim=True)
    max_ent = float(np.log(float(k)))
    return (1.0 - entropy / max_ent).clamp(min=1e-4, max=1.0)


def fuse_probabilities(
    aux_logits: torch.Tensor,
    srv_logits: torch.Tensor,
    params: FusionParameters,
) -> torch.Tensor:
    """Compute policy-preserving fused probability distribution over all M classes."""
    device = srv_logits.device
    num_classes = int(srv_logits.shape[1])
    sup_set = sorted(set(int(c) for c in params.suppressed_classes if 0 <= int(c) < num_classes))
    cov_set = [c for c in range(num_classes) if c not in sup_set]

    # Calibrated full auxiliary distribution (used directly on suppressed classes)
    p_aux_full = F.softmax(aux_logits / max(float(params.temp_aux), 1e-3), dim=1)

    if not cov_set:
        return p_aux_full

    probs = torch.zeros_like(p_aux_full)
    if sup_set:
        sup_idx = torch.tensor(sup_set, device=device, dtype=torch.long)
        probs[:, sup_idx] = p_aux_full[:, sup_idx]
        rem_mass = (1.0 - p_aux_full[:, sup_idx].sum(dim=1, keepdim=True)).clamp(min=0.0, max=1.0)
    else:
        rem_mass = torch.ones((srv_logits.shape[0], 1), device=device, dtype=srv_logits.dtype)

    cov_idx = torch.tensor(cov_set, device=device, dtype=torch.long)
    p_aux_cov = F.softmax(aux_logits[:, cov_idx] / max(float(params.temp_aux), 1e-3), dim=1)
    p_srv_cov = F.softmax(srv_logits[:, cov_idx] / max(float(params.temp_srv), 1e-3), dim=1)

    if params.mode == "fixed":
        w = float(np.clip(params.fixed_weight, 0.0, 1.0))
        p_fused_cov = (1.0 - w) * p_aux_cov + w * p_srv_cov
    elif params.mode == "confidence":
        c_aux = _normalized_entropy_confidence(p_aux_cov)
        c_srv = _normalized_entropy_confidence(p_srv_cov)
        gamma = max(float(params.confidence_gamma), 0.1)
        c_aux_g = c_aux.pow(gamma)
        c_srv_g = c_srv.pow(gamma)
        w_z = c_srv_g / (c_srv_g + c_aux_g + 1e-12)
        p_fused_cov = (1.0 - w_z) * p_aux_cov + w_z * p_srv_cov
    elif params.mode == "class_specific":
        if len(params.class_weights) == num_classes:
            w_vec = torch.tensor(
                [float(np.clip(params.class_weights[c], 0.0, 1.0)) for c in cov_set],
                device=device,
                dtype=srv_logits.dtype,
            ).unsqueeze(0)
        else:
            w_vec = torch.full(
                (1, len(cov_set)),
                float(np.clip(params.fixed_weight, 0.0, 1.0)),
                device=device,
                dtype=srv_logits.dtype,
            )
        p_raw = (1.0 - w_vec) * p_aux_cov + w_vec * p_srv_cov
        p_fused_cov = p_raw / p_raw.sum(dim=1, keepdim=True).clamp(min=1e-12)
    else:
        # Fallback: pure server on eligible classes
        p_fused_cov = p_srv_cov

    probs[:, cov_idx] = rem_mass * p_fused_cov
    # Renormalize numerically to guard against floating-point rounding drift
    probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-12)
    return probs


def _calibrate_scalar_temperature(
    logits: torch.Tensor,
    targets: torch.Tensor,
    eligible_classes: list[int],
) -> float:
    """Find temperature T in [0.2, 5.0] minimizing validation NLL on eligible classes."""
    if not eligible_classes or len(targets) == 0:
        return 1.0
    elig_map = {c: i for i, c in enumerate(eligible_classes)}
    mask = torch.tensor([int(y) in elig_map for y in targets.tolist()], dtype=torch.bool)
    if not bool(mask.any()):
        return 1.0

    cov_idx = torch.tensor(eligible_classes, dtype=torch.long)
    sub_logits = logits[mask][:, cov_idx].detach().float()
    sub_targets = torch.tensor(
        [elig_map[int(y)] for y in targets[mask].tolist()], dtype=torch.long
    )

    best_t = 1.0
    best_nll = float("inf")
    for cand_t in (0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
        nll = float(F.cross_entropy(sub_logits / cand_t, sub_targets).item())
        if nll < best_nll:
            best_nll = nll
            best_t = cand_t
    return float(best_t)


def calibrate_fusion_parameters(
    mode: str,
    aux_logits: torch.Tensor,
    srv_logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    suppressed_classes: list[int],
    default_weight: float = 0.5,
    default_gamma: float = 1.0,
    calibration_source: str = "val_loader",
) -> FusionParameters:
    """Calibrate temperatures and fusion weights strictly on validation logits."""
    aux_l = aux_logits.detach().cpu().float()
    srv_l = srv_logits.detach().cpu().float()
    y_t = targets.detach().cpu().long()
    sup_set = sorted(set(int(c) for c in suppressed_classes))
    cov_set = [c for c in range(num_classes) if c not in sup_set]

    params = FusionParameters(
        mode=mode,
        num_classes=num_classes,
        suppressed_classes=sup_set,
        fixed_weight=float(default_weight),
        confidence_gamma=float(default_gamma),
        class_weights=[float(default_weight)] * num_classes,
        calibration_source=calibration_source,
    )

    if len(y_t) == 0 or calibration_source == "none" or not cov_set:
        return params

    # 1. Calibrate temperatures on eligible classes
    params.temp_aux = _calibrate_scalar_temperature(aux_l, y_t, cov_set)
    params.temp_srv = _calibrate_scalar_temperature(srv_l, y_t, cov_set)

    # Record baseline validation accuracies
    params.val_acc_aux = float((aux_l.argmax(dim=1) == y_t).float().mean().item())
    params.val_acc_srv = float((srv_l.argmax(dim=1) == y_t).float().mean().item())

    # 2. Grid-search best global fixed weight w in [0, 1] by validation NLL (tie-break acc)
    best_w = float(default_weight)
    best_score = (-1.0, float("inf"))
    for w_cand in np.linspace(0.0, 1.0, 21):
        cand_p = FusionParameters(
            mode="fixed",
            num_classes=num_classes,
            suppressed_classes=sup_set,
            temp_aux=params.temp_aux,
            temp_srv=params.temp_srv,
            fixed_weight=float(w_cand),
        )
        probs = fuse_probabilities(aux_l, srv_l, cand_p)
        nll = float(F.nll_loss(torch.log(probs.clamp(min=1e-12)), y_t).item())
        acc = float((probs.argmax(dim=1) == y_t).float().mean().item())
        if (acc > best_score[0] + 1e-6) or (abs(acc - best_score[0]) <= 1e-6 and nll < best_score[1]):
            best_score = (acc, nll)
            best_w = float(w_cand)
    params.fixed_weight = best_w

    if mode == "confidence":
        best_gamma = float(default_gamma)
        best_c_score = (-1.0, float("inf"))
        for g_cand in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            cand_p = FusionParameters(
                mode="confidence",
                num_classes=num_classes,
                suppressed_classes=sup_set,
                temp_aux=params.temp_aux,
                temp_srv=params.temp_srv,
                confidence_gamma=float(g_cand),
            )
            probs = fuse_probabilities(aux_l, srv_l, cand_p)
            nll = float(F.nll_loss(torch.log(probs.clamp(min=1e-12)), y_t).item())
            acc = float((probs.argmax(dim=1) == y_t).float().mean().item())
            if (acc > best_c_score[0] + 1e-6) or (
                abs(acc - best_c_score[0]) <= 1e-6 and nll < best_c_score[1]
            ):
                best_c_score = (acc, nll)
                best_gamma = float(g_cand)
        params.confidence_gamma = best_gamma

    elif mode == "class_specific":
        # Optimize per-class logit weights alpha_c initialized at logit(best_w), L2-regularized
        w0 = float(np.clip(best_w, 0.05, 0.95))
        init_logit = float(np.log(w0 / (1.0 - w0)))
        cov_idx = torch.tensor(cov_set, dtype=torch.long)
        p_aux_cov = F.softmax(aux_l[:, cov_idx] / max(params.temp_aux, 1e-3), dim=1)
        p_srv_cov = F.softmax(srv_l[:, cov_idx] / max(params.temp_srv, 1e-3), dim=1)
        elig_map = {c: i for i, c in enumerate(cov_set)}
        elig_mask = torch.tensor([int(y) in elig_map for y in y_t.tolist()], dtype=torch.bool)
        if bool(elig_mask.any()):
            pa_sub = p_aux_cov[elig_mask]
            ps_sub = p_srv_cov[elig_mask]
            y_sub = torch.tensor([elig_map[int(y)] for y in y_t[elig_mask].tolist()], dtype=torch.long)

            alpha = torch.full((len(cov_set),), init_logit, dtype=torch.float32, requires_grad=True)
            opt = torch.optim.Adam([alpha], lr=0.1)
            for _ in range(120):
                opt.zero_grad()
                w_c = torch.sigmoid(alpha).unsqueeze(0)
                p_raw = (1.0 - w_c) * pa_sub + w_c * ps_sub
                p_norm = p_raw / p_raw.sum(dim=1, keepdim=True).clamp(min=1e-12)
                nll = F.nll_loss(torch.log(p_norm.clamp(min=1e-12)), y_sub)
                reg = 0.02 * torch.mean((alpha - init_logit) ** 2)
                (nll + reg).backward()
                opt.step()
            learned_w = torch.sigmoid(alpha).detach().cpu().tolist()
            weights_full = [0.0] * num_classes
            for cls_id, w_val in zip(cov_set, learned_w):
                weights_full[cls_id] = float(w_val)
            params.class_weights = weights_full
        else:
            params.class_weights = [best_w] * num_classes

    final_probs = fuse_probabilities(aux_l, srv_l, params)
    params.val_acc_fusion = float((final_probs.argmax(dim=1) == y_t).float().mean().item())
    return params


@torch.no_grad()
def evaluate_with_prediction_fusion(
    client_net: nn.Module,
    aux_head: nn.Module,
    server_net: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    params: FusionParameters,
) -> dict[str, float | dict[str, float]]:
    """Evaluate policy-aware fused model (`client_net -> (aux_head, server_net)`) on test_loader."""
    client_net.to(device).eval()
    aux_head.to(device).eval()
    server_net.to(device).eval()

    total_loss = 0.0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for images, targets in test_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        feats = client_net(images)
        aux_logits = aux_head(feats)
        srv_logits = server_net(feats)
        probs = fuse_probabilities(aux_logits, srv_logits, params)
        log_probs = torch.log(probs.clamp(min=1e-12))
        total_loss += float(F.nll_loss(log_probs, targets, reduction="sum").item())
        all_preds.append(probs.argmax(dim=1).detach().cpu().numpy())
        all_targets.append(targets.detach().cpu().numpy())

    return TrainingServer._summarize_predictions(
        all_preds, all_targets, total_loss, params.num_classes
    )
