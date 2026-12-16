"""T03: Lightweight Statistical Classifier Baselines on Frozen Client Feature Extractor.

Evaluates whether training the deep server tail (`server_net`) provides meaningful value
over directly classifying extracted activations using the exact same decrypted global
class statistics (mu_c, sigma_c^2, optional R_c, N_c):
  1. `GaussianStatsClassifier` (`server_classifier_mode="gaussian_nb"`):
     Closed-form Gaussian discriminant (diagonal or shared channel-covariance) directly
     on extracted client activations — zero server backpropagation.
  2. `SyntheticLinearClassifier` (`server_classifier_mode="linear_calib"`):
     Single linear head calibrated via cross-entropy on the exact same synthetic
     representations sampled from global class statistics (CCVR / FedCGS style).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ppav.aggregation.base import DecryptedTrainingSet
from ppav.config import AmpereConfig

from .training_server import TrainingServer


class GaussianStatsClassifier(nn.Module):
    """Closed-form Gaussian log-likelihood classifier built from decrypted PPAV statistics."""

    def __init__(
        self,
        class_statistics: dict[str, Any],
        num_classes: int,
        var_floor: float = 1e-3,
        use_priors: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        means_map: dict[int, np.ndarray] = class_statistics["means"]
        vars_map: dict[int, np.ndarray] = class_statistics.get("variances", {})
        counts_map: dict[int, int] = class_statistics.get("counts", {})
        chols_map: dict[int, np.ndarray] = class_statistics.get("channel_chols", {})
        has_cov = bool(class_statistics.get("has_channel_cov", False)) and bool(chols_map)

        first_mu = next(iter(means_map.values()))
        act_shape = tuple(int(d) for d in first_mu.shape)
        self.act_shape = act_shape
        self.has_channel_cov = has_cov

        mu_arr = np.zeros((num_classes, *act_shape), dtype=np.float32)
        var_arr = np.ones((num_classes, *act_shape), dtype=np.float32)
        active_mask = np.zeros((num_classes,), dtype=bool)
        log_priors = np.full((num_classes,), -1e9, dtype=np.float32)

        total_count = float(max(sum(counts_map.values()), 1))
        for cls, mu in means_map.items():
            c = int(cls)
            active_mask[c] = True
            mu_arr[c] = np.asarray(mu, dtype=np.float32)
            if c in vars_map:
                var_arr[c] = np.maximum(np.asarray(vars_map[c], dtype=np.float32), var_floor)
            if use_priors and counts_map.get(c, 0) > 0:
                log_priors[c] = float(np.log(counts_map[c] / total_count))
            else:
                log_priors[c] = 0.0

        self.register_buffer("means", torch.from_numpy(mu_arr))
        self.register_buffer("vars", torch.from_numpy(var_arr))
        self.register_buffer("stds", torch.sqrt(torch.from_numpy(var_arr)))
        self.register_buffer("log_priors", torch.from_numpy(log_priors))
        self.register_buffer("active_mask", torch.from_numpy(active_mask))

        # Precompute precision factors for structured covariance Sigma_{c,p} = D_{c,p} R_c D_{c,p}
        if has_cov and len(act_shape) >= 2:
            c_b = act_shape[0]
            chol_inv_arr = np.broadcast_to(
                np.eye(c_b, dtype=np.float32), (num_classes, c_b, c_b)
            ).copy()
            corr_logdet_arr = np.zeros((num_classes,), dtype=np.float32)
            for cls, chol in chols_map.items():
                c = int(cls)
                chol64 = np.asarray(chol, dtype=np.float64)
                chol_inv_arr[c] = np.linalg.inv(chol64).astype(np.float32)
                corr_logdet_arr[c] = float(2.0 * np.sum(np.log(np.maximum(np.diag(chol64), 1e-8))))
            self.register_buffer("chol_inv", torch.from_numpy(chol_inv_arr))
            self.register_buffer("corr_logdet", torch.from_numpy(corr_logdet_arr))
        else:
            self.chol_inv = None
            self.corr_logdet = None

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Compute per-class Gaussian log-posterior scores of shape (B, num_classes)."""
        bsz = int(feats.shape[0])
        if self.has_channel_cov and self.chol_inv is not None and self.corr_logdet is not None:
            # Standardized residual: r_{b,c,k,p} = (z_{b,k,p} - mu_{c,k,p}) / std_{c,k,p}
            c_b = int(self.act_shape[0])
            spatial_p = int(np.prod(self.act_shape[1:]))
            z_flat = feats.reshape(bsz, 1, c_b, spatial_p)
            mu_flat = self.means.reshape(1, self.num_classes, c_b, spatial_p)
            std_flat = self.stds.reshape(1, self.num_classes, c_b, spatial_p)
            resid = (z_flat - mu_flat) / std_flat  # (B, M, C_b, P)
            # Whitened by L_c^{-1}: w = L_c^{-1} r
            whitened = torch.einsum("mij,bmjp->bmip", self.chol_inv, resid)
            quad = torch.sum(whitened * whitened, dim=(2, 3))  # (B, M)
            logdet_d = torch.sum(torch.log(self.vars.reshape(self.num_classes, -1)), dim=1)
            logdet = logdet_d + float(spatial_p) * self.corr_logdet  # (M,)
            scores = -0.5 * (quad + logdet.unsqueeze(0)) + self.log_priors.unsqueeze(0)
        else:
            z_flat = feats.reshape(bsz, 1, -1)
            mu_flat = self.means.reshape(1, self.num_classes, -1)
            var_flat = self.vars.reshape(1, self.num_classes, -1)
            diff_sq = (z_flat - mu_flat) ** 2
            ll = -0.5 * torch.sum(diff_sq / var_flat + torch.log(var_flat), dim=2)
            scores = ll + self.log_priors.unsqueeze(0)

        # Mask out suppressed/absent classes
        scores = scores.masked_fill(~self.active_mask.unsqueeze(0), -1e9)
        return scores


class SyntheticLinearClassifier(nn.Module):
    """Single linear classifier calibrated on synthetic activations (CCVR/FedCGS-style)."""

    def __init__(self, act_dim: int, num_classes: int) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(int(act_dim), int(num_classes)))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head(feats)


def fit_and_evaluate_stat_classifier(
    mode: str,
    dataset: DecryptedTrainingSet,
    client_net: nn.Module,
    test_loader: DataLoader,
    cfg: AmpereConfig,
    device: torch.device,
    num_classes: int,
    aux_head: nn.Module | None = None,
    suppressed_classes: list[int] | None = None,
    fallback_mode: str = "none",
) -> tuple[nn.Module, dict[str, float | dict[str, float]]]:
    """Fit a lightweight statistical classifier (`gaussian_nb` or `linear_calib`) and evaluate."""
    if mode == "gaussian_nb":
        if dataset.class_statistics is None:
            raise ValueError(
                "server_classifier_mode='gaussian_nb' requires class_proto statistics."
            )
        clf: nn.Module = GaussianStatsClassifier(
            class_statistics=dataset.class_statistics,
            num_classes=num_classes,
        ).to(device)
        ts = TrainingServer(server_net=clf, num_classes=num_classes)
        eval_res = ts.evaluate_end_to_end(
            client_net=client_net,
            test_loader=test_loader,
            device=device,
            aux_head=aux_head,
            suppressed_classes=suppressed_classes,
            fallback_mode=fallback_mode,
        )
        return clf, eval_res

    if mode == "linear_calib":
        act_dim = int(np.prod(dataset.activations.shape[1:]))
        clf = SyntheticLinearClassifier(act_dim=act_dim, num_classes=num_classes)
        ts = TrainingServer(server_net=clf, num_classes=num_classes)
        ts.train_on_activations(dataset, cfg, device, gpu_ids=None)
        eval_res = ts.evaluate_end_to_end(
            client_net=client_net,
            test_loader=test_loader,
            device=device,
            aux_head=aux_head,
            suppressed_classes=suppressed_classes,
            fallback_mode=fallback_mode,
        )
        return clf, eval_res

    raise ValueError(f"Unsupported statistical classifier mode: {mode}")
