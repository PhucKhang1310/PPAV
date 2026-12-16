"""T03 & WP2: Statistical and Lightweight Classifier Baselines on Frozen Client Extractor.

Implements classifiers operating on the exact same decrypted global class statistics
(mu_c, sigma_c^2, optional R_c, N_c):
  1. `GaussianStatsClassifier` (`gaussian_nb`): Closed-form diagonal or channel-cov Gaussian NB.
  2. `RegularizedLDAClassifier` (`lda`): Closed-form Linear Discriminant Analysis with pooled
     regularized within-class variance/correlation (shared covariance across classes).
  3. `RegularizedQDAClassifier` (`qda`): Friedman-regularized Quadratic Discriminant Analysis
     blending class-specific covariance toward pooled covariance.
  4. `SyntheticLinearClassifier` (`linear_calib` / `aux_kd_linear`): Single linear head
     calibrated on synthetic activations (with optional aux-head knowledge distillation).
  5. `SyntheticMLPClassifier` (`mlp_calib`): Lightweight 2-layer LayerNorm+GELU MLP calibrated
     on synthetic activations (intermediate capacity between linear and deep ResNet tail).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ppav.aggregation.base import DecryptedTrainingSet
from ppav.config import AmpereConfig

from .training_server import TrainingServer


def _safe_psd_corr_inv_logdet(corr_mat: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (L^{-1}, log|R|) for a symmetric correlation matrix via eigen-stabilized Cholesky."""
    sym = 0.5 * (corr_mat + corr_mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-4)
    psd = (eigvecs * eigvals[None, :]) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(psd), 1e-8))
    psd = psd / np.outer(d, d)
    psd = 0.5 * (psd + psd.T)
    np.fill_diagonal(psd, 1.0)
    chol = np.linalg.cholesky(psd)
    chol_inv = np.linalg.inv(chol).astype(np.float32)
    logdet = float(2.0 * np.sum(np.log(np.maximum(np.diag(chol), 1e-8))))
    return chol_inv, logdet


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
            c_b = int(self.act_shape[0])
            spatial_p = int(np.prod(self.act_shape[1:]))
            z_flat = feats.reshape(bsz, 1, c_b, spatial_p)
            mu_flat = self.means.reshape(1, self.num_classes, c_b, spatial_p)
            std_flat = self.stds.reshape(1, self.num_classes, c_b, spatial_p)
            resid = (z_flat - mu_flat) / std_flat
            whitened = torch.einsum("mij,bmjp->bmip", self.chol_inv, resid)
            quad = torch.sum(whitened * whitened, dim=(2, 3))
            logdet_d = torch.sum(torch.log(self.vars.reshape(self.num_classes, -1)), dim=1)
            logdet = logdet_d + float(spatial_p) * self.corr_logdet
            scores = -0.5 * (quad + logdet.unsqueeze(0)) + self.log_priors.unsqueeze(0)
        else:
            z_flat = feats.reshape(bsz, 1, -1)
            mu_flat = self.means.reshape(1, self.num_classes, -1)
            var_flat = self.vars.reshape(1, self.num_classes, -1)
            diff_sq = (z_flat - mu_flat) ** 2
            ll = -0.5 * torch.sum(diff_sq / var_flat + torch.log(var_flat), dim=2)
            scores = ll + self.log_priors.unsqueeze(0)

        return scores.masked_fill(~self.active_mask.unsqueeze(0), -1e9)


class RegularizedLDAClassifier(nn.Module):
    """WP2: Closed-form Regularized Linear Discriminant Analysis with pooled covariance."""

    def __init__(
        self,
        class_statistics: dict[str, Any],
        num_classes: int,
        reg_alpha: float = 0.1,
        var_floor: float = 1e-3,
        use_priors: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        means_map: dict[int, np.ndarray] = class_statistics["means"]
        vars_map: dict[int, np.ndarray] = class_statistics.get("variances", {})
        counts_map: dict[int, int] = class_statistics.get("counts", {})
        corrs_map: dict[int, np.ndarray] = class_statistics.get("channel_corrs", {})
        has_cov = bool(class_statistics.get("has_channel_cov", False)) and bool(corrs_map)

        first_mu = next(iter(means_map.values()))
        act_shape = tuple(int(d) for d in first_mu.shape)
        self.act_shape = act_shape
        self.has_channel_cov = has_cov
        alpha = float(np.clip(reg_alpha, 0.0, 1.0))

        # Pool within-class diagonal variances weighted by N_c
        total_n = 0.0
        pooled_var = np.zeros(act_shape, dtype=np.float64)
        for cls, mu in means_map.items():
            w = float(max(counts_map.get(int(cls), 1), 1))
            v = np.asarray(vars_map.get(int(cls), np.ones_like(mu)), dtype=np.float64)
            pooled_var += w * v
            total_n += w
        pooled_var = pooled_var / max(total_n, 1.0)
        iso_var = float(np.mean(pooled_var))
        reg_var = np.maximum((1.0 - alpha) * pooled_var + alpha * iso_var, var_floor).astype(np.float32)

        mu_arr = np.zeros((num_classes, *act_shape), dtype=np.float32)
        active_mask = np.zeros((num_classes,), dtype=bool)
        log_priors = np.full((num_classes,), -1e9, dtype=np.float32)
        for cls, mu in means_map.items():
            c = int(cls)
            active_mask[c] = True
            mu_arr[c] = np.asarray(mu, dtype=np.float32)
            if use_priors and counts_map.get(c, 0) > 0:
                log_priors[c] = float(np.log(counts_map[c] / max(total_n, 1.0)))
            else:
                log_priors[c] = 0.0

        self.register_buffer("means", torch.from_numpy(mu_arr))
        self.register_buffer("pooled_var", torch.from_numpy(reg_var))
        self.register_buffer("pooled_std", torch.sqrt(torch.from_numpy(reg_var)))
        self.register_buffer("log_priors", torch.from_numpy(log_priors))
        self.register_buffer("active_mask", torch.from_numpy(active_mask))

        if has_cov and len(act_shape) >= 2:
            c_b = act_shape[0]
            pooled_corr = np.zeros((c_b, c_b), dtype=np.float64)
            w_sum = 0.0
            for cls, r_mat in corrs_map.items():
                w = float(max(counts_map.get(int(cls), 1), 1))
                pooled_corr += w * np.asarray(r_mat, dtype=np.float64)
                w_sum += w
            pooled_corr = pooled_corr / max(w_sum, 1.0)
            reg_corr = (1.0 - alpha) * pooled_corr + alpha * np.eye(c_b, dtype=np.float64)
            chol_inv, _ = _safe_psd_corr_inv_logdet(reg_corr)
            self.register_buffer("shared_chol_inv", torch.from_numpy(chol_inv))
        else:
            self.shared_chol_inv = None

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        bsz = int(feats.shape[0])
        if self.has_channel_cov and self.shared_chol_inv is not None:
            c_b = int(self.act_shape[0])
            spatial_p = int(np.prod(self.act_shape[1:]))
            z_std = (feats / self.pooled_std.unsqueeze(0)).reshape(bsz, c_b, spatial_p)
            mu_std = (self.means / self.pooled_std.unsqueeze(0)).reshape(self.num_classes, c_b, spatial_p)
            z_w = torch.einsum("ij,bjp->bip", self.shared_chol_inv, z_std).reshape(bsz, -1)
            mu_w = torch.einsum("ij,mjp->mip", self.shared_chol_inv, mu_std).reshape(self.num_classes, -1)
            # Linear discriminant in whitened space: z_w . mu_w - 0.5 ||mu_w||^2 + log pi_c
            scores = z_w @ mu_w.T - 0.5 * torch.sum(mu_w * mu_w, dim=1).unsqueeze(0)
            scores = scores + self.log_priors.unsqueeze(0)
        else:
            z_flat = feats.reshape(bsz, -1)
            mu_flat = self.means.reshape(self.num_classes, -1)
            inv_var = (1.0 / self.pooled_var.reshape(-1)).unsqueeze(0)
            w_mat = mu_flat * inv_var  # (M, D)
            bias = -0.5 * torch.sum(mu_flat * w_mat, dim=1) + self.log_priors
            scores = z_flat @ w_mat.T + bias.unsqueeze(0)
        return scores.masked_fill(~self.active_mask.unsqueeze(0), -1e9)


class RegularizedQDAClassifier(nn.Module):
    """WP2: Friedman-Regularized QDA blending class-specific covariance toward pooled covariance."""

    def __init__(
        self,
        class_statistics: dict[str, Any],
        num_classes: int,
        reg_alpha: float = 0.2,
        var_floor: float = 1e-3,
        use_priors: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        means_map: dict[int, np.ndarray] = class_statistics["means"]
        vars_map: dict[int, np.ndarray] = class_statistics.get("variances", {})
        counts_map: dict[int, int] = class_statistics.get("counts", {})
        corrs_map: dict[int, np.ndarray] = class_statistics.get("channel_corrs", {})
        has_cov = bool(class_statistics.get("has_channel_cov", False)) and bool(corrs_map)

        first_mu = next(iter(means_map.values()))
        act_shape = tuple(int(d) for d in first_mu.shape)
        self.act_shape = act_shape
        self.has_channel_cov = has_cov
        alpha = float(np.clip(reg_alpha, 0.0, 1.0))

        # Pooled within-class statistics for Friedman shrinkage
        total_n = 0.0
        pooled_var = np.zeros(act_shape, dtype=np.float64)
        for cls, mu in means_map.items():
            w = float(max(counts_map.get(int(cls), 1), 1))
            pooled_var += w * np.asarray(vars_map.get(int(cls), np.ones_like(mu)), dtype=np.float64)
            total_n += w
        pooled_var = pooled_var / max(total_n, 1.0)

        mu_arr = np.zeros((num_classes, *act_shape), dtype=np.float32)
        var_arr = np.ones((num_classes, *act_shape), dtype=np.float32)
        active_mask = np.zeros((num_classes,), dtype=bool)
        log_priors = np.full((num_classes,), -1e9, dtype=np.float32)

        for cls, mu in means_map.items():
            c = int(cls)
            active_mask[c] = True
            mu_arr[c] = np.asarray(mu, dtype=np.float32)
            v_c = np.asarray(vars_map.get(c, pooled_var), dtype=np.float64)
            v_reg = np.maximum((1.0 - alpha) * v_c + alpha * pooled_var, var_floor)
            var_arr[c] = v_reg.astype(np.float32)
            if use_priors and counts_map.get(c, 0) > 0:
                log_priors[c] = float(np.log(counts_map[c] / max(total_n, 1.0)))
            else:
                log_priors[c] = 0.0

        self.register_buffer("means", torch.from_numpy(mu_arr))
        self.register_buffer("vars", torch.from_numpy(var_arr))
        self.register_buffer("stds", torch.sqrt(torch.from_numpy(var_arr)))
        self.register_buffer("log_priors", torch.from_numpy(log_priors))
        self.register_buffer("active_mask", torch.from_numpy(active_mask))

        if has_cov and len(act_shape) >= 2:
            c_b = act_shape[0]
            pooled_corr = np.zeros((c_b, c_b), dtype=np.float64)
            w_sum = 0.0
            for cls, r_mat in corrs_map.items():
                w = float(max(counts_map.get(int(cls), 1), 1))
                pooled_corr += w * np.asarray(r_mat, dtype=np.float64)
                w_sum += w
            pooled_corr = pooled_corr / max(w_sum, 1.0)

            chol_inv_arr = np.broadcast_to(
                np.eye(c_b, dtype=np.float32), (num_classes, c_b, c_b)
            ).copy()
            corr_logdet_arr = np.zeros((num_classes,), dtype=np.float32)
            for cls in means_map.keys():
                c = int(cls)
                r_c = np.asarray(corrs_map.get(c, pooled_corr), dtype=np.float64)
                r_reg = (1.0 - alpha) * r_c + alpha * pooled_corr
                c_inv, c_ld = _safe_psd_corr_inv_logdet(r_reg)
                chol_inv_arr[c] = c_inv
                corr_logdet_arr[c] = c_ld
            self.register_buffer("chol_inv", torch.from_numpy(chol_inv_arr))
            self.register_buffer("corr_logdet", torch.from_numpy(corr_logdet_arr))
        else:
            self.chol_inv = None
            self.corr_logdet = None

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        bsz = int(feats.shape[0])
        if self.has_channel_cov and self.chol_inv is not None and self.corr_logdet is not None:
            c_b = int(self.act_shape[0])
            spatial_p = int(np.prod(self.act_shape[1:]))
            z_flat = feats.reshape(bsz, 1, c_b, spatial_p)
            mu_flat = self.means.reshape(1, self.num_classes, c_b, spatial_p)
            std_flat = self.stds.reshape(1, self.num_classes, c_b, spatial_p)
            resid = (z_flat - mu_flat) / std_flat
            whitened = torch.einsum("mij,bmjp->bmip", self.chol_inv, resid)
            quad = torch.sum(whitened * whitened, dim=(2, 3))
            logdet_d = torch.sum(torch.log(self.vars.reshape(self.num_classes, -1)), dim=1)
            logdet = logdet_d + float(spatial_p) * self.corr_logdet
            scores = -0.5 * (quad + logdet.unsqueeze(0)) + self.log_priors.unsqueeze(0)
        else:
            z_flat = feats.reshape(bsz, 1, -1)
            mu_flat = self.means.reshape(1, self.num_classes, -1)
            var_flat = self.vars.reshape(1, self.num_classes, -1)
            diff_sq = (z_flat - mu_flat) ** 2
            ll = -0.5 * torch.sum(diff_sq / var_flat + torch.log(var_flat), dim=2)
            scores = ll + self.log_priors.unsqueeze(0)
        return scores.masked_fill(~self.active_mask.unsqueeze(0), -1e9)


class FedCGSGlobalClassifier(nn.Module):
    """Closed-form FedCGS Gaussian discriminant using shared total empirical covariance."""

    def __init__(self, class_statistics: dict[str, Any], num_classes: int) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        weights = np.asarray(class_statistics["fedcgs_weights"], dtype=np.float32)
        biases = np.asarray(class_statistics["fedcgs_bias"], dtype=np.float32)
        active = np.asarray(class_statistics["active_mask"], dtype=bool)
        if weights.shape[0] != self.num_classes:
            raise ValueError(f"Expected {self.num_classes} classes in fedcgs_weights, got {weights.shape[0]}")
        self.register_buffer("weights", torch.from_numpy(weights))
        self.register_buffer("biases", torch.from_numpy(biases))
        self.register_buffer("active_mask", torch.from_numpy(active))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        z_flat = feats.reshape(int(feats.shape[0]), -1)
        scores = z_flat @ self.weights.T + self.biases.unsqueeze(0)
        return scores.masked_fill(~self.active_mask.unsqueeze(0), -1e9)


class SyntheticLinearClassifier(nn.Module):
    """Single linear classifier calibrated on synthetic activations (CCVR/FedCGS-style)."""

    def __init__(self, act_dim: int, num_classes: int) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(int(act_dim), int(num_classes)))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head(feats)


class SyntheticMLPClassifier(nn.Module):
    """WP2: Lightweight 2-layer MLP classifier calibrated on synthetic activations."""

    def __init__(
        self,
        act_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(int(act_dim)),
            nn.Linear(int(act_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(int(hidden_dim), int(num_classes)),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head(feats)


def build_statistical_classifier(
    mode: str,
    dataset: DecryptedTrainingSet,
    cfg: AmpereConfig,
    num_classes: int,
    act_dim: int,
) -> nn.Module:
    """Instantiate a statistical or lightweight classifier for Phase 3."""
    if mode == "gaussian_nb":
        if dataset.class_statistics is None:
            raise ValueError("server_classifier_mode='gaussian_nb' requires class_proto statistics.")
        return GaussianStatsClassifier(
            class_statistics=dataset.class_statistics,
            num_classes=num_classes,
        )
    if mode == "lda":
        if dataset.class_statistics is None:
            raise ValueError("server_classifier_mode='lda' requires class_proto statistics.")
        return RegularizedLDAClassifier(
            class_statistics=dataset.class_statistics,
            num_classes=num_classes,
            reg_alpha=cfg.stat_reg_alpha,
        )
    if mode == "qda":
        if dataset.class_statistics is None:
            raise ValueError("server_classifier_mode='qda' requires class_proto statistics.")
        return RegularizedQDAClassifier(
            class_statistics=dataset.class_statistics,
            num_classes=num_classes,
            reg_alpha=cfg.stat_reg_alpha,
        )
    if mode == "fedcgs_global":
        if dataset.class_statistics is None or "fedcgs_weights" not in dataset.class_statistics:
            raise ValueError(
                "server_classifier_mode='fedcgs_global' requires fedcgs_global class_statistics."
            )
        return FedCGSGlobalClassifier(
            class_statistics=dataset.class_statistics,
            num_classes=num_classes,
        )
    if mode in {"linear_calib", "aux_kd_linear"}:
        return SyntheticLinearClassifier(act_dim=act_dim, num_classes=num_classes)
    if mode == "mlp_calib":
        return SyntheticMLPClassifier(
            act_dim=act_dim,
            num_classes=num_classes,
            hidden_dim=cfg.mlp_hidden_dim,
            dropout=cfg.mlp_dropout,
        )
    raise ValueError(f"Unsupported statistical classifier mode: {mode}")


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
    """Fit a lightweight/statistical classifier and evaluate end-to-end."""
    act_dim = int(np.prod(dataset.activations.shape[1:]))
    clf = build_statistical_classifier(mode, dataset, cfg, num_classes, act_dim).to(device)
    ts = TrainingServer(server_net=clf, num_classes=num_classes)
    if mode in {"linear_calib", "aux_kd_linear", "mlp_calib"}:
        kd_alpha = cfg.aux_kd_alpha if cfg.aux_kd_alpha > 0.0 else (0.5 if mode == "aux_kd_linear" else 0.0)
        ts.train_on_activations(
            dataset,
            cfg,
            device,
            gpu_ids=None,
            teacher_head=aux_head if kd_alpha > 0.0 else None,
            kd_alpha=kd_alpha,
            kd_temperature=cfg.aux_kd_temperature,
            suppressed_classes=suppressed_classes,
        )
    eval_res = ts.evaluate_end_to_end(
        client_net=client_net,
        test_loader=test_loader,
        device=device,
        aux_head=aux_head,
        suppressed_classes=suppressed_classes,
        fallback_mode=fallback_mode,
    )
    return clf, eval_res
