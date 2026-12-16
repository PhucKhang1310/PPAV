"""Feature-inversion reconstruction attacks, complete-statistics audits & MIA for PPAV.

Evaluates adversarial exposure regimes against a trained client submodel:
  - P00a / P00b (Class-Label-Only Baselines): Empirical shadow class mean RGB and
    learned class-label decoder (prior baseline with zero activation access).
  - P01 (Plaintext Ampere): Exact per-sample activation z_i = f_client(x_i).
  - P02 (Decrypted CKKS Concat): Decrypted per-sample activation after CKKS round-trip.
  - P03 (PPAV Class Mean): Inversion of global class mean mu_c alone + best-of-K draws.
  - P03b (Complete-Statistics Surrogate Decoder): Joint decoder over {mu_c, sigma_c^2, N_c}
    (plus channel correlation R_c when covariance_mode='channel_shared').
  - P03c (Complete-Statistics White-Box Distribution Matching + Aux Prior): Batch
    gradient inversion matching {mu_c, sigma_c^2[, R_c]} initialized from auxiliary data.
  - Disambiguated MIA:
    (A) Released activation / statistics pool MIA (NN-L2, mean-L2, diagonal Gaussian LL,
        channel-cov Gaussian LL, and auxiliary-calibrated likelihood-ratio test).
    (B) Phase-1 model training MIA (aux-head negative loss & confidence).
  - P04 (Singleton Audit): Verifies custodian K_min gate and per-class policy guardrails.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ppav.aggregation.class_proto import (
    ClassProtoAggregator,
    extract_class_statistics,
    sample_structured_gaussian,
)
from ppav.config import AggregationConfig, CryptoConfig, ExperimentConfig, ShamirConfig
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
from ppav.data.datasets import DatasetBundle, get_dataset_normalization
from ppav.models.split_backbone import build_split_model
from ppav.shamir.custodian import DecryptionGate, PolicyViolationError


def denormalize_images(
    images: torch.Tensor,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> torch.Tensor:
    """Convert normalized (N, 3, H, W) tensor back to [0, 1] RGB range."""
    mean_t = torch.tensor(mean, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
    return torch.clamp(images * std_t + mean_t, 0.0, 1.0)


def compute_psnr(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute per-image PSNR (dB) on [0, 1] tensors of shape (N, C, H, W)."""
    mse = torch.mean((recon - target) ** 2, dim=(1, 2, 3)).clamp(min=1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def _gaussian_kernel_2d(window_size: int = 7, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
    g1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def compute_ssim(
    recon: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 7,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Compute per-image SSIM (Wang et al., 2004) on [0, 1] tensors of shape (N, C, H, W)."""
    channels = int(recon.shape[1])
    kernel = _gaussian_kernel_2d(window_size, sigma, channels).to(
        device=recon.device, dtype=recon.dtype
    )
    pad = window_size // 2

    mu1 = F.conv2d(recon, kernel, padding=pad, groups=channels)
    mu2 = F.conv2d(target, kernel, padding=pad, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(recon * recon, kernel, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(recon * target, kernel, padding=pad, groups=channels) - mu1_mu2

    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / den.clamp(min=1e-12)
    return ssim_map.mean(dim=(1, 2, 3))


class FeatureInversionDecoder(nn.Module):
    """Transposed-CNN attacker mapping intermediate activations (C, H, W) -> RGB (3, 32, 32)."""

    def __init__(self, act_shape: tuple[int, int, int], target_size: int = 32) -> None:
        super().__init__()
        in_ch, h, _w = act_shape
        self.target_size = target_size

        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        ]

        cur_h = h
        cur_ch = 128
        while cur_h < target_size:
            next_ch = max(cur_ch // 2, 32)
            layers.extend(
                [
                    nn.ConvTranspose2d(cur_ch, next_ch, kernel_size=4, stride=2, padding=1),
                    nn.BatchNorm2d(next_ch),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(next_ch, next_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(next_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            cur_ch = next_ch
            cur_h *= 2

        layers.extend(
            [
                nn.Conv2d(cur_ch, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 3, kernel_size=3, padding=1),
                nn.Sigmoid(),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.net(z)
        if out.shape[-1] != self.target_size or out.shape[-2] != self.target_size:
            out = F.interpolate(
                out, size=(self.target_size, self.target_size), mode="bilinear", align_corners=False
            )
        return out


class ClassLabelInversionDecoder(nn.Module):
    """T05: Class-label-only conditional decoder mapping class ID -> RGB (3, 32, 32)."""

    def __init__(self, num_classes: int, target_size: int = 32) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.target_size = int(target_size)
        self.emb = nn.Embedding(self.num_classes, 64 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        h = self.emb(labels).view(-1, 64, 4, 4)
        out = self.net(h)
        if out.shape[-1] != self.target_size or out.shape[-2] != self.target_size:
            out = F.interpolate(
                out, size=(self.target_size, self.target_size), mode="bilinear", align_corners=False
            )
        return out


def _pack_stats_feature_map(
    mu: np.ndarray,
    std: np.ndarray,
    count: int,
    corr: np.ndarray | None = None,
    include_cov_channels: bool = False,
) -> np.ndarray:
    """Stack complete released statistics {mu, std, log(1+N)[, corr_summary]} into (C_in, H, W)."""
    c_b, h, w = int(mu.shape[0]), int(mu.shape[1]), int(mu.shape[2])
    log_n = np.full((1, h, w), float(np.log1p(max(count, 1))), dtype=np.float32)
    parts = [mu.astype(np.float32), std.astype(np.float32), log_n]
    if include_cov_channels:
        if corr is not None:
            # Summarize each channel's off-diagonal correlation energy and mean signed correlation
            off_mask = ~np.eye(c_b, dtype=bool)
            ch_mean_abs = np.mean(np.abs(corr) * off_mask, axis=1).astype(np.float32)
            ch_mean_signed = np.mean(corr * off_mask, axis=1).astype(np.float32)
            cov_feats = np.concatenate([ch_mean_abs, ch_mean_signed], axis=0)[:, None, None]
            cov_map = np.broadcast_to(cov_feats, (2 * c_b, h, w)).copy()
        else:
            cov_map = np.zeros((2 * c_b, h, w), dtype=np.float32)
        parts.append(cov_map)
    return np.concatenate(parts, axis=0)


def train_inversion_decoder(
    client_net: nn.Module,
    shadow_images: torch.Tensor,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> FeatureInversionDecoder:
    """Train a black-box/surrogate inversion decoder on shadow images disjoint from targets."""
    torch.manual_seed(seed)
    client_net.to(device).eval()

    act_list: list[torch.Tensor] = []
    rgb_list: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(shadow_images), batch_size):
            batch_norm = shadow_images[start : start + batch_size].to(device)
            feats = client_net(batch_norm).detach().cpu()
            rgb = denormalize_images(batch_norm, mean, std).detach().cpu()
            act_list.append(feats)
            rgb_list.append(rgb)

    shadow_acts = torch.cat(act_list, dim=0)
    shadow_rgb = torch.cat(rgb_list, dim=0)
    act_shape = tuple(int(d) for d in shadow_acts.shape[1:])
    decoder = FeatureInversionDecoder(act_shape=act_shape, target_size=int(shadow_rgb.shape[-1])).to(
        device
    )

    loader = DataLoader(
        TensorDataset(shadow_acts, shadow_rgb),
        batch_size=batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.Adam(decoder.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    decoder.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        total = 0
        for z_batch, x_rgb in loader:
            z_batch = z_batch.to(device, non_blocking=True)
            x_rgb = x_rgb.to(device, non_blocking=True)
            optimizer.zero_grad()
            recon = decoder(z_batch)
            loss = F.mse_loss(recon, x_rgb) + 0.1 * F.l1_loss(recon, x_rgb)
            loss.backward()
            optimizer.step()
            bs = int(z_batch.size(0))
            epoch_loss += float(loss.item()) * bs
            total += bs
        scheduler.step()
        if epoch == 1 or epoch == epochs or epoch % 5 == 0:
            print(
                f"  [Privacy Decoder] Epoch {epoch}/{epochs} | loss={epoch_loss / max(total, 1):.5f}",
                flush=True,
            )

    decoder.eval()
    return decoder


def train_class_label_decoder(
    shadow_labels: torch.Tensor,
    shadow_rgb: torch.Tensor,
    num_classes: int,
    device: torch.device,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 42,
) -> ClassLabelInversionDecoder:
    """T05: Train a class-label-only reconstruction decoder on the shadow split."""
    torch.manual_seed(seed)
    decoder = ClassLabelInversionDecoder(
        num_classes=num_classes, target_size=int(shadow_rgb.shape[-1])
    ).to(device)
    loader = DataLoader(
        TensorDataset(shadow_labels.long(), shadow_rgb),
        batch_size=batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.Adam(decoder.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    decoder.train()
    for _epoch in range(1, epochs + 1):
        for y_batch, x_rgb in loader:
            y_batch = y_batch.to(device, non_blocking=True)
            x_rgb = x_rgb.to(device, non_blocking=True)
            optimizer.zero_grad()
            recon = decoder(y_batch)
            loss = F.mse_loss(recon, x_rgb) + 0.1 * F.l1_loss(recon, x_rgb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    decoder.eval()
    return decoder


def train_complete_stats_decoder(
    shadow_acts: np.ndarray,
    shadow_labels: np.ndarray,
    shadow_rgb: torch.Tensor,
    num_classes: int,
    device: torch.device,
    include_cov_channels: bool = False,
    num_subsets_per_class: int = 60,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> FeatureInversionDecoder:
    """T04/T11: Train surrogate decoder taking complete statistics {mu, std, log(1+N)[, R]}."""
    rng = np.random.default_rng(seed + 101)
    torch.manual_seed(seed + 101)

    stat_inputs: list[np.ndarray] = []
    target_rgbs: list[torch.Tensor] = []
    rgb_cpu = shadow_rgb.detach().cpu()

    for cls in range(num_classes):
        pos = np.where(shadow_labels == cls)[0]
        if len(pos) < 2:
            continue
        max_sub = min(len(pos), 64)
        for _ in range(num_subsets_per_class):
            sub_n = int(rng.integers(2, max(max_sub, 2) + 1))
            chosen = rng.choice(pos, size=sub_n, replace=False)
            sub_acts = shadow_acts[chosen]
            mu = np.mean(sub_acts, axis=0, dtype=np.float64).astype(np.float32)
            var = np.maximum(np.var(sub_acts.astype(np.float64), axis=0), 1e-6).astype(np.float32)
            std_arr = np.sqrt(var).astype(np.float32)
            corr = None
            if include_cov_channels and sub_acts.ndim >= 3 and sub_acts.shape[1] > 1:
                c_b = int(sub_acts.shape[1])
                centered = (sub_acts.astype(np.float64) - mu[None, ...]).reshape(sub_n, c_b, -1)
                cov_m = np.einsum("ncp,ndp->cd", centered, centered) / float(
                    max(sub_n * centered.shape[2], 1)
                )
                d_v = np.sqrt(np.maximum(np.diag(cov_m), 1e-6))
                corr = np.clip(cov_m / np.outer(d_v, d_v), -1.0, 1.0)
                np.fill_diagonal(corr, 1.0)
            stat_map = _pack_stats_feature_map(
                mu, std_arr, sub_n, corr=corr, include_cov_channels=include_cov_channels
            )
            member_idx = int(rng.choice(chosen))
            stat_inputs.append(stat_map)
            target_rgbs.append(rgb_cpu[member_idx])

    x_stats = torch.from_numpy(np.stack(stat_inputs, axis=0))
    y_rgb = torch.stack(target_rgbs, dim=0)
    in_shape = tuple(int(d) for d in x_stats.shape[1:])
    decoder = FeatureInversionDecoder(
        act_shape=in_shape, target_size=int(y_rgb.shape[-1])
    ).to(device)
    loader = DataLoader(TensorDataset(x_stats, y_rgb), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    decoder.train()
    for _epoch in range(1, epochs + 1):
        for s_batch, r_batch in loader:
            s_batch = s_batch.to(device, non_blocking=True)
            r_batch = r_batch.to(device, non_blocking=True)
            optimizer.zero_grad()
            recon = decoder(s_batch)
            loss = F.mse_loss(recon, r_batch) + 0.1 * F.l1_loss(recon, r_batch)
            loss.backward()
            optimizer.step()
        scheduler.step()

    decoder.eval()
    return decoder


def _whitebox_refine(
    client_net: nn.Module,
    init_rgb: torch.Tensor,
    target_z: torch.Tensor,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    steps: int = 80,
    lr: float = 0.03,
    tv_weight: float = 1e-3,
) -> torch.Tensor:
    """White-box gradient refinement matching individual or mean activation."""
    if steps <= 0:
        return init_rgb
    client_net.eval()
    mean_t = torch.tensor(mean, device=init_rgb.device, dtype=init_rgb.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=init_rgb.device, dtype=init_rgb.dtype).view(1, 3, 1, 1)

    clamped = init_rgb.detach().clamp(1e-4, 1.0 - 1e-4)
    logits = torch.log(clamped / (1.0 - clamped)).clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        x_rgb = torch.sigmoid(logits)
        x_norm = (x_rgb - mean_t) / std_t
        z_pred = client_net(x_norm)
        feat_loss = F.mse_loss(z_pred, target_z)
        tv_h = torch.mean(torch.abs(x_rgb[:, :, 1:, :] - x_rgb[:, :, :-1, :]))
        tv_w = torch.mean(torch.abs(x_rgb[:, :, :, 1:] - x_rgb[:, :, :, :-1]))
        loss = feat_loss + tv_weight * (tv_h + tv_w)
        loss.backward()
        opt.step()

    with torch.no_grad():
        return torch.sigmoid(logits).detach()


def _whitebox_complete_stats_attack(
    client_net: nn.Module,
    init_batch_rgb: torch.Tensor,
    target_mu: torch.Tensor,
    target_var: torch.Tensor,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    target_corr: torch.Tensor | None = None,
    steps: int = 60,
    lr: float = 0.03,
    tv_weight: float = 1e-3,
    aux_anchor_weight: float = 0.05,
) -> torch.Tensor:
    """T04/T11: Optimize a batch of B images to match {mu_c, sigma_c^2[, R_c]} + aux prior."""
    if steps <= 0:
        return init_batch_rgb
    client_net.eval()
    device = init_batch_rgb.device
    mean_t = torch.tensor(mean, device=device, dtype=init_batch_rgb.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=init_batch_rgb.dtype).view(1, 3, 1, 1)

    aux_anchor = init_batch_rgb.detach().clone()
    clamped = aux_anchor.clamp(1e-4, 1.0 - 1e-4)
    logits = torch.log(clamped / (1.0 - clamped)).clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        x_rgb = torch.sigmoid(logits)
        x_norm = (x_rgb - mean_t) / std_t
        z_pred = client_net(x_norm)  # (B, C, H, W)
        batch_mu = z_pred.mean(dim=0)
        batch_var = z_pred.var(dim=0, unbiased=False)
        loss = F.mse_loss(batch_mu, target_mu) + F.mse_loss(batch_var, target_var)

        if target_corr is not None and z_pred.ndim >= 3 and z_pred.shape[1] > 1:
            bsz, c_b = int(z_pred.shape[0]), int(z_pred.shape[1])
            centered = (z_pred - batch_mu.unsqueeze(0)).reshape(bsz, c_b, -1)
            cov_b = torch.einsum("ncp,ndp->cd", centered, centered) / float(
                max(bsz * centered.shape[2], 1)
            )
            diag_std = torch.sqrt(torch.diag(cov_b).clamp(min=1e-6))
            corr_b = cov_b / torch.outer(diag_std, diag_std)
            loss = loss + 0.5 * F.mse_loss(corr_b, target_corr)

        tv_h = torch.mean(torch.abs(x_rgb[:, :, 1:, :] - x_rgb[:, :, :-1, :]))
        tv_w = torch.mean(torch.abs(x_rgb[:, :, :, 1:] - x_rgb[:, :, :, :-1]))
        aux_reg = F.mse_loss(x_rgb, aux_anchor)
        total_loss = loss + tv_weight * (tv_h + tv_w) + aux_anchor_weight * aux_reg
        total_loss.backward()
        opt.step()

    with torch.no_grad():
        return torch.sigmoid(logits).detach()


def audit_singleton_class_privacy(
    act_shape: tuple[int, ...] = (16, 8, 8),
    seed: int = 42,
) -> dict[str, Any]:
    """P04: Audit protocol behavior when a class has k=1 client or n=1 sample."""
    rng = np.random.default_rng(seed)
    client_ids = ["uav_0", "uav_1", "uav_2"]
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(CryptoConfig(scheme="none"))
    pub_ctx, secret = crypto.keygen()

    singleton_act = rng.normal(loc=3.5, scale=0.5, size=(1, *act_shape)).astype(np.float32)
    per_client: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for idx, cid in enumerate(client_ids):
        c12_acts = rng.normal(loc=float(idx), scale=0.3, size=(8, *act_shape)).astype(np.float32)
        c12_lbls = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
        if idx == 0:
            acts = np.concatenate([singleton_act, c12_acts], axis=0)
            lbls = np.concatenate([np.array([0], dtype=np.int64), c12_lbls], axis=0)
        else:
            acts, lbls = c12_acts, c12_lbls
        per_client[cid] = (acts, lbls)

    shamir_cfg = ShamirConfig(
        enabled=True, num_custodians=3, threshold=2, mode="key_split", min_contributors=3
    )

    # Test 1: Global K_min gate rejects 1-client aggregate
    pub_ctx.metadata["session_id"] = "p04_single"
    pub_ctx.metadata["release_scope"] = "p04_single_scope"
    gate1 = build_decryption_gate(secret=secret, pub_ctx=pub_ctx, shamir_cfg=shamir_cfg, client_auth_keys=auth_keys)
    agg_unrestricted = ClassProtoAggregator(
        num_classes=3, estimate_variance=True, synthetic_samples_per_prototype=0, min_class_contributors=1
    )
    single_upload = [
        agg_unrestricted.client_prepare("uav_0", *per_client["uav_0"], crypto, pub_ctx, auth_keys["uav_0"], rng)
    ]
    single_agg = agg_unrestricted.server_aggregate(single_upload, crypto, pub_ctx, rng)
    global_gate_rejected_single_client = False
    try:
        crypto.decrypt_batch_with_gate(
            single_agg.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate1,
            manifest=single_agg.manifest,
            verify_aggregate_fn=single_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        global_gate_rejected_single_client = True

    # Test 2: 3 clients total, Class 0 has k=1 & n=1 (permissive control min_class_contributors=1)
    pub_ctx.metadata["session_id"] = "p04_unrestricted"
    pub_ctx.metadata["release_scope"] = "p04_unrestricted_scope"
    gate2 = build_decryption_gate(secret=secret, pub_ctx=pub_ctx, shamir_cfg=shamir_cfg, client_auth_keys=auth_keys)
    all_uploads_t2 = [
        agg_unrestricted.client_prepare(cid, *per_client[cid], crypto, pub_ctx, auth_keys[cid], rng)
        for cid in client_ids
    ]
    unrestricted_agg = agg_unrestricted.server_aggregate(all_uploads_t2, crypto, pub_ctx, rng)
    dec_unrestricted = crypto.decrypt_batch_with_gate(
        unrestricted_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate2,
        manifest=unrestricted_agg.manifest,
        verify_aggregate_fn=unrestricted_agg.verify_aggregate_fn,
    )
    ds_unrestricted = agg_unrestricted.post_decrypt(dec_unrestricted, unrestricted_agg, rng)
    cls0_idx = int(np.where(ds_unrestricted.hard_labels == 0)[0][0])
    singleton_l2_error = float(np.linalg.norm(ds_unrestricted.activations[cls0_idx] - singleton_act[0]))

    # Test 3: Same 3 clients with strict min_class_contributors=3 suppresses Class 0
    pub_ctx.metadata["session_id"] = "p04_strict"
    pub_ctx.metadata["release_scope"] = "p04_strict_scope"
    strict_agg_cfg = AggregationConfig(
        method="class_proto",
        min_class_contributors=3,
        min_class_samples=10,
        max_client_class_share=0.8,
    )
    gate3 = build_decryption_gate(
        secret=secret,
        pub_ctx=pub_ctx,
        shamir_cfg=shamir_cfg,
        client_auth_keys=auth_keys,
        agg_cfg=strict_agg_cfg,
    )
    agg_strict = ClassProtoAggregator(
        num_classes=3,
        estimate_variance=True,
        synthetic_samples_per_prototype=0,
        min_class_contributors=3,
        min_class_samples=10,
        max_client_class_share=0.8,
    )
    all_uploads_t3 = [
        agg_strict.client_prepare(cid, *per_client[cid], crypto, pub_ctx, auth_keys[cid], rng)
        for cid in client_ids
    ]
    strict_agg = agg_strict.server_aggregate(all_uploads_t3, crypto, pub_ctx, rng)
    dec_strict = crypto.decrypt_batch_with_gate(
        strict_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate3,
        manifest=strict_agg.manifest,
        verify_aggregate_fn=strict_agg.verify_aggregate_fn,
    )
    ds_strict = agg_strict.post_decrypt(dec_strict, strict_agg, rng)
    singleton_suppressed = 0 in ds_strict.stats.get("suppressed_classes", []) and not bool(
        np.any(ds_strict.hard_labels == 0)
    )

    return {
        "global_gate_rejected_single_client": global_gate_rejected_single_client,
        "unrestricted_singleton_released": True,
        "unrestricted_singleton_l2_error": singleton_l2_error,
        "strict_min_class_contributors": 3,
        "strict_min_class_samples": 10,
        "strict_max_client_class_share": 0.8,
        "strict_singleton_suppressed": singleton_suppressed,
        "strict_suppressed_classes": list(ds_strict.stats.get("suppressed_classes", [])),
        "strict_released_classes": sorted(set(int(y) for y in ds_strict.hard_labels.tolist())),
    }


def _summarize_metric(values: torch.Tensor) -> dict[str, float]:
    arr = values.detach().cpu().numpy().astype(np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
    }


def _compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact ROC-AUC via rank statistics (no external dependency required)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    pos_rank_sum = float(np.sum(ranks[sorted_y == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _diag_gaussian_loglik(
    acts: np.ndarray,
    labels: np.ndarray,
    means: dict[int, np.ndarray],
    vars_map: dict[int, np.ndarray],
    var_floor: float = 1e-4,
) -> np.ndarray:
    scores = np.empty(len(acts), dtype=np.float64)
    for i in range(len(acts)):
        cls = int(labels[i])
        z = acts[i].reshape(-1).astype(np.float64)
        mu = means[cls].reshape(-1).astype(np.float64)
        var = np.maximum(vars_map[cls].reshape(-1).astype(np.float64), var_floor)
        scores[i] = -0.5 * float(np.sum(((z - mu) ** 2) / var + np.log(var)))
    return scores


def _channel_cov_gaussian_loglik(
    acts: np.ndarray,
    labels: np.ndarray,
    means: dict[int, np.ndarray],
    vars_map: dict[int, np.ndarray],
    chols_map: dict[int, np.ndarray],
    var_floor: float = 1e-4,
) -> np.ndarray:
    chol_invs = {c: np.linalg.inv(np.asarray(l_mat, dtype=np.float64)) for c, l_mat in chols_map.items()}
    corr_logdets = {
        c: float(2.0 * np.sum(np.log(np.maximum(np.diag(l_mat), 1e-8))))
        for c, l_mat in chols_map.items()
    }
    scores = np.empty(len(acts), dtype=np.float64)
    for i in range(len(acts)):
        cls = int(labels[i])
        z = acts[i].astype(np.float64)
        mu = means[cls].astype(np.float64)
        var = np.maximum(vars_map[cls].astype(np.float64), var_floor)
        c_b = int(mu.shape[0])
        spatial_p = int(np.prod(mu.shape[1:]))
        resid = ((z - mu) / np.sqrt(var)).reshape(c_b, spatial_p)
        if cls in chol_invs:
            whitened = chol_invs[cls] @ resid
            quad = float(np.sum(whitened * whitened))
            logdet = float(np.sum(np.log(var))) + float(spatial_p) * corr_logdets[cls]
        else:
            quad = float(np.sum(resid * resid))
            logdet = float(np.sum(np.log(var)))
        scores[i] = -0.5 * (quad + logdet)
    return scores


def _evaluate_membership_leakage(
    member_acts: np.ndarray,
    member_labels: np.ndarray,
    nonmember_acts: np.ndarray,
    nonmember_labels: np.ndarray,
    class_means: dict[int, np.ndarray],
    class_vars: dict[int, np.ndarray] | None = None,
    class_counts: dict[int, int] | None = None,
    class_chols: dict[int, np.ndarray] | None = None,
    aux_means: dict[int, np.ndarray] | None = None,
    aux_vars: dict[int, np.ndarray] | None = None,
    aux_chols: dict[int, np.ndarray] | None = None,
    member_aux_losses: np.ndarray | None = None,
    nonmember_aux_losses: np.ndarray | None = None,
    member_aux_confs: np.ndarray | None = None,
    nonmember_aux_confs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate disambiguated MIA: (A) Released-pool/stats MIA and (B) Phase-1 model MIA."""
    m_flat = member_acts.reshape(len(member_acts), -1).astype(np.float32)
    nm_flat = nonmember_acts.reshape(len(nonmember_acts), -1).astype(np.float32)

    # A1. Individual-activation pool exposure (Ampere reference: NN-L2 against released pool)
    pool_sq = np.sum(m_flat * m_flat, axis=1)
    nm_sq = np.sum(nm_flat * nm_flat, axis=1)
    dists_sq = np.maximum(nm_sq[:, None] + pool_sq[None, :] - 2.0 * (nm_flat @ m_flat.T), 0.0)
    nm_min_l2 = np.sqrt(np.min(dists_sq, axis=1))
    m_min_l2 = np.zeros(len(m_flat), dtype=np.float32)

    y_true = np.concatenate([np.ones(len(m_flat)), np.zeros(len(nm_flat))])
    indiv_auc = _compute_roc_auc(y_true, np.concatenate([-m_min_l2, -nm_min_l2]))

    # A2. PPAV class-mean exposure: negative L2 distance to mu_c
    m_mean_l2 = np.array(
        [
            float(np.linalg.norm(m_flat[i] - class_means[int(member_labels[i])].reshape(-1)))
            for i in range(len(m_flat))
        ],
        dtype=np.float64,
    )
    nm_mean_l2 = np.array(
        [
            float(np.linalg.norm(nm_flat[i] - class_means[int(nonmember_labels[i])].reshape(-1)))
            for i in range(len(nm_flat))
        ],
        dtype=np.float64,
    )
    ppav_mean_auc = _compute_roc_auc(y_true, np.concatenate([-m_mean_l2, -nm_mean_l2]))

    result: dict[str, Any] = {
        "num_members_eval": int(len(m_flat)),
        "num_nonmembers_eval": int(len(nm_flat)),
        "individual_activation_mia_auc": indiv_auc,
        "ppav_class_mean_mia_auc": ppav_mean_auc,
        "member_dist_to_class_mean_avg": float(np.mean(m_mean_l2)),
        "nonmember_dist_to_class_mean_avg": float(np.mean(nm_mean_l2)),
        "protocol_specification": {
            "activation_pool_mia_definition": (
                "Distinguishes client training samples included in the Phase 2 released "
                "representation from disjoint test-set non-members."
            ),
            "phase1_model_mia_definition": (
                "Distinguishes Phase 1 training members from disjoint test non-members "
                "using client_net + aux_head loss and true-class confidence (independent "
                "of Phase 2 statistical release)."
            ),
            "scoring_functions": [
                "ampere_nn_l2: -min_j ||z - z_j||_2 over released activation pool",
                "ppav_mean_l2: -||z - mu_c||_2",
                "ppav_diag_gaussian_ll: log N(z | mu_c, diag(sigma_c^2))",
                "ppav_complete_stats_aux_lrt: log N(z | mu_c, sigma_c^2) - log N(z | mu_c^aux, sigma_c^{aux,2})",
                "ppav_channel_cov_ll: log N(z | mu_c, D_{c,p} R_c D_{c,p})",
            ],
        },
    }

    # A3. Diagonal Gaussian log-likelihood & auxiliary-calibrated likelihood ratio (complete stats)
    if class_vars:
        m_dll = _diag_gaussian_loglik(member_acts, member_labels, class_means, class_vars)
        nm_dll = _diag_gaussian_loglik(nonmember_acts, nonmember_labels, class_means, class_vars)
        result["ppav_diag_gaussian_ll_mia_auc"] = _compute_roc_auc(
            y_true, np.concatenate([m_dll, nm_dll])
        )
        if aux_means and aux_vars:
            m_aux_dll = _diag_gaussian_loglik(member_acts, member_labels, aux_means, aux_vars)
            nm_aux_dll = _diag_gaussian_loglik(
                nonmember_acts, nonmember_labels, aux_means, aux_vars
            )
            # Count-weighted likelihood ratio using {mu_c, sigma_c^2, N_c} + auxiliary shadow stats
            m_lrt = m_dll - m_aux_dll
            nm_lrt = nm_dll - nm_aux_dll
            if class_counts:
                m_inv_n = np.array(
                    [1.0 / max(float(class_counts.get(int(y), 1)), 1.0) for y in member_labels],
                    dtype=np.float64,
                )
                nm_inv_n = np.array(
                    [1.0 / max(float(class_counts.get(int(y), 1)), 1.0) for y in nonmember_labels],
                    dtype=np.float64,
                )
                result["ppav_complete_stats_aux_lrt_mia_auc"] = _compute_roc_auc(
                    y_true, np.concatenate([m_lrt, nm_lrt])
                )
                result["ppav_complete_stats_count_scaled_lrt_mia_auc"] = _compute_roc_auc(
                    y_true, np.concatenate([m_lrt * m_inv_n, nm_lrt * nm_inv_n])
                )
            else:
                result["ppav_complete_stats_aux_lrt_mia_auc"] = _compute_roc_auc(
                    y_true, np.concatenate([m_lrt, nm_lrt])
                )

        # A4. Shared channel-covariance Gaussian log-likelihood & LRT (T11)
        if class_chols:
            m_cll = _channel_cov_gaussian_loglik(
                member_acts, member_labels, class_means, class_vars, class_chols
            )
            nm_cll = _channel_cov_gaussian_loglik(
                nonmember_acts, nonmember_labels, class_means, class_vars, class_chols
            )
            result["ppav_channel_cov_ll_mia_auc"] = _compute_roc_auc(
                y_true, np.concatenate([m_cll, nm_cll])
            )
            if aux_means and aux_vars and aux_chols:
                m_aux_cll = _channel_cov_gaussian_loglik(
                    member_acts, member_labels, aux_means, aux_vars, aux_chols
                )
                nm_aux_cll = _channel_cov_gaussian_loglik(
                    nonmember_acts, nonmember_labels, aux_means, aux_vars, aux_chols
                )
                result["ppav_channel_cov_aux_lrt_mia_auc"] = _compute_roc_auc(
                    y_true, np.concatenate([m_cll - m_aux_cll, nm_cll - nm_aux_cll])
                )

    # B. Phase-1 Model Training MIA (client_net + aux_head loss & confidence)
    if member_aux_losses is not None and nonmember_aux_losses is not None:
        result["phase1_model_aux_loss_mia_auc"] = _compute_roc_auc(
            y_true, np.concatenate([-member_aux_losses, -nonmember_aux_losses])
        )
    if member_aux_confs is not None and nonmember_aux_confs is not None:
        result["phase1_model_aux_conf_mia_auc"] = _compute_roc_auc(
            y_true, np.concatenate([member_aux_confs, nonmember_aux_confs])
        )

    return result


def _compute_aux_class_stats(
    shadow_acts: np.ndarray,
    shadow_lbls: np.ndarray,
    num_classes: int,
    compute_cov: bool = False,
    shrinkage: float = 0.05,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute shadow/auxiliary class means, variances, and optional channel Cholesky factors."""
    from ppav.aggregation.class_proto import reconstruct_channel_correlation

    aux_means: dict[int, np.ndarray] = {}
    aux_vars: dict[int, np.ndarray] = {}
    aux_chols: dict[int, np.ndarray] = {}
    for cls in range(num_classes):
        mask = shadow_lbls == cls
        if not np.any(mask):
            continue
        sub = shadow_acts[mask]
        mu = np.mean(sub, axis=0, dtype=np.float64).astype(np.float32)
        sec = np.mean(sub.astype(np.float64) ** 2, axis=0).astype(np.float32)
        var = np.maximum(sec - mu * mu, 1e-6).astype(np.float32)
        aux_means[cls] = mu
        aux_vars[cls] = var
        if compute_cov and len(sub) > 1 and sub.ndim >= 3 and sub.shape[1] > 1:
            cov_u = ClassProtoAggregator._compute_cross_channel_upper(sub)
            _, chol = reconstruct_channel_correlation(mu, sec, cov_u, len(sub), shrinkage=shrinkage)
            aux_chols[cls] = chol
    return aux_means, aux_vars, aux_chols


def audit_multi_release_cumulative_leakage(
    per_client_acts: dict[str, tuple[np.ndarray, np.ndarray]],
    nonmember_acts: np.ndarray,
    nonmember_labels: np.ndarray,
    num_classes: int,
    seed: int = 42,
) -> dict[str, Any]:
    """WP4: Audit cumulative disclosure across multiple releases & cohort-differencing risk.

    1. Verifies that PPAV's release_scope guard blocks single-client cohort differencing
       (releasing cohort U then U \\ {uav_0} in the same scope).
    2. Quantifies the exact differencing vulnerability if the guard were disabled: an
       adversary subtracting the two unguarded class sums recovers uav_0's exact local
       class sum (L2 error ~ 0).
    3. Evaluates cumulative MIA AUC across R in {1, 2, 5} authorized releases over
       independent/bootstrapped cohorts (max-score and sum-score accumulation across R).
    """
    rng = np.random.default_rng(seed)
    client_ids = sorted(per_client_acts.keys())

    # 1. Verify scope guard blocks overlapping single-client differencing
    crypto = build_crypto_backend(CryptoConfig(scheme="none"))
    pub_ctx, secret = crypto.keygen()
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    pub_ctx.metadata["client_ids"] = list(client_ids)
    pub_ctx.metadata["release_scope"] = "multi_release_fixed_scope"
    shamir_cfg = ShamirConfig(
        enabled=True,
        num_custodians=3,
        threshold=2,
        min_contributors=min(3, len(client_ids)),
        prevent_replay=True,
    )
    gate = build_decryption_gate(secret, pub_ctx, shamir_cfg, auth_keys)
    agg = ClassProtoAggregator(
        num_classes=num_classes, estimate_variance=True, synthetic_samples_per_prototype=0
    )

    pub_ctx.metadata["session_id"] = "mr_sess_full"
    up_full = [agg.client_prepare(c, *per_client_acts[c], crypto, pub_ctx, auth_keys[c], rng) for c in client_ids]
    enc_full = agg.server_aggregate(up_full, crypto, pub_ctx, rng)
    _ = crypto.decrypt_batch_with_gate(
        enc_full.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate,
        manifest=enc_full.manifest,
        verify_aggregate_fn=enc_full.verify_aggregate_fn,
    )

    differencing_blocked_by_scope_guard = False
    if len(client_ids) >= 2:
        pub_ctx.metadata["session_id"] = "mr_sess_minus_one"
        up_sub = [
            agg.client_prepare(c, *per_client_acts[c], crypto, pub_ctx, auth_keys[c], rng)
            for c in client_ids[1:]
        ]
        enc_sub = agg.server_aggregate(up_sub, crypto, pub_ctx, rng)
        try:
            crypto.decrypt_batch_with_gate(
                enc_sub.encrypted_vectors,
                pub_ctx=pub_ctx,
                gate=gate,
                manifest=enc_sub.manifest,
                verify_aggregate_fn=enc_sub.verify_aggregate_fn,
            )
        except PolicyViolationError:
            differencing_blocked_by_scope_guard = True

    # 2. Quantify unguarded differencing L2 error (why scope guard is mandatory)
    u0_x, u0_y = per_client_acts[client_ids[0]]
    diff_errors: list[float] = []
    for cls in range(num_classes):
        m0 = u0_y == cls
        if not np.any(m0):
            continue
        true_u0_sum = np.sum(u0_x[m0].astype(np.float64), axis=0)
        full_sum = sum(
            np.sum(per_client_acts[c][0][per_client_acts[c][1] == cls].astype(np.float64), axis=0)
            for c in client_ids
            if np.any(per_client_acts[c][1] == cls)
        )
        rest_sum = sum(
            np.sum(per_client_acts[c][0][per_client_acts[c][1] == cls].astype(np.float64), axis=0)
            for c in client_ids[1:]
            if np.any(per_client_acts[c][1] == cls)
        )
        diff_errors.append(float(np.linalg.norm((full_sum - rest_sum) - true_u0_sum)))

    # 3. Cumulative MIA across R in {1, 2, 5} authorized releases (e.g., R independent snapshots)
    all_m_acts = np.concatenate([per_client_acts[c][0] for c in client_ids], axis=0)
    all_m_lbls = np.concatenate([per_client_acts[c][1] for c in client_ids], axis=0)
    n_eval = min(len(nonmember_acts), len(all_m_acts))
    m_idx = rng.choice(len(all_m_acts), size=n_eval, replace=False)
    eval_m_x, eval_m_y = all_m_acts[m_idx], all_m_lbls[m_idx]
    eval_nm_x, eval_nm_y = nonmember_acts[:n_eval], nonmember_labels[:n_eval]
    y_true = np.concatenate([np.ones(n_eval), np.zeros(n_eval)])

    cumulative_mia_by_releases: dict[str, dict[str, float]] = {}
    release_m_scores: list[np.ndarray] = []
    release_nm_scores: list[np.ndarray] = []
    for r in range(1, 6):
        # Each authorized release aggregates a random >= K_min subset (simulating multi-round churn)
        sub_k = max(min(len(client_ids), 3), len(client_ids) - (r % max(len(client_ids) - 2, 1)))
        chosen_c = rng.choice(client_ids, size=sub_k, replace=False).tolist()
        rx = np.concatenate([per_client_acts[c][0] for c in chosen_c], axis=0)
        ry = np.concatenate([per_client_acts[c][1] for c in chosen_c], axis=0)
        r_means, r_vars = {}, {}
        for cls in range(num_classes):
            mask = ry == cls
            if np.any(mask):
                r_means[cls] = np.mean(rx[mask], axis=0, dtype=np.float64).astype(np.float32)
                r_vars[cls] = np.maximum(np.var(rx[mask].astype(np.float64), axis=0), 1e-4).astype(
                    np.float32
                )
            else:
                r_means[cls] = np.zeros(all_m_acts.shape[1:], dtype=np.float32)
                r_vars[cls] = np.ones(all_m_acts.shape[1:], dtype=np.float32)
        release_m_scores.append(_diag_gaussian_loglik(eval_m_x, eval_m_y, r_means, r_vars))
        release_nm_scores.append(_diag_gaussian_loglik(eval_nm_x, eval_nm_y, r_means, r_vars))

        if r in (1, 2, 5):
            # Attacker aggregates log-likelihood scores across all R observed releases
            sum_m = np.sum(release_m_scores, axis=0)
            sum_nm = np.sum(release_nm_scores, axis=0)
            max_m = np.max(release_m_scores, axis=0)
            max_nm = np.max(release_nm_scores, axis=0)
            cumulative_mia_by_releases[f"R_{r}"] = {
                "sum_ll_mia_auc": _compute_roc_auc(y_true, np.concatenate([sum_m, sum_nm])),
                "max_ll_mia_auc": _compute_roc_auc(y_true, np.concatenate([max_m, max_nm])),
            }

    return {
        "differencing_blocked_by_scope_guard": differencing_blocked_by_scope_guard,
        "unguarded_differencing_max_l2_err": float(max(diff_errors)) if diff_errors else 0.0,
        "cumulative_mia_by_releases": cumulative_mia_by_releases,
    }


def evaluate_privacy_regimes(
    cfg: ExperimentConfig,
    checkpoint_path: str | Path,
    bundle: DatasetBundle,
    device: torch.device,
    num_targets_per_class: int = 10,
    decoder_epochs: int = 25,
    whitebox_refine_steps: int = 0,
    synth_draws_per_target: int = 5,
    save_visual_path: str | Path | None = None,
    covariance_mode: str = "diagonal",
    covariance_shrinkage: float = 0.05,
    evaluate_complete_stats: bool = True,
    distmatch_steps: int = 60,
    distmatch_batch_size: int = 8,
) -> dict[str, Any]:
    """Run complete privacy suite: P00 (label-only), P01-P03c, disambiguated MIA, and P04."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    split_model = build_split_model(cfg.model, num_classes=bundle.num_classes)
    split_model.client_net.load_state_dict(ckpt["client_state"])
    client_net = split_model.client_net.to(device).eval()
    aux_head = None
    if "aux_state" in ckpt:
        split_model.aux_head.load_state_dict(ckpt["aux_state"])
        aux_head = split_model.aux_head.to(device).eval()

    mean, std = get_dataset_normalization(bundle.dataset_name)

    # Split test_loader deterministically into shadow (auxiliary) and disjoint target images
    all_test_imgs: list[torch.Tensor] = []
    all_test_lbls: list[torch.Tensor] = []
    for imgs, lbls in bundle.test_loader:
        all_test_imgs.append(imgs)
        all_test_lbls.append(lbls)
    test_imgs = torch.cat(all_test_imgs, dim=0)
    test_lbls = torch.cat(all_test_lbls, dim=0)

    target_indices: list[int] = []
    for cls in range(bundle.num_classes):
        cls_pos = torch.where(test_lbls == cls)[0].tolist()
        target_indices.extend(cls_pos[:num_targets_per_class])
    target_set = set(target_indices)
    shadow_indices = [i for i in range(len(test_imgs)) if i not in target_set]

    shadow_imgs = test_imgs[shadow_indices]
    shadow_lbls = test_lbls[shadow_indices]
    target_imgs = test_imgs[target_indices]
    target_lbls = test_lbls[target_indices]
    target_rgb = denormalize_images(target_imgs.to(device), mean, std)
    shadow_rgb_cpu = denormalize_images(shadow_imgs, mean, std).detach().cpu()

    # Pre-extract shadow activations once for auxiliary stats & complete-stats decoder
    shadow_act_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(shadow_imgs), 128):
            b = shadow_imgs[start : start + 128].to(device)
            shadow_act_parts.append(client_net(b).detach().cpu().numpy().astype(np.float32))
    shadow_acts_np = np.concatenate(shadow_act_parts, axis=0)
    shadow_lbls_np = shadow_lbls.numpy().astype(np.int64)

    # ------------------------------------------------------------------
    # 0. T05: Class-Label-Only Reconstruction Baselines (Empirical + Learned)
    # ------------------------------------------------------------------
    emp_cls_rgb: dict[int, torch.Tensor] = {}
    for cls in range(bundle.num_classes):
        c_pos = torch.where(shadow_lbls == cls)[0]
        if len(c_pos) > 0:
            emp_cls_rgb[cls] = shadow_rgb_cpu[c_pos].mean(dim=0)
        else:
            emp_cls_rgb[cls] = torch.full((3, 32, 32), 0.5)
    p00a_recon = torch.stack([emp_cls_rgb[int(y)] for y in target_lbls.tolist()], dim=0).to(device)
    p00a_psnr = compute_psnr(p00a_recon, target_rgb)
    p00a_ssim = compute_ssim(p00a_recon, target_rgb)

    label_decoder = train_class_label_decoder(
        shadow_labels=shadow_lbls,
        shadow_rgb=shadow_rgb_cpu,
        num_classes=bundle.num_classes,
        device=device,
        epochs=decoder_epochs,
        seed=cfg.seed,
    )
    with torch.no_grad():
        p00b_recon = label_decoder(target_lbls.to(device).long())
    p00b_psnr = compute_psnr(p00b_recon, target_rgb)
    p00b_ssim = compute_ssim(p00b_recon, target_rgb)

    print(
        f"[Privacy] Training FeatureInversionDecoder on {len(shadow_imgs)} shadow images "
        f"(act_shape={split_model.activation_shape}, cov={covariance_mode})...",
        flush=True,
    )
    decoder = train_inversion_decoder(
        client_net=client_net,
        shadow_images=shadow_imgs,
        mean=mean,
        std=std,
        device=device,
        epochs=decoder_epochs,
        seed=cfg.seed,
    )

    # ------------------------------------------------------------------
    # 1. P01: Plaintext Ampere (Individual Activations)
    # ------------------------------------------------------------------
    with torch.no_grad():
        target_z = client_net(target_imgs.to(device))
        p01_recon = decoder(target_z)
    if whitebox_refine_steps > 0:
        p01_recon = _whitebox_refine(
            client_net, p01_recon, target_z.detach(), mean, std, steps=whitebox_refine_steps
        )
    p01_psnr = compute_psnr(p01_recon, target_rgb)
    p01_ssim = compute_ssim(p01_recon, target_rgb)

    # ------------------------------------------------------------------
    # 2. P02: Decrypted CKKS Concat (Individual Activations via CKKS)
    # ------------------------------------------------------------------
    ckks_backend = build_crypto_backend(
        CryptoConfig(
            scheme="ckks",
            ckks_poly_modulus_degree=cfg.crypto.ckks_poly_modulus_degree,
            ckks_coeff_mod_bit_sizes=list(cfg.crypto.ckks_coeff_mod_bit_sizes),
            ckks_global_scale_bits=cfg.crypto.ckks_global_scale_bits,
        )
    )
    pub_ctx, ckks_secret = ckks_backend.keygen()
    z_np = target_z.detach().cpu().numpy().astype(np.float32)
    enc_indiv = [ckks_backend.encrypt_tensor(z_np[i], pub_ctx) for i in range(len(z_np))]
    dec_indiv = ckks_backend.decrypt_batch_from_key_bytes(
        enc_indiv, ckks_secret.serialized, pub_ctx
    )
    z_ckks_t = torch.from_numpy(np.stack(dec_indiv, axis=0).astype(np.float32)).to(device)
    ckks_act_l2_err = float(
        torch.mean(torch.norm((z_ckks_t - target_z).flatten(1), dim=1)).item()
    )

    with torch.no_grad():
        p02_recon = decoder(z_ckks_t)
    if whitebox_refine_steps > 0:
        p02_recon = _whitebox_refine(
            client_net, p02_recon, z_ckks_t.detach(), mean, std, steps=whitebox_refine_steps
        )
    p02_psnr = compute_psnr(p02_recon, target_rgb)
    p02_ssim = compute_ssim(p02_recon, target_rgb)

    # ------------------------------------------------------------------
    # 3. P03: PPAV Global Class Statistics (Diagonal or Shared Channel Cov)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(cfg.seed)
    client_ids = list(bundle.client_extract_loaders.keys())
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    pub_ctx.metadata["client_ids"] = list(client_ids)
    pub_ctx.metadata["session_id"] = f"priv_eval_{covariance_mode}_{cfg.seed}"
    pub_ctx.metadata["release_scope"] = f"priv_scope_{covariance_mode}_{cfg.seed}"
    gate = build_decryption_gate(
        secret=ckks_secret,
        pub_ctx=pub_ctx,
        shamir_cfg=cfg.shamir,
        client_auth_keys=auth_keys,
    )
    aggregator = ClassProtoAggregator(
        num_classes=bundle.num_classes,
        estimate_variance=True,
        synthetic_samples_per_prototype=0,
        min_class_contributors=1,
        pack_classes=True,
        covariance_mode=covariance_mode,
        covariance_shrinkage=covariance_shrinkage,
    )
    uploads = []
    per_client_extracted: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_member_acts: list[np.ndarray] = []
    all_member_lbls: list[np.ndarray] = []
    all_member_aux_losses: list[np.ndarray] = []
    all_member_aux_confs: list[np.ndarray] = []
    with torch.no_grad():
        for cid in client_ids:
            c_acts, c_lbls = [], []
            for imgs, lbls in bundle.client_extract_loaders[cid]:
                imgs_d = imgs.to(device)
                lbls_d = lbls.to(device)
                feats_t = client_net(imgs_d)
                c_acts.append(feats_t.detach().cpu().numpy().astype(np.float32))
                c_lbls.append(lbls.numpy().astype(np.int64))
                if aux_head is not None:
                    a_logits = aux_head(feats_t)
                    a_losses = F.cross_entropy(a_logits, lbls_d, reduction="none")
                    a_probs = F.softmax(a_logits, dim=1)
                    a_confs = a_probs.gather(1, lbls_d.unsqueeze(1)).squeeze(1)
                    all_member_aux_losses.append(a_losses.detach().cpu().numpy())
                    all_member_aux_confs.append(a_confs.detach().cpu().numpy())
            cat_acts = np.concatenate(c_acts, axis=0)
            cat_lbls = np.concatenate(c_lbls, axis=0)
            per_client_extracted[cid] = (cat_acts, cat_lbls)
            all_member_acts.append(cat_acts)
            all_member_lbls.append(cat_lbls)
            uploads.append(
                aggregator.client_prepare(
                    client_id=cid,
                    activations=cat_acts,
                    labels=cat_lbls,
                    crypto=ckks_backend,
                    pub_ctx=pub_ctx,
                    auth_key=auth_keys[cid],
                    rng=rng,
                )
            )
    enc_agg = aggregator.server_aggregate(uploads, ckks_backend, pub_ctx, rng)
    dec_vecs = ckks_backend.decrypt_batch_with_gate(
        enc_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate,
        manifest=enc_agg.manifest,
        direct_secret=None if gate is not None else ckks_secret,
        verify_aggregate_fn=enc_agg.verify_aggregate_fn,
    )
    stats_bundle = extract_class_statistics(
        dec_vecs, enc_agg, covariance_shrinkage=covariance_shrinkage
    )
    class_means: dict[int, np.ndarray] = stats_bundle["means"]
    class_vars: dict[int, np.ndarray] = stats_bundle["variances"]
    class_stds: dict[int, np.ndarray] = stats_bundle["stds"]
    class_counts: dict[int, int] = stats_bundle["counts"]
    class_corrs: dict[int, np.ndarray] = stats_bundle["channel_corrs"]
    class_chols: dict[int, np.ndarray] = stats_bundle["channel_chols"]
    use_cov = bool(stats_bundle["has_channel_cov"]) and bool(class_chols)

    # P03a: Invert global class mean mu_c alone
    mean_z_for_targets = torch.from_numpy(
        np.stack([class_means[int(y)] for y in target_lbls.tolist()], axis=0)
    ).to(device)
    with torch.no_grad():
        p03_mean_recon = decoder(mean_z_for_targets)
    if whitebox_refine_steps > 0:
        p03_mean_recon = _whitebox_refine(
            client_net,
            p03_mean_recon,
            mean_z_for_targets.detach(),
            mean,
            std,
            steps=whitebox_refine_steps,
        )
    p03_mean_psnr = compute_psnr(p03_mean_recon, target_rgb)
    p03_mean_ssim = compute_ssim(p03_mean_recon, target_rgb)

    # P03 best-of-K synthetic draws from N(mu_c, Sigma_c) (diagonal or channel_shared)
    best_synth_psnr = torch.full_like(p03_mean_psnr, -1e9)
    best_synth_ssim = torch.full_like(p03_mean_ssim, -1e9)
    for _k in range(max(synth_draws_per_target, 1)):
        synth_list = [
            sample_structured_gaussian(
                mean=class_means[int(y)],
                std=class_stds[int(y)],
                chol=class_chols.get(int(y)) if use_cov else None,
                num_samples=1,
                rng=rng,
            )[0]
            for y in target_lbls.tolist()
        ]
        synth_z = torch.from_numpy(np.stack(synth_list, axis=0)).to(device)
        with torch.no_grad():
            synth_recon = decoder(synth_z)
        best_synth_psnr = torch.maximum(best_synth_psnr, compute_psnr(synth_recon, target_rgb))
        best_synth_ssim = torch.maximum(best_synth_ssim, compute_ssim(synth_recon, target_rgb))

    regimes_out: dict[str, Any] = {
        "P00a_class_label_only_empirical": {
            "psnr_db": _summarize_metric(p00a_psnr),
            "ssim": _summarize_metric(p00a_ssim),
        },
        "P00b_class_label_only_decoder": {
            "psnr_db": _summarize_metric(p00b_psnr),
            "ssim": _summarize_metric(p00b_ssim),
        },
        "P01_plaintext_ampere": {
            "psnr_db": _summarize_metric(p01_psnr),
            "ssim": _summarize_metric(p01_ssim),
        },
        "P02_decrypted_ckks_concat": {
            "psnr_db": _summarize_metric(p02_psnr),
            "ssim": _summarize_metric(p02_ssim),
        },
        "P03_ppav_class_proto_mean": {
            "psnr_db": _summarize_metric(p03_mean_psnr),
            "ssim": _summarize_metric(p03_mean_ssim),
        },
        "P03_ppav_class_proto_best_synth": {
            "k_draws": int(synth_draws_per_target),
            "covariance_mode": covariance_mode,
            "psnr_db": _summarize_metric(best_synth_psnr),
            "ssim": _summarize_metric(best_synth_ssim),
        },
    }

    # ------------------------------------------------------------------
    # 3b/3c. T04/T11: Complete Released Statistics Attacks {mu, sigma^2, N[, R]}
    # ------------------------------------------------------------------
    p03c_best_recon_for_grid: torch.Tensor | None = None
    if evaluate_complete_stats:
        stats_decoder = train_complete_stats_decoder(
            shadow_acts=shadow_acts_np,
            shadow_labels=shadow_lbls_np,
            shadow_rgb=shadow_rgb_cpu,
            num_classes=bundle.num_classes,
            device=device,
            include_cov_channels=use_cov,
            epochs=max(min(decoder_epochs, 20), 5),
            seed=cfg.seed,
        )
        target_stat_maps = np.stack(
            [
                _pack_stats_feature_map(
                    class_means[int(y)],
                    class_stds[int(y)],
                    class_counts[int(y)],
                    corr=class_corrs.get(int(y)) if use_cov else None,
                    include_cov_channels=use_cov,
                )
                for y in target_lbls.tolist()
            ],
            axis=0,
        )
        with torch.no_grad():
            p03b_recon = stats_decoder(torch.from_numpy(target_stat_maps).to(device))
        p03b_psnr = compute_psnr(p03b_recon, target_rgb)
        p03b_ssim = compute_ssim(p03b_recon, target_rgb)
        regimes_out["P03b_complete_stats_surrogate_decoder"] = {
            "covariance_mode": covariance_mode,
            "psnr_db": _summarize_metric(p03b_psnr),
            "ssim": _summarize_metric(p03b_ssim),
        }

        # P03c: White-box batch distribution matching initialized from auxiliary shadow class images
        distmatch_best_psnr = torch.zeros(len(target_rgb), device=device)
        distmatch_best_ssim = torch.zeros(len(target_rgb), device=device)
        distmatch_mean_psnr = torch.zeros(len(target_rgb), device=device)
        distmatch_mean_ssim = torch.zeros(len(target_rgb), device=device)
        p03c_best_recon = torch.zeros_like(target_rgb)

        for cls in range(bundle.num_classes):
            tgt_pos = torch.where(target_lbls == cls)[0]
            if len(tgt_pos) == 0 or cls not in class_means:
                continue
            sh_pos = torch.where(shadow_lbls == cls)[0]
            bsz = max(min(distmatch_batch_size, len(sh_pos)), 2) if len(sh_pos) >= 2 else 2
            if len(sh_pos) >= bsz:
                init_batch = shadow_rgb_cpu[sh_pos[:bsz]].to(device)
            else:
                init_batch = p03_mean_recon[tgt_pos[0] : tgt_pos[0] + 1].repeat(bsz, 1, 1, 1)

            mu_t = torch.from_numpy(class_means[cls]).to(device)
            var_t = torch.from_numpy(class_vars[cls]).to(device)
            corr_t = (
                torch.from_numpy(class_corrs[cls].astype(np.float32)).to(device)
                if (use_cov and cls in class_corrs)
                else None
            )
            opt_batch = _whitebox_complete_stats_attack(
                client_net=client_net,
                init_batch_rgb=init_batch,
                target_mu=mu_t,
                target_var=var_t,
                mean=mean,
                std=std,
                target_corr=corr_t,
                steps=distmatch_steps,
            )
            for idx_t in tgt_pos.tolist():
                tgt_rep = target_rgb[idx_t : idx_t + 1].expand_as(opt_batch)
                psnrs = compute_psnr(opt_batch, tgt_rep)
                ssims = compute_ssim(opt_batch, tgt_rep)
                best_i = int(torch.argmax(psnrs).item())
                distmatch_best_psnr[idx_t] = psnrs[best_i]
                distmatch_best_ssim[idx_t] = ssims[best_i]
                distmatch_mean_psnr[idx_t] = psnrs.mean()
                distmatch_mean_ssim[idx_t] = ssims.mean()
                p03c_best_recon[idx_t] = opt_batch[best_i]

        p03c_best_recon_for_grid = p03c_best_recon
        regimes_out["P03c_complete_stats_whitebox_distmatch_best"] = {
            "covariance_mode": covariance_mode,
            "distmatch_steps": int(distmatch_steps),
            "distmatch_batch_size": int(distmatch_batch_size),
            "psnr_db": _summarize_metric(distmatch_best_psnr),
            "ssim": _summarize_metric(distmatch_best_ssim),
        }
        regimes_out["P03c_complete_stats_whitebox_distmatch_mean"] = {
            "covariance_mode": covariance_mode,
            "psnr_db": _summarize_metric(distmatch_mean_psnr),
            "ssim": _summarize_metric(distmatch_mean_ssim),
        }

    # ------------------------------------------------------------------
    # 4. P04: Singleton Contributor & Sample Protocol Audit
    # ------------------------------------------------------------------
    singleton_audit = audit_singleton_class_privacy(
        act_shape=split_model.activation_shape, seed=cfg.seed
    )

    # ------------------------------------------------------------------
    # 5. Disambiguated Membership Inference Audit (Pool/Stats + Phase-1 Model)
    # ------------------------------------------------------------------
    member_acts_full = np.concatenate(all_member_acts, axis=0)
    member_lbls_full = np.concatenate(all_member_lbls, axis=0)
    n_eval_mia = min(len(z_np), len(member_acts_full))
    mia_member_idx = rng.choice(len(member_acts_full), size=n_eval_mia, replace=False)

    aux_means, aux_vars, aux_chols = _compute_aux_class_stats(
        shadow_acts_np,
        shadow_lbls_np,
        num_classes=bundle.num_classes,
        compute_cov=use_cov,
        shrinkage=covariance_shrinkage,
    )

    m_aux_losses = None
    nm_aux_losses = None
    m_aux_confs = None
    nm_aux_confs = None
    if aux_head is not None and all_member_aux_losses:
        full_m_losses = np.concatenate(all_member_aux_losses, axis=0)
        full_m_confs = np.concatenate(all_member_aux_confs, axis=0)
        m_aux_losses = full_m_losses[mia_member_idx]
        m_aux_confs = full_m_confs[mia_member_idx]
        with torch.no_grad():
            t_logits = aux_head(target_z[:n_eval_mia])
            t_lbls_d = target_lbls[:n_eval_mia].to(device)
            nm_aux_losses = F.cross_entropy(t_logits, t_lbls_d, reduction="none").detach().cpu().numpy()
            nm_aux_confs = (
                F.softmax(t_logits, dim=1)
                .gather(1, t_lbls_d.unsqueeze(1))
                .squeeze(1)
                .detach()
                .cpu()
                .numpy()
            )

    mia_audit = _evaluate_membership_leakage(
        member_acts=member_acts_full[mia_member_idx],
        member_labels=member_lbls_full[mia_member_idx],
        nonmember_acts=z_np[:n_eval_mia],
        nonmember_labels=target_lbls.numpy()[:n_eval_mia],
        class_means=class_means,
        class_vars=class_vars,
        class_counts=class_counts,
        class_chols=class_chols if use_cov else None,
        aux_means=aux_means,
        aux_vars=aux_vars,
        aux_chols=aux_chols if use_cov else None,
        member_aux_losses=m_aux_losses,
        nonmember_aux_losses=nm_aux_losses,
        member_aux_confs=m_aux_confs,
        nonmember_aux_confs=nm_aux_confs,
    )

    # 6. WP4: Multi-Release Cumulative Disclosure & Differencing Guard Audit
    multi_release_audit = audit_multi_release_cumulative_leakage(
        per_client_acts=per_client_extracted,
        nonmember_acts=z_np,
        nonmember_labels=target_lbls.numpy(),
        num_classes=bundle.num_classes,
        seed=cfg.seed,
    )

    if save_visual_path is not None:
        _save_comparison_grid(
            Path(save_visual_path),
            target_rgb=target_rgb,
            p00_recon=p00b_recon,
            p01_recon=p01_recon,
            p02_recon=p02_recon,
            p03_recon=p03_mean_recon,
            p03c_recon=p03c_best_recon_for_grid,
            target_lbls=target_lbls,
            num_show=min(8, len(target_rgb)),
        )

    return {
        "dataset": bundle.dataset_name,
        "target_population": "legacy_test_generalization_check",
        "backbone": cfg.model.backbone,
        "cut_layer": cfg.model.cut_layer,
        "bottleneck_channels": cfg.model.bottleneck_channels,
        "covariance_mode": covariance_mode,
        "covariance_shrinkage": float(covariance_shrinkage),
        "activation_shape": list(split_model.activation_shape),
        "num_target_images": int(len(target_rgb)),
        "num_shadow_images": int(len(shadow_imgs)),
        "decoder_epochs": int(decoder_epochs),
        "whitebox_refine_steps": int(whitebox_refine_steps),
        "ckks_activation_l2_error": ckks_act_l2_err,
        "regimes": regimes_out,
        "psnr_drop_ampere_to_ppav_db": float(
            torch.mean(p01_psnr).item() - torch.mean(p03_mean_psnr).item()
        ),
        "ssim_drop_ampere_to_ppav": float(
            torch.mean(p01_ssim).item() - torch.mean(p03_mean_ssim).item()
        ),
        "psnr_gap_ppav_vs_label_only_db": float(
            torch.mean(p03_mean_psnr).item() - torch.mean(p00b_psnr).item()
        ),
        "membership_inference_audit": mia_audit,
        "multi_release_cumulative_audit": multi_release_audit,
        "P04_singleton_audit": singleton_audit,
    }


def _digest_int_list(ids: list[int]) -> str:
    return hashlib.sha256(
        json.dumps([int(i) for i in ids], separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_contributor_privacy_splits(
    bundle: DatasetBundle,
    *,
    num_targets_per_class: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Build strictly disjoint contributor-member, nonmember, and shadow splits.

    - Member targets are drawn exclusively from the accepted client extraction loaders
      (the exact images whose activations enter the PPAV statistical aggregate).
    - Nonmember targets are class-matched (equal count per class) from the held-out test set.
    - Shadow decoder training pool uses ONLY the remaining held-out test images, strictly
      disjoint from both member targets and nonmember targets.
    """
    client_ids = sorted(bundle.client_extract_loaders.keys())
    train_imgs_list: list[torch.Tensor] = []
    train_lbls_list: list[torch.Tensor] = []
    train_ids_list: list[int] = []
    train_client_list: list[str] = []

    synth_offset = 0
    for cid in client_ids:
        loader = bundle.client_extract_loaders[cid]
        c_imgs_parts, c_lbls_parts = [], []
        for imgs, lbls in loader:
            c_imgs_parts.append(imgs)
            c_lbls_parts.append(lbls)
        c_imgs = torch.cat(c_imgs_parts, dim=0) if c_imgs_parts else torch.empty((0, 3, 32, 32))
        c_lbls = torch.cat(c_lbls_parts, dim=0) if c_lbls_parts else torch.empty((0,), dtype=torch.long)
        n_c = int(len(c_lbls))
        if cid in bundle.client_extract_sample_ids and len(bundle.client_extract_sample_ids[cid]) == n_c:
            c_ids = [int(i) for i in bundle.client_extract_sample_ids[cid]]
        else:
            c_ids = list(range(synth_offset, synth_offset + n_c))
        synth_offset += n_c
        train_imgs_list.append(c_imgs)
        train_lbls_list.append(c_lbls)
        train_ids_list.extend(c_ids)
        train_client_list.extend([cid] * n_c)

    all_train_imgs = torch.cat(train_imgs_list, dim=0)
    all_train_lbls = torch.cat(train_lbls_list, dim=0).long()
    all_train_ids = np.asarray(train_ids_list, dtype=np.int64)
    cohort_id_set = set(train_ids_list)

    test_imgs_parts, test_lbls_parts = [], []
    for imgs, lbls in bundle.test_loader:
        test_imgs_parts.append(imgs)
        test_lbls_parts.append(lbls)
    all_test_imgs = torch.cat(test_imgs_parts, dim=0)
    all_test_lbls = torch.cat(test_lbls_parts, dim=0).long()
    n_test = int(len(all_test_lbls))
    if bundle.test_sample_ids and len(bundle.test_sample_ids) == n_test:
        all_test_ids = np.asarray([int(i) for i in bundle.test_sample_ids], dtype=np.int64)
    else:
        # Offset synthetic IDs beyond train IDs so disjointness invariant is exact
        base_test = max(train_ids_list, default=-1) + 100000
        all_test_ids = np.arange(base_test, base_test + n_test, dtype=np.int64)

    member_positions: list[int] = []
    nonmember_positions: list[int] = []
    per_class_matched_counts: dict[str, int] = {}
    shortages: dict[str, dict[str, int]] = {}
    noncontributor_classes: list[int] = []

    for cls in range(bundle.num_classes):
        tr_pos = torch.where(all_train_lbls == cls)[0].numpy()
        te_pos = torch.where(all_test_lbls == cls)[0].numpy()
        if len(tr_pos) == 0:
            noncontributor_classes.append(cls)
        # Keep at least half of held-out class samples (or >=1 when possible) for shadow pool
        max_te_for_target = len(te_pos) if len(te_pos) <= 1 else max(1, len(te_pos) - 1)
        matched = min(int(num_targets_per_class), int(len(tr_pos)), int(max_te_for_target))
        per_class_matched_counts[str(cls)] = int(matched)
        if matched < int(num_targets_per_class):
            shortages[str(cls)] = {
                "requested": int(num_targets_per_class),
                "matched": int(matched),
                "available_members": int(len(tr_pos)),
                "available_nonmembers": int(len(te_pos)),
            }
        if matched <= 0:
            continue
        cls_rng = np.random.default_rng(int(seed) * 7919 + int(cls) * 101 + 17)
        sel_tr = np.sort(cls_rng.choice(tr_pos, size=matched, replace=False))
        sel_te = np.sort(cls_rng.choice(te_pos, size=matched, replace=False))
        member_positions.extend(sel_tr.tolist())
        nonmember_positions.extend(sel_te.tolist())

    nonmember_pos_set = set(nonmember_positions)
    shadow_positions = [i for i in range(n_test) if i not in nonmember_pos_set]

    member_ids = [int(all_train_ids[i]) for i in member_positions]
    nonmember_ids = [int(all_test_ids[i]) for i in nonmember_positions]
    shadow_ids = [int(all_test_ids[i]) for i in shadow_positions]

    # Strict disjointness & contributor-inclusion invariants
    member_id_set = set(member_ids)
    nonmember_id_set = set(nonmember_ids)
    shadow_id_set = set(shadow_ids)
    assert member_id_set.issubset(cohort_id_set), "Member targets must belong to accepted upload cohort."
    assert nonmember_id_set.isdisjoint(shadow_id_set), "Nonmember targets must be disjoint from shadow set."
    # On datasets with shared global index space (e.g., EuroSAT), train and test IDs must also be disjoint
    if bundle.dataset_name.lower() == "eurosat":
        assert member_id_set.isdisjoint(nonmember_id_set), "EuroSAT member & nonmember IDs must be disjoint."
        assert member_id_set.isdisjoint(shadow_id_set), "EuroSAT member & shadow IDs must be disjoint."
    assert len(member_positions) == len(nonmember_positions), "Member and nonmember targets must be class-matched."

    member_lbls = all_train_lbls[member_positions]
    nonmember_lbls = all_test_lbls[nonmember_positions]
    assert torch.equal(member_lbls, nonmember_lbls), "Member and nonmember target labels must align 1:1."

    return {
        "member_imgs": all_train_imgs[member_positions],
        "member_lbls": member_lbls,
        "member_ids": member_ids,
        "member_clients": [train_client_list[i] for i in member_positions],
        "nonmember_imgs": all_test_imgs[nonmember_positions],
        "nonmember_lbls": nonmember_lbls,
        "nonmember_ids": nonmember_ids,
        "shadow_imgs": all_test_imgs[shadow_positions],
        "shadow_lbls": all_test_lbls[shadow_positions],
        "shadow_ids": shadow_ids,
        "per_class_matched_counts": per_class_matched_counts,
        "shortages": shortages,
        "noncontributor_classes": noncontributor_classes,
        "split_digests": {
            "member_target_ids_sha256": _digest_int_list(member_ids),
            "nonmember_target_ids_sha256": _digest_int_list(nonmember_ids),
            "shadow_ids_sha256": _digest_int_list(shadow_ids),
            "bundle_split_digest": str(bundle.split_digest),
        },
    }


def evaluate_contributor_privacy_audit(
    cfg: ExperimentConfig,
    checkpoint_path: str | Path,
    bundle: DatasetBundle,
    device: torch.device,
    *,
    num_targets_per_class: int = 10,
    decoder_epochs: int = 25,
    whitebox_refine_steps: int = 50,
    synth_draws_per_target: int = 5,
    covariance_mode: str = "diagonal",
    covariance_shrinkage: float = 0.05,
    evaluate_complete_stats: bool = True,
    distmatch_steps: int = 60,
    distmatch_batch_size: int = 8,
    policies: tuple[str, ...] = ("permissive", "strict"),
    crypto_scheme: str = "ckks",
) -> dict[str, Any]:
    """Primary contributor-based privacy audit evaluating actual contributing images under isolated policies.

    Addresses Section 6 of the SMC 2027 plan:
      - Member inversion targets come directly from accepted client uploads.
      - Shadow decoder training pool is strictly disjoint from both member and nonmember targets.
      - Evaluates permissive (1, 1, 1.0) and strict (3, 10, 0.8) releases in isolated simulations.
      - Separates eligible, suppressed, and noncontributor classes; NEVER imputes a suppressed
        mean or scores a withheld class as zero reconstruction quality.
      - Reports matched-ID comparisons on the eligible subset alongside ordinary single-draw AND
        labeled oracle best-of-K synthetic reconstruction results.
    """
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    split_model = build_split_model(cfg.model, num_classes=bundle.num_classes)
    split_model.client_net.load_state_dict(ckpt["client_state"])
    client_net = split_model.client_net.to(device).eval()
    aux_head = None
    if "aux_state" in ckpt:
        split_model.aux_head.load_state_dict(ckpt["aux_state"])
        aux_head = split_model.aux_head.to(device).eval()

    mean, std = get_dataset_normalization(bundle.dataset_name)
    splits = build_contributor_privacy_splits(
        bundle, num_targets_per_class=num_targets_per_class, seed=cfg.seed
    )

    member_imgs: torch.Tensor = splits["member_imgs"]
    member_lbls: torch.Tensor = splits["member_lbls"]
    nonmember_imgs: torch.Tensor = splits["nonmember_imgs"]
    nonmember_lbls: torch.Tensor = splits["nonmember_lbls"]
    shadow_imgs: torch.Tensor = splits["shadow_imgs"]
    shadow_lbls: torch.Tensor = splits["shadow_lbls"]

    member_rgb = denormalize_images(member_imgs.to(device), mean, std)
    shadow_rgb_cpu = denormalize_images(shadow_imgs, mean, std).detach().cpu()

    # Pre-extract shadow activations once
    shadow_act_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(shadow_imgs), 128):
            b = shadow_imgs[start : start + 128].to(device)
            shadow_act_parts.append(client_net(b).detach().cpu().numpy().astype(np.float32))
    shadow_acts_np = np.concatenate(shadow_act_parts, axis=0)
    shadow_lbls_np = shadow_lbls.numpy().astype(np.int64)

    # Fit shadow-only decoders once (strictly zero access to member or nonmember targets)
    emp_cls_rgb: dict[int, torch.Tensor] = {}
    for cls in range(bundle.num_classes):
        c_pos = torch.where(shadow_lbls == cls)[0]
        emp_cls_rgb[cls] = shadow_rgb_cpu[c_pos].mean(dim=0) if len(c_pos) > 0 else torch.full((3, 32, 32), 0.5)
    p00a_recon = torch.stack([emp_cls_rgb[int(y)] for y in member_lbls.tolist()], dim=0).to(device)
    p00a_psnr_all = compute_psnr(p00a_recon, member_rgb)
    p00a_ssim_all = compute_ssim(p00a_recon, member_rgb)

    label_decoder = train_class_label_decoder(
        shadow_labels=shadow_lbls,
        shadow_rgb=shadow_rgb_cpu,
        num_classes=bundle.num_classes,
        device=device,
        epochs=decoder_epochs,
        seed=cfg.seed,
    )
    with torch.no_grad():
        p00b_recon = label_decoder(member_lbls.to(device).long())
    p00b_psnr_all = compute_psnr(p00b_recon, member_rgb)
    p00b_ssim_all = compute_ssim(p00b_recon, member_rgb)

    decoder = train_inversion_decoder(
        client_net=client_net,
        shadow_images=shadow_imgs,
        mean=mean,
        std=std,
        device=device,
        epochs=decoder_epochs,
        seed=cfg.seed,
    )

    # Extract exact member & nonmember target activations + aux loss/confidence (1:1 aligned)
    with torch.no_grad():
        member_z = client_net(member_imgs.to(device))
        nonmember_z = client_net(nonmember_imgs.to(device))
        p01_recon = decoder(member_z)
    if whitebox_refine_steps > 0:
        p01_recon = _whitebox_refine(
            client_net, p01_recon, member_z.detach(), mean, std, steps=whitebox_refine_steps
        )
    p01_psnr_all = compute_psnr(p01_recon, member_rgb)
    p01_ssim_all = compute_ssim(p01_recon, member_rgb)

    # P02: Individual activation CKKS (or configured backend) round-trip
    backend = build_crypto_backend(
        CryptoConfig(
            scheme=crypto_scheme,
            ckks_poly_modulus_degree=cfg.crypto.ckks_poly_modulus_degree,
            ckks_coeff_mod_bit_sizes=list(cfg.crypto.ckks_coeff_mod_bit_sizes),
            ckks_global_scale_bits=cfg.crypto.ckks_global_scale_bits,
        )
    )
    indiv_pub, indiv_sec = backend.keygen()
    member_z_np = member_z.detach().cpu().numpy().astype(np.float32)
    nonmember_z_np = nonmember_z.detach().cpu().numpy().astype(np.float32)
    enc_indiv = [backend.encrypt_tensor(member_z_np[i], indiv_pub) for i in range(len(member_z_np))]
    dec_indiv = backend.decrypt_batch_from_key_bytes(enc_indiv, indiv_sec.serialized, indiv_pub)
    z_ckks_t = torch.from_numpy(np.stack(dec_indiv, axis=0).astype(np.float32)).to(device)
    ckks_act_l2_err = float(torch.mean(torch.norm((z_ckks_t - member_z).flatten(1), dim=1)).item())

    with torch.no_grad():
        p02_recon = decoder(z_ckks_t)
    if whitebox_refine_steps > 0:
        p02_recon = _whitebox_refine(
            client_net, p02_recon, z_ckks_t.detach(), mean, std, steps=whitebox_refine_steps
        )
    p02_psnr_all = compute_psnr(p02_recon, member_rgb)
    p02_ssim_all = compute_ssim(p02_recon, member_rgb)

    # Phase-1 model MIA baseline scores (1:1 aligned on member_targets vs nonmember_targets)
    m_aux_losses = m_aux_confs = nm_aux_losses = nm_aux_confs = None
    if aux_head is not None:
        with torch.no_grad():
            m_logits = aux_head(member_z)
            m_y = member_lbls.to(device)
            m_aux_losses = F.cross_entropy(m_logits, m_y, reduction="none").detach().cpu().numpy()
            m_aux_confs = F.softmax(m_logits, dim=1).gather(1, m_y.unsqueeze(1)).squeeze(1).detach().cpu().numpy()

            nm_logits = aux_head(nonmember_z)
            nm_y = nonmember_lbls.to(device)
            nm_aux_losses = F.cross_entropy(nm_logits, nm_y, reduction="none").detach().cpu().numpy()
            nm_aux_confs = F.softmax(nm_logits, dim=1).gather(1, nm_y.unsqueeze(1)).squeeze(1).detach().cpu().numpy()

    # Extract all client activations once for isolated policy release simulations
    client_ids = sorted(bundle.client_extract_loaders.keys())
    per_client_extracted: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with torch.no_grad():
        for cid in client_ids:
            c_acts, c_lbls = [], []
            for imgs, lbls in bundle.client_extract_loaders[cid]:
                feats_t = client_net(imgs.to(device))
                c_acts.append(feats_t.detach().cpu().numpy().astype(np.float32))
                c_lbls.append(lbls.numpy().astype(np.int64))
            per_client_extracted[cid] = (
                np.concatenate(c_acts, axis=0),
                np.concatenate(c_lbls, axis=0),
            )

    # Pre-train complete-stats surrogate decoder once on disjoint shadow pool
    use_cov_flag = covariance_mode == "channel_shared"
    stats_decoder = None
    if evaluate_complete_stats:
        stats_decoder = train_complete_stats_decoder(
            shadow_acts=shadow_acts_np,
            shadow_labels=shadow_lbls_np,
            shadow_rgb=shadow_rgb_cpu,
            num_classes=bundle.num_classes,
            device=device,
            include_cov_channels=use_cov_flag,
            epochs=max(min(decoder_epochs, 20), 5),
            seed=cfg.seed,
        )

    aux_means, aux_vars, aux_chols = _compute_aux_class_stats(
        shadow_acts_np,
        shadow_lbls_np,
        num_classes=bundle.num_classes,
        compute_cov=use_cov_flag,
        shrinkage=covariance_shrinkage,
    )

    # Policy definitions (evaluated in strictly isolated fresh sessions/gates!)
    policy_specs = {
        "permissive": {"min_class_contributors": 1, "min_class_samples": 1, "max_client_class_share": 1.0},
        "strict": {"min_class_contributors": 3, "min_class_samples": 10, "max_client_class_share": 0.8},
    }

    policy_reports: dict[str, Any] = {}
    for pol_name in policies:
        if pol_name not in policy_specs:
            raise ValueError(f"Unsupported policy name for privacy audit: {pol_name}")
        p_cfg = policy_specs[pol_name]
        pol_rng = np.random.default_rng(cfg.seed * 131 + (1 if pol_name == "permissive" else 2))

        pub_ctx, pol_secret = backend.keygen()
        auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
        pub_ctx.metadata["client_ids"] = list(client_ids)
        pub_ctx.metadata["session_id"] = f"contrib_priv_{pol_name}_{cfg.seed}"
        pub_ctx.metadata["release_scope"] = f"contrib_scope_{pol_name}_{cfg.seed}"
        pol_agg_cfg = AggregationConfig(
            method="class_proto",
            estimate_variance=True,
            synthetic_samples_per_prototype=0,
            min_class_contributors=int(p_cfg["min_class_contributors"]),
            min_class_samples=int(p_cfg["min_class_samples"]),
            max_client_class_share=float(p_cfg["max_client_class_share"]),
            pack_classes=True,
            covariance_mode=covariance_mode,
            covariance_shrinkage=covariance_shrinkage,
        )
        gate = build_decryption_gate(
            secret=pol_secret,
            pub_ctx=pub_ctx,
            shamir_cfg=cfg.shamir,
            client_auth_keys=auth_keys,
            agg_cfg=pol_agg_cfg,
        )
        aggregator = ClassProtoAggregator(
            num_classes=bundle.num_classes,
            estimate_variance=True,
            synthetic_samples_per_prototype=0,
            min_class_contributors=int(p_cfg["min_class_contributors"]),
            min_class_samples=int(p_cfg["min_class_samples"]),
            max_client_class_share=float(p_cfg["max_client_class_share"]),
            pack_classes=True,
            covariance_mode=covariance_mode,
            covariance_shrinkage=covariance_shrinkage,
        )
        uploads = [
            aggregator.client_prepare(
                client_id=cid,
                activations=per_client_extracted[cid][0],
                labels=per_client_extracted[cid][1],
                crypto=backend,
                pub_ctx=pub_ctx,
                auth_key=auth_keys[cid],
                rng=pol_rng,
            )
            for cid in client_ids
        ]

        try:
            enc_agg = aggregator.server_aggregate(uploads, backend, pub_ctx, pol_rng)
            dec_vecs = backend.decrypt_batch_with_gate(
                enc_agg.encrypted_vectors,
                pub_ctx=pub_ctx,
                gate=gate,
                manifest=enc_agg.manifest,
                direct_secret=None if gate is not None else pol_secret,
                verify_aggregate_fn=enc_agg.verify_aggregate_fn,
            )
            stats_bundle = extract_class_statistics(
                dec_vecs, enc_agg, covariance_shrinkage=covariance_shrinkage
            )
            all_blocked = False
            refusal_reason = None
        except PolicyViolationError as exc:
            all_blocked = True
            refusal_reason = str(exc)
            stats_bundle = {
                "means": {},
                "variances": {},
                "stds": {},
                "counts": {},
                "channel_corrs": {},
                "channel_chols": {},
                "has_channel_cov": False,
                "suppressed_classes": [
                    c for c in range(bundle.num_classes) if c not in splits["noncontributor_classes"]
                ],
                "suppression_reasons": {},
            }

        class_means: dict[int, np.ndarray] = stats_bundle["means"]
        class_vars: dict[int, np.ndarray] = stats_bundle["variances"]
        class_stds: dict[int, np.ndarray] = stats_bundle["stds"]
        class_counts: dict[int, int] = stats_bundle["counts"]
        class_corrs: dict[int, np.ndarray] = stats_bundle["channel_corrs"]
        class_chols: dict[int, np.ndarray] = stats_bundle["channel_chols"]
        use_cov = bool(stats_bundle.get("has_channel_cov", False)) and bool(class_chols)

        eligible_classes = sorted(int(c) for c in class_means.keys())
        noncontrib_set = set(int(c) for c in splits["noncontributor_classes"])
        suppressed_classes = sorted(
            c for c in range(bundle.num_classes) if c not in eligible_classes and c not in noncontrib_set
        )

        # Select ONLY eligible member targets (NEVER impute or zero-score suppressed classes!)
        elig_set = set(eligible_classes)
        elig_pos = [i for i, y in enumerate(member_lbls.tolist()) if int(y) in elig_set]
        sup_pos = [i for i, y in enumerate(member_lbls.tolist()) if int(y) in set(suppressed_classes)]

        coverage = {
            "policy_name": pol_name,
            "thresholds": dict(p_cfg),
            "all_classes_suppressed": all_blocked,
            "policy_refusal_reason": refusal_reason,
            "eligible_classes": eligible_classes,
            "suppressed_classes": suppressed_classes,
            "noncontributor_classes": sorted(noncontrib_set),
            "class_coverage_ratio": float(len(eligible_classes) / max(bundle.num_classes, 1)),
            "eligible_target_count": len(elig_pos),
            "suppressed_target_count": len(sup_pos),
            "total_member_targets": int(len(member_lbls)),
            "target_coverage_ratio": float(len(elig_pos) / max(len(member_lbls), 1)),
            "eligible_target_ids_sha256": _digest_int_list([splits["member_ids"][i] for i in elig_pos]),
        }

        if not elig_pos:
            policy_reports[pol_name] = {
                "coverage": coverage,
                "regimes_eligible_matched": {},
                "membership_inference_eligible": None,
                "note": "No eligible classes released under this policy; suppressed classes are withheld and not imputed.",
            }
            continue

        elig_idx_t = torch.tensor(elig_pos, dtype=torch.long, device=device)
        elig_lbls = member_lbls[elig_pos]
        elig_rgb = member_rgb[elig_idx_t]

        # Matched-ID baseline scores on the exact eligible subset
        regimes_pol: dict[str, Any] = {
            "P00a_class_label_only_empirical": {
                "psnr_db": _summarize_metric(p00a_psnr_all[elig_idx_t]),
                "ssim": _summarize_metric(p00a_ssim_all[elig_idx_t]),
            },
            "P00b_class_label_only_decoder": {
                "psnr_db": _summarize_metric(p00b_psnr_all[elig_idx_t]),
                "ssim": _summarize_metric(p00b_ssim_all[elig_idx_t]),
            },
            "P01_plaintext_ampere": {
                "psnr_db": _summarize_metric(p01_psnr_all[elig_idx_t]),
                "ssim": _summarize_metric(p01_ssim_all[elig_idx_t]),
            },
            "P02_decrypted_ckks_concat": {
                "psnr_db": _summarize_metric(p02_psnr_all[elig_idx_t]),
                "ssim": _summarize_metric(p02_ssim_all[elig_idx_t]),
            },
        }

        # P03a: Released global class mean mu_c
        mean_z_elig = torch.from_numpy(
            np.stack([class_means[int(y)] for y in elig_lbls.tolist()], axis=0)
        ).to(device)
        with torch.no_grad():
            p03_mean_recon = decoder(mean_z_elig)
        if whitebox_refine_steps > 0:
            p03_mean_recon = _whitebox_refine(
                client_net, p03_mean_recon, mean_z_elig.detach(), mean, std, steps=whitebox_refine_steps
            )
        p03_mean_psnr = compute_psnr(p03_mean_recon, elig_rgb)
        p03_mean_ssim = compute_ssim(p03_mean_recon, elig_rgb)
        regimes_pol["P03_ppav_class_proto_mean"] = {
            "psnr_db": _summarize_metric(p03_mean_psnr),
            "ssim": _summarize_metric(p03_mean_ssim),
        }

        # P03 synthetic draws: report BOTH ordinary single draw (k=0) AND labeled oracle best-of-K!
        single_psnr: torch.Tensor | None = None
        single_ssim: torch.Tensor | None = None
        best_synth_psnr = torch.full_like(p03_mean_psnr, -1e9)
        best_synth_ssim = torch.full_like(p03_mean_ssim, -1e9)
        for k_idx in range(max(synth_draws_per_target, 1)):
            synth_list = [
                sample_structured_gaussian(
                    mean=class_means[int(y)],
                    std=class_stds[int(y)],
                    chol=class_chols.get(int(y)) if use_cov else None,
                    num_samples=1,
                    rng=pol_rng,
                )[0]
                for y in elig_lbls.tolist()
            ]
            synth_z = torch.from_numpy(np.stack(synth_list, axis=0)).to(device)
            with torch.no_grad():
                synth_recon = decoder(synth_z)
            cur_psnr = compute_psnr(synth_recon, elig_rgb)
            cur_ssim = compute_ssim(synth_recon, elig_rgb)
            if k_idx == 0:
                single_psnr = cur_psnr
                single_ssim = cur_ssim
            best_synth_psnr = torch.maximum(best_synth_psnr, cur_psnr)
            best_synth_ssim = torch.maximum(best_synth_ssim, cur_ssim)

        assert single_psnr is not None and single_ssim is not None
        regimes_pol["P03_ppav_class_proto_single_draw"] = {
            "selection_mode": "ordinary_single_draw",
            "covariance_mode": covariance_mode,
            "psnr_db": _summarize_metric(single_psnr),
            "ssim": _summarize_metric(single_ssim),
        }
        regimes_pol["P03_ppav_class_proto_best_synth_oracle"] = {
            "selection_mode": "target_selected_best_of_k_oracle_upper_bound",
            "k_draws": int(synth_draws_per_target),
            "covariance_mode": covariance_mode,
            "psnr_db": _summarize_metric(best_synth_psnr),
            "ssim": _summarize_metric(best_synth_ssim),
        }

        if evaluate_complete_stats and stats_decoder is not None:
            elig_stat_maps = np.stack(
                [
                    _pack_stats_feature_map(
                        class_means[int(y)],
                        class_stds[int(y)],
                        class_counts[int(y)],
                        corr=class_corrs.get(int(y)) if use_cov else None,
                        include_cov_channels=use_cov,
                    )
                    for y in elig_lbls.tolist()
                ],
                axis=0,
            )
            with torch.no_grad():
                p03b_recon = stats_decoder(torch.from_numpy(elig_stat_maps).to(device))
            regimes_pol["P03b_complete_stats_surrogate_decoder"] = {
                "covariance_mode": covariance_mode,
                "psnr_db": _summarize_metric(compute_psnr(p03b_recon, elig_rgb)),
                "ssim": _summarize_metric(compute_ssim(p03b_recon, elig_rgb)),
            }

            dm_best_psnr = torch.zeros(len(elig_rgb), device=device)
            dm_best_ssim = torch.zeros(len(elig_rgb), device=device)
            dm_mean_psnr = torch.zeros(len(elig_rgb), device=device)
            dm_mean_ssim = torch.zeros(len(elig_rgb), device=device)
            for cls in eligible_classes:
                tgt_pos = torch.where(elig_lbls == cls)[0]
                if len(tgt_pos) == 0:
                    continue
                sh_pos = torch.where(shadow_lbls == cls)[0]
                bsz = max(min(distmatch_batch_size, len(sh_pos)), 2) if len(sh_pos) >= 2 else 2
                if len(sh_pos) >= bsz:
                    init_batch = shadow_rgb_cpu[sh_pos[:bsz]].to(device)
                else:
                    init_batch = p03_mean_recon[tgt_pos[0] : tgt_pos[0] + 1].repeat(bsz, 1, 1, 1)
                opt_batch = _whitebox_complete_stats_attack(
                    client_net=client_net,
                    init_batch_rgb=init_batch,
                    target_mu=torch.from_numpy(class_means[cls]).to(device),
                    target_var=torch.from_numpy(class_vars[cls]).to(device),
                    mean=mean,
                    std=std,
                    target_corr=(
                        torch.from_numpy(class_corrs[cls].astype(np.float32)).to(device)
                        if (use_cov and cls in class_corrs)
                        else None
                    ),
                    steps=distmatch_steps,
                )
                for idx_t in tgt_pos.tolist():
                    tgt_rep = elig_rgb[idx_t : idx_t + 1].expand_as(opt_batch)
                    psnrs = compute_psnr(opt_batch, tgt_rep)
                    ssims = compute_ssim(opt_batch, tgt_rep)
                    best_i = int(torch.argmax(psnrs).item())
                    dm_best_psnr[idx_t] = psnrs[best_i]
                    dm_best_ssim[idx_t] = ssims[best_i]
                    dm_mean_psnr[idx_t] = psnrs.mean()
                    dm_mean_ssim[idx_t] = ssims.mean()

            regimes_pol["P03c_complete_stats_whitebox_distmatch_best_oracle"] = {
                "selection_mode": "target_selected_best_in_batch_oracle_upper_bound",
                "covariance_mode": covariance_mode,
                "distmatch_steps": int(distmatch_steps),
                "distmatch_batch_size": int(distmatch_batch_size),
                "psnr_db": _summarize_metric(dm_best_psnr),
                "ssim": _summarize_metric(dm_best_ssim),
            }
            regimes_pol["P03c_complete_stats_whitebox_distmatch_mean"] = {
                "covariance_mode": covariance_mode,
                "psnr_db": _summarize_metric(dm_mean_psnr),
                "ssim": _summarize_metric(dm_mean_ssim),
            }

        # Class-matched MIA on the exact eligible member vs nonmember pairs (1:1 aligned!)
        elig_pos_arr = np.asarray(elig_pos, dtype=np.int64)
        mia_pol = _evaluate_membership_leakage(
            member_acts=member_z_np[elig_pos_arr],
            member_labels=member_lbls.numpy()[elig_pos_arr],
            nonmember_acts=nonmember_z_np[elig_pos_arr],
            nonmember_labels=nonmember_lbls.numpy()[elig_pos_arr],
            class_means=class_means,
            class_vars=class_vars,
            class_counts=class_counts,
            class_chols=class_chols if use_cov else None,
            aux_means=aux_means,
            aux_vars=aux_vars,
            aux_chols=aux_chols if use_cov else None,
            member_aux_losses=m_aux_losses[elig_pos_arr] if m_aux_losses is not None else None,
            nonmember_aux_losses=nm_aux_losses[elig_pos_arr] if nm_aux_losses is not None else None,
            member_aux_confs=m_aux_confs[elig_pos_arr] if m_aux_confs is not None else None,
            nonmember_aux_confs=nm_aux_confs[elig_pos_arr] if nm_aux_confs is not None else None,
        )

        # Per-seed paired differences on identical eligible IDs
        paired_diffs = {
            "psnr_drop_ampere_to_ppav_mean_db": float(
                torch.mean(p01_psnr_all[elig_idx_t] - p03_mean_psnr).item()
            ),
            "ssim_drop_ampere_to_ppav_mean": float(
                torch.mean(p01_ssim_all[elig_idx_t] - p03_mean_ssim).item()
            ),
            "psnr_gap_ppav_mean_vs_label_decoder_db": float(
                torch.mean(p03_mean_psnr - p00b_psnr_all[elig_idx_t]).item()
            ),
            "psnr_gap_ppav_single_draw_vs_label_decoder_db": float(
                torch.mean(single_psnr - p00b_psnr_all[elig_idx_t]).item()
            ),
        }

        policy_reports[pol_name] = {
            "coverage": coverage,
            "regimes_eligible_matched": regimes_pol,
            "paired_differences_eligible": paired_diffs,
            "membership_inference_eligible": mia_pol,
        }

    return {
        "schema_version": "smc2027_v2_contributor_privacy_1.0",
        "target_population": "contributing_training_members",
        "dataset": bundle.dataset_name,
        "seed": int(cfg.seed),
        "dirichlet_alpha": float(cfg.dataset.dirichlet_alpha),
        "backbone": cfg.model.backbone,
        "cut_layer": int(cfg.model.cut_layer),
        "bottleneck_channels": cfg.model.bottleneck_channels,
        "crypto_scheme": crypto_scheme,
        "covariance_mode": covariance_mode,
        "covariance_shrinkage": float(covariance_shrinkage),
        "activation_shape": list(split_model.activation_shape),
        "attack_budget": {
            "num_targets_per_class_requested": int(num_targets_per_class),
            "decoder_epochs": int(decoder_epochs),
            "whitebox_refine_steps": int(whitebox_refine_steps),
            "distmatch_steps": int(distmatch_steps),
            "synth_draws_per_target": int(synth_draws_per_target),
        },
        "population_summary": {
            "num_member_targets": int(len(member_lbls)),
            "num_nonmember_targets": int(len(nonmember_lbls)),
            "num_shadow_images": int(len(shadow_imgs)),
            "per_class_matched_counts": splits["per_class_matched_counts"],
            "shortages": splits["shortages"],
            "noncontributor_classes": splits["noncontributor_classes"],
            "split_digests": splits["split_digests"],
        },
        "ckks_activation_l2_error": ckks_act_l2_err,
        "policies": policy_reports,
    }


def _save_comparison_grid(
    save_path: Path,
    target_rgb: torch.Tensor,
    p01_recon: torch.Tensor,
    p02_recon: torch.Tensor,
    p03_recon: torch.Tensor,
    target_lbls: torch.Tensor,
    num_show: int = 8,
    p00_recon: torch.Tensor | None = None,
    p03c_recon: torch.Tensor | None = None,
) -> None:
    """Save a publication-ready visual reconstruction comparison grid if matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Privacy] matplotlib not installed; skipping visual reconstruction grid.")
        return

    chosen: list[int] = []
    seen_cls: set[int] = set()
    for idx, y in enumerate(target_lbls.tolist()):
        if y not in seen_cls:
            chosen.append(idx)
            seen_cls.add(y)
        if len(chosen) >= num_show:
            break
    if len(chosen) < num_show:
        chosen = list(range(num_show))

    rows: list[tuple[str, torch.Tensor]] = [("Original", target_rgb)]
    if p00_recon is not None:
        rows.append(("P00: Class Label Only", p00_recon))
    rows.extend(
        [
            ("P01: Plaintext Ampere", p01_recon),
            ("P02: Decrypted CKKS Concat", p02_recon),
            ("P03: PPAV Class Mean", p03_recon),
        ]
    )
    if p03c_recon is not None:
        rows.append(("P03c: Complete Stats WB", p03c_recon))

    fig, axes = plt.subplots(
        len(rows), len(chosen), figsize=(len(chosen) * 1.5, 1.55 * len(rows)), squeeze=False
    )
    for r_idx, (title, tensor) in enumerate(rows):
        for c_idx, sample_idx in enumerate(chosen):
            ax = axes[r_idx, c_idx]
            img = tensor[sample_idx].detach().cpu().permute(1, 2, 0).numpy()
            ax.imshow(np.clip(img, 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(title, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
            if r_idx == 0:
                ax.set_title(f"cls {int(target_lbls[sample_idx])}", fontsize=8)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Privacy] Saved visual reconstruction grid to {save_path}")
