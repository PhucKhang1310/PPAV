"""Feature-inversion reconstruction attack & singleton-class privacy audit for PPAV.

Evaluates three adversarial exposure regimes against a trained client submodel:
  - P01 (Plaintext Ampere): Exact per-sample activation z_i = f_client(x_i)
  - P02 (Decrypted CKKS Concat): Decrypted per-sample activation z_hat_i after CKKS round-trip
  - P03 (PPAV Class Statistics): Decrypted global class mean mu_c and diagonal variance sigma_c^2
Plus:
  - P04 (Singleton Audit): Verifies custodian K_min gate and per-class min_class_contributors
    guardrail when a class has k=1 contributing client or n=1 sample.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ppav.aggregation.class_proto import ClassProtoAggregator
from ppav.config import CryptoConfig, ExperimentConfig, ShamirConfig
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

    # Extract activations once on shadow set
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
    """Optional white-box gradient refinement starting from decoder output."""
    if steps <= 0:
        return init_rgb
    client_net.eval()
    mean_t = torch.tensor(mean, device=init_rgb.device, dtype=init_rgb.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=init_rgb.device, dtype=init_rgb.dtype).view(1, 3, 1, 1)

    # Optimize in logit space to keep x strictly inside [0, 1]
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


def audit_singleton_class_privacy(
    act_shape: tuple[int, ...] = (16, 8, 8),
    seed: int = 42,
) -> dict[str, Any]:
    """P04: Audit protocol behavior when a class has k=1 client or n=1 sample.

    Tests three properties:
      1. DecryptionGate enforces global K_min=3 contributors (rejects 1-client manifest).
      2. ClassProtoAggregator with min_class_contributors=1 releases exact singleton activation
         when k=1 client holds n=1 sample of a rare class (explicitly quantifying the vulnerability).
      3. ClassProtoAggregator with min_class_contributors=3 suppresses the singleton class,
         preventing single-client / single-sample disclosure.
    """
    rng = np.random.default_rng(seed)
    client_ids = ["uav_0", "uav_1", "uav_2"]
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(CryptoConfig(scheme="none"))
    pub_ctx, secret = crypto.keygen()
    gate = build_decryption_gate(
        secret=secret,
        pub_ctx=pub_ctx,
        shamir_cfg=ShamirConfig(
            enabled=True, num_custodians=3, threshold=2, mode="key_split", min_contributors=3
        ),
        client_auth_keys=auth_keys,
    )

    # Synthetic activations: Class 0 appears ONLY in uav_0 with n=1 sample.
    # Classes 1 and 2 appear in all 3 clients (4 samples each).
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

    # Test 1: Global K_min gate rejects 1-client aggregate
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
            single_agg.encrypted_vectors, pub_ctx=pub_ctx, gate=gate, manifest=single_agg.manifest
        )
    except PolicyViolationError:
        global_gate_rejected_single_client = True

    # Test 2: 3 clients total, but Class 0 has k=1 client & n=1 sample (min_class_contributors=1)
    all_uploads = [
        agg_unrestricted.client_prepare(cid, *per_client[cid], crypto, pub_ctx, auth_keys[cid], rng)
        for cid in client_ids
    ]
    unrestricted_agg = agg_unrestricted.server_aggregate(all_uploads, crypto, pub_ctx, rng)
    dec_unrestricted = crypto.decrypt_batch_with_gate(
        unrestricted_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate,
        manifest=unrestricted_agg.manifest,
    )
    ds_unrestricted = agg_unrestricted.post_decrypt(dec_unrestricted, unrestricted_agg, rng)
    cls0_idx = int(np.where(ds_unrestricted.hard_labels == 0)[0][0])
    singleton_l2_error = float(np.linalg.norm(ds_unrestricted.activations[cls0_idx] - singleton_act[0]))

    # Test 3: Same 3 clients with min_class_contributors=3 suppresses Class 0
    agg_strict = ClassProtoAggregator(
        num_classes=3, estimate_variance=True, synthetic_samples_per_prototype=0, min_class_contributors=3
    )
    strict_agg = agg_strict.server_aggregate(all_uploads, crypto, pub_ctx, rng)
    dec_strict = crypto.decrypt_batch_with_gate(
        strict_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate,
        manifest=strict_agg.manifest,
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
    # Average ranks for ties (1-indexed)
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


def _evaluate_membership_leakage(
    member_acts: np.ndarray,
    member_labels: np.ndarray,
    nonmember_acts: np.ndarray,
    nonmember_labels: np.ndarray,
    class_means: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Compare feature-space membership inference ROC-AUC for individual activations vs. PPAV means.

    Scores each candidate sample by negative L2 distance to the released representation:
      - Individual activations (Ampere / Decrypted CKKS Concat): distance to nearest released
        client training activation z_j (members have exact 0.0 distance -> AUC ~ 1.0).
      - PPAV Global Class Statistics: distance to the released global class mean mu_c
        (cannot distinguish individual members from non-members -> AUC ~ 0.50).
    """
    m_flat = member_acts.reshape(len(member_acts), -1).astype(np.float32)
    nm_flat = nonmember_acts.reshape(len(nonmember_acts), -1).astype(np.float32)

    # 1. Individual-activation exposure: nearest-neighbor distance against released member pool
    # For each member m_i, nearest neighbor in the released pool is itself (distance ~ 0.0)
    # For each non-member nm_i, compute exact min L2 distance to member pool
    pool_sq = np.sum(m_flat * m_flat, axis=1)
    nm_sq = np.sum(nm_flat * nm_flat, axis=1)
    # Pairwise squared distances (N_nm, N_pool)
    dists_sq = np.maximum(nm_sq[:, None] + pool_sq[None, :] - 2.0 * (nm_flat @ m_flat.T), 0.0)
    nm_min_l2 = np.sqrt(np.min(dists_sq, axis=1))
    m_min_l2 = np.zeros(len(m_flat), dtype=np.float32)

    y_true = np.concatenate([np.ones(len(m_flat)), np.zeros(len(nm_flat))])
    indiv_scores = np.concatenate([-m_min_l2, -nm_min_l2])
    indiv_auc = _compute_roc_auc(y_true, indiv_scores)

    # 2. PPAV class-mean exposure: distance to released class mean mu_c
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
    ppav_scores = np.concatenate([-m_mean_l2, -nm_mean_l2])
    ppav_auc = _compute_roc_auc(y_true, ppav_scores)

    return {
        "num_members_eval": int(len(m_flat)),
        "num_nonmembers_eval": int(len(nm_flat)),
        "individual_activation_mia_auc": indiv_auc,
        "ppav_class_mean_mia_auc": ppav_auc,
        "member_dist_to_class_mean_avg": float(np.mean(m_mean_l2)),
        "nonmember_dist_to_class_mean_avg": float(np.mean(nm_mean_l2)),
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
) -> dict[str, Any]:
    """Run P01 (Ampere), P02 (CKKS Concat), P03 (PPAV Class Proto), and P04 (Singleton Audit)."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    split_model = build_split_model(cfg.model, num_classes=bundle.num_classes)
    split_model.client_net.load_state_dict(ckpt["client_state"])
    client_net = split_model.client_net.to(device).eval()

    mean, std = get_dataset_normalization(bundle.dataset_name)

    # Split test_loader deterministically into shadow (decoder training) and disjoint target images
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
    target_imgs = test_imgs[target_indices]
    target_lbls = test_lbls[target_indices]
    target_rgb = denormalize_images(target_imgs.to(device), mean, std)

    print(
        f"[Privacy] Training FeatureInversionDecoder on {len(shadow_imgs)} shadow images "
        f"(act_shape={split_model.activation_shape})...",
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

    # 1. Extract target individual activations (P01: Plaintext Ampere)
    with torch.no_grad():
        target_z = client_net(target_imgs.to(device))
        p01_recon = decoder(target_z)
    if whitebox_refine_steps > 0:
        p01_recon = _whitebox_refine(
            client_net, p01_recon, target_z.detach(), mean, std, steps=whitebox_refine_steps
        )
    p01_psnr = compute_psnr(p01_recon, target_rgb)
    p01_ssim = compute_ssim(p01_recon, target_rgb)

    # 2. P02: Decrypted CKKS Concat (encrypt + decrypt each individual activation via CKKS)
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

    # 3. P03: PPAV Global Class Statistics (CKKS class_proto aggregated across all clients)
    rng = np.random.default_rng(cfg.seed)
    client_ids = list(bundle.client_extract_loaders.keys())
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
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
    )
    uploads = []
    all_member_acts: list[np.ndarray] = []
    all_member_lbls: list[np.ndarray] = []
    with torch.no_grad():
        for cid in client_ids:
            c_acts, c_lbls = [], []
            for imgs, lbls in bundle.client_extract_loaders[cid]:
                feats = client_net(imgs.to(device)).detach().cpu().numpy().astype(np.float32)
                c_acts.append(feats)
                c_lbls.append(lbls.numpy().astype(np.int64))
            cat_acts = np.concatenate(c_acts, axis=0)
            cat_lbls = np.concatenate(c_lbls, axis=0)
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
    )

    classes_list: list[int] = enc_agg.metadata["classes"]
    counts_list: list[int] = enc_agg.metadata["counts"]
    n_proto = len(classes_list)
    sum_vecs = dec_vecs[:n_proto]
    sq_vecs = dec_vecs[n_proto:]
    class_means: dict[int, np.ndarray] = {}
    class_stds: dict[int, np.ndarray] = {}
    for idx, (cls, cnt) in enumerate(zip(classes_list, counts_list)):
        mu = (np.asarray(sum_vecs[idx], dtype=np.float32) / float(cnt)).astype(np.float32)
        second = np.asarray(sq_vecs[idx], dtype=np.float32) / float(cnt)
        var = np.maximum(second - mu * mu, 1e-6)
        class_means[cls] = mu
        class_stds[cls] = np.sqrt(var).astype(np.float32)

    # Invert global class mean mu_c for each target image of class c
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

    # Also test best-of-K synthetic samples drawn from N(mu_c, diag(sigma_c^2))
    best_synth_psnr = torch.full_like(p03_mean_psnr, -1e9)
    best_synth_ssim = torch.full_like(p03_mean_ssim, -1e9)
    for _k in range(max(synth_draws_per_target, 1)):
        synth_list = [
            class_means[int(y)]
            + rng.normal(size=class_means[int(y)].shape).astype(np.float32) * class_stds[int(y)]
            for y in target_lbls.tolist()
        ]
        synth_z = torch.from_numpy(np.stack(synth_list, axis=0)).to(device)
        with torch.no_grad():
            synth_recon = decoder(synth_z)
        best_synth_psnr = torch.maximum(best_synth_psnr, compute_psnr(synth_recon, target_rgb))
        best_synth_ssim = torch.maximum(best_synth_ssim, compute_ssim(synth_recon, target_rgb))

    # 4. P04: Singleton Contributor & Sample Protocol Audit
    singleton_audit = audit_singleton_class_privacy(
        act_shape=split_model.activation_shape, seed=cfg.seed
    )

    # 5. Membership Inference (Feature-Distance MIA ROC-AUC) on balanced member/non-member sets
    member_acts_full = np.concatenate(all_member_acts, axis=0)
    member_lbls_full = np.concatenate(all_member_lbls, axis=0)
    n_eval_mia = min(len(z_np), len(member_acts_full))
    mia_member_idx = rng.choice(len(member_acts_full), size=n_eval_mia, replace=False)
    mia_audit = _evaluate_membership_leakage(
        member_acts=member_acts_full[mia_member_idx],
        member_labels=member_lbls_full[mia_member_idx],
        nonmember_acts=z_np[:n_eval_mia],
        nonmember_labels=target_lbls.numpy()[:n_eval_mia],
        class_means=class_means,
    )

    if save_visual_path is not None:
        _save_comparison_grid(
            Path(save_visual_path),
            target_rgb=target_rgb,
            p01_recon=p01_recon,
            p02_recon=p02_recon,
            p03_recon=p03_mean_recon,
            target_lbls=target_lbls,
            num_show=min(8, len(target_rgb)),
        )

    return {
        "dataset": bundle.dataset_name,
        "backbone": cfg.model.backbone,
        "cut_layer": cfg.model.cut_layer,
        "bottleneck_channels": cfg.model.bottleneck_channels,
        "activation_shape": list(split_model.activation_shape),
        "num_target_images": int(len(target_rgb)),
        "decoder_epochs": int(decoder_epochs),
        "whitebox_refine_steps": int(whitebox_refine_steps),
        "ckks_activation_l2_error": ckks_act_l2_err,
        "regimes": {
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
                "psnr_db": _summarize_metric(best_synth_psnr),
                "ssim": _summarize_metric(best_synth_ssim),
            },
        },
        "psnr_drop_ampere_to_ppav_db": float(
            torch.mean(p01_psnr).item() - torch.mean(p03_mean_psnr).item()
        ),
        "ssim_drop_ampere_to_ppav": float(
            torch.mean(p01_ssim).item() - torch.mean(p03_mean_ssim).item()
        ),
        "membership_inference_audit": mia_audit,
        "P04_singleton_audit": singleton_audit,
    }


def _save_comparison_grid(
    save_path: Path,
    target_rgb: torch.Tensor,
    p01_recon: torch.Tensor,
    p02_recon: torch.Tensor,
    p03_recon: torch.Tensor,
    target_lbls: torch.Tensor,
    num_show: int = 8,
) -> None:
    """Save a publication-ready 4-row visual comparison grid if matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Privacy] matplotlib not installed; skipping visual reconstruction grid.")
        return

    # Pick 1 sample per distinct class up to num_show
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

    rows = [
        ("Original", target_rgb),
        ("P01: Plaintext Ampere", p01_recon),
        ("P02: Decrypted CKKS Concat", p02_recon),
        ("P03: PPAV Class Statistics", p03_recon),
    ]
    fig, axes = plt.subplots(
        len(rows), len(chosen), figsize=(len(chosen) * 1.5, 6.2), squeeze=False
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
