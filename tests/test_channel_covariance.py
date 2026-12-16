"""Unit & real-CKKS integration tests for WP3: Shared Channel Covariance & Distribution Fidelity."""

from __future__ import annotations

import numpy as np
import pytest

from ppav.aggregation.class_proto import (
    ClassProtoAggregator,
    extract_class_statistics,
    reconstruct_channel_correlation,
    sample_structured_gaussian,
)
from ppav.config import AggregationConfig, CryptoConfig, ShamirConfig
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
from ppav.metrics.distribution import evaluate_class_distribution_fidelity
from ppav.shamir.custodian import DecryptionGate


def _make_correlated_activations(
    num_samples: int,
    c_b: int = 16,
    h: int = 8,
    w: int = 8,
    rho: float = 0.75,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic activations with spatially varying means & strong channel correlation."""
    rng = np.random.default_rng(seed)
    # Toeplitz channel correlation matrix R[a, b] = rho^{|a - b|}
    idx = np.arange(c_b)
    true_corr = rho ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(true_corr)

    spatial_means = rng.normal(loc=1.0, scale=0.8, size=(c_b, h, w))
    spatial_stds = rng.uniform(0.3, 1.2, size=(c_b, h, w))

    eps = rng.normal(size=(num_samples, c_b, h * w))
    corr_noise = np.einsum("ij,njp->nip", chol, eps).reshape(num_samples, c_b, h, w)
    acts = (spatial_means[None, ...] + corr_noise * spatial_stds[None, ...]).astype(np.float32)
    return acts, true_corr


def test_reconstruct_channel_correlation_centers_spatial_means_accurately() -> None:
    acts, true_corr = _make_correlated_activations(num_samples=2000, c_b=16, h=8, w=8, rho=0.75)
    mean = np.mean(acts, axis=0, dtype=np.float64)
    sec = np.mean(acts.astype(np.float64) ** 2, axis=0)
    cov_upper = ClassProtoAggregator._compute_cross_channel_upper(acts)

    corr_hat, chol_hat = reconstruct_channel_correlation(
        mean=mean, second_moment=sec, cov_upper=cov_upper, count=len(acts), shrinkage=0.0
    )
    assert corr_hat.shape == (16, 16)
    assert chol_hat.shape == (16, 16)
    np.testing.assert_allclose(corr_hat, corr_hat.T, atol=1e-10)
    np.testing.assert_allclose(np.diag(corr_hat), np.ones(16), atol=1e-10)
    # Empirical correlation over 2000 * 64 spatial vectors should closely match true Toeplitz R
    np.testing.assert_allclose(corr_hat, true_corr, atol=0.06)
    np.testing.assert_allclose(chol_hat @ chol_hat.T, corr_hat, atol=1e-8)

    # Full shrinkage lambda=1.0 collapses to identity
    corr_id, _ = reconstruct_channel_correlation(
        mean=mean, second_moment=sec, cov_upper=cov_upper, count=len(acts), shrinkage=1.0
    )
    np.testing.assert_allclose(corr_id, np.eye(16), atol=1e-8)


def test_channel_covariance_improves_distribution_fidelity_over_diagonal() -> None:
    acts, _ = _make_correlated_activations(num_samples=400, c_b=8, h=4, w=4, rho=0.85, seed=99)
    lbls = np.zeros((len(acts),), dtype=np.int64)
    mean = np.mean(acts, axis=0).astype(np.float32)
    sec = np.mean(acts.astype(np.float64) ** 2, axis=0).astype(np.float32)
    std = np.sqrt(np.maximum(sec - mean * mean, 1e-6)).astype(np.float32)
    cov_upper = ClassProtoAggregator._compute_cross_channel_upper(acts)
    _, chol = reconstruct_channel_correlation(mean, sec, cov_upper, len(acts), shrinkage=0.05)

    rng_d = np.random.default_rng(7)
    rng_c = np.random.default_rng(7)
    synth_diag = sample_structured_gaussian(mean, std, None, 400, rng_d)
    synth_cov = sample_structured_gaussian(mean, std, chol, 400, rng_c)

    fid_diag = evaluate_class_distribution_fidelity(
        acts, lbls, synth_diag, np.zeros(400, dtype=np.int64), num_classes=1, num_projections=128
    )
    fid_cov = evaluate_class_distribution_fidelity(
        acts, lbls, synth_cov, np.zeros(400, dtype=np.int64), num_classes=1, num_projections=128
    )
    assert fid_cov["prior_weighted_swd"] < fid_diag["prior_weighted_swd"]
    assert fid_cov["prior_weighted_mmd"] < fid_diag["prior_weighted_mmd"]


def test_ckks_packed_channel_cov_34_classes_per_ct_and_suppression() -> None:
    pytest.importorskip("tenseal")
    rng = np.random.default_rng(42)
    num_classes = 10
    client_ids = ["uav_0", "uav_1", "uav_2", "uav_3", "uav_4"]
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

    crypto = build_crypto_backend(
        CryptoConfig(
            scheme="ckks",
            ckks_poly_modulus_degree=8192,  # 4096 slots -> 4 act classes/CT, 34 cov classes/CT
            ckks_coeff_mod_bit_sizes=[60, 40, 40, 60],
            ckks_global_scale_bits=40,
        )
    )
    pub_ctx, secret = crypto.keygen()
    pub_ctx.metadata["client_ids"] = list(client_ids)
    pub_ctx.metadata["session_id"] = "test_cov_pack_ckks"
    pub_ctx.metadata["release_scope"] = "test_cov_pack_scope"

    agg_cfg = AggregationConfig(
        method="class_proto",
        estimate_variance=True,
        covariance_mode="channel_shared",
        covariance_shrinkage=0.05,
        synthetic_samples_per_prototype=5,
        min_class_contributors=3,
        min_class_samples=10,
        max_client_class_share=0.8,
        pack_classes=True,
    )
    gate = build_decryption_gate(
        secret,
        pub_ctx,
        ShamirConfig(enabled=True, num_custodians=5, threshold=3, min_contributors=3),
        auth_keys,
        agg_cfg=agg_cfg,
    )
    agg = ClassProtoAggregator(
        num_classes=num_classes,
        estimate_variance=True,
        synthetic_samples_per_prototype=5,
        min_class_contributors=3,
        min_class_samples=10,
        max_client_class_share=0.8,
        pack_classes=True,
        covariance_mode="channel_shared",
        covariance_shrinkage=0.05,
    )

    # Class 9 only held by uav_0 (violates k_min=3 & rho_max=0.8); Classes 0..8 held by all 5 clients
    per_client = {}
    all_x, all_y = [], []
    for idx, cid in enumerate(client_ids):
        xs, ys = [], []
        for cls in range(num_classes):
            if cls == 9 and idx > 0:
                continue
            x_cls, _ = _make_correlated_activations(
                num_samples=4, c_b=16, h=8, w=8, rho=0.7, seed=100 * idx + cls
            )
            xs.append(x_cls)
            ys.append(np.full((4,), cls, dtype=np.int64))
        cx, cy = np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)
        per_client[cid] = (cx, cy)
        all_x.append(cx)
        all_y.append(cy)

    uploads = [
        agg.client_prepare(cid, *per_client[cid], crypto, pub_ctx, auth_keys[cid], rng)
        for cid in client_ids
    ]
    # 10 classes x 120 off-diagonal elements = 1200 <= 4096 -> strictly 1 cov ciphertext per client!
    assert all(len(u.payload["packed_cov_sums"]) == 1 for u in uploads)
    assert uploads[0].payload["cov_classes_per_ct"] == 34

    enc_agg = agg.server_aggregate(uploads, crypto, pub_ctx, rng)
    assert enc_agg.metadata["suppressed_classes"] == [9]
    assert enc_agg.metadata["cov_classes_per_ct"] == 34

    dec_vecs = crypto.decrypt_batch_with_gate(
        enc_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate,
        manifest=enc_agg.manifest,
        verify_aggregate_fn=enc_agg.verify_aggregate_fn,
    )

    # Check raw decrypted covariance ciphertext: slot 9 (class 9) MUST be zeroed to CKKS noise floor
    cov_ct_arr = np.asarray(dec_vecs[-1], dtype=np.float64)
    assert float(np.max(np.abs(cov_ct_arr[9]))) < 1e-4

    # Check neighbor class 0 correlation matches exact plaintext ground truth
    stats = extract_class_statistics(dec_vecs, enc_agg, covariance_shrinkage=0.05)
    cat_x = np.concatenate(all_x, axis=0)
    cat_y = np.concatenate(all_y, axis=0)
    c0 = cat_x[cat_y == 0]
    true_corr, _ = reconstruct_channel_correlation(
        np.mean(c0, axis=0),
        np.mean(c0.astype(np.float64) ** 2, axis=0),
        ClassProtoAggregator._compute_cross_channel_upper(c0),
        len(c0),
        shrinkage=0.05,
    )
    np.testing.assert_allclose(stats["channel_corrs"][0], true_corr, atol=1e-2)

    ds = agg.post_decrypt(dec_vecs, enc_agg, rng)
    assert ds.hard_labels is not None
    assert 9 not in set(ds.hard_labels.tolist())
    assert ds.stats["covariance_mode"] == "channel_shared"
    assert ds.stats["cov_upload_bytes"] > 0
