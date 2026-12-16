"""Phase 2 tests for FedCGS global and CCVR class-wise matched-feature baselines."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ppav.aggregation.full_stats import (
    CCVRFullAggregator,
    FedCGSGlobalAggregator,
    pack_symmetric_upper,
    unpack_symmetric_upper,
)
from ppav.config import AggregationConfig, AmpereConfig, CryptoConfig, ExperimentConfig
from ppav.crypto.registry import build_crypto_backend
from ppav.sfl.stat_classifier import build_statistical_classifier


def _run_distributed_round(
    aggregator,
    client_data: dict[str, tuple[np.ndarray, np.ndarray]],
    seed: int = 123,
):
    crypto = build_crypto_backend(CryptoConfig(scheme="none"))
    pub_ctx, secret = crypto.keygen()
    pub_ctx.metadata["session_id"] = "test_full_stats"
    rng = np.random.default_rng(seed)
    uploads = []
    for cid, (acts, lbls) in client_data.items():
        uploads.append(
            aggregator.client_prepare(
                client_id=cid,
                activations=acts,
                labels=lbls,
                crypto=crypto,
                pub_ctx=pub_ctx,
                auth_key=f"key_{cid}".encode(),
                rng=rng,
            )
        )
    agg = aggregator.server_aggregate(uploads, crypto, pub_ctx, rng)
    dec = crypto.decrypt_batch_from_key_bytes(agg.encrypted_vectors, secret.serialized, pub_ctx)
    ds = aggregator.post_decrypt(dec, agg, rng)
    return uploads, agg, ds


def test_symmetric_triangular_pack_unpack_roundtrip() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((16, 16))
    sym = 0.5 * (a + a.T)
    packed = pack_symmetric_upper(sym)
    assert packed.dtype == np.float32
    assert packed.shape == (16 * 17 // 2,)
    unpacked = unpack_symmetric_upper(packed, 16)
    assert unpacked.dtype == np.float64
    np.testing.assert_allclose(unpacked, sym, atol=1e-6)


def test_fedcgs_matches_centralized_estimator_and_excludes_absent_classes() -> None:
    rng = np.random.default_rng(7)
    dim = 12
    # Unequal client sizes, singleton local class (class 2 on uav_1), absent class (class 3)
    c0_z = rng.standard_normal((15, dim)).astype(np.float32) + 1.0
    c0_y = np.array([0] * 10 + [1] * 5, dtype=np.int64)
    c1_z = rng.standard_normal((8, dim)).astype(np.float32) - 0.5
    c1_y = np.array([0] * 2 + [1] * 5 + [2] * 1, dtype=np.int64)
    c2_z = rng.standard_normal((6, dim)).astype(np.float32) + 2.0
    c2_y = np.array([2] * 6, dtype=np.int64)

    all_z = np.concatenate([c0_z, c1_z, c2_z], axis=0).astype(np.float64)
    all_y = np.concatenate([c0_y, c1_y, c2_y], axis=0)

    # Centralized reference (FedCGS Eqs. 6-10)
    n_total = len(all_z)
    global_mu = np.mean(all_z, axis=0)
    cov_total = np.cov(all_z, rowvar=False, ddof=1)
    ridge = 1e-6 * float(np.mean(np.diag(cov_total))) + 1e-6
    cov_reg = cov_total + ridge * np.eye(dim)

    agg = FedCGSGlobalAggregator(num_classes=4)
    uploads, _, ds = _run_distributed_round(
        agg,
        {"uav_0": (c0_z, c0_y), "uav_1": (c1_z, c1_y), "uav_2": (c2_z, c2_y)},
    )

    # Zero dummy training examples
    assert ds.activations.shape == (0, dim)
    assert ds.class_statistics is not None
    cs = ds.class_statistics
    assert cs["absent_classes"] == [3]
    assert bool(cs["active_mask"][3]) is False

    for c in [0, 1, 2]:
        mu_ref = np.mean(all_z[all_y == c], axis=0)
        w_ref = np.linalg.solve(cov_reg, mu_ref)
        b_ref = float(np.log(np.sum(all_y == c) / n_total) - 0.5 * np.dot(mu_ref, w_ref))
        np.testing.assert_allclose(cs["fedcgs_weights"][c], w_ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(cs["fedcgs_bias"][c], b_ref, rtol=1e-4, atol=1e-4)

    # Verify exact serialized upload byte accounting (FP32 sums + FP32 upper tri + int64 counts)
    tri_len = dim * (dim + 1) // 2
    for u in uploads:
        n_cls_u = len(u.payload["present_classes"])
        expected_bytes = n_cls_u * dim * 4 + tri_len * 4 + 4 * 8
        assert u.total_bytes == expected_bytes

    # Verify closed-form FedCGS classifier produces finite logits & masks absent class 3
    clf = build_statistical_classifier("fedcgs_global", ds, AmpereConfig(), num_classes=4, act_dim=dim)
    logits = clf(torch.from_numpy(all_z[:5].astype(np.float32)))
    assert torch.isfinite(logits).all()
    assert (logits[:, 3] < -1e8).all()


def test_ccvr_matches_centralized_unbiased_cov_with_singletons_and_exact_draws() -> None:
    rng = np.random.default_rng(19)
    dim = 10
    # Class 0: split unevenly across 3 clients (including a local singleton on uav_2)
    # Class 1: global singleton (only 1 sample total!) -> mean-only fallback
    # Class 2: absent
    c0_z = rng.standard_normal((12, dim)).astype(np.float32) * 2.0 + 3.0
    c0_y = np.zeros((12,), dtype=np.int64)
    c1_z = rng.standard_normal((7, dim)).astype(np.float32) * 0.5 - 4.0
    c1_y = np.zeros((7,), dtype=np.int64)
    c2_z = rng.standard_normal((2, dim)).astype(np.float32) + 1.0
    c2_y = np.array([0, 1], dtype=np.int64)  # 1 sample of class 0, 1 global singleton of class 1

    all_c0 = np.concatenate([c0_z, c1_z, c2_z[:1]], axis=0).astype(np.float64)
    ref_mu0 = np.mean(all_c0, axis=0)
    ref_cov0 = np.cov(all_c0, rowvar=False, ddof=1)

    agg = CCVRFullAggregator(num_classes=3, virtual_samples_per_class=31)
    uploads, _, ds = _run_distributed_round(
        agg,
        {"uav_0": (c0_z, c0_y), "uav_1": (c1_z, c1_y), "uav_2": (c2_z, c2_y)},
    )

    # Exact virtual draw count: 2 present classes * 31 = 62
    assert ds.activations.shape == (62, dim)
    assert ds.hard_labels is not None
    assert int(np.sum(ds.hard_labels == 0)) == 31
    assert int(np.sum(ds.hard_labels == 1)) == 31
    assert int(np.sum(ds.hard_labels == 2)) == 0
    assert ds.stats["singleton_classes"] == [1]
    assert ds.stats["absent_classes"] == [2]

    # Global mean & variance diagonal match centralized unbiased reference closely
    np.testing.assert_allclose(ds.class_statistics["means"][0], ref_mu0, atol=1e-5)
    np.testing.assert_allclose(ds.class_statistics["variances"][0], np.diag(ref_cov0), rtol=1e-4, atol=1e-4)

    # Exact serialized payload bytes
    tri_len = dim * (dim + 1) // 2
    for u in uploads:
        n_cls_u = len(u.payload["present_classes"])
        assert u.total_bytes == n_cls_u * (dim * 4 + tri_len * 4) + 3 * 8


def test_rank_deficient_and_singular_data_produce_finite_predictions() -> None:
    # Fewer samples than dimensions (N=4, D=20) + identical duplicate rows -> rank deficient
    z = np.zeros((4, 20), dtype=np.float32)
    z[0, 0] = 1.0
    z[1, 0] = 1.0
    z[2, 1] = -2.0
    z[3, 1] = -2.0
    y = np.array([0, 0, 1, 1], dtype=np.int64)

    _, _, ds_fed = _run_distributed_round(FedCGSGlobalAggregator(num_classes=2), {"uav_0": (z, y)})
    clf = build_statistical_classifier("fedcgs_global", ds_fed, AmpereConfig(), num_classes=2, act_dim=20)
    logits = clf(torch.from_numpy(z))
    assert torch.isfinite(logits).all()

    _, _, ds_ccvr = _run_distributed_round(
        CCVRFullAggregator(num_classes=2, virtual_samples_per_class=10), {"uav_0": (z, y)}
    )
    assert np.isfinite(ds_ccvr.activations).all()
    assert ds_ccvr.activations.shape == (20, 20)


def test_encrypted_backends_rejected_for_fedcgs_and_ccvr() -> None:
    for method in ("fedcgs_global", "ccvr_full"):
        for scheme in ("ckks", "secagg", "paillier"):
            cfg = ExperimentConfig(
                crypto=CryptoConfig(scheme=scheme),
                aggregation=AggregationConfig(method=method),
            )
            with pytest.raises(ValueError, match="plaintext matched-feature"):
                cfg.validate()
