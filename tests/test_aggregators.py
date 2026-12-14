"""Unit tests verifying all four activation aggregation methods across crypto backends."""

from __future__ import annotations

import numpy as np
import pytest

from ppav.aggregation.multi_proto import MultiProtoAggregator, initialize_shared_anchors
from ppav.aggregation.registry import build_aggregator
from ppav.config import AggregationConfig, CryptoConfig, ShamirConfig
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
from ppav.shamir.custodian import DecryptionGate


def _make_synthetic_client_activations(
    num_clients: int = 3,
    samples_per_client: int = 12,
    num_classes: int = 3,
    act_shape: tuple[int, ...] = (2, 2, 2),
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    per_client: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_x, all_y = [], []
    for cid in range(num_clients):
        labels = np.repeat(np.arange(num_classes), samples_per_client // num_classes)
        # Class-centered activations so prototypes are clearly separated
        acts = np.stack(
            [
                rng.normal(loc=float(y) * 2.0, scale=0.25, size=act_shape).astype(np.float32)
                for y in labels
            ],
            axis=0,
        )
        per_client[f"uav_{cid}"] = (acts, labels.astype(np.int64))
        all_x.append(acts)
        all_y.append(labels.astype(np.int64))
    return per_client, np.concatenate(all_x, axis=0), np.concatenate(all_y, axis=0)


@pytest.mark.parametrize("scheme", ["none", "ckks", "paillier"])
@pytest.mark.parametrize("method", ["concat", "class_proto", "multi_proto", "mixup"])
def test_all_aggregators_with_all_crypto_backends(scheme: str, method: str) -> None:
    if scheme == "paillier":
        pytest.importorskip("phe")
    if scheme == "ckks":
        pytest.importorskip("tenseal")

    per_client, all_x, all_y = _make_synthetic_client_activations()
    client_ids = list(per_client.keys())
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

    crypto_cfg = CryptoConfig(
        scheme=scheme,
        paillier_key_size=512,
        paillier_precision_bits=16,
        ckks_poly_modulus_degree=4096,
        ckks_coeff_mod_bit_sizes=[40, 20, 20, 40],
        ckks_global_scale_bits=20,
    )
    shamir_cfg = ShamirConfig(
        enabled=True,
        num_custodians=3,
        threshold=2,
        mode="threshold_partial" if scheme == "paillier" else "key_split",
        min_contributors=3,
    )
    agg_cfg = AggregationConfig(
        method=method,
        prototypes_per_class=2,
        alignment="shared_anchors",
        estimate_variance=(method in {"class_proto", "multi_proto"}),
        synthetic_samples_per_prototype=3,
        mixup_num_samples=10,
        mixup_group_size=3,
        mixup_max_sample_reuse=5,
    )

    backend = build_crypto_backend(crypto_cfg)
    pub_ctx, secret = backend.keygen()
    gate = build_decryption_gate(secret, pub_ctx, shamir_cfg, auth_keys)
    aggregator = build_aggregator(agg_cfg, num_classes=3, seed=42)

    rng = np.random.default_rng(42)
    shared_state = None
    if isinstance(aggregator, MultiProtoAggregator):
        shared_state = {
            "anchors": initialize_shared_anchors(
                num_classes=3, prototypes_per_class=2, act_shape=(2, 2, 2), seed=42
            )
        }

    uploads = [
        aggregator.client_prepare(
            client_id=cid,
            activations=per_client[cid][0],
            labels=per_client[cid][1],
            crypto=backend,
            pub_ctx=pub_ctx,
            auth_key=auth_keys[cid],
            rng=rng,
            shared_state=shared_state,
        )
        for cid in client_ids
    ]

    enc_agg = aggregator.server_aggregate(uploads, backend, pub_ctx, rng)
    decrypted = backend.decrypt_batch_with_gate(
        enc_agg.encrypted_vectors, pub_ctx=pub_ctx, gate=gate, manifest=enc_agg.manifest
    )
    ds = aggregator.post_decrypt(decrypted, enc_agg, rng)

    assert ds.activations.shape[1:] == (2, 2, 2)

    if method == "concat":
        assert ds.hard_labels is not None
        assert ds.soft_labels is None
        assert len(ds.activations) == len(all_x)
        np.testing.assert_allclose(ds.activations, all_x, atol=1e-2)
        np.testing.assert_array_equal(ds.hard_labels, all_y)

    elif method == "class_proto":
        assert ds.hard_labels is not None
        # First sample of each (1 + 3) block is the exact global class mean
        for cls in range(3):
            expected_mean = np.mean(all_x[all_y == cls], axis=0)
            proto_idx = cls * (1 + 3)
            np.testing.assert_allclose(ds.activations[proto_idx], expected_mean, atol=2e-2)

    elif method == "multi_proto":
        assert ds.hard_labels is not None
        assert ds.stats["num_prototypes"] >= 3

    elif method == "mixup":
        assert ds.hard_labels is None
        assert ds.soft_labels is not None
        assert ds.soft_labels.shape == (10, 3)
        np.testing.assert_allclose(np.sum(ds.soft_labels, axis=1), np.ones(10), atol=1e-5)
        assert ds.stats["max_observed_reuse"] <= 5


def test_multi_proto_fed_kmeans_round() -> None:
    per_client, _, _ = _make_synthetic_client_activations()
    client_ids = list(per_client.keys())
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

    backend = build_crypto_backend(CryptoConfig(scheme="none"))
    pub_ctx, secret = backend.keygen()
    gate = build_decryption_gate(
        secret, pub_ctx, ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3), auth_keys
    )
    agg = MultiProtoAggregator(
        num_classes=3,
        prototypes_per_class=2,
        alignment="fed_kmeans",
        estimate_variance=False,
        synthetic_samples_per_prototype=0,
        seed=42,
    )
    rng = np.random.default_rng(42)
    anchors = initialize_shared_anchors(3, 2, (2, 2, 2), seed=42)

    uploads = [
        agg.client_prepare(
            cid,
            per_client[cid][0],
            per_client[cid][1],
            backend,
            pub_ctx,
            auth_keys[cid],
            rng,
            shared_state={"anchors": anchors, "centroids_only": True},
        )
        for cid in client_ids
    ]
    enc_agg = agg.server_aggregate(uploads, backend, pub_ctx, rng)
    dec = backend.decrypt_batch_with_gate(
        enc_agg.encrypted_vectors, pub_ctx=pub_ctx, gate=gate, manifest=enc_agg.manifest
    )
    centroids = agg.extract_centroids_dict(dec, enc_agg, anchors)
    assert set(centroids.keys()) == {0, 1, 2}
    assert centroids[0].shape == (2, 8)
