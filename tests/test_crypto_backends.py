"""Unit tests for switchable Plaintext, Paillier, and CKKS crypto backends."""

from __future__ import annotations

import numpy as np
import pytest

from ppav.config import CryptoConfig, ShamirConfig
from ppav.crypto.base import EncryptedVector, compute_vectors_digest
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
from ppav.shamir.custodian import AggregationManifest, DecryptionGate, create_attestation


def _make_valid_manifest(
    client_ids: list[str],
    auth_keys: dict[str, bytes],
    vectors: list[EncryptedVector],
) -> AggregationManifest:
    return AggregationManifest(
        aggregation_method="class_proto",
        contributor_ids=client_ids,
        aggregate_digest=compute_vectors_digest(vectors),
        attestations=[create_attestation(cid, f"d-{cid}", auth_keys[cid]) for cid in client_ids],
    )


@pytest.mark.parametrize(
    "scheme,shamir_mode",
    [
        ("none", "key_split"),
        ("paillier", "key_split"),
        ("paillier", "threshold_partial"),
        ("ckks", "key_split"),
    ],
)
def test_crypto_backend_homomorphic_add_and_weighted_sum(scheme: str, shamir_mode: str) -> None:
    if scheme == "paillier":
        pytest.importorskip("phe")
    if scheme == "ckks":
        pytest.importorskip("tenseal")

    crypto_cfg = CryptoConfig(
        scheme=scheme,
        paillier_key_size=512,  # Fast key size for unit tests
        paillier_precision_bits=16,
        ckks_poly_modulus_degree=4096,
        ckks_coeff_mod_bit_sizes=[38, 25, 38],
        ckks_global_scale_bits=25,
    )
    shamir_cfg = ShamirConfig(
        enabled=True,
        num_custodians=5,
        threshold=3,
        mode=shamir_mode,
        min_contributors=3,
    )

    client_ids = ["uav_0", "uav_1", "uav_2"]
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

    backend = build_crypto_backend(crypto_cfg)
    pub_ctx, secret = backend.keygen()
    gate = build_decryption_gate(secret, pub_ctx, shamir_cfg, auth_keys)

    if scheme == "ckks":
        assert not pub_ctx.raw.is_private()

    rng = np.random.default_rng(7)
    v1 = rng.standard_normal((2, 4)).astype(np.float32)
    v2 = rng.standard_normal((2, 4)).astype(np.float32)

    ct1 = backend.encrypt_tensor(v1, pub_ctx)
    ct2 = backend.encrypt_tensor(v2, pub_ctx)
    assert ct1.size_bytes > 0

    ct_sum = backend.add(ct1, ct2, pub_ctx)
    ct_mix = backend.weighted_sum([ct1, ct2], [0.35, 0.65], pub_ctx)
    ct_zero = backend.mul_scalar(ct1, 0.0, pub_ctx)
    manifest = _make_valid_manifest(client_ids, auth_keys, [ct_sum, ct_mix, ct_zero])

    dec_sum, dec_mix, dec_zero = backend.decrypt_batch_with_gate(
        [ct_sum, ct_mix, ct_zero],
        pub_ctx=pub_ctx,
        gate=gate,
        manifest=manifest,
    )

    np.testing.assert_allclose(dec_sum, v1 + v2, atol=1e-2)
    np.testing.assert_allclose(dec_mix, 0.35 * v1 + 0.65 * v2, atol=1e-2)
    np.testing.assert_allclose(dec_zero, np.zeros_like(v1), atol=1e-2)


def test_ckks_multi_chunk_packing_above_slot_count() -> None:
    pytest.importorskip("tenseal")
    crypto_cfg = CryptoConfig(
        scheme="ckks",
        ckks_poly_modulus_degree=4096,  # 2048 slots per ciphertext
        ckks_coeff_mod_bit_sizes=[30, 20, 20, 30],
        ckks_global_scale_bits=20,
    )
    backend = build_crypto_backend(crypto_cfg)
    pub_ctx, secret = backend.keygen()

    # 5,000 elements -> forces 3 packed CKKS ciphertext chunks
    vec = np.linspace(-2.0, 2.0, 5000, dtype=np.float32).reshape(50, 10, 10)
    ct = backend.encrypt_tensor(vec, pub_ctx)
    assert len(ct.payload["chunks"]) == 3

    dec = backend.decrypt_tensor_from_key_bytes(ct, secret.serialized, pub_ctx)
    assert dec.shape == (50, 10, 10)
    np.testing.assert_allclose(dec, vec, atol=1e-2)
