"""Unit tests for Shamir's Secret Sharing, Custodian Policy Gate, and Threshold Paillier."""

from __future__ import annotations

import secrets

import pytest

from ppav.shamir.custodian import (
    AggregationManifest,
    CustodianPolicy,
    DecryptionGate,
    KeyCustodian,
    PolicyViolationError,
    create_attestation,
)
from ppav.shamir.sss import (
    ShamirError,
    ShamirShare,
    ShareVerificationError,
    reconstruct_secret,
    split_secret,
)
from ppav.shamir.threshold_paillier import (
    combine_and_decode_phe,
    partial_decrypt_raw,
    split_paillier_private_key,
)


@pytest.mark.parametrize("secret_len", [0, 1, 32, 64, 65, 257, 4096])
def test_shamir_split_and_reconstruct_any_length(secret_len: int) -> None:
    secret = secrets.token_bytes(secret_len)
    shares = split_secret(secret, threshold=3, num_shares=5)
    assert len(shares) == 5

    # Any 3 of 5 shares must reconstruct the exact secret
    assert reconstruct_secret([shares[0], shares[2], shares[4]]) == secret
    assert reconstruct_secret([shares[1], shares[3], shares[4]]) == secret
    # Passing more than threshold shares also works
    assert reconstruct_secret(shares) == secret


def test_shamir_rejects_fewer_than_threshold() -> None:
    secret = b"top-secret-ckks-key-material"
    shares = split_secret(secret, threshold=3, num_shares=5)
    with pytest.raises(ShamirError):
        reconstruct_secret(shares[:2])


def test_shamir_detects_corrupted_share() -> None:
    secret = b"private-key-bytes-for-integrity-check" * 5
    shares = split_secret(secret, threshold=3, num_shares=5)
    bad_chunks = (shares[1].chunks[0] ^ 0xFF,) + shares[1].chunks[1:]
    tampered = ShamirShare(
        index=shares[1].index,
        chunks=bad_chunks,
        secret_len=shares[1].secret_len,
        threshold=shares[1].threshold,
        num_shares=shares[1].num_shares,
        prime=shares[1].prime,
        commitment=shares[1].commitment,
    )
    with pytest.raises(ShareVerificationError):
        reconstruct_secret([shares[0], tampered, shares[2]])


def test_custodian_policy_blocks_insufficient_contributors_and_bad_hmac() -> None:
    client_ids = ["uav_0", "uav_1", "uav_2", "uav_3"]
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    shares = split_secret(b"secret-key", threshold=2, num_shares=3)
    policy = CustodianPolicy(min_contributors=3, require_attestations=True)

    custodians = [
        KeyCustodian(
            custodian_id=s.index,
            policy=policy,
            client_auth_keys=auth_keys,
            key_share=s,
        )
        for s in shares
    ]
    gate = DecryptionGate(custodians=custodians, threshold=2, mode="key_split")

    # Only 2 contributors -> MUST be rejected (prevents single-client decryption attack)
    small_manifest = AggregationManifest(
        aggregation_method="class_proto",
        contributor_ids=["uav_0", "uav_1"],
        aggregate_digest="abc",
        attestations=[
            create_attestation("uav_0", "d0", auth_keys["uav_0"]),
            create_attestation("uav_1", "d1", auth_keys["uav_1"]),
        ],
    )
    with pytest.raises(PolicyViolationError):
        gate.authorize_and_reconstruct_key(small_manifest)

    # 3 contributors but forged HMAC -> MUST be rejected
    forged_manifest = AggregationManifest(
        aggregation_method="class_proto",
        contributor_ids=["uav_0", "uav_1", "uav_2"],
        aggregate_digest="abc",
        attestations=[
            create_attestation("uav_0", "d0", auth_keys["uav_0"]),
            create_attestation("uav_1", "d1", auth_keys["uav_1"]),
            create_attestation("uav_2", "d2", b"wrong-key"),
        ],
    )
    with pytest.raises(PolicyViolationError):
        gate.authorize_and_reconstruct_key(forged_manifest)

    # 3 valid contributors -> succeeds
    valid_manifest = AggregationManifest(
        aggregation_method="class_proto",
        contributor_ids=["uav_0", "uav_1", "uav_2"],
        aggregate_digest="abc",
        attestations=[
            create_attestation("uav_0", "d0", auth_keys["uav_0"]),
            create_attestation("uav_1", "d1", auth_keys["uav_1"]),
            create_attestation("uav_2", "d2", auth_keys["uav_2"]),
        ],
    )
    assert gate.authorize_and_reconstruct_key(valid_manifest) == b"secret-key"


def test_threshold_paillier_partial_decryption_matches_phe() -> None:
    phe = pytest.importorskip("phe")
    pub_key, priv_key = phe.paillier.generate_paillier_keypair(n_length=512)
    shares = split_paillier_private_key(
        n=pub_key.n, p=priv_key.p, q=priv_key.q, threshold=3, num_shares=5
    )

    values = [0.0, 3.14159, -12.75, 42.5, -0.00125]
    for val in values:
        enc = pub_key.encrypt(val, precision=2**-16)
        raw_ct = int(enc.ciphertext(be_secure=False))
        partials = [partial_decrypt_raw(raw_ct, s) for s in [shares[0], shares[2], shares[4]]]
        recovered = combine_and_decode_phe(
            partials,
            pub_key=pub_key,
            exponent=int(enc.exponent),
            delta=shares[0].delta,
            threshold=3,
        )
        direct = float(priv_key.decrypt(enc))
        assert recovered == pytest.approx(direct, abs=1e-6)
        assert recovered == pytest.approx(val, abs=1e-3)
