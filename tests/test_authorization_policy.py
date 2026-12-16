"""Unit and CKKS integration tests for WP1: Authorization binding, replay & policy enforcement."""

from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import pytest

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from audit_authorization_policy import run_authorization_audit  # noqa: E402
from ppav.aggregation.class_proto import ClassProtoAggregator  # noqa: E402
from ppav.config import AggregationConfig, CryptoConfig, ShamirConfig  # noqa: E402
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate  # noqa: E402
from ppav.shamir.custodian import (  # noqa: E402
    DecryptionGate,
    PolicyViolationError,
    compute_approval_digest,
    compute_class_eligibility,
)


def test_class_eligibility_enforces_kmin_nmin_and_rhomax() -> None:
    counts = {
        "uav_0": {0: 10, 1: 10, 2: 2, 3: 45},
        "uav_1": {0: 10, 1: 10, 2: 2, 3: 3},
        "uav_2": {0: 10, 1: 0, 2: 2, 3: 2},
    }
    elig = compute_class_eligibility(
        client_class_counts=counts,
        num_classes=4,
        min_class_contributors=3,
        min_class_samples=10,
        max_client_class_share=0.8,
    )
    assert elig["class_mask"] == {0: True, 1: False, 2: False, 3: False}
    assert elig["suppressed_classes"] == [1, 2, 3]
    assert elig["suppression_reasons"][1] == ["k_min"]
    assert elig["suppression_reasons"][2] == ["n_min"]
    assert elig["suppression_reasons"][3] == ["max_share"]


@pytest.mark.parametrize("scheme", ["none", "ckks"])
def test_full_authorization_audit_positive_and_negative(scheme: str) -> None:
    if scheme == "ckks":
        pytest.importorskip("tenseal")
    report = run_authorization_audit(scheme=scheme, seed=42)
    assert report["num_total"] == 10
    assert report["num_passed"] == 10
    assert report["all_passed"] is True
    for chk_name, passed in report["checks"].items():
        assert passed is True, f"Check failed for scheme={scheme}: {chk_name}"
    assert report["custodian_verify_sec"] >= 0.0
    assert report["custodian_reconstruct_sec"] >= 0.0


def test_custodian_blocks_tampered_client_upload_during_reaggregation() -> None:
    rng = np.random.default_rng(7)
    client_ids = ["uav_0", "uav_1", "uav_2"]
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(CryptoConfig(scheme="none"))
    pub_ctx, secret = crypto.keygen()
    pub_ctx.metadata["session_id"] = "sess_tamper"
    pub_ctx.metadata["release_scope"] = "scope_tamper"
    agg_cfg = AggregationConfig(
        method="class_proto", min_class_contributors=3, min_class_samples=6, max_client_class_share=0.8
    )
    gate = build_decryption_gate(
        secret,
        pub_ctx,
        ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3, verify_aggregate=True),
        auth_keys,
        agg_cfg=agg_cfg,
    )
    agg = ClassProtoAggregator(
        num_classes=2,
        estimate_variance=True,
        synthetic_samples_per_prototype=0,
        min_class_contributors=3,
        min_class_samples=6,
        max_client_class_share=0.8,
    )
    uploads = []
    for cid in client_ids:
        x = rng.normal(size=(8, 4, 2, 2)).astype(np.float32)
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
        uploads.append(agg.client_prepare(cid, x, y, crypto, pub_ctx, auth_keys[cid], rng))

    enc_agg = agg.server_aggregate(uploads, crypto, pub_ctx, rng)
    # Tamper with one client's encrypted sum in-place AFTER attestation was signed
    uploads[0].payload["sums"][0] = crypto.encrypt_tensor(np.zeros((4, 2, 2), dtype=np.float32), pub_ctx)
    with pytest.raises(PolicyViolationError):
        crypto.decrypt_batch_with_gate(
            enc_agg.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate,
            manifest=enc_agg.manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )


def test_verify_aggregate_flag_can_be_disabled_for_ablation() -> None:
    rng = np.random.default_rng(11)
    client_ids = ["uav_0", "uav_1", "uav_2"]
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(CryptoConfig(scheme="none"))
    pub_ctx, secret = crypto.keygen()
    pub_ctx.metadata["session_id"] = "sess_ablation"
    pub_ctx.metadata["release_scope"] = "scope_ablation"
    gate = build_decryption_gate(
        secret,
        pub_ctx,
        ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3, verify_aggregate=False),
        auth_keys,
    )
    agg = ClassProtoAggregator(num_classes=2, estimate_variance=True, synthetic_samples_per_prototype=0)
    uploads = [
        agg.client_prepare(
            cid,
            rng.normal(size=(4, 4, 2, 2)).astype(np.float32),
            np.array([0, 0, 1, 1], dtype=np.int64),
            crypto,
            pub_ctx,
            auth_keys[cid],
            rng,
        )
        for cid in client_ids
    ]
    enc_agg = agg.server_aggregate(uploads, crypto, pub_ctx, rng)
    assert enc_agg.manifest.approval_digest == compute_approval_digest(
        enc_agg.manifest.session_id,
        enc_agg.manifest.contributor_ids,
        enc_agg.manifest.class_mask,
        enc_agg.manifest.aggregate_digest,
    )
    dec = crypto.decrypt_batch_with_gate(
        enc_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate,
        manifest=enc_agg.manifest,
        verify_aggregate_fn=enc_agg.verify_aggregate_fn,
    )
    assert len(dec) == 4
