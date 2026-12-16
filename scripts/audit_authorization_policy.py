#!/usr/bin/env python3
"""T06: Cryptographic Authorization Binding & Contributor Policy Protocol Audit.

Systematically verifies PPAV's strengthened custodian authorization and expanded
per-class disclosure-control rules under both Plaintext and real TenSEAL CKKS
(packed classes + optional shared channel covariance):
  1. Positive authorization: valid session, authenticated uploads, bound approval
     digest, independent homomorphic re-aggregation verification -> APPROVED.
  2. Ciphertext substitution attack: valid 5-client manifest submitted alongside a
     single-client ciphertext -> REJECTED (PolicyViolationError).
  3. Forged class mask / unauthorized suppressed class release -> REJECTED.
  4. Tampered client class counts (metadata digest mismatch) -> REJECTED.
  5. Session replay attack (duplicate session_id) -> REJECTED.
  6. Overlapping-cohort differencing attack (N=5 then N=4 in same scope) -> REJECTED.
  7. Expanded per-class policy enforcement (k_min=3, N_min=10, rho_max=0.8):
     - Class violating k_min (k=2) -> SUPPRESSED & zeroed to CKKS noise floor.
     - Class violating N_min (k=3, N=6 < 10) -> SUPPRESSED & zeroed to CKKS noise floor.
     - Class violating rho_max (k=3, counts=[45, 3, 2], share=0.90 > 0.80) -> SUPPRESSED & zeroed.
     - Eligible neighbor class sharing the exact same packed ciphertext -> PRESERVED.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.aggregation.class_proto import ClassProtoAggregator  # noqa: E402
from ppav.config import AggregationConfig, CryptoConfig, ShamirConfig  # noqa: E402
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate  # noqa: E402
from ppav.shamir.custodian import (  # noqa: E402
    DecryptionGate,
    PolicyViolationError,
    compute_approval_digest,
)


def _make_adversarial_cohort_data(
    act_shape: tuple[int, ...] = (16, 8, 8),
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Construct 5 clients over 4 classes (packed in 1 CKKS ciphertext) exercising all rules:
    - Class 0: Eligible (5 clients, 50 samples, max share 0.20)
    - Class 1: Fails k_min=3 (only 2 clients, 20 samples)
    - Class 2: Fails N_min=10 (3 clients, 2+2+2 = 6 samples)
    - Class 3: Fails rho_max=0.8 (3 clients, 45+3+2 = 50 samples -> uav_0 share = 0.90)
    """
    rng = np.random.default_rng(seed)
    client_counts: dict[str, dict[int, int]] = {
        "uav_0": {0: 10, 1: 10, 2: 2, 3: 45},
        "uav_1": {0: 10, 1: 10, 2: 2, 3: 3},
        "uav_2": {0: 10, 1: 0, 2: 2, 3: 2},
        "uav_3": {0: 10, 1: 0, 2: 0, 3: 0},
        "uav_4": {0: 10, 1: 0, 2: 0, 3: 0},
    }
    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for idx, (cid, cls_map) in enumerate(client_counts.items()):
        acts_list: list[np.ndarray] = []
        lbls_list: list[np.ndarray] = []
        for cls, cnt in cls_map.items():
            if cnt <= 0:
                continue
            x = rng.normal(loc=1.5 + 0.5 * cls + 0.1 * idx, scale=0.3, size=(cnt, *act_shape)).astype(
                np.float32
            )
            y = np.full((cnt,), cls, dtype=np.int64)
            acts_list.append(x)
            lbls_list.append(y)
        data[cid] = (np.concatenate(acts_list, axis=0), np.concatenate(lbls_list, axis=0))
    return data


def run_authorization_audit(scheme: str = "ckks", seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    act_shape = (16, 8, 8)
    data = _make_adversarial_cohort_data(act_shape=act_shape, seed=seed)
    client_ids = list(data.keys())
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

    crypto_cfg = (
        CryptoConfig(
            scheme="ckks",
            ckks_poly_modulus_degree=8192,
            ckks_coeff_mod_bit_sizes=[60, 40, 40, 60],
            ckks_global_scale_bits=40,
        )
        if scheme == "ckks"
        else CryptoConfig(scheme="none")
    )
    shamir_cfg = ShamirConfig(
        enabled=True,
        num_custodians=5,
        threshold=3,
        mode="key_split",
        min_contributors=3,
        verify_aggregate=True,
        prevent_replay=True,
    )
    agg_cfg = AggregationConfig(
        method="class_proto",
        estimate_variance=True,
        covariance_mode="channel_shared",
        covariance_shrinkage=0.05,
        synthetic_samples_per_prototype=0,
        min_class_contributors=3,
        min_class_samples=10,
        max_client_class_share=0.8,
        pack_classes=(scheme == "ckks"),
    )

    crypto = build_crypto_backend(crypto_cfg)
    pub_ctx, secret = crypto.keygen()
    pub_ctx.metadata["client_ids"] = list(client_ids)
    pub_ctx.metadata["session_id"] = f"audit_sess_{scheme}_{seed}"
    pub_ctx.metadata["release_scope"] = f"audit_scope_{scheme}_{seed}"

    agg = ClassProtoAggregator(
        num_classes=4,
        estimate_variance=True,
        synthetic_samples_per_prototype=0,
        min_class_contributors=agg_cfg.min_class_contributors,
        min_class_samples=agg_cfg.min_class_samples,
        max_client_class_share=agg_cfg.max_client_class_share,
        pack_classes=agg_cfg.pack_classes,
        covariance_mode=agg_cfg.covariance_mode,
        covariance_shrinkage=agg_cfg.covariance_shrinkage,
    )

    uploads = [
        agg.client_prepare(cid, *data[cid], crypto, pub_ctx, auth_keys[cid], rng)
        for cid in client_ids
    ]
    enc_agg = agg.server_aggregate(uploads, crypto, pub_ctx, rng)

    # Compute ground-truth Class 0 mean
    c0_x = np.concatenate([data[c][0][data[c][1] == 0] for c in client_ids], axis=0)
    true_c0_mean = np.mean(c0_x, axis=0)

    # Helper to build a fresh gate for isolated negative tests
    def _fresh_gate() -> DecryptionGate:
        g = build_decryption_gate(secret, pub_ctx, shamir_cfg, auth_keys, agg_cfg=agg_cfg)
        assert g is not None
        return g

    # Test 1: Positive authorization + strict policy enforcement & packed slot zeroing
    gate_pos = _fresh_gate()
    dec_vecs = crypto.decrypt_batch_with_gate(
        enc_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate_pos,
        manifest=enc_agg.manifest,
        verify_aggregate_fn=enc_agg.verify_aggregate_fn,
    )
    ds = agg.post_decrypt(dec_vecs, enc_agg, rng)
    c0_err = float(np.max(np.abs(ds.activations[0] - true_c0_mean)))
    suppressed = sorted(int(c) for c in enc_agg.metadata["suppressed_classes"])
    reasons = {str(k): list(v) for k, v in enc_agg.metadata["suppression_reasons"].items()}

    # Verify raw decrypted slots for suppressed classes (1, 2, 3) are zeroed in sum, sq, AND cov
    sup_slot_max_abs = {"sum": 0.0, "sq": 0.0, "cov": 0.0}
    if enc_agg.metadata.get("packed", False):
        g_sum = np.asarray(dec_vecs[0], dtype=np.float64)
        g_sq = np.asarray(dec_vecs[1], dtype=np.float64)
        g_cov = np.asarray(dec_vecs[2], dtype=np.float64)
        for sup_cls in [1, 2, 3]:
            sup_slot_max_abs["sum"] = max(sup_slot_max_abs["sum"], float(np.max(np.abs(g_sum[sup_cls]))))
            sup_slot_max_abs["sq"] = max(sup_slot_max_abs["sq"], float(np.max(np.abs(g_sq[sup_cls]))))
            sup_slot_max_abs["cov"] = max(sup_slot_max_abs["cov"], float(np.max(np.abs(g_cov[sup_cls]))))

    positive_passed = (
        suppressed == [1, 2, 3]
        and reasons.get("1") == ["k_min"]
        and reasons.get("2") == ["n_min"]
        and reasons.get("3") == ["max_share"]
        and c0_err < 1e-2
        and sup_slot_max_abs["sum"] < 1e-4
        and sup_slot_max_abs["sq"] < 1e-4
        and sup_slot_max_abs["cov"] < 1e-4
    )

    # Test 2: Ciphertext substitution attack (pass uav_0's individual ciphertexts with valid manifest)
    gate_sub = _fresh_gate()
    single_vec = (
        [uploads[0].payload["packed_sums"][0], uploads[0].payload["packed_sq_sums"][0], uploads[0].payload["packed_cov_sums"][0]]
        if enc_agg.metadata.get("packed", False)
        else [uploads[0].payload["sums"][0], uploads[0].payload["sq_sums"][0], uploads[0].payload["cov_sums"][0]]
    )
    ciphertext_swap_blocked = False
    try:
        crypto.decrypt_batch_with_gate(
            single_vec,
            pub_ctx=pub_ctx,
            gate=gate_sub,
            manifest=enc_agg.manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        ciphertext_swap_blocked = True

    # Test 3: Forged class mask (server tries to mark Class 3 eligible despite rho_max=0.90)
    gate_mask = _fresh_gate()
    forged_manifest = copy.deepcopy(enc_agg.manifest)
    forged_manifest.class_mask[3] = True
    forged_manifest.approval_digest = compute_approval_digest(
        forged_manifest.session_id,
        forged_manifest.contributor_ids,
        forged_manifest.class_mask,
        forged_manifest.aggregate_digest,
    )
    forged_mask_blocked = False
    try:
        crypto.decrypt_batch_with_gate(
            enc_agg.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate_mask,
            manifest=forged_manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        forged_mask_blocked = True

    # Test 4: Tampered client class counts (server lies about uav_0's count for class 3)
    gate_meta = _fresh_gate()
    tampered_counts_manifest = copy.deepcopy(enc_agg.manifest)
    tampered_counts_manifest.client_class_counts["uav_0"][3] = 5
    tampered_counts_blocked = False
    try:
        crypto.decrypt_batch_with_gate(
            enc_agg.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate_meta,
            manifest=tampered_counts_manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        tampered_counts_blocked = True

    # Test 5: Session replay attack (resubmit exact same manifest to gate_pos)
    replay_blocked = False
    try:
        crypto.decrypt_batch_with_gate(
            enc_agg.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate_pos,
            manifest=enc_agg.manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        replay_blocked = True

    # Test 6: Overlapping-cohort differencing attack (new session_id, same release_scope, N=4 cohort)
    pub_ctx_diff = copy.copy(pub_ctx)
    pub_ctx_diff.metadata = dict(pub_ctx.metadata)
    pub_ctx_diff.metadata["session_id"] = f"audit_sess_diff_{scheme}_{seed}"
    # Keep identical release_scope!
    uploads_diff = [
        agg.client_prepare(cid, *data[cid], crypto, pub_ctx_diff, auth_keys[cid], rng)
        for cid in client_ids[:-1]
    ]
    enc_diff = agg.server_aggregate(uploads_diff, crypto, pub_ctx_diff, rng)
    differencing_blocked = False
    try:
        crypto.decrypt_batch_with_gate(
            enc_diff.encrypted_vectors,
            pub_ctx=pub_ctx_diff,
            gate=gate_pos,
            manifest=enc_diff.manifest,
            verify_aggregate_fn=enc_diff.verify_aggregate_fn,
        )
    except PolicyViolationError:
        differencing_blocked = True

    all_passed = all(
        [
            positive_passed,
            ciphertext_swap_blocked,
            forged_mask_blocked,
            tampered_counts_blocked,
            replay_blocked,
            differencing_blocked,
        ]
    )
    return {
        "scheme": scheme,
        "policy": {
            "k_min": agg_cfg.min_class_contributors,
            "N_min": agg_cfg.min_class_samples,
            "rho_max": agg_cfg.max_client_class_share,
            "verify_aggregate": shamir_cfg.verify_aggregate,
            "prevent_replay": shamir_cfg.prevent_replay,
        },
        "custodian_verify_sec": float(gate_pos.last_verify_sec),
        "custodian_reconstruct_sec": float(gate_pos.last_reconstruct_sec),
        "eligible_class0_max_abs_err": c0_err,
        "suppressed_classes": suppressed,
        "suppression_reasons": reasons,
        "suppressed_slot_max_abs": sup_slot_max_abs,
        "checks": {
            "positive_authorization_and_suppression": positive_passed,
            "ciphertext_substitution_blocked": ciphertext_swap_blocked,
            "forged_class_mask_blocked": forged_mask_blocked,
            "tampered_client_counts_blocked": tampered_counts_blocked,
            "session_replay_blocked": replay_blocked,
            "overlapping_cohort_differencing_blocked": differencing_blocked,
        },
        "all_passed": all_passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="T06: Audit custodian authorization binding, replay protection, and per-class policy."
    )
    parser.add_argument("--results-dir", default="outputs/paper_smc2027")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results: dict[str, Any] = {"plaintext": run_authorization_audit("none", seed=args.seed)}
    try:
        results["ckks_packed_channel_cov"] = run_authorization_audit("ckks", seed=args.seed)
    except ImportError as exc:
        results["ckks_packed_channel_cov"] = {"available": False, "reason": str(exc)}

    out_path = Path(args.results_dir) / "authorization_policy_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("=" * 76)
    print("T06: AUTHORIZATION BINDING & CONTRIBUTOR POLICY AUDIT")
    print("=" * 76)
    all_ok = True
    for name, res in results.items():
        if not res.get("available", True):
            print(f"  [{name}] SKIPPED: {res.get('reason')}")
            continue
        passed = bool(res["all_passed"])
        all_ok = all_ok and passed
        print(
            f"  [{name}] PASS={passed} | verify={res['custodian_verify_sec']:.4f}s | "
            f"suppressed={res['suppressed_classes']} | c0_err={res['eligible_class0_max_abs_err']:.2e}"
        )
        for chk_name, chk_ok in res["checks"].items():
            print(f"    - {chk_name}: {'PASS' if chk_ok else 'FAIL'}")
    print(f"Saved authorization audit to {out_path}")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
