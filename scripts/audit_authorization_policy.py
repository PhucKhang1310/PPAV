#!/usr/bin/env python3
"""T06 & WP4: Complete 10-Case Cryptographic Authorization & Contributor Policy Audit.

Verifies all 10 required protocol properties under both Plaintext and real TenSEAL CKKS
(packed classes + shared channel covariance):
   1. Correct authenticated aggregate                     -> ACCEPTED
   2. Modified aggregate ciphertext (substitution/tamper) -> REJECTED
   3. Unauthorized cohort substitution                    -> REJECTED
   4. Missing or duplicated contributions                 -> REJECTED
   5. Replayed decryption authorization                   -> REJECTED
   6. Unauthorized overlapping release (differencing)     -> REJECTED
   7. Incorrect class suppression mask / forged counts    -> REJECTED
   8. Suppressed covariance & moment statistics           -> PROTECTED (< 1e-4)
   9. Eligible neighboring slots in shared packed CT      -> PRESERVED (< 1e-2)
  10. Authorized client dropout (4 of 5 surviving)        -> ACCEPTED & exact aggregate
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.aggregation.class_proto import (  # noqa: E402
    ClassProtoAggregator,
    extract_class_statistics,
    reconstruct_channel_correlation,
)
from ppav.config import AggregationConfig, CryptoConfig, ShamirConfig  # noqa: E402
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate  # noqa: E402
from ppav.shamir.custodian import (  # noqa: E402
    DecryptionGate,
    PolicyViolationError,
    compute_approval_digest,
    create_attestation,
)


def _make_adversarial_cohort_data(
    act_shape: tuple[int, ...] = (16, 8, 8),
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """5 clients over 4 classes (packed in 1 CKKS CT) exercising k_min, N_min, rho_max:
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
    t_all = time.perf_counter()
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

    # Exact plaintext ground truth for eligible Class 0 (mean & channel correlation)
    c0_x = np.concatenate([data[c][0][data[c][1] == 0] for c in client_ids], axis=0)
    true_c0_mean = np.mean(c0_x, axis=0)
    true_c0_sec = np.mean(c0_x.astype(np.float64) ** 2, axis=0)
    true_c0_corr, _ = reconstruct_channel_correlation(
        true_c0_mean,
        true_c0_sec,
        ClassProtoAggregator._compute_cross_channel_upper(c0_x),
        len(c0_x),
        shrinkage=agg_cfg.covariance_shrinkage,
    )

    def _fresh_gate() -> DecryptionGate:
        g = build_decryption_gate(secret, pub_ctx, shamir_cfg, auth_keys, agg_cfg=agg_cfg)
        assert g is not None
        return g

    # 1, 8, 9: Positive authorization + suppressed slots protected + neighbor slots preserved
    gate_pos = _fresh_gate()
    dec_vecs = crypto.decrypt_batch_with_gate(
        enc_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate_pos,
        manifest=enc_agg.manifest,
        verify_aggregate_fn=enc_agg.verify_aggregate_fn,
    )
    stats = extract_class_statistics(dec_vecs, enc_agg, covariance_shrinkage=agg_cfg.covariance_shrinkage)
    c0_mean_err = float(np.max(np.abs(stats["means"][0] - true_c0_mean)))
    c0_corr_err = float(np.max(np.abs(stats["channel_corrs"][0] - true_c0_corr)))
    suppressed = sorted(int(c) for c in enc_agg.metadata["suppressed_classes"])
    reasons = {str(k): list(v) for k, v in enc_agg.metadata["suppression_reasons"].items()}

    sup_slot_max_abs = {"sum": 0.0, "sq": 0.0, "cov": 0.0}
    if enc_agg.metadata.get("packed", False):
        g_sum = np.asarray(dec_vecs[0], dtype=np.float64)
        g_sq = np.asarray(dec_vecs[1], dtype=np.float64)
        g_cov = np.asarray(dec_vecs[2], dtype=np.float64)
        for sup_cls in [1, 2, 3]:
            sup_slot_max_abs["sum"] = max(sup_slot_max_abs["sum"], float(np.max(np.abs(g_sum[sup_cls]))))
            sup_slot_max_abs["sq"] = max(sup_slot_max_abs["sq"], float(np.max(np.abs(g_sq[sup_cls]))))
            sup_slot_max_abs["cov"] = max(sup_slot_max_abs["cov"], float(np.max(np.abs(g_cov[sup_cls]))))

    chk_positive = (
        suppressed == [1, 2, 3]
        and reasons.get("1") == ["k_min"]
        and reasons.get("2") == ["n_min"]
        and reasons.get("3") == ["max_share"]
    )
    chk_suppressed_protected = (
        sup_slot_max_abs["sum"] < 1e-4
        and sup_slot_max_abs["sq"] < 1e-4
        and sup_slot_max_abs["cov"] < 1e-4
        and (1 not in stats["means"] and 2 not in stats["means"] and 3 not in stats["means"])
    )
    chk_neighbor_preserved = c0_mean_err < 1e-2 and c0_corr_err < 1e-2

    # 2: Modified aggregate ciphertext / substitution attack
    gate_sub = _fresh_gate()
    single_vec = (
        [uploads[0].payload["packed_sums"][0], uploads[0].payload["packed_sq_sums"][0], uploads[0].payload["packed_cov_sums"][0]]
        if enc_agg.metadata.get("packed", False)
        else [uploads[0].payload["sums"][0], uploads[0].payload["sq_sums"][0], uploads[0].payload["cov_sums"][0]]
    )
    chk_modified_ct_rejected = False
    try:
        crypto.decrypt_batch_with_gate(
            single_vec,
            pub_ctx=pub_ctx,
            gate=gate_sub,
            manifest=enc_agg.manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        chk_modified_ct_rejected = True

    # 3: Unauthorized cohort substitution (swap uav_4 for unknown/rogue client id)
    gate_cohort = _fresh_gate()
    rogue_manifest = copy.deepcopy(enc_agg.manifest)
    rogue_manifest.contributor_ids[-1] = "uav_rogue"
    rogue_manifest.attestations[-1] = create_attestation(
        "uav_rogue",
        rogue_manifest.attestations[-1].payload_digest,
        b"rogue-secret-key",
        session_id=rogue_manifest.session_id,
        metadata_digest=rogue_manifest.attestations[-1].metadata_digest,
    )
    rogue_manifest.approval_digest = compute_approval_digest(
        rogue_manifest.session_id,
        rogue_manifest.contributor_ids,
        rogue_manifest.class_mask,
        rogue_manifest.aggregate_digest,
    )
    chk_cohort_sub_rejected = False
    try:
        crypto.decrypt_batch_with_gate(
            enc_agg.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate_cohort,
            manifest=rogue_manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        chk_cohort_sub_rejected = True

    # 4a: Duplicated contributions (duplicate uav_0 to fake quorum)
    gate_dup = _fresh_gate()
    dup_manifest = copy.deepcopy(enc_agg.manifest)
    dup_manifest.contributor_ids = ["uav_0", "uav_0", "uav_1"]
    dup_manifest.attestations = [enc_agg.manifest.attestations[0], enc_agg.manifest.attestations[0], enc_agg.manifest.attestations[1]]
    dup_manifest.approval_digest = compute_approval_digest(
        dup_manifest.session_id,
        dup_manifest.contributor_ids,
        dup_manifest.class_mask,
        dup_manifest.aggregate_digest,
    )
    dup_blocked = False
    try:
        crypto.decrypt_batch_with_gate(
            enc_agg.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate_dup,
            manifest=dup_manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        dup_blocked = True

    # 4b: Missing contribution (server omits uav_4 from homomorphic sum while claiming 5 clients)
    gate_miss = _fresh_gate()
    enc_missing = agg.server_aggregate(uploads[:-1], crypto, pub_ctx, rng)
    miss_blocked = False
    try:
        crypto.decrypt_batch_with_gate(
            enc_missing.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate_miss,
            manifest=enc_agg.manifest,  # Claims all 5 clients
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        miss_blocked = True
    chk_missing_or_dup_rejected = dup_blocked and miss_blocked

    # 5: Replayed decryption authorization (same session_id on gate_pos)
    chk_replay_rejected = False
    try:
        crypto.decrypt_batch_with_gate(
            enc_agg.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate_pos,
            manifest=enc_agg.manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
    except PolicyViolationError:
        chk_replay_rejected = True

    # 6: Unauthorized overlapping release (new session_id, SAME release_scope, N=4 cohort)
    pub_ctx_diff = copy.copy(pub_ctx)
    pub_ctx_diff.metadata = dict(pub_ctx.metadata)
    pub_ctx_diff.metadata["session_id"] = f"audit_sess_diff_{scheme}_{seed}"
    uploads_diff = [
        agg.client_prepare(cid, *data[cid], crypto, pub_ctx_diff, auth_keys[cid], rng)
        for cid in client_ids[:-1]
    ]
    enc_diff = agg.server_aggregate(uploads_diff, crypto, pub_ctx_diff, rng)
    chk_overlapping_rejected = False
    try:
        crypto.decrypt_batch_with_gate(
            enc_diff.encrypted_vectors,
            pub_ctx=pub_ctx_diff,
            gate=gate_pos,
            manifest=enc_diff.manifest,
            verify_aggregate_fn=enc_diff.verify_aggregate_fn,
        )
    except PolicyViolationError:
        chk_overlapping_rejected = True

    # 7: Incorrect class suppression mask + tampered client counts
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
    chk_incorrect_mask_rejected = forged_mask_blocked and tampered_counts_blocked

    # 10: Authorized client dropout (4 of 5 surviving in a fresh authorized session & scope)
    gate_drop = _fresh_gate()
    pub_ctx_drop = copy.copy(pub_ctx)
    pub_ctx_drop.metadata = dict(pub_ctx.metadata)
    pub_ctx_drop.metadata["session_id"] = f"audit_sess_drop_{scheme}_{seed}"
    pub_ctx_drop.metadata["release_scope"] = f"audit_scope_drop_{scheme}_{seed}"
    surviving_ids = client_ids[:-1]  # Drop uav_4 (4 >= min_contributors=3)
    uploads_drop = [
        agg.client_prepare(cid, *data[cid], crypto, pub_ctx_drop, auth_keys[cid], rng)
        for cid in surviving_ids
    ]
    enc_drop = agg.server_aggregate(uploads_drop, crypto, pub_ctx_drop, rng)
    dec_drop = crypto.decrypt_batch_with_gate(
        enc_drop.encrypted_vectors,
        pub_ctx=pub_ctx_drop,
        gate=gate_drop,
        manifest=enc_drop.manifest,
        verify_aggregate_fn=enc_drop.verify_aggregate_fn,
    )
    stats_drop = extract_class_statistics(dec_drop, enc_drop, covariance_shrinkage=agg_cfg.covariance_shrinkage)
    c0_surv = np.concatenate([data[c][0][data[c][1] == 0] for c in surviving_ids], axis=0)
    drop_c0_err = float(np.max(np.abs(stats_drop["means"][0] - np.mean(c0_surv, axis=0))))
    chk_authorized_dropout = drop_c0_err < 1e-2

    checks = {
        "01_correct_authenticated_aggregate_accepted": chk_positive,
        "02_modified_aggregate_ciphertext_rejected": chk_modified_ct_rejected,
        "03_unauthorized_cohort_substitution_rejected": chk_cohort_sub_rejected,
        "04_missing_or_duplicated_contributions_rejected": chk_missing_or_dup_rejected,
        "05_replayed_decryption_authorization_rejected": chk_replay_rejected,
        "06_unauthorized_overlapping_release_rejected": chk_overlapping_rejected,
        "07_incorrect_class_suppression_mask_rejected": chk_incorrect_mask_rejected,
        "08_suppressed_covariance_statistics_protected": chk_suppressed_protected,
        "09_eligible_neighboring_slots_preserved": chk_neighbor_preserved,
        "10_authorized_client_dropout_surviving_aggregate": chk_authorized_dropout,
    }
    all_passed = all(checks.values())
    return {
        "scheme": scheme,
        "policy": {
            "k_min": agg_cfg.min_class_contributors,
            "N_min": agg_cfg.min_class_samples,
            "rho_max": agg_cfg.max_client_class_share,
            "verify_aggregate": shamir_cfg.verify_aggregate,
            "prevent_replay": shamir_cfg.prevent_replay,
        },
        "total_audit_sec": float(time.perf_counter() - t_all),
        "custodian_verify_sec": float(gate_pos.last_verify_sec),
        "custodian_reconstruct_sec": float(gate_pos.last_reconstruct_sec),
        "eligible_class0_mean_max_abs_err": c0_mean_err,
        "eligible_class0_corr_max_abs_err": c0_corr_err,
        "authorized_dropout_c0_max_abs_err": drop_c0_err,
        "suppressed_classes": suppressed,
        "suppression_reasons": reasons,
        "suppressed_slot_max_abs": sup_slot_max_abs,
        "checks": checks,
        "num_passed": sum(1 for v in checks.values() if v),
        "num_total": len(checks),
        "all_passed": all_passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="T06 & WP4: 10-case authorization binding, replay & contributor policy audit."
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

    print("=" * 78)
    print("T06 & WP4: 10-CASE AUTHORIZATION BINDING & CONTRIBUTOR POLICY AUDIT")
    print("=" * 78)
    all_ok = True
    for name, res in results.items():
        if not res.get("available", True):
            print(f"  [{name}] SKIPPED: {res.get('reason')}")
            continue
        passed = bool(res["all_passed"])
        all_ok = all_ok and passed
        print(
            f"  [{name}] {res['num_passed']}/{res['num_total']} PASSED | "
            f"verify={res['custodian_verify_sec']:.4f}s | "
            f"c0_mean_err={res['eligible_class0_mean_max_abs_err']:.2e} | "
            f"c0_corr_err={res['eligible_class0_corr_max_abs_err']:.2e}"
        )
        for chk_name, chk_ok in res["checks"].items():
            print(f"    - {chk_name}: {'PASS' if chk_ok else 'FAIL'}")
    print(f"Saved authorization audit to {out_path}")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
