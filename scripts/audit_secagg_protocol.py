#!/usr/bin/env python3
"""Essential Item 3: Secure Aggregation (SecAgg) Protocol, Communication & Dropout Audit.

Quantifies and experimentally verifies the systems & security trade-offs between:
  - Bonawitz-style Pairwise-Masked SecAgg (Z_{2^64})
  - PPAV Packed CKKS (4 classes/ciphertext, Shamir key_split)
  - Threshold Paillier (threshold_partial)

Outputs `outputs/paper_smc2027/secagg_protocol_audit.json` containing:
  1. Multi-round protocol communication breakdown (Round 0 DH keys, Round 1 Shamir
     recovery shares, Round 2 masked payload, Round 3 dropout unmasking) for N in {5, 10, 20}
     on CIFAR-10 and CIFAR-100.
  2. Live 1-client dropout experiment (N=5, dropping uav_4 mid-protocol) proving SecAgg
     fails catastrophically without interactive Round 3 unmasking, while Packed CKKS
     completes asynchronously in 1 round with exact surviving-client statistics.
  3. Structured threat, collusion, and trust-assumption matrix for Section IV of the paper.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.aggregation.class_proto import ClassProtoAggregator  # noqa: E402
from ppav.config import CryptoConfig, ShamirConfig  # noqa: E402
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate  # noqa: E402
from ppav.shamir.custodian import DecryptionGate  # noqa: E402

MIB = float(1024 * 1024)


def compute_bonawitz_protocol_bytes(
    num_clients: int,
    num_classes: int,
    act_dim: int = 1024,
    num_moments: int = 2,
    dropout_count: int = 0,
    dh_key_bytes: int = 32,
    encrypted_share_bytes: int = 64,
    unmask_share_bytes: int = 32,
    field_bytes: int = 8,
) -> dict[str, Any]:
    """Exact analytical byte accounting for Bonawitz et al. single-server SecAgg."""
    n = int(num_clients)
    d = int(dropout_count)
    surviving = max(n - d, 0)

    # Round 0: Each client uploads 2 DH public keys (c_pk, s_pk), server broadcasts to N-1 peers
    r0_upload = n * (2 * dh_key_bytes)
    r0_download = n * ((n - 1) * 2 * dh_key_bytes)

    # Round 1: Each client sends 2 encrypted Shamir shares (pairwise seed + self-mask) to N-1 peers
    r1_upload = n * (n - 1) * (2 * encrypted_share_bytes)
    r1_download = r1_upload

    # Round 2: Surviving clients upload masked Z_{2^64} class statistics (dense over all C classes)
    r2_per_client = num_classes * num_moments * act_dim * field_bytes
    r2_upload = surviving * r2_per_client

    # Round 3: Surviving clients send unmasking shares:
    #   - pairwise seed shares for each dropped client (d)
    #   - self-mask shares for each surviving client (surviving)
    r3_upload = surviving * (d + surviving) * unmask_share_bytes

    total_upload_bytes = r0_upload + r1_upload + r2_upload + r3_upload
    total_bidir_bytes = total_upload_bytes + r0_download + r1_download
    return {
        "num_clients": n,
        "num_classes": int(num_classes),
        "dropout_count": d,
        "interactive_rounds": 4,
        "round0_dh_bytes": int(r0_upload + r0_download),
        "round1_shamir_shares_bytes": int(r1_upload + r1_download),
        "round2_masked_payload_bytes": int(r2_upload),
        "round3_unmasking_bytes": int(r3_upload),
        "total_upload_mib": float(total_upload_bytes / MIB),
        "total_bidirectional_mib": float(total_bidir_bytes / MIB),
        "payload_only_mib": float(r2_upload / MIB),
        "protocol_control_overhead_kib": float(
            (r0_upload + r0_download + r1_upload + r1_download + r3_upload) / 1024.0
        ),
    }


def run_live_dropout_comparison(
    num_clients: int = 5,
    num_classes: int = 10,
    act_shape: tuple[int, ...] = (16, 8, 8),
    seed: int = 42,
) -> dict[str, Any]:
    """Drop 1 client after setup/before upload and compare SecAgg vs. Packed CKKS behavior."""
    rng = np.random.default_rng(seed)
    client_ids = [f"uav_{i}" for i in range(num_clients)]
    surviving_ids = client_ids[:-1]  # Drop uav_4 mid-protocol
    dropped_id = client_ids[-1]
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

    per_client: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for idx, cid in enumerate(client_ids):
        lbls = np.repeat(np.arange(num_classes, dtype=np.int64), 3)
        acts = rng.normal(loc=0.5 + 0.1 * idx, scale=0.25, size=(len(lbls), *act_shape)).astype(
            np.float32
        )
        per_client[cid] = (acts, lbls)

    # Ground-truth class means over the 4 surviving clients
    surv_x = np.concatenate([per_client[c][0] for c in surviving_ids], axis=0)
    surv_y = np.concatenate([per_client[c][1] for c in surviving_ids], axis=0)
    true_means = {c: np.mean(surv_x[surv_y == c], axis=0) for c in range(num_classes)}

    shamir_cfg = ShamirConfig(
        enabled=True, num_custodians=5, threshold=3, mode="key_split", min_contributors=3
    )

    # 1. SecAgg with 1 dropped client (without interactive Round 3 unmasking)
    secagg = build_crypto_backend(CryptoConfig(scheme="secagg"))
    sa_pub, sa_sec = secagg.keygen()
    sa_pub.metadata["client_ids"] = list(client_ids)  # Pairwise setup included all 5 clients
    sa_gate = build_decryption_gate(sa_sec, sa_pub, shamir_cfg, auth_keys)
    sa_agg = ClassProtoAggregator(
        num_classes=num_classes, estimate_variance=True, synthetic_samples_per_prototype=0
    )
    sa_uploads = [
        sa_agg.client_prepare(c, *per_client[c], secagg, sa_pub, auth_keys[c], rng)
        for c in surviving_ids
    ]
    sa_enc = sa_agg.server_aggregate(sa_uploads, secagg, sa_pub, rng)
    sa_dec = secagg.decrypt_batch_with_gate(
        sa_enc.encrypted_vectors, pub_ctx=sa_pub, gate=sa_gate, manifest=sa_enc.manifest
    )
    sa_ds = sa_agg.post_decrypt(sa_dec, sa_enc, rng)
    sa_errors = [
        float(np.linalg.norm(sa_ds.activations[i] - true_means[int(sa_ds.hard_labels[i])]))
        for i in range(len(sa_ds.activations))
    ]

    # 2. Packed CKKS (N=8192) with the exact same 1 dropped client (1 asynchronous round)
    ckks_result: dict[str, Any]
    try:
        ckks = build_crypto_backend(
            CryptoConfig(
                scheme="ckks",
                ckks_poly_modulus_degree=8192,
                ckks_coeff_mod_bit_sizes=[60, 40, 40, 60],
                ckks_global_scale_bits=40,
            )
        )
        ck_pub, ck_sec = ckks.keygen()
        ck_pub.metadata["client_ids"] = list(client_ids)
        ck_gate = build_decryption_gate(ck_sec, ck_pub, shamir_cfg, auth_keys)
        ck_agg = ClassProtoAggregator(
            num_classes=num_classes,
            estimate_variance=True,
            synthetic_samples_per_prototype=0,
            pack_classes=True,
        )
        ck_uploads = [
            ck_agg.client_prepare(c, *per_client[c], ckks, ck_pub, auth_keys[c], rng)
            for c in surviving_ids
        ]
        ck_enc = ck_agg.server_aggregate(ck_uploads, ckks, ck_pub, rng)
        ck_dec = ckks.decrypt_batch_with_gate(
            ck_enc.encrypted_vectors, pub_ctx=ck_pub, gate=ck_gate, manifest=ck_enc.manifest
        )
        ck_ds = ck_agg.post_decrypt(ck_dec, ck_enc, rng)
        ck_errors = [
            float(np.linalg.norm(ck_ds.activations[i] - true_means[int(ck_ds.hard_labels[i])]))
            for i in range(len(ck_ds.activations))
        ]
        ckks_result = {
            "available": True,
            "extra_recovery_rounds": 0,
            "surviving_upload_mib": float(sum(u.total_bytes for u in ck_uploads) / MIB),
            "max_class_mean_l2_error": float(max(ck_errors)),
            "succeeded_without_recovery": bool(max(ck_errors) < 1e-3),
        }
    except ImportError:
        ckks_result = {"available": False}

    return {
        "cohort_size": num_clients,
        "dropped_client": dropped_id,
        "surviving_clients": len(surviving_ids),
        "secagg_without_round3_recovery": {
            "max_class_mean_l2_error": float(max(sa_errors)),
            "min_class_mean_l2_error": float(min(sa_errors)),
            "catastrophic_mask_failure": bool(min(sa_errors) > 1e6),
            "requires_interactive_round3_unmasking": True,
        },
        "packed_ckks_one_shot": ckks_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit SecAgg multi-round protocol bytes, dropout behavior, and collusion assumptions."
    )
    parser.add_argument("--results-dir", default="outputs/paper_smc2027")
    args = parser.parse_args()

    protocol_matrix = [
        compute_bonawitz_protocol_bytes(num_clients=5, num_classes=10, dropout_count=0),
        compute_bonawitz_protocol_bytes(num_clients=5, num_classes=10, dropout_count=1),
        compute_bonawitz_protocol_bytes(num_clients=10, num_classes=10, dropout_count=0),
        compute_bonawitz_protocol_bytes(num_clients=20, num_classes=10, dropout_count=0),
        compute_bonawitz_protocol_bytes(num_clients=5, num_classes=100, dropout_count=0),
    ]
    dropout_exp = run_live_dropout_comparison(num_clients=5, num_classes=10)

    security_assumptions = {
        "secagg_bonawitz": {
            "rounds": "4 synchronous rounds (DH setup, Shamir shares, masked upload, unmasking)",
            "dropout_handling": "Requires online Round 3 threshold unmasking from >= t surviving clients",
            "server_collusion_limit": "Privacy holds if server + colluding clients < threshold t",
            "per_class_suppression": "Cannot homomorphically zero individual class slots before unmasking without extra round",
        },
        "ppav_packed_ckks_key_split": {
            "rounds": "1 asynchronous upload round (no inter-client key agreement)",
            "dropout_handling": "Native — surviving clients' ciphertexts sum directly if count >= K_min",
            "server_collusion_limit": "Holds if < t key custodians collude and decryption authority is honest-but-curious (transient key reconstruction, not true threshold CKKS)",
            "per_class_suppression": "Native homomorphic mul_plain slot zeroing prior to decryption",
        },
        "threshold_paillier": {
            "rounds": "1 upload round + 1 partial-decryption round among t custodians",
            "dropout_handling": "Native — surviving clients' ciphertexts sum directly if count >= K_min",
            "server_collusion_limit": "True threshold decryption: private key is never assembled at any node; holds if < t custodians collude",
            "per_class_suppression": "Native per-class filtering on server (unpacked scalar ciphertexts)",
        },
    }

    report = {
        "bonawitz_protocol_communication": protocol_matrix,
        "live_dropout_experiment": dropout_exp,
        "security_and_collusion_comparison": security_assumptions,
    }

    out_path = Path(args.results_dir) / "secagg_protocol_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("=" * 76)
    print("SECAGG PROTOCOL & DROPOUT AUDIT SUMMARY")
    print("=" * 76)
    for row in protocol_matrix:
        print(
            f"  N={row['num_clients']:2d} C={row['num_classes']:3d} drop={row['dropout_count']} | "
            f"payload={row['payload_only_mib']:.3f} MiB | "
            f"total_bidir={row['total_bidirectional_mib']:.3f} MiB | "
            f"ctrl={row['protocol_control_overhead_kib']:.1f} KiB | rounds={row['interactive_rounds']}"
        )
    print("-" * 76)
    print(
        f"  Live 1-client dropout (N=5): "
        f"SecAgg_no_R3_err={dropout_exp['secagg_without_round3_recovery']['max_class_mean_l2_error']:.2e} "
        f"(failed={dropout_exp['secagg_without_round3_recovery']['catastrophic_mask_failure']}) | "
        f"Packed_CKKS={dropout_exp['packed_ckks_one_shot']}"
    )
    print(f"Saved protocol audit to {out_path}")


if __name__ == "__main__":
    main()
