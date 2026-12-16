#!/usr/bin/env python3
"""T07: Fair SecAgg (with Round-3 Shamir Recovery) vs. Packed CKKS Dropout Benchmark.

Evaluates controlled dropout rates (0%, 20%, 40%, plus over-threshold 60% breach) across
identical surviving client cohorts for:
  1. Packed CKKS (1 asynchronous upload round, native surviving-cohort aggregation,
     custodian verification, and homomorphic per-class suppression)
  2. Full Bonawitz SecAgg WITH Round-3 Shamir dropout recovery (4 synchronous rounds)
  3. Reference SecAgg WITHOUT Round-3 recovery (illustrating why recovery is required)

Outputs:
  - `outputs/paper_smc2027/secagg_dropout_benchmark.json`
  - `outputs/paper_smc2027/secagg_protocol_audit.json` (backward-compatible summary)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.aggregation.class_proto import ClassProtoAggregator  # noqa: E402
from ppav.config import CryptoConfig, ShamirConfig  # noqa: E402
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate  # noqa: E402
from ppav.crypto.secagg_backend import (  # noqa: E402
    BonawitzSecAggProtocol,
    InsufficientSurvivorsError,
)
from ppav.shamir.custodian import DecryptionGate, PolicyViolationError  # noqa: E402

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

    r0_upload = n * (2 * dh_key_bytes)
    r0_download = n * ((n - 1) * 2 * dh_key_bytes)
    r1_upload = n * (n - 1) * (2 * encrypted_share_bytes)
    r1_download = r1_upload
    r2_per_client = num_classes * num_moments * act_dim * field_bytes
    r2_upload = surviving * r2_per_client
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


def _pack_client_stats_vector(
    acts: np.ndarray,
    lbls: np.ndarray,
    num_classes: int,
    act_shape: tuple[int, ...],
) -> np.ndarray:
    """Compute dense (2, num_classes, *act_shape) [sums, sq_sums] tensor for SecAgg."""
    out = np.zeros((2, num_classes, *act_shape), dtype=np.float32)
    for cls in range(num_classes):
        mask = lbls == cls
        if np.any(mask):
            sub = acts[mask].astype(np.float64)
            out[0, cls] = np.sum(sub, axis=0).astype(np.float32)
            out[1, cls] = np.sum(sub * sub, axis=0).astype(np.float32)
    return out


def run_live_dropout_comparison(
    num_clients: int = 5,
    num_classes: int = 10,
    act_shape: tuple[int, ...] = (16, 8, 8),
    seed: int = 42,
) -> dict[str, Any]:
    """Reference 1-client dropout check comparing SecAgg without recovery vs. Packed CKKS."""
    rng = np.random.default_rng(seed)
    client_ids = [f"uav_{i}" for i in range(num_clients)]
    surviving_ids = client_ids[:-1]
    dropped_id = client_ids[-1]
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

    per_client: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for idx, cid in enumerate(client_ids):
        lbls = np.repeat(np.arange(num_classes, dtype=np.int64), 3)
        acts = rng.normal(loc=0.5 + 0.1 * idx, scale=0.25, size=(len(lbls), *act_shape)).astype(
            np.float32
        )
        per_client[cid] = (acts, lbls)

    surv_x = np.concatenate([per_client[c][0] for c in surviving_ids], axis=0)
    surv_y = np.concatenate([per_client[c][1] for c in surviving_ids], axis=0)
    true_means = {c: np.mean(surv_x[surv_y == c], axis=0) for c in range(num_classes)}

    shamir_cfg = ShamirConfig(
        enabled=True, num_custodians=5, threshold=3, mode="key_split", min_contributors=3
    )

    secagg = build_crypto_backend(CryptoConfig(scheme="secagg"))
    sa_pub, sa_sec = secagg.keygen()
    sa_pub.metadata["client_ids"] = list(client_ids)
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


def run_controlled_dropout_sweep(
    cohort_sizes: list[int] | tuple[int, ...] = (5, 10),
    dropout_rates: list[float] | tuple[float, ...] = (0.0, 0.2, 0.4),
    num_classes: int = 10,
    act_shape: tuple[int, ...] = (16, 8, 8),
    num_trials: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare Packed CKKS vs. Bonawitz SecAgg (with recovery) on identical surviving cohorts."""
    rng = np.random.default_rng(seed)
    bonawitz = BonawitzSecAggProtocol(precision_bits=24)

    # Check TenSEAL availability once
    try:
        ckks = build_crypto_backend(
            CryptoConfig(
                scheme="ckks",
                ckks_poly_modulus_degree=8192,
                ckks_coeff_mod_bit_sizes=[60, 40, 40, 60],
                ckks_global_scale_bits=40,
            )
        )
        ckks_available = True
    except ImportError:
        ckks = None
        ckks_available = False

    rows: list[dict[str, Any]] = []

    for n_clients in cohort_sizes:
        threshold = max(3, int(np.ceil(0.6 * n_clients)))
        client_ids = [f"uav_{i}" for i in range(n_clients)]
        auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

        per_client: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        dense_stats: dict[str, np.ndarray] = {}
        for idx, cid in enumerate(client_ids):
            lbls = np.repeat(np.arange(num_classes, dtype=np.int64), 3)
            acts = rng.normal(
                loc=0.5 + 0.08 * idx, scale=0.25, size=(len(lbls), *act_shape)
            ).astype(np.float32)
            per_client[cid] = (acts, lbls)
            dense_stats[cid] = _pack_client_stats_vector(acts, lbls, num_classes, act_shape)

        for drop_rate in dropout_rates:
            n_drop = int(round(n_clients * drop_rate))
            sa_rec_completed = 0
            sa_rec_l2_errs: list[float] = []
            sa_rec_latencies: list[float] = []
            sa_rec_recovery_secs: list[float] = []
            sa_rec_payload_mibs: list[float] = []
            sa_rec_total_mibs: list[float] = []

            ck_completed = 0
            ck_l2_errs: list[float] = []
            ck_latencies: list[float] = []
            ck_upload_mibs: list[float] = []

            for trial in range(num_trials):
                dropped = (
                    sorted(rng.choice(client_ids, size=n_drop, replace=False).tolist())
                    if n_drop > 0
                    else []
                )
                surviving = [c for c in client_ids if c not in set(dropped)]

                # Ground-truth surviving aggregate
                true_surv_sum = sum(dense_stats[c] for c in surviving)
                true_means = {}
                surv_x = np.concatenate([per_client[c][0] for c in surviving], axis=0)
                surv_y = np.concatenate([per_client[c][1] for c in surviving], axis=0)
                for cls in range(num_classes):
                    true_means[cls] = np.mean(surv_x[surv_y == cls], axis=0)

                # 1. Bonawitz SecAgg WITH Round-3 Shamir dropout recovery
                try:
                    sa_res = bonawitz.run_protocol(
                        client_vectors=dense_stats,
                        threshold=threshold,
                        dropped_round2_ids=dropped,
                        tag=f"n{n_clients}_d{n_drop}_t{trial}",
                    )
                    sa_rec_completed += 1
                    rec_agg = sa_res["recovered_aggregate"]
                    err_l2 = float(np.linalg.norm(rec_agg - true_surv_sum))
                    sa_rec_l2_errs.append(err_l2)
                    sa_rec_latencies.append(sa_res["total_compute_sec"])
                    sa_rec_recovery_secs.append(sa_res["round3_recovery_sec"])
                    sa_rec_payload_mibs.append(sa_res["payload_upload_bytes"] / MIB)
                    sa_rec_total_mibs.append(sa_res["total_protocol_traffic_bytes"] / MIB)
                except InsufficientSurvivorsError:
                    pass

                # 2. Packed CKKS (1 asynchronous round, surviving cohort sums directly)
                if ckks_available and ckks is not None:
                    t_ck = time.perf_counter()
                    ck_pub, ck_sec = ckks.keygen()
                    ck_pub.metadata["client_ids"] = list(client_ids)
                    ck_pub.metadata["session_id"] = f"ck_n{n_clients}_d{n_drop}_t{trial}"
                    ck_pub.metadata["release_scope"] = f"ck_scope_n{n_clients}_d{n_drop}_t{trial}"
                    shamir_cfg = ShamirConfig(
                        enabled=True,
                        num_custodians=5,
                        threshold=3,
                        mode="key_split",
                        min_contributors=threshold,
                        verify_aggregate=True,
                        prevent_replay=True,
                    )
                    ck_gate = build_decryption_gate(ck_sec, ck_pub, shamir_cfg, auth_keys)
                    ck_agg = ClassProtoAggregator(
                        num_classes=num_classes,
                        estimate_variance=True,
                        synthetic_samples_per_prototype=0,
                        pack_classes=True,
                    )
                    try:
                        ck_uploads = [
                            ck_agg.client_prepare(c, *per_client[c], ckks, ck_pub, auth_keys[c], rng)
                            for c in surviving
                        ]
                        ck_enc = ck_agg.server_aggregate(ck_uploads, ckks, ck_pub, rng)
                        ck_dec = ckks.decrypt_batch_with_gate(
                            ck_enc.encrypted_vectors,
                            pub_ctx=ck_pub,
                            gate=ck_gate,
                            manifest=ck_enc.manifest,
                            verify_aggregate_fn=ck_enc.verify_aggregate_fn,
                        )
                        ck_ds = ck_agg.post_decrypt(ck_dec, ck_enc, rng)
                        ck_sec_elapsed = time.perf_counter() - t_ck
                        ck_completed += 1
                        ck_mean_err = max(
                            float(np.linalg.norm(ck_ds.activations[i] - true_means[int(ck_ds.hard_labels[i])]))
                            for i in range(len(ck_ds.activations))
                        )
                        ck_l2_errs.append(ck_mean_err)
                        ck_latencies.append(ck_sec_elapsed)
                        ck_upload_mibs.append(sum(u.total_bytes for u in ck_uploads) / MIB)
                    except PolicyViolationError:
                        pass

            rows.append(
                {
                    "num_clients": int(n_clients),
                    "threshold": int(threshold),
                    "dropout_rate": float(drop_rate),
                    "dropout_count": int(n_drop),
                    "surviving_clients": int(n_clients - n_drop),
                    "trials": int(num_trials),
                    "secagg_with_recovery": {
                        "completion_rate": float(sa_rec_completed / max(num_trials, 1)),
                        "interactive_rounds": 4,
                        "max_l2_error": float(max(sa_rec_l2_errs)) if sa_rec_l2_errs else None,
                        "mean_compute_sec": float(np.mean(sa_rec_latencies)) if sa_rec_latencies else None,
                        "mean_recovery_sec": float(np.mean(sa_rec_recovery_secs)) if sa_rec_recovery_secs else None,
                        "payload_upload_mib": float(np.mean(sa_rec_payload_mibs)) if sa_rec_payload_mibs else None,
                        "total_protocol_traffic_mib": float(np.mean(sa_rec_total_mibs)) if sa_rec_total_mibs else None,
                    },
                    "packed_ckks": {
                        "available": ckks_available,
                        "completion_rate": float(ck_completed / max(num_trials, 1)) if ckks_available else None,
                        "interactive_rounds": 1,
                        "max_mean_l2_error": float(max(ck_l2_errs)) if ck_l2_errs else None,
                        "mean_compute_sec": float(np.mean(ck_latencies)) if ck_latencies else None,
                        "payload_upload_mib": float(np.mean(ck_upload_mibs)) if ck_upload_mibs else None,
                    },
                }
            )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="T07: Controlled SecAgg (with Shamir recovery) vs. Packed CKKS dropout benchmark."
    )
    parser.add_argument("--results-dir", default="outputs/paper_smc2027")
    parser.add_argument("--cohort-sizes", nargs="+", type=int, default=[5, 10])
    parser.add_argument("--dropout-rates", nargs="+", type=float, default=[0.0, 0.2, 0.4])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dropout_rows = run_controlled_dropout_sweep(
        cohort_sizes=args.cohort_sizes,
        dropout_rates=args.dropout_rates,
        num_trials=args.trials,
        seed=args.seed,
    )
    protocol_matrix = [
        compute_bonawitz_protocol_bytes(num_clients=5, num_classes=10, dropout_count=0),
        compute_bonawitz_protocol_bytes(num_clients=5, num_classes=10, dropout_count=1),
        compute_bonawitz_protocol_bytes(num_clients=5, num_classes=10, dropout_count=2),
        compute_bonawitz_protocol_bytes(num_clients=10, num_classes=10, dropout_count=0),
        compute_bonawitz_protocol_bytes(num_clients=10, num_classes=10, dropout_count=2),
        compute_bonawitz_protocol_bytes(num_clients=10, num_classes=10, dropout_count=4),
        compute_bonawitz_protocol_bytes(num_clients=20, num_classes=10, dropout_count=0),
        compute_bonawitz_protocol_bytes(num_clients=5, num_classes=100, dropout_count=0),
    ]

    report = {
        "controlled_dropout_benchmark": dropout_rows,
        "live_dropout_no_recovery_reference": run_live_dropout_comparison(
            num_clients=5, num_classes=10, seed=args.seed
        ),
        "bonawitz_protocol_communication": protocol_matrix,
        "comparison_notes": {
            "secagg_with_recovery": (
                "Full 4-round Bonawitz et al. protocol using Shamir secret sharing of pairwise "
                "seed keys and self-masks. Recovers exact surviving-cohort aggregates up to "
                "threshold t, at the cost of 4 synchronous rounds, O(N^2) key/share exchange, "
                "and no homomorphic per-class slot masking prior to unmasking."
            ),
            "packed_ckks": (
                "Single-round asynchronous upload. Surviving ciphertexts sum directly with "
                "custodian re-aggregation verification and native homomorphic mul_plain "
                "per-class suppression, under transient Shamir key reconstruction (not true "
                "multiparty threshold CKKS)."
            ),
        },
    }

    bench_path = out_dir / "secagg_dropout_benchmark.json"
    with bench_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    # Also refresh legacy filename for downstream compatibility
    with (out_dir / "secagg_protocol_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("=" * 84)
    print("T07: CONTROLLED DROPOUT BENCHMARK (SECAGG WITH RECOVERY vs. PACKED CKKS)")
    print("=" * 84)
    for row in dropout_rows:
        sa = row["secagg_with_recovery"]
        ck = row["packed_ckks"]
        sa_err = f"{sa['max_l2_error']:.2e}" if sa["max_l2_error"] is not None else "FAIL"
        ck_err = (
            f"{ck['max_mean_l2_error']:.2e}"
            if ck.get("max_mean_l2_error") is not None
            else ("N/A" if not ck["available"] else "FAIL")
        )
        print(
            f"  N={row['num_clients']:2d} drop={int(row['dropout_rate']*100):2d}% (surv={row['surviving_clients']:2d}) | "
            f"SecAgg+Rec: comp={sa['completion_rate']:.0%} err={sa_err} "
            f"t={sa['mean_compute_sec'] or 0:.3f}s (r3={sa['mean_recovery_sec'] or 0:.3f}s) "
            f"traf={sa['total_protocol_traffic_mib'] or 0:.3f} MiB | "
            f"PackedCKKS: comp={ck['completion_rate'] or 0:.0%} err={ck_err} "
            f"t={ck['mean_compute_sec'] or 0:.3f}s up={ck['payload_upload_mib'] or 0:.3f} MiB"
        )
    print(f"Saved dropout benchmark to {bench_path}")


if __name__ == "__main__":
    main()
