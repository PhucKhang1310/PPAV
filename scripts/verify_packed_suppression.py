#!/usr/bin/env python3
"""Essential Item 2: Verify real-CKKS packed ciphertext suppression after decryption.

Runs actual TenSEAL CKKS (N=8192, [60,40,40,60], scale=2^40) on saved Dirichlet alpha=0.1
Phase 1 checkpoints with `pack_classes=True` and `min_class_contributors=3`.
After server-side homomorphic `mul_plain` slot masking and custodian decryption, verifies:
  1. Every suppressed class slot in BOTH decrypted `sum` and `sq_sum` tensors is zeroed to
     the CKKS noise floor (~1e-7), making suppressed class statistics unrecoverable.
  2. Non-suppressed neighbor classes sharing the exact same 4-class packed ciphertext retain
     full numerical fidelity against exact plaintext ground truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.aggregation.class_proto import ClassProtoAggregator  # noqa: E402
from ppav.config import load_config  # noqa: E402
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate  # noqa: E402
from ppav.data.datasets import load_dataset_splits  # noqa: E402
from ppav.models.split_backbone import build_split_model  # noqa: E402
from ppav.sfl.orchestrator import resolve_device, set_global_seed  # noqa: E402
from ppav.shamir.custodian import DecryptionGate  # noqa: E402


def verify_seed(
    seed: int,
    base_configs: list[Path],
    ckpt_dir: Path,
    min_class_contributors: int = 3,
) -> dict[str, Any]:
    ckpt_path = ckpt_dir / f"cifar10_dir0.1_n5_cut3_bn16_r10_s{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing H01 alpha=0.1 checkpoint: {ckpt_path}. Run suite p2 first."
        )

    cfg = load_config(
        [*base_configs, Path("configs/crypto/ckks.yaml"), Path("configs/aggregation/class_proto.yaml")],
        overrides=[
            f"seed={seed}",
            "dataset.partition=dirichlet",
            "dataset.dirichlet_alpha=0.1",
            "aggregation.pack_classes=true",
            f"aggregation.min_class_contributors={min_class_contributors}",
        ],
    )
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    device = resolve_device(cfg.device)
    bundle = load_dataset_splits(cfg.dataset, seed=seed)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    split_model = build_split_model(cfg.model, num_classes=bundle.num_classes)
    split_model.client_net.load_state_dict(ckpt["client_state"])
    client_net = split_model.client_net.to(device).eval()

    client_ids = list(bundle.client_extract_loaders.keys())
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(cfg.crypto)
    pub_ctx, secret = crypto.keygen()
    pub_ctx.metadata["client_ids"] = list(client_ids)
    gate = build_decryption_gate(secret, pub_ctx, cfg.shamir, auth_keys)

    agg = ClassProtoAggregator(
        num_classes=bundle.num_classes,
        estimate_variance=True,
        synthetic_samples_per_prototype=0,
        min_class_contributors=min_class_contributors,
        pack_classes=True,
    )

    # Extract real client activations and compute exact plaintext class sums/sq_sums for ground truth
    plain_sums: dict[int, np.ndarray] = {}
    plain_sqs: dict[int, np.ndarray] = {}
    plain_counts: dict[int, int] = {c: 0 for c in range(bundle.num_classes)}
    uploads = []

    with torch.no_grad():
        for cid in client_ids:
            c_acts, c_lbls = [], []
            for imgs, lbls in bundle.client_extract_loaders[cid]:
                feats = client_net(imgs.to(device)).detach().cpu().numpy().astype(np.float32)
                c_acts.append(feats)
                c_lbls.append(lbls.numpy().astype(np.int64))
            acts = np.concatenate(c_acts, axis=0)
            lbls = np.concatenate(c_lbls, axis=0)

            for cls in range(bundle.num_classes):
                mask = lbls == cls
                cnt = int(np.sum(mask))
                if cnt > 0:
                    plain_counts[cls] += cnt
                    cs = np.sum(acts[mask], axis=0, dtype=np.float64)
                    cq = np.sum(acts[mask].astype(np.float64) ** 2, axis=0)
                    plain_sums[cls] = plain_sums[cls] + cs if cls in plain_sums else cs
                    plain_sqs[cls] = plain_sqs[cls] + cq if cls in plain_sqs else cq

            uploads.append(
                agg.client_prepare(cid, acts, lbls, crypto, pub_ctx, auth_keys[cid], rng)
            )

    enc_agg = agg.server_aggregate(uploads, crypto, pub_ctx, rng)
    dec_vecs = crypto.decrypt_batch_with_gate(
        enc_agg.encrypted_vectors,
        pub_ctx=pub_ctx,
        gate=gate,
        manifest=enc_agg.manifest,
        direct_secret=None if gate is not None else secret,
    )

    suppressed_set = set(int(c) for c in enc_agg.metadata["suppressed_classes"])
    active_groups: list[dict[str, Any]] = enc_agg.metadata["active_groups"]
    n_grp = len(active_groups)
    dec_sums = dec_vecs[:n_grp]
    dec_sqs = dec_vecs[n_grp:]

    suppressed_slot_reports: list[dict[str, Any]] = []
    neighbor_slot_reports: list[dict[str, Any]] = []
    partially_suppressed_groups = 0

    for g_pos, g_meta in enumerate(active_groups):
        grp_classes: list[int] = g_meta["group_classes"]
        allowed_slots = set(int(s) for s in g_meta["allowed_slots"])
        g_sum = np.asarray(dec_sums[g_pos], dtype=np.float64)
        g_sq = np.asarray(dec_sqs[g_pos], dtype=np.float64)

        has_sup_here = any(c in suppressed_set for c in grp_classes)
        if has_sup_here:
            partially_suppressed_groups += 1

        for slot_i, cls in enumerate(grp_classes):
            if cls in suppressed_set:
                # Raw decrypted slot MUST be zeroed to CKKS noise floor
                suppressed_slot_reports.append(
                    {
                        "group_idx": int(g_meta["group_idx"]),
                        "slot_idx": int(slot_i),
                        "class_id": int(cls),
                        "true_unmasked_sum_l2": float(np.linalg.norm(plain_sums[cls])),
                        "decrypted_sum_max_abs": float(np.max(np.abs(g_sum[slot_i]))),
                        "decrypted_sum_l2": float(np.linalg.norm(g_sum[slot_i])),
                        "decrypted_sq_max_abs": float(np.max(np.abs(g_sq[slot_i]))),
                        "decrypted_sq_l2": float(np.linalg.norm(g_sq[slot_i])),
                    }
                )
            elif slot_i in allowed_slots and has_sup_here:
                # Neighbor class sharing a partially-suppressed packed ciphertext
                true_mean = plain_sums[cls] / float(plain_counts[cls])
                dec_mean = g_sum[slot_i] / float(plain_counts[cls])
                true_sec = plain_sqs[cls] / float(plain_counts[cls])
                dec_sec = g_sq[slot_i] / float(plain_counts[cls])
                neighbor_slot_reports.append(
                    {
                        "group_idx": int(g_meta["group_idx"]),
                        "slot_idx": int(slot_i),
                        "class_id": int(cls),
                        "mean_max_abs_err": float(np.max(np.abs(dec_mean - true_mean))),
                        "mean_l2_err": float(np.linalg.norm(dec_mean - true_mean)),
                        "sq_mean_max_abs_err": float(np.max(np.abs(dec_sec - true_sec))),
                    }
                )

    max_sup_sum = max((r["decrypted_sum_max_abs"] for r in suppressed_slot_reports), default=0.0)
    max_sup_sq = max((r["decrypted_sq_max_abs"] for r in suppressed_slot_reports), default=0.0)
    max_nbr_err = max((r["mean_max_abs_err"] for r in neighbor_slot_reports), default=0.0)
    passed = (
        len(suppressed_set) > 0
        and max_sup_sum < 1e-4
        and max_sup_sq < 1e-4
        and max_nbr_err < 1e-2
    )

    return {
        "seed": int(seed),
        "ckks_poly_modulus_degree": cfg.crypto.ckks_poly_modulus_degree,
        "classes_per_ciphertext": int(enc_agg.metadata["classes_per_ct"]),
        "min_class_contributors": int(min_class_contributors),
        "suppressed_classes": sorted(suppressed_set),
        "partially_suppressed_packed_groups": int(partially_suppressed_groups),
        "max_suppressed_sum_abs": float(max_sup_sum),
        "max_suppressed_sq_abs": float(max_sup_sq),
        "max_neighbor_mean_abs_err": float(max_nbr_err),
        "passed": bool(passed),
        "suppressed_slots": suppressed_slot_reports,
        "shared_ct_neighbor_slots": neighbor_slot_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify real TenSEAL CKKS packed ciphertext suppression after decryption."
    )
    parser.add_argument(
        "--base-configs",
        nargs="+",
        default=["configs/base.yaml", "configs/paper_smc2027.yaml"],
    )
    parser.add_argument(
        "--results-dir",
        default="outputs/paper_smc2027",
        help="Paper results directory containing checkpoints/.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ckpt_dir = results_dir / "checkpoints"
    base_cfgs = [Path(p) for p in args.base_configs]

    per_seed = [verify_seed(s, base_cfgs, ckpt_dir) for s in args.seeds]
    all_passed = all(r["passed"] for r in per_seed)
    summary = {
        "all_seeds_passed": all_passed,
        "seeds": args.seeds,
        "worst_suppressed_sum_abs": max(r["max_suppressed_sum_abs"] for r in per_seed),
        "worst_suppressed_sq_abs": max(r["max_suppressed_sq_abs"] for r in per_seed),
        "worst_neighbor_mean_abs_err": max(r["max_neighbor_mean_abs_err"] for r in per_seed),
        "per_seed": per_seed,
    }

    out_path = results_dir / "packed_suppression_audit.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("=" * 76)
    print("REAL-CKKS PACKED CIPHERTEXT SUPPRESSION AUDIT")
    print("=" * 76)
    for r in per_seed:
        print(
            f"  seed={r['seed']} | suppressed={r['suppressed_classes']} | "
            f"shared_groups={r['partially_suppressed_packed_groups']} | "
            f"sup_sum_max={r['max_suppressed_sum_abs']:.2e} | "
            f"sup_sq_max={r['max_suppressed_sq_abs']:.2e} | "
            f"nbr_err={r['max_neighbor_mean_abs_err']:.2e} | PASS={r['passed']}"
        )
    print(f"Saved audit report to {out_path}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
