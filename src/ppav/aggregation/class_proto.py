"""Method 2: Class-wise Homomorphic Activation Aggregation (FedProto-style).

Supports:
  - Optional cross-class SIMD ciphertext packing (`pack_classes=True`), which packs
    `slot_count // act_dim` classes (e.g., 4 classes of 1,024-D into a 4,096-slot CKKS
    ciphertext), reducing CKKS upload volume and crypto latency by up to ~4x.
  - Per-class minimum contributor enforcement (`min_class_contributors`), using
    homomorphic plaintext masking (`mul_plain`) to zero out suppressed classes before
    decryption when multiple classes share a packed ciphertext.
  - Pairwise-masked Secure Aggregation (`scheme='secagg'`), emitting all class slots
    (zeros for absent classes) so pairwise additive masks cancel cleanly on the server.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ppav.crypto.base import ActivationCryptoBackend, EncryptedVector, PublicContext
from ppav.shamir.custodian import PolicyViolationError

from .base import (
    ActivationAggregator,
    ClientUpload,
    DecryptedTrainingSet,
    EncryptedAggregate,
)


class ClassProtoAggregator(ActivationAggregator):
    """Homomorphically sums per-class activations across UAVs into global class prototypes."""

    method = "class_proto"

    def __init__(
        self,
        num_classes: int = 10,
        estimate_variance: bool = True,
        synthetic_samples_per_prototype: int = 50,
        min_class_contributors: int = 1,
        pack_classes: bool = False,
    ) -> None:
        self.num_classes = int(num_classes)
        self.estimate_variance = bool(estimate_variance)
        self.synthetic_samples_per_prototype = int(synthetic_samples_per_prototype)
        self.min_class_contributors = max(int(min_class_contributors), 1)
        self.pack_classes = bool(pack_classes)

    def _compute_classes_per_ct(self, act_dim: int, pub_ctx: PublicContext) -> int:
        if not self.pack_classes or act_dim <= 0:
            return 1
        slot_count = int(pub_ctx.metadata.get("slot_count", 0))
        if slot_count <= 0:
            return 1
        return max(slot_count // act_dim, 1)

    def client_prepare(
        self,
        client_id: str,
        activations: np.ndarray,
        labels: np.ndarray,
        crypto: ActivationCryptoBackend,
        pub_ctx: PublicContext,
        auth_key: bytes,
        rng: np.random.Generator,
        shared_state: dict[str, Any] | None = None,
    ) -> ClientUpload:
        acts = np.asarray(activations, dtype=np.float32)
        lbls = np.asarray(labels, dtype=np.int64)
        act_shape = tuple(int(d) for d in acts.shape[1:])
        act_dim = int(np.prod(act_shape))
        classes_per_ct = self._compute_classes_per_ct(act_dim, pub_ctx)
        require_dense_cohort = crypto.scheme == "secagg"

        # ------------------------------------------------------------------
        # Cross-class SIMD packed path (e.g., 4 x 1,024-D classes per CKKS ct)
        # ------------------------------------------------------------------
        if classes_per_ct > 1:
            groups = [
                list(range(start, min(start + classes_per_ct, self.num_classes)))
                for start in range(0, self.num_classes, classes_per_ct)
            ]
            packed_sums: dict[int, EncryptedVector] = {}
            packed_sq_sums: dict[int, EncryptedVector] = {}
            counts: dict[int, int] = {}
            all_vecs: list[EncryptedVector] = []

            for g_idx, grp in enumerate(groups):
                grp_has_data = False
                p_sum = np.zeros((len(grp), *act_shape), dtype=np.float32)
                p_sq = (
                    np.zeros((len(grp), *act_shape), dtype=np.float32)
                    if self.estimate_variance
                    else None
                )
                for slot_i, cls in enumerate(grp):
                    mask = lbls == cls
                    cnt = int(np.sum(mask))
                    if cnt > 0:
                        grp_has_data = True
                        counts[cls] = cnt
                        cls_acts = acts[mask]
                        p_sum[slot_i] = np.sum(cls_acts, axis=0, dtype=np.float64).astype(np.float32)
                        if p_sq is not None:
                            p_sq[slot_i] = np.sum(
                                cls_acts.astype(np.float64) ** 2, axis=0
                            ).astype(np.float32)

                if not grp_has_data and not require_dense_cohort:
                    continue

                enc_s = crypto.encrypt_tensor_for_client(
                    p_sum, pub_ctx, client_id=client_id, tag=f"pack_sum_g{g_idx}"
                )
                packed_sums[g_idx] = enc_s
                all_vecs.append(enc_s)

                if p_sq is not None:
                    enc_q = crypto.encrypt_tensor_for_client(
                        p_sq, pub_ctx, client_id=client_id, tag=f"pack_sq_g{g_idx}"
                    )
                    packed_sq_sums[g_idx] = enc_q
                    all_vecs.append(enc_q)

            total_bytes = sum(v.size_bytes for v in all_vecs)
            attestation = self._build_attestation(client_id, all_vecs, auth_key)
            return ClientUpload(
                client_id=client_id,
                method=self.method,
                payload={
                    "packed": True,
                    "act_shape": act_shape,
                    "classes_per_ct": classes_per_ct,
                    "groups": groups,
                    "packed_sums": packed_sums,
                    "packed_sq_sums": packed_sq_sums,
                    "counts": counts,
                },
                total_bytes=total_bytes,
                plaintext_bytes=int(acts.nbytes),
                num_raw_samples=len(acts),
                attestation=attestation,
            )

        # ------------------------------------------------------------------
        # Standard per-class path (unpacked CKKS, Paillier, Plaintext, SecAgg)
        # ------------------------------------------------------------------
        enc_sums: dict[int, EncryptedVector] = {}
        enc_sq_sums: dict[int, EncryptedVector] = {}
        counts = {}
        all_vecs = []

        for cls in range(self.num_classes):
            mask = lbls == cls
            count = int(np.sum(mask))
            if count == 0 and not require_dense_cohort:
                continue

            if count > 0:
                cls_acts = acts[mask]
                cls_sum = np.sum(cls_acts, axis=0, dtype=np.float64).astype(np.float32)
                counts[cls] = count
            else:
                cls_acts = None
                cls_sum = np.zeros(act_shape, dtype=np.float32)

            enc_s = crypto.encrypt_tensor_for_client(
                cls_sum, pub_ctx, client_id=client_id, tag=f"cls_sum_{cls}"
            )
            enc_sums[cls] = enc_s
            all_vecs.append(enc_s)

            if self.estimate_variance:
                if cls_acts is not None:
                    cls_sq_sum = np.sum(
                        cls_acts.astype(np.float64) ** 2, axis=0
                    ).astype(np.float32)
                else:
                    cls_sq_sum = np.zeros(act_shape, dtype=np.float32)
                enc_q = crypto.encrypt_tensor_for_client(
                    cls_sq_sum, pub_ctx, client_id=client_id, tag=f"cls_sq_{cls}"
                )
                enc_sq_sums[cls] = enc_q
                all_vecs.append(enc_q)

        total_bytes = sum(v.size_bytes for v in all_vecs)
        attestation = self._build_attestation(client_id, all_vecs, auth_key)

        return ClientUpload(
            client_id=client_id,
            method=self.method,
            payload={
                "packed": False,
                "sums": enc_sums,
                "sq_sums": enc_sq_sums,
                "counts": counts,
            },
            total_bytes=total_bytes,
            plaintext_bytes=int(acts.nbytes),
            num_raw_samples=len(acts),
            attestation=attestation,
        )

    def server_aggregate(
        self,
        uploads: Sequence[ClientUpload],
        crypto: ActivationCryptoBackend,
        pub_ctx: PublicContext,
        rng: np.random.Generator,
    ) -> EncryptedAggregate:
        contributors_per_class: dict[int, int] = {}
        samples_per_class: dict[int, int] = {}
        suppressed_classes: list[int] = []

        for cls in range(self.num_classes):
            contrib = sum(1 for u in uploads if int(u.payload["counts"].get(cls, 0)) > 0)
            total_cnt = sum(int(u.payload["counts"].get(cls, 0)) for u in uploads)
            contributors_per_class[cls] = contrib
            samples_per_class[cls] = total_cnt
            if 0 < contrib < self.min_class_contributors:
                suppressed_classes.append(cls)

        is_packed = any(bool(u.payload.get("packed", False)) for u in uploads)
        if is_packed:
            first_packed = next(u for u in uploads if u.payload.get("packed", False))
            groups: list[list[int]] = first_packed.payload["groups"]
            act_shape: tuple[int, ...] = tuple(first_packed.payload["act_shape"])
            classes_per_ct = int(first_packed.payload["classes_per_ct"])

            active_groups: list[dict[str, Any]] = []
            agg_sum_vecs: list[EncryptedVector] = []
            agg_sq_vecs: list[EncryptedVector] = []

            for g_idx, grp in enumerate(groups):
                grp_sum_cts = [
                    u.payload["packed_sums"][g_idx]
                    for u in uploads
                    if g_idx in u.payload["packed_sums"]
                ]
                if not grp_sum_cts:
                    continue

                allowed_slots = [
                    slot_i
                    for slot_i, cls in enumerate(grp)
                    if contributors_per_class[cls] >= self.min_class_contributors
                    and samples_per_class[cls] > 0
                ]
                if not allowed_slots:
                    continue

                has_suppressed_in_group = any(
                    0 < contributors_per_class[cls] < self.min_class_contributors for cls in grp
                )
                sum_agg = crypto.sum_vectors(grp_sum_cts, pub_ctx)
                if has_suppressed_in_group:
                    slot_mask = np.zeros((len(grp), *act_shape), dtype=np.float32)
                    for slot_i in allowed_slots:
                        slot_mask[slot_i] = 1.0
                    sum_agg = crypto.mul_plain(sum_agg, slot_mask, pub_ctx)
                agg_sum_vecs.append(sum_agg)

                if self.estimate_variance:
                    grp_sq_cts = [
                        u.payload["packed_sq_sums"][g_idx]
                        for u in uploads
                        if g_idx in u.payload["packed_sq_sums"]
                    ]
                    sq_agg = crypto.sum_vectors(grp_sq_cts, pub_ctx)
                    if has_suppressed_in_group:
                        sq_agg = crypto.mul_plain(sq_agg, slot_mask, pub_ctx)
                    agg_sq_vecs.append(sq_agg)

                active_groups.append(
                    {
                        "group_idx": g_idx,
                        "group_classes": grp,
                        "allowed_slots": allowed_slots,
                        "counts": [samples_per_class[grp[si]] for si in allowed_slots],
                    }
                )

            if not active_groups:
                raise PolicyViolationError(
                    f"All classes had fewer than min_class_contributors={self.min_class_contributors} "
                    f"contributing clients (suppressed_classes={suppressed_classes})."
                )

            all_encrypted = agg_sum_vecs + agg_sq_vecs
            total_bytes = sum(v.size_bytes for v in all_encrypted)
            num_active_classes = sum(len(g["allowed_slots"]) for g in active_groups)
            manifest = self._build_manifest(
                method=self.method,
                uploads=uploads,
                agg_vectors=all_encrypted,
                metadata={
                    "num_prototypes": num_active_classes,
                    "packed_classes": True,
                    "classes_per_ciphertext": classes_per_ct,
                    "num_packed_groups": len(active_groups),
                    "min_class_contributors": self.min_class_contributors,
                    "suppressed_classes": suppressed_classes,
                },
            )
            return EncryptedAggregate(
                method=self.method,
                encrypted_vectors=all_encrypted,
                metadata={
                    "packed": True,
                    "classes_per_ct": classes_per_ct,
                    "active_groups": active_groups,
                    "has_variance": self.estimate_variance,
                    "contributors_per_class": contributors_per_class,
                    "samples_per_class": samples_per_class,
                    "suppressed_classes": suppressed_classes,
                },
                manifest=manifest,
                total_bytes=total_bytes,
            )

        # Standard unpacked aggregation path
        active_classes: list[int] = []
        agg_sum_vecs = []
        agg_sq_vecs = []
        total_counts: list[int] = []

        for cls in range(self.num_classes):
            if samples_per_class[cls] == 0:
                continue
            if contributors_per_class[cls] < self.min_class_contributors:
                continue
            cls_sum_cts = [u.payload["sums"][cls] for u in uploads if cls in u.payload["sums"]]
            if not cls_sum_cts:
                continue
            active_classes.append(cls)
            total_counts.append(samples_per_class[cls])
            agg_sum_vecs.append(crypto.sum_vectors(cls_sum_cts, pub_ctx))

            if self.estimate_variance:
                cls_sq_cts = [
                    u.payload["sq_sums"][cls] for u in uploads if cls in u.payload["sq_sums"]
                ]
                agg_sq_vecs.append(crypto.sum_vectors(cls_sq_cts, pub_ctx))

        if not active_classes:
            raise PolicyViolationError(
                f"All classes had fewer than min_class_contributors={self.min_class_contributors} "
                f"contributing clients (suppressed_classes={suppressed_classes})."
            )

        all_encrypted = agg_sum_vecs + agg_sq_vecs
        total_bytes = sum(v.size_bytes for v in all_encrypted)
        manifest = self._build_manifest(
            method=self.method,
            uploads=uploads,
            agg_vectors=all_encrypted,
            metadata={
                "num_prototypes": len(active_classes),
                "packed_classes": False,
                "min_class_contributors": self.min_class_contributors,
                "suppressed_classes": suppressed_classes,
            },
        )

        return EncryptedAggregate(
            method=self.method,
            encrypted_vectors=all_encrypted,
            metadata={
                "packed": False,
                "classes": active_classes,
                "counts": total_counts,
                "has_variance": self.estimate_variance,
                "contributors_per_class": contributors_per_class,
                "samples_per_class": samples_per_class,
                "suppressed_classes": suppressed_classes,
            },
            manifest=manifest,
            total_bytes=total_bytes,
        )

    def post_decrypt(
        self,
        decrypted_vectors: Sequence[np.ndarray],
        aggregate: EncryptedAggregate,
        rng: np.random.Generator,
    ) -> DecryptedTrainingSet:
        has_variance: bool = bool(aggregate.metadata["has_variance"])
        is_packed: bool = bool(aggregate.metadata.get("packed", False))

        classes: list[int] = []
        counts: list[int] = []
        sum_vecs: list[np.ndarray] = []
        sq_vecs: list[np.ndarray] = []

        if is_packed:
            active_groups: list[dict[str, Any]] = aggregate.metadata["active_groups"]
            n_grp = len(active_groups)
            grp_sums = decrypted_vectors[:n_grp]
            grp_sqs = decrypted_vectors[n_grp:] if has_variance else []

            for g_pos, g_meta in enumerate(active_groups):
                grp_classes: list[int] = g_meta["group_classes"]
                allowed_slots: list[int] = g_meta["allowed_slots"]
                slot_counts: list[int] = g_meta["counts"]
                g_sum_arr = np.asarray(grp_sums[g_pos], dtype=np.float32)
                g_sq_arr = (
                    np.asarray(grp_sqs[g_pos], dtype=np.float32) if has_variance else None
                )
                for slot_i, cnt in zip(allowed_slots, slot_counts):
                    classes.append(int(grp_classes[slot_i]))
                    counts.append(int(cnt))
                    sum_vecs.append(g_sum_arr[slot_i])
                    if g_sq_arr is not None:
                        sq_vecs.append(g_sq_arr[slot_i])
        else:
            classes = list(aggregate.metadata["classes"])
            counts = list(aggregate.metadata["counts"])
            n_proto = len(classes)
            sum_vecs = [np.asarray(v, dtype=np.float32) for v in decrypted_vectors[:n_proto]]
            sq_vecs = (
                [np.asarray(v, dtype=np.float32) for v in decrypted_vectors[n_proto:]]
                if has_variance
                else []
            )

        out_acts: list[np.ndarray] = []
        out_labels: list[int] = []

        for idx, (cls, count) in enumerate(zip(classes, counts)):
            mean = (sum_vecs[idx] / float(count)).astype(np.float32)
            out_acts.append(mean)
            out_labels.append(cls)

            if has_variance and self.synthetic_samples_per_prototype > 0 and count > 1:
                second_moment = sq_vecs[idx] / float(count)
                var = np.maximum(second_moment - mean * mean, 1e-6)
                std = np.sqrt(var)
                noise = rng.normal(
                    loc=0.0,
                    scale=1.0,
                    size=(self.synthetic_samples_per_prototype, *mean.shape),
                ).astype(np.float32)
                synth = mean[None, ...] + noise * std[None, ...]
                for s_idx in range(self.synthetic_samples_per_prototype):
                    out_acts.append(synth[s_idx])
                    out_labels.append(cls)

        return DecryptedTrainingSet(
            activations=np.stack(out_acts, axis=0),
            hard_labels=np.asarray(out_labels, dtype=np.int64),
            soft_labels=None,
            stats={
                "num_prototypes": len(classes),
                "num_training_samples": len(out_acts),
                "has_variance_augmentation": has_variance
                and self.synthetic_samples_per_prototype > 0,
                "packed_classes": is_packed,
                "classes_per_ciphertext": int(aggregate.metadata.get("classes_per_ct", 1)),
                "min_class_contributors": self.min_class_contributors,
                "contributors_per_class": {
                    str(k): int(v)
                    for k, v in aggregate.metadata.get("contributors_per_class", {}).items()
                },
                "suppressed_classes": list(aggregate.metadata.get("suppressed_classes", [])),
            },
        )
