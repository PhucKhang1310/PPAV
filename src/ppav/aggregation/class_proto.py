"""Method 2: Class-wise Homomorphic Activation Aggregation (FedProto-style)."""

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
    ) -> None:
        self.num_classes = int(num_classes)
        self.estimate_variance = bool(estimate_variance)
        self.synthetic_samples_per_prototype = int(synthetic_samples_per_prototype)
        self.min_class_contributors = max(int(min_class_contributors), 1)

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

        enc_sums: dict[int, EncryptedVector] = {}
        enc_sq_sums: dict[int, EncryptedVector] = {}
        counts: dict[int, int] = {}
        all_vecs: list[EncryptedVector] = []

        for cls in range(self.num_classes):
            mask = lbls == cls
            count = int(np.sum(mask))
            if count == 0:
                continue
            cls_acts = acts[mask]
            cls_sum = np.sum(cls_acts, axis=0, dtype=np.float64).astype(np.float32)
            enc_s = crypto.encrypt_tensor(cls_sum, pub_ctx)
            enc_sums[cls] = enc_s
            counts[cls] = count
            all_vecs.append(enc_s)

            if self.estimate_variance:
                cls_sq_sum = np.sum(
                    cls_acts.astype(np.float64) ** 2, axis=0
                ).astype(np.float32)
                enc_q = crypto.encrypt_tensor(cls_sq_sum, pub_ctx)
                enc_sq_sums[cls] = enc_q
                all_vecs.append(enc_q)

        total_bytes = sum(v.size_bytes for v in all_vecs)
        attestation = self._build_attestation(client_id, all_vecs, auth_key)

        return ClientUpload(
            client_id=client_id,
            method=self.method,
            payload={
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
        active_classes: list[int] = []
        agg_sum_vecs: list[EncryptedVector] = []
        agg_sq_vecs: list[EncryptedVector] = []
        total_counts: list[int] = []
        contributors_per_class: dict[int, int] = {}
        samples_per_class: dict[int, int] = {}
        suppressed_classes: list[int] = []

        for cls in range(self.num_classes):
            cls_sum_cts = [u.payload["sums"][cls] for u in uploads if cls in u.payload["sums"]]
            contributors_per_class[cls] = len(cls_sum_cts)
            cls_count = sum(u.payload["counts"][cls] for u in uploads if cls in u.payload["counts"])
            samples_per_class[cls] = cls_count
            if not cls_sum_cts:
                continue
            if len(cls_sum_cts) < self.min_class_contributors:
                suppressed_classes.append(cls)
                continue
            active_classes.append(cls)
            total_counts.append(cls_count)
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
                "min_class_contributors": self.min_class_contributors,
                "suppressed_classes": suppressed_classes,
            },
        )

        return EncryptedAggregate(
            method=self.method,
            encrypted_vectors=all_encrypted,
            metadata={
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
        classes: list[int] = aggregate.metadata["classes"]
        counts: list[int] = aggregate.metadata["counts"]
        has_variance: bool = bool(aggregate.metadata["has_variance"])
        n_proto = len(classes)

        sum_vecs = decrypted_vectors[:n_proto]
        sq_vecs = decrypted_vectors[n_proto:] if has_variance else []

        out_acts: list[np.ndarray] = []
        out_labels: list[int] = []

        for idx, (cls, count) in enumerate(zip(classes, counts)):
            mean = (np.asarray(sum_vecs[idx], dtype=np.float32) / float(count)).astype(np.float32)
            out_acts.append(mean)
            out_labels.append(cls)

            if has_variance and self.synthetic_samples_per_prototype > 0 and count > 1:
                second_moment = np.asarray(sq_vecs[idx], dtype=np.float32) / float(count)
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
                "num_prototypes": n_proto,
                "num_training_samples": len(out_acts),
                "has_variance_augmentation": has_variance
                and self.synthetic_samples_per_prototype > 0,
                "min_class_contributors": self.min_class_contributors,
                "contributors_per_class": {
                    str(k): int(v)
                    for k, v in aggregate.metadata.get("contributors_per_class", {}).items()
                },
                "suppressed_classes": list(aggregate.metadata.get("suppressed_classes", [])),
            },
        )
