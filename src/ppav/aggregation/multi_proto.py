"""Method 3: Multiple Aligned Prototypes per Class via Homomorphic Aggregation.

Solves cross-UAV cluster alignment using either:
- `shared_anchors`: deterministic unit-norm projection anchors shared across all UAVs
  (1-round, zero additional communication or privacy exposure).
- `fed_kmeans`: iterative encrypted homomorphic centroid refinement starting from
  shared anchors, run via the same crypto + Shamir DecryptionGate pipeline.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ppav.crypto.base import ActivationCryptoBackend, EncryptedVector, PublicContext

from .base import (
    ActivationAggregator,
    ClientUpload,
    DecryptedTrainingSet,
    EncryptedAggregate,
)


def initialize_shared_anchors(
    num_classes: int,
    prototypes_per_class: int,
    act_shape: tuple[int, ...],
    seed: int = 42,
) -> dict[int, np.ndarray]:
    """Generate deterministic unit-norm cluster anchors per class shared by all UAVs."""
    rng = np.random.default_rng(seed)
    dim = int(np.prod(act_shape))
    anchors: dict[int, np.ndarray] = {}
    for cls in range(num_classes):
        mat = rng.standard_normal(size=(prototypes_per_class, dim)).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
        anchors[cls] = mat / norms
    return anchors


def _assign_clusters(
    cls_acts: np.ndarray,
    references: np.ndarray,
    metric: str = "cosine",
) -> np.ndarray:
    """Assign each sample in `cls_acts` to nearest aligned reference cluster in [0, M)."""
    flat = cls_acts.reshape(len(cls_acts), -1).astype(np.float32)
    ref_flat = references.reshape(len(references), -1).astype(np.float32)

    if metric == "cosine":
        flat_norm = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)
        ref_norm = ref_flat / (np.linalg.norm(ref_flat, axis=1, keepdims=True) + 1e-8)
        sims = flat_norm @ ref_norm.T
        return np.argmax(sims, axis=1)

    # Squared Euclidean distance
    # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
    x_sq = np.sum(flat * flat, axis=1, keepdims=True)
    c_sq = np.sum(ref_flat * ref_flat, axis=1, keepdims=True).T
    dists = x_sq + c_sq - 2.0 * (flat @ ref_flat.T)
    return np.argmin(dists, axis=1)


class MultiProtoAggregator(ActivationAggregator):
    """Generates M aligned prototypes per class via homomorphic cluster summation."""

    method = "multi_proto"

    def __init__(
        self,
        num_classes: int = 10,
        prototypes_per_class: int = 5,
        alignment: str = "shared_anchors",
        estimate_variance: bool = True,
        synthetic_samples_per_prototype: int = 20,
        seed: int = 42,
    ) -> None:
        self.num_classes = int(num_classes)
        self.prototypes_per_class = int(prototypes_per_class)
        self.alignment = alignment
        self.estimate_variance = bool(estimate_variance)
        self.synthetic_samples_per_prototype = int(synthetic_samples_per_prototype)
        self.seed = int(seed)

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
        act_shape = tuple(acts.shape[1:])

        if shared_state is not None and "centroids" in shared_state:
            references: dict[int, np.ndarray] = shared_state["centroids"]
            metric = "euclidean"
        elif shared_state is not None and "anchors" in shared_state:
            references = shared_state["anchors"]
            metric = "cosine"
        else:
            references = initialize_shared_anchors(
                self.num_classes, self.prototypes_per_class, act_shape, seed=self.seed
            )
            metric = "cosine"

        # Allow centroid-only rounds during fed_kmeans (skip variance for speed)
        include_variance = self.estimate_variance and not (
            shared_state is not None and shared_state.get("centroids_only", False)
        )

        enc_sums: dict[tuple[int, int], EncryptedVector] = {}
        enc_sq_sums: dict[tuple[int, int], EncryptedVector] = {}
        counts: dict[tuple[int, int], int] = {}
        all_vecs: list[EncryptedVector] = []

        for cls in range(self.num_classes):
            mask = lbls == cls
            if not np.any(mask):
                continue
            cls_acts = acts[mask]
            cluster_ids = _assign_clusters(cls_acts, references[cls], metric=metric)

            for m in range(self.prototypes_per_class):
                c_mask = cluster_ids == m
                count = int(np.sum(c_mask))
                if count == 0:
                    continue
                bucket = cls_acts[c_mask]
                b_sum = np.sum(bucket, axis=0, dtype=np.float64).astype(np.float32)
                enc_s = crypto.encrypt_tensor(b_sum, pub_ctx)
                key = (cls, m)
                enc_sums[key] = enc_s
                counts[key] = count
                all_vecs.append(enc_s)

                if include_variance:
                    b_sq = np.sum(bucket.astype(np.float64) ** 2, axis=0).astype(np.float32)
                    enc_q = crypto.encrypt_tensor(b_sq, pub_ctx)
                    enc_sq_sums[key] = enc_q
                    all_vecs.append(enc_q)

        total_bytes = sum(v.size_bytes for v in all_vecs)
        session_id = str(
            (shared_state or {}).get("session_id")
            or pub_ctx.metadata.get("session_id", "")
        )
        attestation = self._build_attestation(
            client_id, all_vecs, auth_key, session_id=session_id
        )

        return ClientUpload(
            client_id=client_id,
            method=self.method,
            payload={
                "sums": enc_sums,
                "sq_sums": enc_sq_sums,
                "counts": counts,
                "include_variance": include_variance,
                "act_shape": act_shape,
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
        include_variance = all(u.payload.get("include_variance", False) for u in uploads)
        act_shape = uploads[0].payload["act_shape"]

        active_keys: list[tuple[int, int]] = []
        agg_sum_vecs: list[EncryptedVector] = []
        agg_sq_vecs: list[EncryptedVector] = []
        total_counts: list[int] = []

        for cls in range(self.num_classes):
            for m in range(self.prototypes_per_class):
                key = (cls, m)
                bucket_cts = [u.payload["sums"][key] for u in uploads if key in u.payload["sums"]]
                if not bucket_cts:
                    continue
                bucket_count = sum(
                    u.payload["counts"][key] for u in uploads if key in u.payload["counts"]
                )
                active_keys.append(key)
                total_counts.append(bucket_count)
                agg_sum_vecs.append(crypto.sum_vectors(bucket_cts, pub_ctx))

                if include_variance:
                    sq_cts = [
                        u.payload["sq_sums"][key]
                        for u in uploads
                        if key in u.payload["sq_sums"]
                    ]
                    agg_sq_vecs.append(crypto.sum_vectors(sq_cts, pub_ctx))

        all_encrypted = agg_sum_vecs + agg_sq_vecs
        total_bytes = sum(v.size_bytes for v in all_encrypted)
        manifest = self._build_manifest(
            method=self.method,
            uploads=uploads,
            agg_vectors=all_encrypted,
            metadata={"num_prototypes": len(active_keys)},
            session_id=str(pub_ctx.metadata.get("session_id", "")),
            release_scope=str(pub_ctx.metadata.get("release_scope", "")),
        )

        return EncryptedAggregate(
            method=self.method,
            encrypted_vectors=all_encrypted,
            metadata={
                "keys": active_keys,
                "counts": total_counts,
                "has_variance": include_variance,
                "act_shape": act_shape,
            },
            manifest=manifest,
            total_bytes=total_bytes,
        )

    def extract_centroids_dict(
        self,
        decrypted_vectors: Sequence[np.ndarray],
        aggregate: EncryptedAggregate,
        fallback_references: dict[int, np.ndarray],
    ) -> dict[int, np.ndarray]:
        """Build updated per-class centroid tables for the next fed_kmeans round."""
        keys: list[tuple[int, int]] = aggregate.metadata["keys"]
        counts: list[int] = aggregate.metadata["counts"]
        act_shape: tuple[int, ...] = aggregate.metadata["act_shape"]
        dim = int(np.prod(act_shape))

        updated: dict[int, np.ndarray] = {
            cls: ref.reshape(self.prototypes_per_class, dim).copy()
            for cls, ref in fallback_references.items()
        }
        for idx, ((cls, m), count) in enumerate(zip(keys, counts)):
            mean = (np.asarray(decrypted_vectors[idx], dtype=np.float32) / float(count)).reshape(
                dim
            )
            updated[cls][m] = mean
        return updated

    def post_decrypt(
        self,
        decrypted_vectors: Sequence[np.ndarray],
        aggregate: EncryptedAggregate,
        rng: np.random.Generator,
    ) -> DecryptedTrainingSet:
        keys: list[tuple[int, int]] = aggregate.metadata["keys"]
        counts: list[int] = aggregate.metadata["counts"]
        has_variance: bool = bool(aggregate.metadata["has_variance"])
        n_proto = len(keys)

        sum_vecs = decrypted_vectors[:n_proto]
        sq_vecs = decrypted_vectors[n_proto:] if has_variance else []

        out_acts: list[np.ndarray] = []
        out_labels: list[int] = []

        for idx, ((cls, _m), count) in enumerate(zip(keys, counts)):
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
                "prototypes_per_class_target": self.prototypes_per_class,
                "num_training_samples": len(out_acts),
                "alignment": self.alignment,
                "has_variance_augmentation": has_variance
                and self.synthetic_samples_per_prototype > 0,
            },
        )
