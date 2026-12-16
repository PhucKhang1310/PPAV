"""Method 4: Homomorphic Activation Mixing (Encrypted Feature-Space Mixup).

Generates mixed intermediate activations:
    a_tilde = sum_{i in S} lambda_i * a_i
    y_tilde = sum_{i in S} lambda_i * y_i
across distinct UAVs strictly in the encrypted domain, while enforcing a per-sample
reuse cap (`max_sample_reuse`) to mitigate linear-system inversion attacks.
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


class MixupAggregator(ActivationAggregator):
    """Creates homomorphically mixed activations and soft labels across distinct UAVs."""

    method = "mixup"

    def __init__(
        self,
        num_classes: int = 10,
        num_samples: int = 1000,
        group_size: int = 3,
        dirichlet_alpha: float = 1.0,
        max_sample_reuse: int = 5,
        max_activations_per_client: int | None = None,
    ) -> None:
        self.num_classes = int(num_classes)
        self.num_samples = int(num_samples)
        self.group_size = int(group_size)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.max_sample_reuse = int(max_sample_reuse)
        self.max_activations_per_client = max_activations_per_client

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

        if self.max_activations_per_client is not None and len(acts) > self.max_activations_per_client:
            idx = rng.choice(len(acts), size=self.max_activations_per_client, replace=False)
            acts = acts[idx]
            lbls = lbls[idx]

        enc_vectors = [crypto.encrypt_tensor(acts[i], pub_ctx) for i in range(len(acts))]
        one_hot = np.zeros((len(lbls), self.num_classes), dtype=np.float32)
        one_hot[np.arange(len(lbls)), lbls] = 1.0

        total_bytes = sum(v.size_bytes for v in enc_vectors)
        session_id = str(
            (shared_state or {}).get("session_id")
            or pub_ctx.metadata.get("session_id", "")
        )
        attestation = self._build_attestation(
            client_id, enc_vectors, auth_key, session_id=session_id
        )

        return ClientUpload(
            client_id=client_id,
            method=self.method,
            payload={"vectors": enc_vectors, "one_hot": one_hot},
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
        num_clients = len(uploads)
        group_k = min(self.group_size, num_clients)
        if group_k < 2:
            raise ValueError(f"MixupAggregator requires >= 2 clients, received {num_clients}.")

        # Track per-client sample reuse counts to prevent linear-equation recovery
        reuse_counts: list[np.ndarray] = [
            np.zeros(len(u.payload["vectors"]), dtype=np.int64) for u in uploads
        ]

        mixed_vectors: list[EncryptedVector] = []
        mixed_labels: list[np.ndarray] = []

        for _ in range(self.num_samples):
            eligible_clients = [
                c_idx
                for c_idx in range(num_clients)
                if np.any(reuse_counts[c_idx] < self.max_sample_reuse)
            ]
            if len(eligible_clients) < group_k:
                break

            chosen_clients = rng.choice(eligible_clients, size=group_k, replace=False)

            raw_weights = rng.dirichlet(np.full(group_k, self.dirichlet_alpha, dtype=np.float64))
            # Clamp minimum weight to avoid single-client dominance or near-zero CKKS scalars
            weights = np.clip(raw_weights, 0.05, 1.0)
            weights = weights / np.sum(weights)

            selected_cts: list[EncryptedVector] = []
            soft_y = np.zeros((self.num_classes,), dtype=np.float32)

            for c_idx, weight in zip(chosen_clients, weights):
                avail = np.where(reuse_counts[c_idx] < self.max_sample_reuse)[0]
                s_idx = int(rng.choice(avail))
                reuse_counts[c_idx][s_idx] += 1
                selected_cts.append(uploads[c_idx].payload["vectors"][s_idx])
                soft_y += float(weight) * uploads[c_idx].payload["one_hot"][s_idx]

            mixed_ct = crypto.weighted_sum(selected_cts, weights.tolist(), pub_ctx)
            mixed_vectors.append(mixed_ct)
            mixed_labels.append(soft_y)

        if not mixed_vectors:
            raise RuntimeError("MixupAggregator could not construct any mixed samples.")

        total_bytes = sum(v.size_bytes for v in mixed_vectors)
        max_observed_reuse = max(int(np.max(rc)) for rc in reuse_counts if len(rc) > 0)
        manifest = self._build_manifest(
            method=self.method,
            uploads=uploads,
            agg_vectors=mixed_vectors,
            metadata={
                "num_mixed_samples": len(mixed_vectors),
                "group_size": group_k,
                "max_observed_reuse": max_observed_reuse,
            },
            session_id=str(pub_ctx.metadata.get("session_id", "")),
            release_scope=str(pub_ctx.metadata.get("release_scope", "")),
        )

        return EncryptedAggregate(
            method=self.method,
            encrypted_vectors=mixed_vectors,
            metadata={
                "soft_labels": np.stack(mixed_labels, axis=0),
                "group_size": group_k,
                "max_observed_reuse": max_observed_reuse,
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
        acts = np.stack([np.asarray(v, dtype=np.float32) for v in decrypted_vectors], axis=0)
        soft_labels = np.asarray(aggregate.metadata["soft_labels"], dtype=np.float32)
        return DecryptedTrainingSet(
            activations=acts,
            hard_labels=None,
            soft_labels=soft_labels,
            stats={
                "num_training_samples": int(len(acts)),
                "group_size": int(aggregate.metadata["group_size"]),
                "max_observed_reuse": int(aggregate.metadata["max_observed_reuse"]),
            },
        )
