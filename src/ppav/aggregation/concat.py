"""Method 1: Encrypted Activation Concatenation (Ampere baseline in encrypted domain)."""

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


class ConcatAggregator(ActivationAggregator):
    """Concatenates encrypted per-sample activations without homomorphic arithmetic."""

    method = "concat"

    def __init__(self, max_activations_per_client: int | None = None) -> None:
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

        enc_vectors: list[EncryptedVector] = [
            crypto.encrypt_tensor(acts[i], pub_ctx) for i in range(len(acts))
        ]
        total_bytes = sum(v.size_bytes for v in enc_vectors)
        plaintext_bytes = int(acts.nbytes)
        attestation = self._build_attestation(client_id, enc_vectors, auth_key)

        return ClientUpload(
            client_id=client_id,
            method=self.method,
            payload={"vectors": enc_vectors, "labels": lbls},
            total_bytes=total_bytes,
            plaintext_bytes=plaintext_bytes,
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
        all_vectors: list[EncryptedVector] = []
        all_labels: list[np.ndarray] = []
        for upload in uploads:
            all_vectors.extend(upload.payload["vectors"])
            all_labels.append(upload.payload["labels"])

        concat_labels = np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.int64)
        total_bytes = sum(v.size_bytes for v in all_vectors)
        manifest = self._build_manifest(
            method=self.method,
            uploads=uploads,
            agg_vectors=all_vectors,
            metadata={"num_samples": len(all_vectors)},
        )

        return EncryptedAggregate(
            method=self.method,
            encrypted_vectors=all_vectors,
            metadata={"labels": concat_labels},
            manifest=manifest,
            total_bytes=total_bytes,
        )

    def post_decrypt(
        self,
        decrypted_vectors: Sequence[np.ndarray],
        aggregate: EncryptedAggregate,
        rng: np.random.Generator,
    ) -> DecryptedTrainingSet:
        if not decrypted_vectors:
            raise ValueError("No decrypted activations received for concat aggregation.")
        acts = np.stack([np.asarray(v, dtype=np.float32) for v in decrypted_vectors], axis=0)
        labels = np.asarray(aggregate.metadata["labels"], dtype=np.int64)
        return DecryptedTrainingSet(
            activations=acts,
            hard_labels=labels,
            soft_labels=None,
            stats={"num_training_samples": int(len(acts))},
        )
