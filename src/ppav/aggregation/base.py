"""Abstract Strategy interface for the four activation aggregation methods."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ppav.crypto.base import ActivationCryptoBackend, EncryptedVector, PublicContext
from ppav.shamir.custodian import (
    AggregationManifest,
    ContributorAttestation,
    create_attestation,
)


def compute_vectors_digest(vectors: Sequence[EncryptedVector]) -> str:
    """Compute a combined SHA-256 digest over a sequence of EncryptedVectors."""
    hasher = hashlib.sha256()
    for vec in vectors:
        hasher.update(vec.digest.encode("utf-8"))
    return hasher.hexdigest()


@dataclass
class ClientUpload:
    """Encrypted activation payload uploaded by one UAV client to the Aggregation Server."""

    client_id: str
    method: str
    payload: dict[str, Any]
    total_bytes: int
    plaintext_bytes: int
    num_raw_samples: int
    attestation: ContributorAttestation


@dataclass
class EncryptedAggregate:
    """Aggregated ciphertext bundle produced by the untrusted Aggregation Server."""

    method: str
    encrypted_vectors: list[EncryptedVector]
    metadata: dict[str, Any]
    manifest: AggregationManifest
    total_bytes: int


@dataclass
class DecryptedTrainingSet:
    """Plaintext activation dataset handed to the Training Server for Phase 3."""

    activations: np.ndarray  # shape: (N, *act_shape), float32
    hard_labels: np.ndarray | None = None  # shape: (N,), int64
    soft_labels: np.ndarray | None = None  # shape: (N, num_classes), float32
    stats: dict[str, Any] = field(default_factory=dict)


class ActivationAggregator(ABC):
    """Unified interface for Method 1 (concat), 2 (class_proto), 3 (multi_proto), 4 (mixup)."""

    method: str = "base"

    @abstractmethod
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
        """Prepare and encrypt a UAV's local activations using only the public context."""

    @abstractmethod
    def server_aggregate(
        self,
        uploads: Sequence[ClientUpload],
        crypto: ActivationCryptoBackend,
        pub_ctx: PublicContext,
        rng: np.random.Generator,
    ) -> EncryptedAggregate:
        """Combine client uploads strictly in the encrypted domain (no secret key)."""

    @abstractmethod
    def post_decrypt(
        self,
        decrypted_vectors: Sequence[np.ndarray],
        aggregate: EncryptedAggregate,
        rng: np.random.Generator,
    ) -> DecryptedTrainingSet:
        """Convert decrypted aggregate tensors into a Phase 3 server training dataset."""

    @staticmethod
    def _build_attestation(
        client_id: str,
        vectors: Sequence[EncryptedVector],
        auth_key: bytes,
    ) -> ContributorAttestation:
        digest = compute_vectors_digest(vectors)
        return create_attestation(client_id, digest, auth_key)

    @staticmethod
    def _build_manifest(
        method: str,
        uploads: Sequence[ClientUpload],
        agg_vectors: Sequence[EncryptedVector],
        metadata: dict[str, Any] | None = None,
    ) -> AggregationManifest:
        return AggregationManifest(
            aggregation_method=method,
            contributor_ids=[u.client_id for u in uploads],
            aggregate_digest=compute_vectors_digest(agg_vectors),
            attestations=[u.attestation for u in uploads],
            metadata=metadata or {},
        )
