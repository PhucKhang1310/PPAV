"""Abstract Strategy interface for the four activation aggregation methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ppav.crypto.base import (
    ActivationCryptoBackend,
    EncryptedVector,
    PublicContext,
    compute_vectors_digest,
)
from ppav.shamir.custodian import (
    AggregationManifest,
    ContributorAttestation,
    canonical_class_counts_digest,
    compute_approval_digest,
    create_attestation,
)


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
    verify_aggregate_fn: Callable[[], str] | None = None


@dataclass
class DecryptedTrainingSet:
    """Plaintext activation dataset handed to the Training Server for Phase 3."""

    activations: np.ndarray  # shape: (N, *act_shape), float32
    hard_labels: np.ndarray | None = None  # shape: (N,), int64
    soft_labels: np.ndarray | None = None  # shape: (N, num_classes), float32
    stats: dict[str, Any] = field(default_factory=dict)
    class_statistics: dict[str, Any] | None = None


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
        session_id: str = "",
        class_counts: Mapping[int, int] | None = None,
    ) -> ContributorAttestation:
        digest = compute_vectors_digest(vectors)
        meta_digest = (
            canonical_class_counts_digest(class_counts) if class_counts is not None else ""
        )
        return create_attestation(
            client_id=client_id,
            payload_digest=digest,
            auth_key=auth_key,
            session_id=session_id,
            metadata_digest=meta_digest,
        )

    @staticmethod
    def _build_manifest(
        method: str,
        uploads: Sequence[ClientUpload],
        agg_vectors: Sequence[EncryptedVector],
        metadata: dict[str, Any] | None = None,
        session_id: str = "",
        release_scope: str = "",
        class_mask: dict[int, bool] | None = None,
        client_class_counts: dict[str, dict[int, int]] | None = None,
    ) -> AggregationManifest:
        agg_digest = compute_vectors_digest(agg_vectors)
        c_ids = [u.client_id for u in uploads]
        resolved_session = session_id
        if not resolved_session and uploads:
            att_sessions = {u.attestation.session_id for u in uploads if u.attestation.session_id}
            if len(att_sessions) == 1:
                resolved_session = next(iter(att_sessions))
        mask = dict(class_mask) if class_mask is not None else {}
        approval = compute_approval_digest(
            session_id=resolved_session,
            contributor_ids=c_ids,
            class_mask=mask,
            aggregate_digest=agg_digest,
        )
        return AggregationManifest(
            aggregation_method=method,
            contributor_ids=c_ids,
            aggregate_digest=agg_digest,
            attestations=[u.attestation for u in uploads],
            metadata=metadata or {},
            session_id=resolved_session,
            release_scope=release_scope,
            class_mask=mask,
            client_class_counts=client_class_counts or {},
            approval_digest=approval,
        )
