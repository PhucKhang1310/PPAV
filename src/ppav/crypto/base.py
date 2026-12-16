"""Abstract interface for switchable activation-layer homomorphic encryption."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
from typing import Any, Callable, Sequence

import numpy as np

from ppav.shamir.custodian import AggregationManifest, DecryptionGate


@dataclass
class PublicContext:
    """Public-only encryption/evaluation context (safe to share with untrusted servers)."""

    scheme: str
    raw: Any
    metadata: dict[str, Any]


@dataclass
class SecretKeyMaterial:
    """Serialized private key material passed ONLY to key setup / Shamir dealer."""

    scheme: str
    serialized: bytes
    raw: Any = None


@dataclass
class EncryptedVector:
    """Uniform wrapper around an encrypted (or plaintext) activation tensor."""

    scheme: str
    shape: tuple[int, ...]
    num_elements: int
    payload: Any
    size_bytes: int
    digest: str


def compute_vectors_digest(vectors: Sequence[EncryptedVector]) -> str:
    """Compute a combined SHA-256 digest over a sequence of EncryptedVectors."""
    hasher = hashlib.sha256()
    for vec in vectors:
        hasher.update(vec.digest.encode("utf-8"))
    return hasher.hexdigest()


class ActivationCryptoBackend(ABC):
    """Uniform Strategy interface for plaintext, Paillier, and CKKS activation crypto."""

    scheme: str = "base"

    @abstractmethod
    def keygen(self) -> tuple[PublicContext, SecretKeyMaterial]:
        """Generate a fresh public evaluation context and serialized secret key."""

    @abstractmethod
    def encrypt_tensor(self, tensor: np.ndarray, pub_ctx: PublicContext) -> EncryptedVector:
        """Encrypt a float32/float64 numpy tensor using only the public context."""

    def encrypt_tensor_for_client(
        self,
        tensor: np.ndarray,
        pub_ctx: PublicContext,
        client_id: str,
        tag: str,
    ) -> EncryptedVector:
        """Encrypt a tensor with optional client/tag context (used by pairwise-masked SecAgg)."""
        return self.encrypt_tensor(tensor, pub_ctx)

    @abstractmethod
    def add(
        self, a: EncryptedVector, b: EncryptedVector, pub_ctx: PublicContext
    ) -> EncryptedVector:
        """Homomorphically add two encrypted tensors of identical shape."""

    @abstractmethod
    def mul_scalar(
        self, a: EncryptedVector, scalar: float, pub_ctx: PublicContext
    ) -> EncryptedVector:
        """Homomorphically multiply an encrypted tensor by a plaintext scalar."""

    def mul_plain(
        self, a: EncryptedVector, mask: np.ndarray, pub_ctx: PublicContext
    ) -> EncryptedVector:
        """Element-wise homomorphic multiplication by a plaintext tensor of matching shape."""
        raise NotImplementedError(f"{self.__class__.__name__} does not implement mul_plain().")

    @abstractmethod
    def decrypt_tensor_from_key_bytes(
        self, ct: EncryptedVector, secret_bytes: bytes, pub_ctx: PublicContext
    ) -> np.ndarray:
        """Decrypt a single EncryptedVector using raw serialized secret key bytes."""

    def decrypt_batch_from_key_bytes(
        self,
        cts: Sequence[EncryptedVector],
        secret_bytes: bytes,
        pub_ctx: PublicContext,
    ) -> list[np.ndarray]:
        """Decrypt a batch of EncryptedVectors using reconstructed secret key bytes."""
        return [self.decrypt_tensor_from_key_bytes(ct, secret_bytes, pub_ctx) for ct in cts]

    def sum_vectors(
        self, vectors: Sequence[EncryptedVector], pub_ctx: PublicContext
    ) -> EncryptedVector:
        """Homomorphically sum a non-empty sequence of encrypted vectors."""
        if not vectors:
            raise ValueError("Cannot sum an empty sequence of encrypted vectors.")
        acc = vectors[0]
        for vec in vectors[1:]:
            acc = self.add(acc, vec, pub_ctx)
        return acc

    def weighted_sum(
        self,
        vectors: Sequence[EncryptedVector],
        weights: Sequence[float],
        pub_ctx: PublicContext,
    ) -> EncryptedVector:
        """Compute homomorphic weighted linear combination sum_i w_i * v_i."""
        if len(vectors) != len(weights) or not vectors:
            raise ValueError("vectors and weights must be non-empty and equal length.")

        terms: list[EncryptedVector] = []
        for vec, w in zip(vectors, weights):
            if abs(float(w)) < 1e-12:
                continue
            terms.append(self.mul_scalar(vec, float(w), pub_ctx))

        if not terms:
            zeros = np.zeros(vectors[0].shape, dtype=np.float32)
            return self.encrypt_tensor(zeros, pub_ctx)

        return self.sum_vectors(terms, pub_ctx)

    def decrypt_batch_with_gate(
        self,
        cts: Sequence[EncryptedVector],
        pub_ctx: PublicContext,
        gate: DecryptionGate | None,
        manifest: AggregationManifest,
        direct_secret: SecretKeyMaterial | None = None,
        verify_aggregate_fn: Callable[[], str] | None = None,
    ) -> list[np.ndarray]:
        """Decrypt a batch through the Shamir DecryptionGate (or direct key if SSS disabled)."""
        if not cts:
            return []

        if gate is None:
            if direct_secret is None:
                raise ValueError("Either gate or direct_secret must be provided for decryption.")
            return self.decrypt_batch_from_key_bytes(cts, direct_secret.serialized, pub_ctx)

        actual_digest = compute_vectors_digest(cts)
        return gate.run_with_reconstructed_key(
            manifest,
            lambda key_bytes: self.decrypt_batch_from_key_bytes(cts, key_bytes, pub_ctx),
            actual_aggregate_digest=actual_digest,
            verify_aggregate_fn=verify_aggregate_fn,
        )
