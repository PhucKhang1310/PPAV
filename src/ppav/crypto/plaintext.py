"""Plaintext no-op crypto backend used as the Ampere accuracy/overhead baseline."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from ppav.shamir.custodian import AggregationManifest, DecryptionGate, digest_bytes

from .base import (
    ActivationCryptoBackend,
    EncryptedVector,
    PublicContext,
    SecretKeyMaterial,
    compute_vectors_digest,
)


class PlaintextBackend(ActivationCryptoBackend):
    """Unencrypted FP32 pass-through backend conforming to ActivationCryptoBackend."""

    scheme = "none"

    def keygen(self) -> tuple[PublicContext, SecretKeyMaterial]:
        pub = PublicContext(scheme=self.scheme, raw=None, metadata={"dtype": "float32"})
        sec = SecretKeyMaterial(scheme=self.scheme, serialized=b"plaintext-noop-key", raw=None)
        return pub, sec

    def encrypt_tensor(self, tensor: np.ndarray, pub_ctx: PublicContext) -> EncryptedVector:
        arr = np.asarray(tensor, dtype=np.float32).copy()
        raw_bytes = arr.tobytes()
        return EncryptedVector(
            scheme=self.scheme,
            shape=tuple(arr.shape),
            num_elements=int(arr.size),
            payload=arr,
            size_bytes=len(raw_bytes),
            digest=digest_bytes(raw_bytes),
        )

    def add(
        self, a: EncryptedVector, b: EncryptedVector, pub_ctx: PublicContext
    ) -> EncryptedVector:
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
        res = (a.payload + b.payload).astype(np.float32, copy=False)
        raw_bytes = res.tobytes()
        return EncryptedVector(
            scheme=self.scheme,
            shape=a.shape,
            num_elements=a.num_elements,
            payload=res,
            size_bytes=len(raw_bytes),
            digest=digest_bytes(raw_bytes),
        )

    def mul_scalar(
        self, a: EncryptedVector, scalar: float, pub_ctx: PublicContext
    ) -> EncryptedVector:
        res = (a.payload * float(scalar)).astype(np.float32, copy=False)
        raw_bytes = res.tobytes()
        return EncryptedVector(
            scheme=self.scheme,
            shape=a.shape,
            num_elements=a.num_elements,
            payload=res,
            size_bytes=len(raw_bytes),
            digest=digest_bytes(raw_bytes),
        )

    def mul_plain(
        self, a: EncryptedVector, mask: np.ndarray, pub_ctx: PublicContext
    ) -> EncryptedVector:
        m = np.asarray(mask, dtype=np.float32).reshape(a.shape)
        res = (a.payload * m).astype(np.float32, copy=False)
        raw_bytes = res.tobytes()
        return EncryptedVector(
            scheme=self.scheme,
            shape=a.shape,
            num_elements=a.num_elements,
            payload=res,
            size_bytes=len(raw_bytes),
            digest=digest_bytes(raw_bytes),
        )

    def decrypt_tensor_from_key_bytes(
        self, ct: EncryptedVector, secret_bytes: bytes, pub_ctx: PublicContext
    ) -> np.ndarray:
        return np.asarray(ct.payload, dtype=np.float32).reshape(ct.shape).copy()

    def decrypt_batch_with_gate(
        self,
        cts: Sequence[EncryptedVector],
        pub_ctx: PublicContext,
        gate: DecryptionGate | None,
        manifest: AggregationManifest,
        direct_secret: SecretKeyMaterial | None = None,
        verify_aggregate_fn: Callable[[], str] | None = None,
    ) -> list[np.ndarray]:
        if not cts:
            return []
        if gate is not None:
            # Still verify custodian quorum/policy and ciphertext binding on plaintext baseline
            actual_digest = compute_vectors_digest(cts)
            gate.authorize_and_reconstruct_key(
                manifest,
                actual_aggregate_digest=actual_digest,
                verify_aggregate_fn=verify_aggregate_fn,
            )
        return [np.asarray(ct.payload, dtype=np.float32).reshape(ct.shape).copy() for ct in cts]
