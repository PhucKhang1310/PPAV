"""Pairwise-masked Secure Aggregation (Bonawitz et al. style) baseline backend.

Each participating client masks its quantized fixed-point activation statistics using
pairwise PRG masks derived from shared pairwise seeds over Z_{2^64}:
    y_i = q(x_i) + sum_{j > i} PRG(s_{i,j}, tag) - sum_{j < i} PRG(s_{j,i}, tag)  (mod 2^64)
Every individual upload is computationally indistinguishable from uniform random bytes,
while summing across the full cohort cancels all pairwise masks exactly to zero.
"""

from __future__ import annotations

import hashlib
import secrets
from typing import Sequence

import numpy as np

from ppav.shamir.custodian import AggregationManifest, DecryptionGate, digest_bytes

from .base import ActivationCryptoBackend, EncryptedVector, PublicContext, SecretKeyMaterial


def _derive_pairwise_mask_u64(
    session_seed: bytes,
    cid_low: str,
    cid_high: str,
    tag: str,
    num_elements: int,
) -> np.ndarray:
    """Derive a deterministic pseudorandom uint64 mask vector for pair (cid_low, cid_high)."""
    h = hashlib.sha256()
    h.update(session_seed)
    h.update(b"|")
    h.update(cid_low.encode("utf-8"))
    h.update(b"|")
    h.update(cid_high.encode("utf-8"))
    h.update(b"|")
    h.update(tag.encode("utf-8"))
    seed_u32 = np.frombuffer(h.digest(), dtype=np.uint32)
    rng = np.random.default_rng(seed_u32)
    return np.frombuffer(rng.bytes(num_elements * 8), dtype=np.uint64).copy()


class SecAggBackend(ActivationCryptoBackend):
    """Mask-based Secure Aggregation over Z_{2^64} fixed-point arithmetic."""

    scheme = "secagg"

    def __init__(self, precision_bits: int = 24) -> None:
        self.precision_bits = int(precision_bits)
        self.scale = float(1 << self.precision_bits)

    def keygen(self) -> tuple[PublicContext, SecretKeyMaterial]:
        session_seed = secrets.token_bytes(32)
        pub = PublicContext(
            scheme=self.scheme,
            raw={"session_seed": session_seed},
            metadata={
                "dtype": "uint64",
                "precision_bits": self.precision_bits,
                "field_bits": 64,
                "client_ids": [],
            },
        )
        sec = SecretKeyMaterial(scheme=self.scheme, serialized=session_seed, raw=None)
        return pub, sec

    def encrypt_tensor(self, tensor: np.ndarray, pub_ctx: PublicContext) -> EncryptedVector:
        arr = np.asarray(tensor, dtype=np.float64)
        quant = np.rint(arr * self.scale).astype(np.int64).view(np.uint64)
        raw_bytes = quant.tobytes()
        return EncryptedVector(
            scheme=self.scheme,
            shape=tuple(arr.shape),
            num_elements=int(arr.size),
            payload=quant,
            size_bytes=len(raw_bytes),
            digest=digest_bytes(raw_bytes),
        )

    def encrypt_tensor_for_client(
        self,
        tensor: np.ndarray,
        pub_ctx: PublicContext,
        client_id: str,
        tag: str,
    ) -> EncryptedVector:
        arr = np.asarray(tensor, dtype=np.float64)
        quant_flat = np.rint(arr.reshape(-1) * self.scale).astype(np.int64).view(np.uint64).copy()

        client_ids: list[str] = list(pub_ctx.metadata.get("client_ids", []))
        session_seed: bytes = pub_ctx.raw["session_seed"]
        num_elements = int(quant_flat.size)

        with np.errstate(over="ignore"):
            for other_id in client_ids:
                if other_id == client_id:
                    continue
                if client_id < other_id:
                    mask = _derive_pairwise_mask_u64(
                        session_seed, client_id, other_id, tag, num_elements
                    )
                    quant_flat = np.add(quant_flat, mask, dtype=np.uint64)
                else:
                    mask = _derive_pairwise_mask_u64(
                        session_seed, other_id, client_id, tag, num_elements
                    )
                    quant_flat = np.subtract(quant_flat, mask, dtype=np.uint64)

        masked = quant_flat.reshape(arr.shape)
        raw_bytes = masked.tobytes()
        return EncryptedVector(
            scheme=self.scheme,
            shape=tuple(arr.shape),
            num_elements=num_elements,
            payload=masked,
            size_bytes=len(raw_bytes),
            digest=digest_bytes(raw_bytes),
        )

    def add(
        self, a: EncryptedVector, b: EncryptedVector, pub_ctx: PublicContext
    ) -> EncryptedVector:
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
        with np.errstate(over="ignore"):
            res = np.add(a.payload, b.payload, dtype=np.uint64)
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
        raise NotImplementedError(
            "SecAggBackend supports additive aggregation only (class_proto), not scalar multiplication."
        )

    def decrypt_tensor_from_key_bytes(
        self, ct: EncryptedVector, secret_bytes: bytes, pub_ctx: PublicContext
    ) -> np.ndarray:
        signed = np.asarray(ct.payload, dtype=np.uint64).view(np.int64)
        return (signed.astype(np.float64) / self.scale).astype(np.float32).reshape(ct.shape)

    def decrypt_batch_with_gate(
        self,
        cts: Sequence[EncryptedVector],
        pub_ctx: PublicContext,
        gate: DecryptionGate | None,
        manifest: AggregationManifest,
        direct_secret: SecretKeyMaterial | None = None,
    ) -> list[np.ndarray]:
        if not cts:
            return []
        if gate is not None:
            # Verify custodian quorum/attestation policy on the masked aggregate manifest
            gate.authorize_and_reconstruct_key(manifest)
        return [self.decrypt_tensor_from_key_bytes(ct, b"", pub_ctx) for ct in cts]
