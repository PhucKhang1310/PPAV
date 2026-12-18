"""CKKS SIMD-packed Homomorphic Encryption backend powered by TenSEAL.

Packs up to `poly_modulus_degree // 2` real-valued activation elements into a
single ciphertext (e.g., 4,096 floats per ciphertext for N = 8192), drastically
reducing communication volume and runtime compared to scalar Paillier.
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np

from .base import ActivationCryptoBackend, EncryptedVector, PublicContext, SecretKeyMaterial


def _import_tenseal() -> Any:
    try:
        import tenseal as ts
    except ImportError as exc:
        raise ImportError(
            "CKKSBackend requires 'tenseal'. Install via `pip install tenseal` (Python 3.11+)."
        ) from exc
    return ts


def _ckks_digest_and_size(chunks: Sequence[Any]) -> tuple[str, int]:
    """Serialize CKKSVector chunks to measure exact wire bytes and SHA-256 digest."""
    hasher = hashlib.sha256()
    total_bytes = 0
    for chunk in chunks:
        raw = chunk.serialize()
        total_bytes += len(raw)
        hasher.update(raw)
    return hasher.hexdigest(), total_bytes


class CKKSBackend(ActivationCryptoBackend):
    """SIMD-packed approximate real-number CKKS backend via TenSEAL."""

    scheme = "ckks"

    def __init__(
        self,
        poly_modulus_degree: int = 8192,
        coeff_mod_bit_sizes: Sequence[int] = (60, 40, 40, 60),
        global_scale_bits: int = 40,
    ) -> None:
        self.poly_modulus_degree = int(poly_modulus_degree)
        self.coeff_mod_bit_sizes = [int(b) for b in coeff_mod_bit_sizes]
        self.global_scale_bits = int(global_scale_bits)
        self.slot_count = self.poly_modulus_degree // 2

    def keygen(self) -> tuple[PublicContext, SecretKeyMaterial]:
        ts = _import_tenseal()
        full_ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=self.poly_modulus_degree,
            coeff_mod_bit_sizes=self.coeff_mod_bit_sizes,
        )
        full_ctx.global_scale = 2**self.global_scale_bits

        # Serialize full context (including secret key) for Shamir splitting
        secret_bytes = full_ctx.serialize(
            save_public_key=True,
            save_secret_key=True,
            save_galois_keys=False,
            save_relin_keys=False,
        )

        # Serialize public-only context for UAVs and untrusted Aggregation Server
        public_bytes = full_ctx.serialize(
            save_public_key=True,
            save_secret_key=False,
            save_galois_keys=False,
            save_relin_keys=False,
        )
        pub_ctx_obj = ts.context_from(public_bytes)
        if pub_ctx_obj.is_private():
            raise RuntimeError("Public TenSEAL context unexpectedly retained secret key!")

        pub_ctx = PublicContext(
            scheme=self.scheme,
            raw=pub_ctx_obj,
            metadata={
                "poly_modulus_degree": self.poly_modulus_degree,
                "slot_count": self.slot_count,
                "global_scale_bits": self.global_scale_bits,
                "public_context_bytes": len(public_bytes),
            },
        )
        sec = SecretKeyMaterial(scheme=self.scheme, serialized=secret_bytes, raw=None)
        return pub_ctx, sec

    def encrypt_tensor(self, tensor: np.ndarray, pub_ctx: PublicContext) -> EncryptedVector:
        ts = _import_tenseal()
        arr = np.asarray(tensor, dtype=np.float64)
        flat = arr.reshape(-1)
        ctx = pub_ctx.raw

        chunks: list[Any] = []
        chunk_lengths: list[int] = []
        for start in range(0, len(flat), self.slot_count):
            sub = flat[start : start + self.slot_count]
            chunks.append(ts.ckks_vector(ctx, sub.tolist()))
            chunk_lengths.append(len(sub))

        if not chunks:
            chunks.append(ts.ckks_vector(ctx, [0.0]))
            chunk_lengths.append(0)

        digest, size_bytes = _ckks_digest_and_size(chunks)
        return EncryptedVector(
            scheme=self.scheme,
            shape=tuple(arr.shape),
            num_elements=int(flat.size),
            payload={"chunks": chunks, "chunk_lengths": chunk_lengths},
            size_bytes=size_bytes,
            digest=digest,
        )

    def add(
        self, a: EncryptedVector, b: EncryptedVector, pub_ctx: PublicContext
    ) -> EncryptedVector:
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
        chunks_a = a.payload["chunks"]
        chunks_b = b.payload["chunks"]
        res_chunks = [ca + cb for ca, cb in zip(chunks_a, chunks_b)]
        digest, size_bytes = _ckks_digest_and_size(res_chunks)
        return EncryptedVector(
            scheme=self.scheme,
            shape=a.shape,
            num_elements=a.num_elements,
            payload={"chunks": res_chunks, "chunk_lengths": list(a.payload["chunk_lengths"])},
            size_bytes=size_bytes,
            digest=digest,
        )

    def mul_scalar(
        self, a: EncryptedVector, scalar: float, pub_ctx: PublicContext
    ) -> EncryptedVector:
        ts = _import_tenseal()
        s = float(scalar)
        if abs(s) < 1e-12:
            # Guard against TenSEAL transparent-ciphertext error when multiplying by 0.0
            ctx = pub_ctx.raw
            zero_chunks = [
                ts.ckks_vector(ctx, [0.0] * max(length, 1))
                for length in a.payload["chunk_lengths"]
            ]
            digest, size_bytes = _ckks_digest_and_size(zero_chunks)
            return EncryptedVector(
                scheme=self.scheme,
                shape=a.shape,
                num_elements=a.num_elements,
                payload={"chunks": zero_chunks, "chunk_lengths": list(a.payload["chunk_lengths"])},
                size_bytes=size_bytes,
                digest=digest,
            )

        res_chunks = [c * s for c in a.payload["chunks"]]
        digest, size_bytes = _ckks_digest_and_size(res_chunks)
        return EncryptedVector(
            scheme=self.scheme,
            shape=a.shape,
            num_elements=a.num_elements,
            payload={"chunks": res_chunks, "chunk_lengths": list(a.payload["chunk_lengths"])},
            size_bytes=size_bytes,
            digest=digest,
        )

    def mul_plain(
        self, a: EncryptedVector, mask: np.ndarray, pub_ctx: PublicContext
    ) -> EncryptedVector:
        ts = _import_tenseal()
        flat_mask = np.asarray(mask, dtype=np.float64).reshape(-1)
        if flat_mask.size != a.num_elements:
            raise ValueError(
                f"Plaintext mask size ({flat_mask.size}) != ciphertext elements ({a.num_elements})"
            )
        ctx = pub_ctx.raw
        res_chunks: list[Any] = []
        cursor = 0
        for chunk, length in zip(a.payload["chunks"], a.payload["chunk_lengths"]):
            sub = flat_mask[cursor : cursor + length]
            cursor += length
            if length == 0 or float(np.max(np.abs(sub))) < 1e-12:
                # Guard against TenSEAL transparent-ciphertext error when multiplying by all zeros
                res_chunks.append(ts.ckks_vector(ctx, [0.0] * max(length, 1)))
            else:
                res_chunks.append(chunk * sub.tolist())
        digest, size_bytes = _ckks_digest_and_size(res_chunks)
        return EncryptedVector(
            scheme=self.scheme,
            shape=a.shape,
            num_elements=a.num_elements,
            payload={"chunks": res_chunks, "chunk_lengths": list(a.payload["chunk_lengths"])},
            size_bytes=size_bytes,
            digest=digest,
        )

    def decrypt_tensor_from_key_bytes(
        self, ct: EncryptedVector, secret_bytes: bytes, pub_ctx: PublicContext
    ) -> np.ndarray:
        return self.decrypt_batch_from_key_bytes([ct], secret_bytes, pub_ctx)[0]

    def decrypt_batch_from_key_bytes(
        self,
        cts: Sequence[EncryptedVector],
        secret_bytes: bytes,
        pub_ctx: PublicContext,
    ) -> list[np.ndarray]:
        ts = _import_tenseal()
        sec_ctx = ts.context_from(secret_bytes)

        outputs: list[np.ndarray] = []
        for ct in cts:
            parts: list[np.ndarray] = []
            for chunk, length in zip(ct.payload["chunks"], ct.payload["chunk_lengths"]):
                if length == 0:
                    continue
                # Link serialized ciphertext to the reconstructed private context
                linked = ts.ckks_vector_from(sec_ctx, chunk.serialize())
                decrypted = linked.decrypt()
                parts.append(np.asarray(decrypted[:length], dtype=np.float32))
            if parts:
                flat = np.concatenate(parts, axis=0)
            else:
                flat = np.zeros((0,), dtype=np.float32)
            outputs.append(flat.reshape(ct.shape))
        return outputs
