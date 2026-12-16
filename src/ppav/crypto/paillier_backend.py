"""Paillier Partially Homomorphic Encryption backend (python-paillier / phe).

Supports both:
- Standard Shamir key_split mode (private key (n, p, q) split across custodians)
- True threshold_partial mode (custodians compute partial decryptions locally
  without ever assembling the full Paillier private key in one place).
"""

from __future__ import annotations

import atexit
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from typing import Any, Callable, Sequence

import numpy as np

from ppav.shamir.custodian import AggregationManifest, DecryptionGate

from .base import (
    ActivationCryptoBackend,
    EncryptedVector,
    PublicContext,
    SecretKeyMaterial,
    compute_vectors_digest,
)


def _encrypt_chunk(args: tuple[int, list[float], float]) -> list[tuple[int, int]]:
    """Worker helper for multiprocessing Paillier encryption (picklable integers only)."""
    n, values, precision = args
    paillier = _import_phe()
    pub_key = paillier.PaillierPublicKey(n=n)
    out: list[tuple[int, int]] = []
    for val in values:
        enc = pub_key.encrypt(val, precision=precision)
        out.append((int(enc.ciphertext(be_secure=False)), int(enc.exponent)))
    return out


def _import_phe() -> Any:
    try:
        from phe import paillier
    except ImportError as exc:
        raise ImportError(
            "PaillierBackend requires 'phe' (python-paillier). Install via `pip install phe`."
        ) from exc
    return paillier


def _paillier_digest_and_size(cts: Sequence[Any], n_bits: int) -> tuple[str, int]:
    """Compute SHA-256 digest and exact fixed-width serialized byte size."""
    # Fixed-width ciphertext representation in Z_{n^2}: ceil(2 * n_bits / 8) bytes + 4-byte exponent
    ct_byte_width = (2 * n_bits + 7) // 8
    hasher = hashlib.sha256()
    for enc in cts:
        raw_int = int(enc.ciphertext(be_secure=False))
        hasher.update(raw_int.to_bytes(ct_byte_width, byteorder="big"))
        hasher.update(int(enc.exponent).to_bytes(4, byteorder="big", signed=True))
    total_bytes = len(cts) * (ct_byte_width + 4)
    return hasher.hexdigest(), total_bytes


class PaillierBackend(ActivationCryptoBackend):
    """Element-wise Paillier PHE backend with fixed-point float encoding."""

    scheme = "paillier"

    def __init__(
        self,
        key_size: int = 2048,
        precision_bits: int = 16,
        num_workers: int = 0,
    ) -> None:
        self.key_size = int(key_size)
        self.precision_bits = int(precision_bits)
        self.precision = 2.0 ** (-self.precision_bits)
        self.num_workers = max(int(num_workers), 0)
        self._executor: ProcessPoolExecutor | None = None

    def _get_executor(self) -> ProcessPoolExecutor | None:
        if self.num_workers <= 1:
            return None
        if self._executor is None:
            self._executor = ProcessPoolExecutor(max_workers=self.num_workers)
            atexit.register(self._executor.shutdown, wait=False)
        return self._executor

    def keygen(self) -> tuple[PublicContext, SecretKeyMaterial]:
        paillier = _import_phe()
        pub_key, priv_key = paillier.generate_paillier_keypair(n_length=self.key_size)
        pub_ctx = PublicContext(
            scheme=self.scheme,
            raw=pub_key,
            metadata={
                "key_size": self.key_size,
                "precision_bits": self.precision_bits,
                "n_bits": pub_key.n.bit_length(),
            },
        )
        serialized = json.dumps(
            {
                "n": str(pub_key.n),
                "p": str(priv_key.p),
                "q": str(priv_key.q),
            }
        ).encode("utf-8")
        sec = SecretKeyMaterial(scheme=self.scheme, serialized=serialized, raw=priv_key)
        return pub_ctx, sec

    @staticmethod
    def deserialize_private_key(secret_bytes: bytes) -> tuple[Any, Any]:
        paillier = _import_phe()
        data = json.loads(secret_bytes.decode("utf-8"))
        n = int(data["n"])
        p = int(data["p"])
        q = int(data["q"])
        pub_key = paillier.PaillierPublicKey(n=n)
        priv_key = paillier.PaillierPrivateKey(public_key=pub_key, p=p, q=q)
        return pub_key, priv_key

    def encrypt_tensor(self, tensor: np.ndarray, pub_ctx: PublicContext) -> EncryptedVector:
        arr = np.asarray(tensor, dtype=np.float64)
        flat = arr.reshape(-1)
        pub_key = pub_ctx.raw
        if self.num_workers > 1 and flat.size >= self.num_workers * 16:
            paillier = _import_phe()
            values = flat.tolist()
            n_chunks = self.num_workers
            chunk_size = (len(values) + n_chunks - 1) // n_chunks
            tasks = [
                (pub_key.n, values[i : i + chunk_size], self.precision)
                for i in range(0, len(values), chunk_size)
            ]
            pool = self._get_executor()
            assert pool is not None
            chunks = list(pool.map(_encrypt_chunk, tasks))
            cts = [
                paillier.EncryptedNumber(pub_key, raw_ct, exp)
                for chunk in chunks
                for raw_ct, exp in chunk
            ]
        else:
            cts = [pub_key.encrypt(float(val), precision=self.precision) for val in flat]
        digest, size_bytes = _paillier_digest_and_size(cts, pub_ctx.metadata["n_bits"])
        return EncryptedVector(
            scheme=self.scheme,
            shape=tuple(arr.shape),
            num_elements=int(flat.size),
            payload=cts,
            size_bytes=size_bytes,
            digest=digest,
        )

    def add(
        self, a: EncryptedVector, b: EncryptedVector, pub_ctx: PublicContext
    ) -> EncryptedVector:
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
        res_cts = [ca + cb for ca, cb in zip(a.payload, b.payload)]
        digest, size_bytes = _paillier_digest_and_size(res_cts, pub_ctx.metadata["n_bits"])
        return EncryptedVector(
            scheme=self.scheme,
            shape=a.shape,
            num_elements=a.num_elements,
            payload=res_cts,
            size_bytes=size_bytes,
            digest=digest,
        )

    def mul_scalar(
        self, a: EncryptedVector, scalar: float, pub_ctx: PublicContext
    ) -> EncryptedVector:
        # Quantize scalar to preserve controlled fixed-point precision
        quantized = round(float(scalar) * (1 << self.precision_bits)) / float(
            1 << self.precision_bits
        )
        res_cts = [ca * quantized for ca in a.payload]
        digest, size_bytes = _paillier_digest_and_size(res_cts, pub_ctx.metadata["n_bits"])
        return EncryptedVector(
            scheme=self.scheme,
            shape=a.shape,
            num_elements=a.num_elements,
            payload=res_cts,
            size_bytes=size_bytes,
            digest=digest,
        )

    def decrypt_tensor_from_key_bytes(
        self, ct: EncryptedVector, secret_bytes: bytes, pub_ctx: PublicContext
    ) -> np.ndarray:
        _, priv_key = self.deserialize_private_key(secret_bytes)
        vals = [float(priv_key.decrypt(num)) for num in ct.payload]
        return np.asarray(vals, dtype=np.float32).reshape(ct.shape)

    def decrypt_batch_from_key_bytes(
        self,
        cts: Sequence[EncryptedVector],
        secret_bytes: bytes,
        pub_ctx: PublicContext,
    ) -> list[np.ndarray]:
        _, priv_key = self.deserialize_private_key(secret_bytes)
        outputs: list[np.ndarray] = []
        for ct in cts:
            vals = [float(priv_key.decrypt(num)) for num in ct.payload]
            outputs.append(np.asarray(vals, dtype=np.float32).reshape(ct.shape))
        return outputs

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

        if gate is not None and gate.mode == "threshold_partial":
            actual_digest = compute_vectors_digest(cts)
            # Flatten all ciphertexts across the batch so custodians verify manifest once
            flat_cts: list[Any] = []
            lengths: list[int] = []
            for ct in cts:
                flat_cts.extend(ct.payload)
                lengths.append(len(ct.payload))

            flat_vals = gate.threshold_decrypt_paillier_numbers(
                flat_cts,
                pub_key=pub_ctx.raw,
                manifest=manifest,
                num_workers=self.num_workers,
                executor=self._get_executor(),
                actual_aggregate_digest=actual_digest,
                verify_aggregate_fn=verify_aggregate_fn,
            )

            outputs: list[np.ndarray] = []
            cursor = 0
            for ct, length in zip(cts, lengths):
                chunk = flat_vals[cursor : cursor + length]
                outputs.append(np.asarray(chunk, dtype=np.float32).reshape(ct.shape))
                cursor += length
            return outputs

        return super().decrypt_batch_with_gate(
            cts,
            pub_ctx,
            gate,
            manifest,
            direct_secret,
            verify_aggregate_fn=verify_aggregate_fn,
        )
