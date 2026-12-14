"""Shamir's (t, n) Secret Sharing over GF(P) for arbitrary byte payloads.

Uses the 13th Mersenne prime P = 2^521 - 1 so that 64-byte (512-bit) chunks fit
strictly below P with fast exact modular arithmetic in Python.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from typing import Sequence

# 13th Mersenne prime: 2^521 - 1 (521 bits > 512 bits per 64-byte chunk)
DEFAULT_PRIME: int = (1 << 521) - 1
CHUNK_BYTES: int = 64


class ShamirError(Exception):
    """Base error for Shamir's Secret Sharing operations."""


class ShareVerificationError(ShamirError):
    """Raised when reconstructed secret fails integrity verification."""


@dataclass(frozen=True)
class ShamirShare:
    """Single participant share produced by Shamir's (t, n) secret sharing."""

    index: int
    chunks: tuple[int, ...]
    secret_len: int
    threshold: int
    num_shares: int
    prime: int = DEFAULT_PRIME
    commitment: str = ""


def _eval_poly(coeffs: Sequence[int], x: int, prime: int) -> int:
    """Evaluate polynomial c[0] + c[1]*x + ... mod prime using Horner's method."""
    acc = 0
    for coeff in reversed(coeffs):
        acc = (acc * x + coeff) % prime
    return acc


def split_secret(
    secret: bytes,
    threshold: int,
    num_shares: int,
    prime: int = DEFAULT_PRIME,
) -> list[ShamirShare]:
    """Split arbitrary secret bytes into `num_shares` shares with quorum `threshold`."""
    if not isinstance(secret, (bytes, bytearray)):
        raise TypeError("secret must be bytes or bytearray")
    secret_bytes = bytes(secret)
    if num_shares < 1:
        raise ValueError("num_shares must be >= 1")
    if not (1 <= threshold <= num_shares):
        raise ValueError(f"threshold ({threshold}) must be in [1, num_shares ({num_shares})]")

    max_chunk_int = (1 << (CHUNK_BYTES * 8)) - 1
    if prime <= max_chunk_int:
        raise ValueError("prime must exceed 2^(CHUNK_BYTES * 8) - 1")

    commitment = hashlib.sha256(secret_bytes).hexdigest()

    # Split secret into 64-byte big-endian chunks (handle empty secret safely)
    if len(secret_bytes) == 0:
        chunk_ints = [0]
    else:
        chunk_ints = []
        for offset in range(0, len(secret_bytes), CHUNK_BYTES):
            chunk = secret_bytes[offset : offset + CHUNK_BYTES]
            chunk_ints.append(int.from_bytes(chunk, byteorder="big"))

    per_share_chunks: list[list[int]] = [[] for _ in range(num_shares)]

    for chunk_val in chunk_ints:
        # Random polynomial f(x) = chunk_val + a_1 x + ... + a_{t-1} x^{t-1} mod prime
        coeffs = [chunk_val] + [secrets.randbelow(prime - 1) + 1 for _ in range(threshold - 1)]
        for i in range(1, num_shares + 1):
            per_share_chunks[i - 1].append(_eval_poly(coeffs, i, prime))

    return [
        ShamirShare(
            index=i,
            chunks=tuple(per_share_chunks[i - 1]),
            secret_len=len(secret_bytes),
            threshold=threshold,
            num_shares=num_shares,
            prime=prime,
            commitment=commitment,
        )
        for i in range(1, num_shares + 1)
    ]


def reconstruct_secret(
    shares: Sequence[ShamirShare],
    verify_commitment: bool = True,
) -> bytes:
    """Reconstruct secret bytes from >= threshold valid Shamir shares."""
    if not shares:
        raise ShamirError("At least one share is required for reconstruction.")

    first = shares[0]
    prime = first.prime
    secret_len = first.secret_len
    threshold = first.threshold
    num_chunks = len(first.chunks)
    commitment = first.commitment

    if len(shares) < threshold:
        raise ShamirError(
            f"Insufficient shares: received {len(shares)}, threshold is {threshold}."
        )

    # Use the first `threshold` distinct shares
    seen_indices: set[int] = set()
    selected: list[ShamirShare] = []
    for share in shares:
        if share.index in seen_indices:
            raise ShamirError(f"Duplicate share index detected: {share.index}")
        if share.prime != prime or share.secret_len != secret_len or len(share.chunks) != num_chunks:
            raise ShamirError("Inconsistent share metadata across provided shares.")
        if share.commitment != commitment:
            raise ShareVerificationError("Share commitment mismatch across provided shares.")
        seen_indices.add(share.index)
        selected.append(share)
        if len(selected) == threshold:
            break

    xs = [s.index for s in selected]

    # Precompute Lagrange basis coefficients l_i(0) mod prime
    lagrange_weights: list[int] = []
    for i, x_i in enumerate(xs):
        num = 1
        den = 1
        for j, x_j in enumerate(xs):
            if i == j:
                continue
            num = (num * (-x_j)) % prime
            den = (den * (x_i - x_j)) % prime
        weight = (num * pow(den, -1, prime)) % prime
        lagrange_weights.append(weight)

    if secret_len == 0:
        recovered = b""
    else:
        out_parts: list[bytes] = []
        remaining = secret_len
        for c_idx in range(num_chunks):
            val = 0
            for share, weight in zip(selected, lagrange_weights):
                val = (val + share.chunks[c_idx] * weight) % prime
            expected_len = min(CHUNK_BYTES, remaining)
            try:
                out_parts.append(val.to_bytes(expected_len, byteorder="big"))
            except OverflowError as exc:
                raise ShareVerificationError(
                    "Reconstructed chunk overflowed expected byte width (corrupted shares)."
                ) from exc
            remaining -= expected_len
        recovered = b"".join(out_parts)

    if verify_commitment and commitment:
        actual = hashlib.sha256(recovered).hexdigest()
        if actual != commitment:
            raise ShareVerificationError(
                "Reconstructed secret failed SHA-256 commitment verification "
                "(corrupted or forged share detected)."
            )

    return recovered
