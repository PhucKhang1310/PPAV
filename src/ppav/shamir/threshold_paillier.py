"""True Threshold Paillier decryption using Shamir integer shares.

Allows `threshold` of `num_shares` custodians to compute partial decryptions
`c_i = c^(Delta * s_i) mod n^2` without ever reconstructing the full Paillier
private key in one place.

Directly interoperable with `phe.paillier` ciphertexts (which use g = n + 1).
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class ThresholdPaillierShare:
    """Single custodian's Shamir share of the Paillier decryption exponent d."""

    index: int
    value: int
    n: int
    delta: int
    threshold: int
    num_shares: int


@dataclass(frozen=True)
class PartialDecryption:
    """Partial decryption produced by one custodian for a single ciphertext."""

    index: int
    value: int


def split_paillier_private_key(
    n: int,
    p: int,
    q: int,
    threshold: int,
    num_shares: int,
) -> list[ThresholdPaillierShare]:
    """Split a Paillier private key (p, q) into (threshold, num_shares) integer shares.

    Constructs d in [1, n*lambda) such that:
        d == 0 (mod lambda)
        d == 1 (mod n)
    where lambda = lcm(p - 1, q - 1), then evaluates a random degree-(t-1)
    polynomial over Z_{n*lambda} at x = 1..num_shares.
    """
    if p * q != n:
        raise ValueError("Invalid Paillier key factors: p * q != n")
    if not (1 <= threshold <= num_shares):
        raise ValueError(f"threshold ({threshold}) must be in [1, num_shares ({num_shares})]")

    lam = math.lcm(p - 1, q - 1)
    if math.gcd(n, lam) != 1:
        raise ValueError("Paillier modulus must satisfy gcd(n, lcm(p-1, q-1)) == 1")

    delta = math.factorial(num_shares)
    if math.gcd(delta, n) != 1:
        raise ValueError("num_shares! must be coprime to Paillier modulus n")

    # d = lam * (lam^{-1} mod n) satisfies d == 0 (mod lam) and d == 1 (mod n)
    d = (lam * pow(lam, -1, n)) % (n * lam)
    modulus = n * lam

    coeffs = [d] + [secrets.randbelow(modulus) for _ in range(threshold - 1)]

    shares: list[ThresholdPaillierShare] = []
    for idx in range(1, num_shares + 1):
        val = 0
        for coeff in reversed(coeffs):
            val = (val * idx + coeff) % modulus
        shares.append(
            ThresholdPaillierShare(
                index=idx,
                value=val,
                n=n,
                delta=delta,
                threshold=threshold,
                num_shares=num_shares,
            )
        )
    return shares


def partial_decrypt_raw(
    ciphertext_int: int,
    share: ThresholdPaillierShare,
) -> PartialDecryption:
    """Compute partial decryption c_i = c^(Delta * s_i) mod n^2 for one ciphertext."""
    n_sq = share.n * share.n
    exp = share.delta * share.value
    c_i = pow(ciphertext_int, exp, n_sq)
    return PartialDecryption(index=share.index, value=c_i)


def combine_partial_decryptions_raw(
    partials: Sequence[PartialDecryption],
    n: int,
    delta: int,
    threshold: int,
) -> int:
    """Combine >= threshold partial decryptions to recover raw plaintext integer in [0, n)."""
    if len(partials) < threshold:
        raise ValueError(
            f"Insufficient partial decryptions: got {len(partials)}, need {threshold}."
        )

    selected: list[PartialDecryption] = []
    seen: set[int] = set()
    for part in partials:
        if part.index in seen:
            raise ValueError(f"Duplicate custodian index in partial decryptions: {part.index}")
        seen.add(part.index)
        selected.append(part)
        if len(selected) == threshold:
            break

    n_sq = n * n
    xs = [p.index for p in selected]

    c_comb = 1
    for i, part in enumerate(selected):
        x_i = xs[i]
        num = delta
        den = 1
        for j, x_j in enumerate(xs):
            if i == j:
                continue
            num *= -x_j
            den *= x_i - x_j
        if num % den != 0:
            raise RuntimeError("Scaled Lagrange coefficient was not an exact integer.")
        mu_i = num // den

        if mu_i >= 0:
            term = pow(part.value, mu_i, n_sq)
        else:
            inv_val = pow(part.value, -1, n_sq)
            term = pow(inv_val, -mu_i, n_sq)
        c_comb = (c_comb * term) % n_sq

    if (c_comb - 1) % n != 0:
        raise ValueError(
            "Combined partial decryption is invalid (not congruent to 1 mod n). "
            "Check share validity or threshold."
        )

    l_val = (c_comb - 1) // n
    inv_delta_sq = pow((delta * delta) % n, -1, n)
    return (l_val * inv_delta_sq) % n


def combine_and_decode_phe(
    partials: Sequence[PartialDecryption],
    pub_key: Any,
    exponent: int,
    delta: int,
    threshold: int,
) -> float:
    """Combine partial decryptions and decode using phe's exact EncodedNumber convention."""
    from phe.encoding import EncodedNumber

    raw_x = combine_partial_decryptions_raw(partials, n=pub_key.n, delta=delta, threshold=threshold)
    encoded = EncodedNumber(pub_key, raw_x, exponent)
    return float(encoded.decode())
