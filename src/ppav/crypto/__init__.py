"""Switchable activation-layer encryption backends (Plaintext, Paillier, CKKS)."""

from .base import (
    ActivationCryptoBackend,
    EncryptedVector,
    PublicContext,
    SecretKeyMaterial,
)
from .ckks_backend import CKKSBackend
from .paillier_backend import PaillierBackend
from .plaintext import PlaintextBackend
from .registry import build_crypto_backend, build_decryption_gate
from .secagg_backend import SecAggBackend

__all__ = [
    "ActivationCryptoBackend",
    "CKKSBackend",
    "EncryptedVector",
    "PaillierBackend",
    "PlaintextBackend",
    "PublicContext",
    "SecAggBackend",
    "SecretKeyMaterial",
    "build_crypto_backend",
    "build_decryption_gate",
]
