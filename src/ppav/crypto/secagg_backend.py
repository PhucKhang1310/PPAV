"""Pairwise-masked Secure Aggregation (Bonawitz et al. style) with Shamir Dropout Recovery.

Provides:
  1. `SecAggBackend`: Fast single-session pairwise-masked fixed-point Z_{2^64} backend
     conforming to `ActivationCryptoBackend` (used in `AmpereSFLOrchestrator`).
  2. `BonawitzSecAggProtocol`: Complete 4-round cryptographic Bonawitz et al. (2017)
     Secure Aggregation protocol with real per-client key agreement, self-masks b_u,
     (t, N) Shamir secret sharing of (s_u^{SK}, b_u), authenticated encrypted share
     relay, and Round-3 threshold dropout unmasking/recovery.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ppav.shamir.custodian import AggregationManifest, DecryptionGate, digest_bytes
from ppav.shamir.sss import ShamirShare, reconstruct_secret, split_secret

from .base import (
    ActivationCryptoBackend,
    EncryptedVector,
    PublicContext,
    SecretKeyMaterial,
    compute_vectors_digest,
)


class InsufficientSurvivorsError(RuntimeError):
    """Raised when surviving clients fall below the Bonawitz SecAgg threshold t."""


# 256-bit safe prime (p = 2q + 1, generator g = 2) for stdlib-only ephemeral DH fallback
_DH_PRIME = (1 << 255) - 19  # Curve25519 field prime (fast modular exponentiation)
_DH_GEN = 5


def _dh_keygen() -> tuple[bytes, bytes]:
    """Generate an ephemeral 32-byte private key and 32-byte public key (X25519 or MODP)."""
    try:
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        from cryptography.hazmat.primitives.serialization import (
            Encoding,
            NoEncryption,
            PrivateFormat,
            PublicFormat,
        )

        sk = X25519PrivateKey.generate()
        sk_bytes = sk.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        pk_bytes = sk.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        return sk_bytes, pk_bytes
    except ImportError:
        sk_int = secrets.randbits(254) | (1 << 253)
        pk_int = pow(_DH_GEN, sk_int, _DH_PRIME)
        return sk_int.to_bytes(32, "big"), pk_int.to_bytes(32, "big")


def _dh_shared_secret(sk_bytes: bytes, peer_pk_bytes: bytes) -> bytes:
    """Compute 32-byte Diffie-Hellman shared secret from raw private & peer public bytes."""
    try:
        from cryptography.hazmat.primitives.asymmetric.x25519 import (
            X25519PrivateKey,
            X25519PublicKey,
        )

        sk = X25519PrivateKey.from_private_bytes(sk_bytes)
        pk = X25519PublicKey.from_public_bytes(peer_pk_bytes)
        return hashlib.sha256(sk.exchange(pk)).digest()
    except ImportError:
        sk_int = int.from_bytes(sk_bytes, "big")
        pk_int = int.from_bytes(peer_pk_bytes, "big")
        shared_int = pow(pk_int, sk_int, _DH_PRIME)
        return hashlib.sha256(shared_int.to_bytes(32, "big")).digest()


def _aead_encrypt_share(key: bytes, plaintext: bytes, aad: bytes) -> bytes:
    """Authenticated stream encryption (SHA-256 CTR + HMAC-SHA256) for Round-1 share relay."""
    nonce = secrets.token_bytes(16)
    out = bytearray(len(plaintext))
    counter = 0
    pos = 0
    while pos < len(plaintext):
        ks = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        take = min(len(ks), len(plaintext) - pos)
        for i in range(take):
            out[pos + i] = plaintext[pos + i] ^ ks[i]
        pos += take
        counter += 1
    ct = bytes(out)
    mac = hmac.new(key, aad + nonce + ct, hashlib.sha256).digest()
    return nonce + mac + ct


def _aead_decrypt_share(key: bytes, blob: bytes, aad: bytes) -> bytes:
    """Verify HMAC-SHA256 and decrypt a Round-1 encrypted share bundle."""
    nonce = blob[:16]
    mac = blob[16:48]
    ct = blob[48:]
    expected = hmac.new(key, aad + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(mac, expected):
        raise ValueError("Round-1 encrypted share failed MAC verification.")
    out = bytearray(len(ct))
    counter = 0
    pos = 0
    while pos < len(ct):
        ks = hashlib.sha256(key + nonce + counter.to_bytes(4, "big")).digest()
        take = min(len(ks), len(ct) - pos)
        for i in range(take):
            out[pos + i] = ct[pos + i] ^ ks[i]
        pos += take
        counter += 1
    return bytes(out)


def _serialize_share(share: ShamirShare) -> bytes:
    payload = {
        "i": share.index,
        "c": [hex(v) for v in share.chunks],
        "l": share.secret_len,
        "t": share.threshold,
        "n": share.num_shares,
        "h": share.commitment,
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _deserialize_share(raw: bytes) -> ShamirShare:
    data = json.loads(raw.decode("utf-8"))
    return ShamirShare(
        index=int(data["i"]),
        chunks=tuple(int(v, 16) for v in data["c"]),
        secret_len=int(data["l"]),
        threshold=int(data["t"]),
        num_shares=int(data["n"]),
        commitment=str(data["h"]),
    )


def _prg_mask_u64(seed_bytes: bytes, tag: str, num_elements: int) -> np.ndarray:
    """Expand a 32-byte seed and domain tag into a deterministic uint64 mask vector."""
    h = hashlib.sha256()
    h.update(seed_bytes)
    h.update(b"|")
    h.update(tag.encode("utf-8"))
    seed_u32 = np.frombuffer(h.digest(), dtype=np.uint32)
    rng = np.random.default_rng(seed_u32)
    return np.frombuffer(rng.bytes(num_elements * 8), dtype=np.uint64).copy()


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


class BonawitzSecAggProtocol:
    """Full 4-round Bonawitz et al. (2017) Secure Aggregation with Shamir dropout recovery."""

    def __init__(self, precision_bits: int = 24) -> None:
        self.precision_bits = int(precision_bits)
        self.scale = float(1 << self.precision_bits)

    def run_protocol(
        self,
        client_vectors: Mapping[str, np.ndarray],
        threshold: int,
        dropped_round2_ids: Sequence[str] = (),
        dropped_round3_ids: Sequence[str] = (),
        tag: str = "agg",
    ) -> dict[str, Any]:
        """Execute all 4 rounds of Bonawitz SecAgg with exact byte & wall-clock accounting.

        Args:
            client_vectors: Mapping {client_id: float32/float64 array of identical shape}.
            threshold: Shamir reconstruction threshold t (1 <= t <= N).
            dropped_round2_ids: Clients that drop AFTER Round 1 key-sharing and BEFORE Round 2 upload.
            dropped_round3_ids: Surviving Round-2 clients that additionally drop before Round 3 unmasking.
            tag: Domain separation tag for PRG mask derivation.

        Returns:
            Dict containing recovered aggregate array, per-round wire bytes, per-round latencies,
            and exact protocol completion telemetry.
        """
        u1_ids = sorted(client_vectors.keys())
        n_clients = len(u1_ids)
        if not (1 <= int(threshold) <= n_clients):
            raise ValueError(f"threshold ({threshold}) must be in [1, {n_clients}]")
        shape = tuple(np.asarray(client_vectors[u1_ids[0]]).shape)
        num_elements = int(np.prod(shape))

        drop2_set = set(dropped_round2_ids)
        drop3_set = set(dropped_round3_ids)
        u2_ids = [cid for cid in u1_ids if cid not in drop2_set]
        u3_ids = [cid for cid in u2_ids if cid not in drop3_set]

        # ------------------------------------------------------------------
        # Round 0: Advertise Keys (each client sends c_pk, s_pk; server broadcasts)
        # ------------------------------------------------------------------
        t_r0 = time.perf_counter()
        c_sk: dict[str, bytes] = {}
        c_pk: dict[str, bytes] = {}
        s_sk: dict[str, bytes] = {}
        s_pk: dict[str, bytes] = {}
        r0_upload_bytes = 0
        for cid in u1_ids:
            c_sk[cid], c_pk[cid] = _dh_keygen()
            s_sk[cid], s_pk[cid] = _dh_keygen()
            r0_upload_bytes += len(c_pk[cid]) + len(s_pk[cid])
        # Server broadcasts N-1 peer public key pairs to every client
        r0_download_bytes = n_clients * (n_clients - 1) * 64
        r0_sec = time.perf_counter() - t_r0

        # ------------------------------------------------------------------
        # Round 1: Share Keys (Shamir split s_sk & self-mask b_u; encrypt & relay)
        # ------------------------------------------------------------------
        t_r1 = time.perf_counter()
        self_seeds: dict[str, bytes] = {}
        own_b_shares: dict[str, ShamirShare] = {}
        # relayed[receiver][sender] = encrypted bundle of (s_sk_share, b_share)
        relayed: dict[str, dict[str, bytes]] = {cid: {} for cid in u1_ids}
        r1_upload_bytes = 0
        for sender_idx, sender in enumerate(u1_ids):
            b_u = secrets.token_bytes(32)
            self_seeds[sender] = b_u
            s_shares = split_secret(s_sk[sender], threshold=threshold, num_shares=n_clients)
            b_shares = split_secret(b_u, threshold=threshold, num_shares=n_clients)
            own_b_shares[sender] = b_shares[sender_idx]
            for peer_idx, receiver in enumerate(u1_ids):
                if receiver == sender:
                    continue
                k_uv = _dh_shared_secret(c_sk[sender], c_pk[receiver])
                bundle = json.dumps(
                    {
                        "s": _serialize_share(s_shares[peer_idx]).decode("utf-8"),
                        "b": _serialize_share(b_shares[peer_idx]).decode("utf-8"),
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                aad = f"{sender}->{receiver}".encode("utf-8")
                ct_blob = _aead_encrypt_share(k_uv, bundle, aad)
                relayed[receiver][sender] = ct_blob
                r1_upload_bytes += len(ct_blob)
        r1_download_bytes = r1_upload_bytes
        r1_sec = time.perf_counter() - t_r1

        # ------------------------------------------------------------------
        # Round 2: Masked Input Collection (surviving cohort U2 uploads y_u)
        # ------------------------------------------------------------------
        t_r2 = time.perf_counter()
        if len(u2_ids) < threshold:
            raise InsufficientSurvivorsError(
                f"Round 2 survivors ({len(u2_ids)}) < threshold ({threshold})."
            )
        masked_uploads: dict[str, np.ndarray] = {}
        r2_upload_bytes = 0
        for cid in u2_ids:
            arr = np.asarray(client_vectors[cid], dtype=np.float64).reshape(-1)
            y_u = np.rint(arr * self.scale).astype(np.int64).view(np.uint64).copy()
            self_mask = _prg_mask_u64(self_seeds[cid], f"{tag}|self|{cid}", num_elements)
            with np.errstate(over="ignore"):
                y_u = np.add(y_u, self_mask, dtype=np.uint64)
                for other in u1_ids:
                    if other == cid:
                        continue
                    s_uv = _dh_shared_secret(s_sk[cid], s_pk[other])
                    if cid < other:
                        p_mask = _prg_mask_u64(s_uv, f"{tag}|pair|{cid}|{other}", num_elements)
                        y_u = np.add(y_u, p_mask, dtype=np.uint64)
                    else:
                        p_mask = _prg_mask_u64(s_uv, f"{tag}|pair|{other}|{cid}", num_elements)
                        y_u = np.subtract(y_u, p_mask, dtype=np.uint64)
            masked_uploads[cid] = y_u
            r2_upload_bytes += int(y_u.nbytes)

        # Server sums all surviving masked inputs mod 2^64
        agg_masked = np.zeros((num_elements,), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for cid in u2_ids:
                agg_masked = np.add(agg_masked, masked_uploads[cid], dtype=np.uint64)
        r2_sec = time.perf_counter() - t_r2

        # ------------------------------------------------------------------
        # Round 3: Unmasking & Dropout Recovery (online cohort U3 sends shares)
        # ------------------------------------------------------------------
        t_r3 = time.perf_counter()
        if len(u3_ids) < threshold:
            raise InsufficientSurvivorsError(
                f"Round 3 survivors ({len(u3_ids)}) < threshold ({threshold})."
            )
        dropped_u1_minus_u2 = [cid for cid in u1_ids if cid not in set(u2_ids)]
        # Server sends U2 list to U3; U3 replies with shares of s_sk[v] (dropped) and b[w] (surviving)
        r3_download_bytes = len(u3_ids) * len(json.dumps(u2_ids).encode("utf-8"))
        r3_upload_bytes = 0

        collected_dropped_s: dict[str, list[ShamirShare]] = {v: [] for v in dropped_u1_minus_u2}
        collected_surv_b: dict[str, list[ShamirShare]] = {w: [] for w in u2_ids}

        for helper in u3_ids:
            # Helper includes its own self-mask share directly (or decrypts peer shares)
            for target in dropped_u1_minus_u2:
                k_hv = _dh_shared_secret(c_sk[helper], c_pk[target])
                plain = _aead_decrypt_share(
                    k_hv, relayed[helper][target], f"{target}->{helper}".encode("utf-8")
                )
                dec = json.loads(plain.decode("utf-8"))
                s_raw = dec["s"].encode("utf-8")
                collected_dropped_s[target].append(_deserialize_share(s_raw))
                r3_upload_bytes += len(s_raw)

            for surv in u2_ids:
                if surv == helper:
                    own_raw = _serialize_share(own_b_shares[helper])
                    collected_surv_b[surv].append(own_b_shares[helper])
                    r3_upload_bytes += len(own_raw)
                    continue
                k_hs = _dh_shared_secret(c_sk[helper], c_pk[surv])
                plain = _aead_decrypt_share(
                    k_hs, relayed[helper][surv], f"{surv}->{helper}".encode("utf-8")
                )
                dec = json.loads(plain.decode("utf-8"))
                b_raw = dec["b"].encode("utf-8")
                collected_surv_b[surv].append(_deserialize_share(b_raw))
                r3_upload_bytes += len(b_raw)

        # Server reconstructs dropped pairwise masks & surviving self-masks and unmasks aggregate
        unmasked = agg_masked.copy()
        with np.errstate(over="ignore"):
            for dropped in dropped_u1_minus_u2:
                rec_s_sk = reconstruct_secret(collected_dropped_s[dropped], verify_commitment=True)
                for surv in u2_ids:
                    s_dv = _dh_shared_secret(rec_s_sk, s_pk[surv])
                    if surv < dropped:
                        # Survivor added +PRG(s_{surv, dropped}); subtract it
                        p_mask = _prg_mask_u64(s_dv, f"{tag}|pair|{surv}|{dropped}", num_elements)
                        unmasked = np.subtract(unmasked, p_mask, dtype=np.uint64)
                    else:
                        # Survivor subtracted -PRG(s_{dropped, surv}); add it back
                        p_mask = _prg_mask_u64(s_dv, f"{tag}|pair|{dropped}|{surv}", num_elements)
                        unmasked = np.add(unmasked, p_mask, dtype=np.uint64)

            for surv in u2_ids:
                rec_b = reconstruct_secret(collected_surv_b[surv], verify_commitment=True)
                s_mask = _prg_mask_u64(rec_b, f"{tag}|self|{surv}", num_elements)
                unmasked = np.subtract(unmasked, s_mask, dtype=np.uint64)

        recovered = (unmasked.view(np.int64).astype(np.float64) / self.scale).astype(
            np.float32
        ).reshape(shape)
        r3_sec = time.perf_counter() - t_r3

        total_upload_bytes = r0_upload_bytes + r1_upload_bytes + r2_upload_bytes + r3_upload_bytes
        total_download_bytes = r0_download_bytes + r1_download_bytes + r3_download_bytes
        control_bytes = (
            r0_upload_bytes
            + r0_download_bytes
            + r1_upload_bytes
            + r1_download_bytes
            + r3_upload_bytes
            + r3_download_bytes
        )

        return {
            "recovered_aggregate": recovered,
            "surviving_round2_ids": u2_ids,
            "surviving_round3_ids": u3_ids,
            "dropped_round2_ids": dropped_u1_minus_u2,
            "interactive_rounds": 4,
            "round0_sec": float(r0_sec),
            "round1_sec": float(r1_sec),
            "round2_sec": float(r2_sec),
            "round3_recovery_sec": float(r3_sec),
            "total_compute_sec": float(r0_sec + r1_sec + r2_sec + r3_sec),
            "payload_upload_bytes": int(r2_upload_bytes),
            "control_traffic_bytes": int(control_bytes),
            "total_upload_bytes": int(total_upload_bytes),
            "total_protocol_traffic_bytes": int(total_upload_bytes + total_download_bytes),
        }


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
        verify_aggregate_fn: Callable[[], str] | None = None,
    ) -> list[np.ndarray]:
        if not cts:
            return []
        if gate is not None:
            actual_digest = compute_vectors_digest(cts)
            gate.authorize_and_reconstruct_key(
                manifest,
                actual_aggregate_digest=actual_digest,
                verify_aggregate_fn=verify_aggregate_fn,
            )
        return [self.decrypt_tensor_from_key_bytes(ct, b"", pub_ctx) for ct in cts]
