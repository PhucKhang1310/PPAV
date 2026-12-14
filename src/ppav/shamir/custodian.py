"""Policy-enforcing Key Custodians and Decryption Gate.

Ensures that authorized decryption only happens when:
1. At least `min_contributors` distinct authenticated UAV clients contributed to
   the encrypted aggregate (preventing the aggregation server from requesting
   decryption of an individual client's ciphertext).
2. At least `threshold` of `num_custodians` independent custodians approve the
   manifest and release their Shamir share or threshold partial decryption.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .sss import ShamirShare, reconstruct_secret
from .threshold_paillier import (
    PartialDecryption,
    ThresholdPaillierShare,
    combine_and_decode_phe,
    partial_decrypt_raw,
)


def _partial_decrypt_chunk(
    args: tuple[list[int], int, int, int],
) -> list[PartialDecryption]:
    """Worker helper for multiprocessing Paillier partial decryptions."""
    ciphertext_ints, exp, n_sq, index = args
    return [
        PartialDecryption(index=index, value=pow(ct_int, exp, n_sq))
        for ct_int in ciphertext_ints
    ]


class PolicyViolationError(PermissionError):
    """Raised when a custodian rejects a decryption request due to policy violation."""


def digest_bytes(data: bytes) -> str:
    """Return SHA-256 hex digest of a serialized byte payload."""
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class ContributorAttestation:
    """Per-UAV HMAC attestation binding a client ID to its uploaded ciphertext digest."""

    client_id: str
    payload_digest: str
    hmac_tag: str


def create_attestation(client_id: str, payload_digest: str, auth_key: bytes) -> ContributorAttestation:
    """Sign (client_id || payload_digest) using the UAV's registered authentication key."""
    msg = f"{client_id}:{payload_digest}".encode("utf-8")
    tag = hmac.new(auth_key, msg, hashlib.sha256).hexdigest()
    return ContributorAttestation(
        client_id=client_id,
        payload_digest=payload_digest,
        hmac_tag=tag,
    )


@dataclass
class AggregationManifest:
    """Auditable manifest submitted by the Aggregation Server alongside an aggregate."""

    aggregation_method: str
    contributor_ids: list[str]
    aggregate_digest: str
    attestations: list[ContributorAttestation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CustodianPolicy:
    """Decryption authorization rules enforced independently by every custodian."""

    min_contributors: int = 3
    require_attestations: bool = True
    allowed_methods: frozenset[str] = frozenset(
        {"concat", "class_proto", "multi_proto", "mixup", "fed_kmeans_centroids"}
    )


class KeyCustodian:
    """Independent key custodian holding a single Shamir share and verifying policy."""

    def __init__(
        self,
        custodian_id: int,
        policy: CustodianPolicy,
        client_auth_keys: dict[str, bytes],
        key_share: ShamirShare | None = None,
        paillier_share: ThresholdPaillierShare | None = None,
    ) -> None:
        self.custodian_id = custodian_id
        self.policy = policy
        self._client_auth_keys = dict(client_auth_keys)
        self._key_share = key_share
        self._paillier_share = paillier_share
        self.approved_requests: int = 0
        self.rejected_requests: int = 0

    def verify_manifest(self, manifest: AggregationManifest) -> None:
        """Verify that the aggregate satisfies minimum-contributor & authentication rules."""
        if manifest.aggregation_method not in self.policy.allowed_methods:
            self.rejected_requests += 1
            raise PolicyViolationError(
                f"Custodian {self.custodian_id}: disallowed aggregation method "
                f"'{manifest.aggregation_method}'."
            )

        unique_contributors = set(manifest.contributor_ids)
        if len(unique_contributors) < self.policy.min_contributors:
            self.rejected_requests += 1
            raise PolicyViolationError(
                f"Custodian {self.custodian_id}: aggregate has only "
                f"{len(unique_contributors)} unique contributors, fewer than policy "
                f"minimum {self.policy.min_contributors}."
            )

        if self.policy.require_attestations:
            verified_clients: set[str] = set()
            for att in manifest.attestations:
                if att.client_id not in self._client_auth_keys:
                    self.rejected_requests += 1
                    raise PolicyViolationError(
                        f"Custodian {self.custodian_id}: unknown client_id '{att.client_id}'."
                    )
                expected = create_attestation(
                    att.client_id, att.payload_digest, self._client_auth_keys[att.client_id]
                )
                if not hmac.compare_digest(att.hmac_tag, expected.hmac_tag):
                    self.rejected_requests += 1
                    raise PolicyViolationError(
                        f"Custodian {self.custodian_id}: invalid HMAC attestation for "
                        f"client '{att.client_id}'."
                    )
                verified_clients.add(att.client_id)

            if len(verified_clients) < self.policy.min_contributors:
                self.rejected_requests += 1
                raise PolicyViolationError(
                    f"Custodian {self.custodian_id}: only {len(verified_clients)} verified "
                    f"attestations, fewer than policy minimum {self.policy.min_contributors}."
                )

    def release_key_share(self, manifest: AggregationManifest) -> ShamirShare:
        """Verify manifest and release Shamir secret-key share."""
        if self._key_share is None:
            raise RuntimeError(f"Custodian {self.custodian_id} does not hold a key_split share.")
        self.verify_manifest(manifest)
        self.approved_requests += 1
        return self._key_share

    def compute_partial_decryptions(
        self,
        ciphertext_ints: Sequence[int],
        manifest: AggregationManifest,
        num_workers: int = 0,
        executor: ProcessPoolExecutor | None = None,
    ) -> list[PartialDecryption]:
        """Verify manifest and compute Paillier partial decryptions without exposing share."""
        if self._paillier_share is None:
            raise RuntimeError(
                f"Custodian {self.custodian_id} does not hold a threshold Paillier share."
            )
        self.verify_manifest(manifest)
        self.approved_requests += 1
        share = self._paillier_share
        ct_list = list(ciphertext_ints)
        if num_workers > 1 and len(ct_list) >= num_workers * 16:
            n_sq = share.n * share.n
            exp = share.delta * share.value
            chunk_size = (len(ct_list) + num_workers - 1) // num_workers
            tasks = [
                (ct_list[i : i + chunk_size], exp, n_sq, share.index)
                for i in range(0, len(ct_list), chunk_size)
            ]
            if executor is not None:
                chunks = list(executor.map(_partial_decrypt_chunk, tasks))
            else:
                with ProcessPoolExecutor(max_workers=num_workers) as pool:
                    chunks = list(pool.map(_partial_decrypt_chunk, tasks))
            return [part for chunk in chunks for part in chunk]
        return [partial_decrypt_raw(ct_int, share) for ct_int in ct_list]


class DecryptionGate:
    """Coordinates threshold custodian authorization and aggregate decryption."""

    def __init__(
        self,
        custodians: Sequence[KeyCustodian],
        threshold: int,
        mode: str = "key_split",
    ) -> None:
        if len(custodians) < threshold:
            raise ValueError("Number of custodians must be >= threshold.")
        self.custodians = list(custodians)
        self.threshold = threshold
        self.mode = mode

    @staticmethod
    def generate_client_auth_keys(client_ids: Sequence[str]) -> dict[str, bytes]:
        """Generate per-UAV 256-bit HMAC keys during setup."""
        return {cid: secrets.token_bytes(32) for cid in client_ids}

    def authorize_and_reconstruct_key(
        self,
        manifest: AggregationManifest,
        active_custodian_indices: Sequence[int] | None = None,
    ) -> bytes:
        """Collect `threshold` verified Shamir shares and reconstruct secret key bytes."""
        chosen = self._select_custodians(active_custodian_indices)
        shares = [cust.release_key_share(manifest) for cust in chosen]
        return reconstruct_secret(shares, verify_commitment=True)

    def run_with_reconstructed_key(
        self,
        manifest: AggregationManifest,
        decrypt_fn: Callable[[bytes], Any],
        active_custodian_indices: Sequence[int] | None = None,
    ) -> Any:
        """Transiently reconstruct key material, run `decrypt_fn`, then discard buffer."""
        key_bytes = bytearray(
            self.authorize_and_reconstruct_key(manifest, active_custodian_indices)
        )
        try:
            return decrypt_fn(bytes(key_bytes))
        finally:
            for idx in range(len(key_bytes)):
                key_bytes[idx] = 0

    def threshold_decrypt_paillier_numbers(
        self,
        encrypted_numbers: Sequence[Any],
        pub_key: Any,
        manifest: AggregationManifest,
        active_custodian_indices: Sequence[int] | None = None,
        num_workers: int = 0,
        executor: ProcessPoolExecutor | None = None,
    ) -> list[float]:
        """Decrypt a vector of `phe.EncryptedNumber`s via true partial decryption."""
        if self.mode != "threshold_partial":
            raise RuntimeError(
                "threshold_decrypt_paillier_numbers requires mode='threshold_partial'."
            )
        chosen = self._select_custodians(active_custodian_indices)
        first_share = chosen[0]._paillier_share
        if first_share is None:
            raise RuntimeError("Custodians do not hold ThresholdPaillierShare objects.")
        delta = first_share.delta

        raw_cts = [int(num.ciphertext(be_secure=False)) for num in encrypted_numbers]
        exponents = [int(num.exponent) for num in encrypted_numbers]

        # Each custodian independently verifies manifest and computes partial decryptions
        per_custodian_partials = [
            cust.compute_partial_decryptions(
                raw_cts, manifest, num_workers=num_workers, executor=executor
            )
            for cust in chosen
        ]

        results: list[float] = []
        for elem_idx, exp in enumerate(exponents):
            elem_partials = [partials[elem_idx] for partials in per_custodian_partials]
            val = combine_and_decode_phe(
                elem_partials,
                pub_key=pub_key,
                exponent=exp,
                delta=delta,
                threshold=self.threshold,
            )
            results.append(val)
        return results

    def _select_custodians(
        self, active_custodian_indices: Sequence[int] | None
    ) -> list[KeyCustodian]:
        if active_custodian_indices is None:
            return self.custodians[: self.threshold]
        selected = [self.custodians[i] for i in active_custodian_indices]
        if len(selected) < self.threshold:
            raise ValueError(
                f"Selected {len(selected)} custodians, fewer than threshold {self.threshold}."
            )
        return selected[: self.threshold]
