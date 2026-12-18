"""Policy-enforcing Key Custodians and Decryption Gate.

Ensures that authorized decryption only happens when:
1. At least `min_contributors` distinct authenticated UAV clients contributed to
   the encrypted aggregate (preventing the aggregation server from requesting
   decryption of an individual client's ciphertext).
2. The actual ciphertexts submitted for decryption match the approved aggregate
   digest bound to `(session_id || cohort || class_mask || aggregate_digest)`.
3. Per-class contributor policies (`k_c >= k_min`, `N_c >= N_min`, and
   `max_u (n_{u,c} / N_c) <= rho_max`) hold for every released class, verified
   independently from authenticated client metadata.
4. No session replay or overlapping-cohort differencing release is permitted
   within the same release scope.
5. At least `threshold` of `num_custodians` independent custodians approve the
   manifest and release their Shamir share or threshold partial decryption.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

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


def canonical_metadata_digest(metadata: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 digest of a canonical JSON metadata mapping."""
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return digest_bytes(encoded)


def canonical_class_counts_digest(counts: Mapping[int, int] | Mapping[str, int]) -> str:
    """Return deterministic SHA-256 digest of a client's per-class sample counts."""
    normalized = {str(int(k)): int(v) for k, v in counts.items() if int(v) > 0}
    return canonical_metadata_digest({"counts": normalized})


def compute_approval_digest(
    session_id: str,
    contributor_ids: Sequence[str],
    class_mask: Mapping[int, bool] | Mapping[str, bool],
    aggregate_digest: str,
) -> str:
    """Bind approval to H(session_id || sorted(cohort) || class_mask || aggregate_digest)."""
    normalized_mask = {str(int(k)): bool(v) for k, v in class_mask.items()}
    payload = {
        "session_id": str(session_id),
        "cohort": sorted(set(str(c) for c in contributor_ids)),
        "class_mask": normalized_mask,
        "aggregate_digest": str(aggregate_digest),
    }
    return canonical_metadata_digest(payload)


def compute_class_eligibility(
    client_class_counts: Mapping[str, Mapping[int, int]],
    num_classes: int,
    min_class_contributors: int = 1,
    min_class_samples: int = 1,
    max_client_class_share: float = 1.0,
) -> dict[str, Any]:
    """Evaluate per-class eligibility against k_min, N_min, and rho_max policies.

    Rules for class `c` with `N_c > 0`:
      1. `k_c >= min_class_contributors`
      2. `N_c >= min_class_samples`
      3. `max_u (n_{u,c} / N_c) <= max_client_class_share + 1e-12`
    """
    contributors_per_class: dict[int, int] = {}
    samples_per_class: dict[int, int] = {}
    max_share_per_class: dict[int, float] = {}
    class_mask: dict[int, bool] = {}
    suppressed_classes: list[int] = []
    suppression_reasons: dict[int, list[str]] = {}

    for cls in range(int(num_classes)):
        per_client_cnts = [
            int(cnts.get(cls, 0))
            for cnts in client_class_counts.values()
            if int(cnts.get(cls, 0)) > 0
        ]
        k_c = len(per_client_cnts)
        n_c = sum(per_client_cnts)
        max_share = float(max(per_client_cnts) / n_c) if n_c > 0 else 0.0

        contributors_per_class[cls] = k_c
        samples_per_class[cls] = n_c
        max_share_per_class[cls] = max_share

        if n_c == 0:
            class_mask[cls] = False
            continue

        reasons: list[str] = []
        if k_c < int(min_class_contributors):
            reasons.append("k_min")
        if n_c < int(min_class_samples):
            reasons.append("n_min")
        if max_share > float(max_client_class_share) + 1e-12:
            reasons.append("max_share")

        if reasons:
            class_mask[cls] = False
            suppressed_classes.append(cls)
            suppression_reasons[cls] = reasons
        else:
            class_mask[cls] = True

    return {
        "contributors_per_class": contributors_per_class,
        "samples_per_class": samples_per_class,
        "max_share_per_class": max_share_per_class,
        "class_mask": class_mask,
        "suppressed_classes": suppressed_classes,
        "suppression_reasons": suppression_reasons,
    }


@dataclass(frozen=True)
class ContributorAttestation:
    """Per-UAV HMAC attestation binding client ID, session, ciphertext digest, and metadata."""

    client_id: str
    payload_digest: str
    hmac_tag: str
    session_id: str = ""
    metadata_digest: str = ""


def create_attestation(
    client_id: str,
    payload_digest: str,
    auth_key: bytes,
    session_id: str = "",
    metadata_digest: str = "",
) -> ContributorAttestation:
    """Sign client upload digest (+ optional session & metadata digest) using UAV HMAC key."""
    if session_id or metadata_digest:
        msg = f"{session_id}:{client_id}:{payload_digest}:{metadata_digest}".encode("utf-8")
    else:
        msg = f"{client_id}:{payload_digest}".encode("utf-8")
    tag = hmac.new(auth_key, msg, hashlib.sha256).hexdigest()
    return ContributorAttestation(
        client_id=client_id,
        payload_digest=payload_digest,
        hmac_tag=tag,
        session_id=session_id,
        metadata_digest=metadata_digest,
    )


@dataclass
class AggregationManifest:
    """Auditable manifest submitted by the Aggregation Server alongside an aggregate."""

    aggregation_method: str
    contributor_ids: list[str]
    aggregate_digest: str
    attestations: list[ContributorAttestation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    session_id: str = ""
    release_scope: str = ""
    class_mask: dict[int, bool] = field(default_factory=dict)
    client_class_counts: dict[str, dict[int, int]] = field(default_factory=dict)
    approval_digest: str = ""


@dataclass(frozen=True)
class CustodianPolicy:
    """Decryption authorization rules enforced independently by every custodian."""

    min_contributors: int = 3
    require_attestations: bool = True
    allowed_methods: frozenset[str] = frozenset(
        {
            "concat",
            "class_proto",
            "multi_proto",
            "mixup",
            "fed_kmeans_centroids",
        }
    )
    min_class_contributors: int = 1
    min_class_samples: int = 1
    max_client_class_share: float = 1.0
    require_ciphertext_binding: bool = True
    require_verified_release: bool = False
    prevent_replay: bool = True
    allow_single_release_per_scope: bool = True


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
        self._released_sessions: set[str] = set()
        self._released_cohorts_by_scope: dict[str, list[frozenset[str]]] = {}

    def verify_manifest(
        self,
        manifest: AggregationManifest,
        actual_aggregate_digest: str | None = None,
        verify_aggregate_fn: Callable[[], str] | None = None,
    ) -> None:
        """Verify contributor rules, HMACs, ciphertext binding, class policy, and replay safety."""
        if manifest.aggregation_method not in self.policy.allowed_methods:
            self.rejected_requests += 1
            raise PolicyViolationError(
                f"Custodian {self.custodian_id}: disallowed aggregation method "
                f"'{manifest.aggregation_method}'."
            )

        unique_contributors = set(manifest.contributor_ids)
        if len(manifest.contributor_ids) != len(unique_contributors):
            self.rejected_requests += 1
            raise PolicyViolationError(
                f"Custodian {self.custodian_id}: duplicate contributor_ids detected in manifest."
            )
        if len(unique_contributors) < self.policy.min_contributors:
            self.rejected_requests += 1
            raise PolicyViolationError(
                f"Custodian {self.custodian_id}: aggregate has only "
                f"{len(unique_contributors)} unique contributors, fewer than policy "
                f"minimum {self.policy.min_contributors}."
            )

        if self.policy.require_verified_release and (
            manifest.aggregation_method != "class_proto"
            or not manifest.session_id
            or not manifest.release_scope
            or not manifest.approval_digest
            or not manifest.class_mask
            or set(manifest.client_class_counts) != unique_contributors
            or any(not counts for counts in manifest.client_class_counts.values())
            or any(not att.metadata_digest for att in manifest.attestations)
            or actual_aggregate_digest is None
            or verify_aggregate_fn is None
        ):
            self.rejected_requests += 1
            raise PolicyViolationError("Incomplete verified class release.")

        # 1. Verify per-client HMAC attestations, session binding, and metadata digests
        if self.policy.require_attestations:
            verified_clients: set[str] = set()
            for att in manifest.attestations:
                if att.client_id in verified_clients:
                    self.rejected_requests += 1
                    raise PolicyViolationError(
                        f"Custodian {self.custodian_id}: duplicate attestation for client "
                        f"'{att.client_id}'."
                    )
                if att.client_id not in self._client_auth_keys:
                    self.rejected_requests += 1
                    raise PolicyViolationError(
                        f"Custodian {self.custodian_id}: unknown client_id '{att.client_id}'."
                    )
                if att.client_id not in unique_contributors:
                    self.rejected_requests += 1
                    raise PolicyViolationError(
                        f"Custodian {self.custodian_id}: attestation client '{att.client_id}' "
                        f"does not match declared contributor cohort."
                    )
                if manifest.session_id and att.session_id != manifest.session_id:
                    self.rejected_requests += 1
                    raise PolicyViolationError(
                        f"Custodian {self.custodian_id}: attestation session_id mismatch for "
                        f"client '{att.client_id}' ('{att.session_id}' != '{manifest.session_id}')."
                    )
                expected = create_attestation(
                    att.client_id,
                    att.payload_digest,
                    self._client_auth_keys[att.client_id],
                    session_id=att.session_id,
                    metadata_digest=att.metadata_digest,
                )
                if not hmac.compare_digest(att.hmac_tag, expected.hmac_tag):
                    self.rejected_requests += 1
                    raise PolicyViolationError(
                        f"Custodian {self.custodian_id}: invalid HMAC attestation for "
                        f"client '{att.client_id}'."
                    )
                if att.client_id in manifest.client_class_counts and att.metadata_digest:
                    expected_meta = canonical_class_counts_digest(
                        manifest.client_class_counts[att.client_id]
                    )
                    if not hmac.compare_digest(att.metadata_digest, expected_meta):
                        self.rejected_requests += 1
                        raise PolicyViolationError(
                            f"Custodian {self.custodian_id}: client metadata digest mismatch "
                            f"for '{att.client_id}' (tampered class counts detected)."
                        )
                verified_clients.add(att.client_id)

            if len(verified_clients) < self.policy.min_contributors:
                self.rejected_requests += 1
                raise PolicyViolationError(
                    f"Custodian {self.custodian_id}: only {len(verified_clients)} verified "
                    f"attestations, fewer than policy minimum {self.policy.min_contributors}."
                )
            if not unique_contributors.issubset(verified_clients):
                missing = sorted(unique_contributors - verified_clients)
                self.rejected_requests += 1
                raise PolicyViolationError(
                    f"Custodian {self.custodian_id}: unverified contributor(s) {missing}."
                )

        # 2. Verify ciphertext binding and approval digest H(session || cohort || mask || agg)
        if self.policy.require_ciphertext_binding and actual_aggregate_digest is not None:
            if not hmac.compare_digest(actual_aggregate_digest, manifest.aggregate_digest):
                self.rejected_requests += 1
                raise PolicyViolationError(
                    f"Custodian {self.custodian_id}: submitted ciphertext digest does not match "
                    f"manifest aggregate_digest (possible ciphertext substitution attack)."
                )

        if manifest.approval_digest:
            expected_approval = compute_approval_digest(
                session_id=manifest.session_id,
                contributor_ids=manifest.contributor_ids,
                class_mask=manifest.class_mask,
                aggregate_digest=manifest.aggregate_digest,
            )
            if not hmac.compare_digest(manifest.approval_digest, expected_approval):
                self.rejected_requests += 1
                raise PolicyViolationError(
                    f"Custodian {self.custodian_id}: manifest approval_digest mismatch "
                    f"(tampered session, cohort, class mask, or aggregate digest)."
                )

        # 3. Independently verify per-class eligibility policy against authenticated counts
        if manifest.client_class_counts and manifest.class_mask:
            num_classes = max(int(c) for c in manifest.class_mask.keys()) + 1
            elig = compute_class_eligibility(
                client_class_counts=manifest.client_class_counts,
                num_classes=num_classes,
                min_class_contributors=self.policy.min_class_contributors,
                min_class_samples=self.policy.min_class_samples,
                max_client_class_share=self.policy.max_client_class_share,
            )
            expected_mask: dict[int, bool] = elig["class_mask"]
            unauthorized_classes = [
                int(cls)
                for cls, allowed in manifest.class_mask.items()
                if bool(allowed) and not expected_mask.get(int(cls), False)
            ]
            if unauthorized_classes:
                self.rejected_requests += 1
                raise PolicyViolationError(
                    f"Custodian {self.custodian_id}: manifest authorizes release of ineligible "
                    f"class(es) {sorted(unauthorized_classes)} violating policy "
                    f"(k_min={self.policy.min_class_contributors}, "
                    f"N_min={self.policy.min_class_samples}, "
                    f"rho_max={self.policy.max_client_class_share})."
                )

        # 4. Independent aggregate derivation verification (recomputed from authenticated uploads)
        if verify_aggregate_fn is not None:
            recomputed_digest = verify_aggregate_fn()
            if not hmac.compare_digest(recomputed_digest, manifest.aggregate_digest):
                self.rejected_requests += 1
                raise PolicyViolationError(
                    f"Custodian {self.custodian_id}: independently recomputed aggregate digest "
                    f"differs from manifest aggregate_digest."
                )
            if actual_aggregate_digest is not None and not hmac.compare_digest(
                recomputed_digest, actual_aggregate_digest
            ):
                self.rejected_requests += 1
                raise PolicyViolationError(
                    f"Custodian {self.custodian_id}: submitted ciphertext does not match "
                    f"independently verified aggregate."
                )

        # 5. Replay & overlapping-cohort differencing prevention
        if self.policy.prevent_replay:
            if manifest.session_id and manifest.session_id in self._released_sessions:
                self.rejected_requests += 1
                raise PolicyViolationError(
                    f"Custodian {self.custodian_id}: replay detected for session_id "
                    f"'{manifest.session_id}'."
                )
            if manifest.release_scope:
                prev_cohorts = self._released_cohorts_by_scope.get(manifest.release_scope, [])
                if prev_cohorts:
                    if self.policy.allow_single_release_per_scope:
                        self.rejected_requests += 1
                        raise PolicyViolationError(
                            f"Custodian {self.custodian_id}: repeated release in scope "
                            f"'{manifest.release_scope}' rejected to prevent cohort differencing."
                        )
                    cur_cohort = frozenset(unique_contributors)
                    for prev in prev_cohorts:
                        sym_diff = len(cur_cohort ^ prev)
                        if sym_diff < self.policy.min_contributors:
                            self.rejected_requests += 1
                            raise PolicyViolationError(
                                f"Custodian {self.custodian_id}: overlapping cohort differs by "
                                f"only {sym_diff} client(s) (< {self.policy.min_contributors}) in "
                                f"scope '{manifest.release_scope}' (differencing attack blocked)."
                            )

    def _record_approval(self, manifest: AggregationManifest) -> None:
        self.approved_requests += 1
        if manifest.session_id:
            self._released_sessions.add(manifest.session_id)
        if manifest.release_scope:
            self._released_cohorts_by_scope.setdefault(manifest.release_scope, []).append(
                frozenset(manifest.contributor_ids)
            )

    def release_key_share(
        self,
        manifest: AggregationManifest,
        actual_aggregate_digest: str | None = None,
        verify_aggregate_fn: Callable[[], str] | None = None,
    ) -> ShamirShare:
        """Verify manifest and release Shamir secret-key share."""
        if self._key_share is None:
            raise RuntimeError(f"Custodian {self.custodian_id} does not hold a key_split share.")
        self.verify_manifest(
            manifest,
            actual_aggregate_digest=actual_aggregate_digest,
            verify_aggregate_fn=verify_aggregate_fn,
        )
        self._record_approval(manifest)
        return self._key_share

    def compute_partial_decryptions(
        self,
        ciphertext_ints: Sequence[int],
        manifest: AggregationManifest,
        num_workers: int = 0,
        executor: ProcessPoolExecutor | None = None,
        actual_aggregate_digest: str | None = None,
        verify_aggregate_fn: Callable[[], str] | None = None,
    ) -> list[PartialDecryption]:
        """Verify manifest and compute Paillier partial decryptions without exposing share."""
        if self._paillier_share is None:
            raise RuntimeError(
                f"Custodian {self.custodian_id} does not hold a threshold Paillier share."
            )
        self.verify_manifest(
            manifest,
            actual_aggregate_digest=actual_aggregate_digest,
            verify_aggregate_fn=verify_aggregate_fn,
        )
        self._record_approval(manifest)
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
        verify_aggregate: bool = True,
    ) -> None:
        if len(custodians) < threshold:
            raise ValueError("Number of custodians must be >= threshold.")
        self.custodians = list(custodians)
        self.threshold = threshold
        self.mode = mode
        self.verify_aggregate = bool(verify_aggregate)
        self.last_verify_sec: float = 0.0
        self.last_reconstruct_sec: float = 0.0
        self.total_verify_sec: float = 0.0
        self.total_reconstruct_sec: float = 0.0

    @staticmethod
    def generate_client_auth_keys(client_ids: Sequence[str]) -> dict[str, bytes]:
        """Generate per-UAV 256-bit HMAC keys during setup."""
        return {cid: secrets.token_bytes(32) for cid in client_ids}

    def authorize_and_reconstruct_key(
        self,
        manifest: AggregationManifest,
        active_custodian_indices: Sequence[int] | None = None,
        actual_aggregate_digest: str | None = None,
        verify_aggregate_fn: Callable[[], str] | None = None,
    ) -> bytes:
        """Collect `threshold` verified Shamir shares and reconstruct secret key bytes."""
        chosen = self._select_custodians(active_custodian_indices)
        fn = verify_aggregate_fn if self.verify_aggregate else None
        t_v = time.perf_counter()
        shares = [
            cust.release_key_share(
                manifest,
                actual_aggregate_digest=actual_aggregate_digest,
                verify_aggregate_fn=fn,
            )
            for cust in chosen
        ]
        self.last_verify_sec = time.perf_counter() - t_v
        self.total_verify_sec += self.last_verify_sec

        t_r = time.perf_counter()
        secret = reconstruct_secret(shares, verify_commitment=True)
        self.last_reconstruct_sec = time.perf_counter() - t_r
        self.total_reconstruct_sec += self.last_reconstruct_sec
        return secret

    def run_with_reconstructed_key(
        self,
        manifest: AggregationManifest,
        decrypt_fn: Callable[[bytes], Any],
        active_custodian_indices: Sequence[int] | None = None,
        actual_aggregate_digest: str | None = None,
        verify_aggregate_fn: Callable[[], str] | None = None,
    ) -> Any:
        """Transiently reconstruct key material, run `decrypt_fn`, then discard buffer."""
        key_bytes = bytearray(
            self.authorize_and_reconstruct_key(
                manifest,
                active_custodian_indices=active_custodian_indices,
                actual_aggregate_digest=actual_aggregate_digest,
                verify_aggregate_fn=verify_aggregate_fn,
            )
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
        actual_aggregate_digest: str | None = None,
        verify_aggregate_fn: Callable[[], str] | None = None,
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
        fn = verify_aggregate_fn if self.verify_aggregate else None

        # Each custodian independently verifies manifest and computes partial decryptions
        t_v = time.perf_counter()
        per_custodian_partials = [
            cust.compute_partial_decryptions(
                raw_cts,
                manifest,
                num_workers=num_workers,
                executor=executor,
                actual_aggregate_digest=actual_aggregate_digest,
                verify_aggregate_fn=fn,
            )
            for cust in chosen
        ]
        self.last_verify_sec = time.perf_counter() - t_v
        self.total_verify_sec += self.last_verify_sec

        t_r = time.perf_counter()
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
        self.last_reconstruct_sec = time.perf_counter() - t_r
        self.total_reconstruct_sec += self.last_reconstruct_sec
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
