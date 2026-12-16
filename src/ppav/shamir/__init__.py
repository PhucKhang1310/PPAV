"""Shamir's Secret Sharing, Custodian Policy Enforcement, and Threshold Paillier."""

from .custodian import (
    AggregationManifest,
    ContributorAttestation,
    CustodianPolicy,
    DecryptionGate,
    KeyCustodian,
    PolicyViolationError,
    canonical_class_counts_digest,
    canonical_metadata_digest,
    compute_approval_digest,
    compute_class_eligibility,
    create_attestation,
    digest_bytes,
)
from .sss import (
    DEFAULT_PRIME,
    ShamirError,
    ShamirShare,
    ShareVerificationError,
    reconstruct_secret,
    split_secret,
)
from .threshold_paillier import (
    PartialDecryption,
    ThresholdPaillierShare,
    combine_and_decode_phe,
    combine_partial_decryptions_raw,
    partial_decrypt_raw,
    split_paillier_private_key,
)

__all__ = [
    "AggregationManifest",
    "ContributorAttestation",
    "CustodianPolicy",
    "DEFAULT_PRIME",
    "DecryptionGate",
    "KeyCustodian",
    "PartialDecryption",
    "PolicyViolationError",
    "ShamirError",
    "ShamirShare",
    "ShareVerificationError",
    "ThresholdPaillierShare",
    "canonical_class_counts_digest",
    "canonical_metadata_digest",
    "combine_and_decode_phe",
    "combine_partial_decryptions_raw",
    "compute_approval_digest",
    "compute_class_eligibility",
    "create_attestation",
    "digest_bytes",
    "partial_decrypt_raw",
    "reconstruct_secret",
    "split_paillier_private_key",
    "split_secret",
]
