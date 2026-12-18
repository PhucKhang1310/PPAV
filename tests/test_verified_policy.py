"""Offline checks for the verified class release. Uses only the standard library."""

import unittest

from ppav.shamir.custodian import (
    AggregationManifest,
    CustodianPolicy,
    DecryptionGate,
    KeyCustodian,
    PolicyViolationError,
    canonical_class_counts_digest,
    compute_approval_digest,
    compute_class_eligibility,
    create_attestation,
)
from ppav.shamir.sss import split_secret


class VerifiedReleaseTests(unittest.TestCase):
    def setUp(self):
        self.counts = {
            "a": {0: 8, 1: 6, 2: 3, 3: 18},
            "b": {0: 1, 1: 6, 2: 3, 3: 1},
            "c": {0: 1, 2: 3, 3: 1},
        }
        keys = DecryptionGate.generate_client_auth_keys(list(self.counts))
        self.mask = {0: True, 1: False, 2: False, 3: False}
        policy = CustodianPolicy(
            min_class_contributors=3, min_class_samples=10, max_client_class_share=0.8,
            require_verified_release=True,
        )
        shares = split_secret(b"test-key", threshold=3, num_shares=5)
        self.gate = DecryptionGate(
            [KeyCustodian(s.index, policy, keys, key_share=s) for s in shares], threshold=3
        )
        self.manifest = AggregationManifest(
            aggregation_method="class_proto", contributor_ids=list(keys),
            aggregate_digest="aggregate", session_id="session", release_scope="scope",
            class_mask=self.mask, client_class_counts=self.counts,
            attestations=[
                create_attestation(
                    cid, "payload", key, "session", canonical_class_counts_digest(self.counts[cid])
                )
                for cid, key in keys.items()
            ],
        )

    def release(self, actual="aggregate", verify=lambda: "aggregate"):
        self.manifest.approval_digest = compute_approval_digest(
            "session", list(self.counts), self.mask, "aggregate"
        )
        return self.gate.authorize_and_reconstruct_key(
            self.manifest, actual_aggregate_digest=actual, verify_aggregate_fn=verify
        )

    def test_threshold_boundaries_and_replay(self):
        eligibility = compute_class_eligibility(self.counts, 4, 3, 10, 0.8)
        self.assertEqual(eligibility["class_mask"], self.mask)
        self.assertEqual(eligibility["suppression_reasons"],
                         {1: ["k_min"], 2: ["n_min"], 3: ["max_share"]})
        self.assertEqual(self.release(), b"test-key")
        with self.assertRaises(PolicyViolationError):
            self.release()

    def test_require_matching_ciphertext_and_independent_verification(self):
        for actual, verify in [("other", lambda: "aggregate"), ("aggregate", None),
                               ("aggregate", lambda: "other")]:
            with self.subTest(actual=actual, verify=verify), self.assertRaises(PolicyViolationError):
                self.release(actual, verify)

    def test_reject_changed_counts(self):
        self.counts["a"][0] += 1
        with self.assertRaises(PolicyViolationError):
            self.release()

    def test_reject_disallowed_class_even_with_updated_approval(self):
        self.mask[1] = True
        with self.assertRaises(PolicyViolationError):
            self.release()
