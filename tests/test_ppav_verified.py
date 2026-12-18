"""Paper preset integration tests with synthetic activations and no dataset downloads."""

from pathlib import Path

import numpy as np
import pytest
import torch

from ppav.aggregation.class_proto import NoEligibleClasses
from ppav.aggregation.registry import build_aggregator
from ppav.config import load_config
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
from ppav.sfl.training_server import apply_aux_fallback
from ppav.shamir.custodian import DecryptionGate, PolicyViolationError


PRESET = Path(__file__).parents[1] / "configs/deployments/ppav_verified.yaml"


def test_auxiliary_probability_mass():
    logits = torch.tensor([[0.0, 10.0, 0.0]])
    aux = torch.tensor([[0.1, 0.4, 0.5]]).log()
    mixed = apply_aux_fallback(logits, aux, [1])
    torch.testing.assert_close(mixed, torch.tensor([[0.3, 0.4, 0.3]]))
    torch.testing.assert_close(apply_aux_fallback(logits, aux, []), logits.softmax(1))
    torch.testing.assert_close(apply_aux_fallback(logits, aux, [0, 1, 2]), aux.exp())


def test_verified_ckks_suppression_and_replay():
    pytest.importorskip("tenseal")
    cfg = load_config([PRESET])
    assert cfg.shamir.verify_aggregate and cfg.shamir.threshold == 3
    assert cfg.ampere.suppressed_class_fallback == "aux_probs"
    rng = np.random.default_rng(42)
    crypto = build_crypto_backend(cfg.crypto)
    ctx, secret = crypto.keygen()
    ctx.metadata.update(session_id="test", release_scope="test")
    keys = DecryptionGate.generate_client_auth_keys(["a", "b", "c"])
    gate = build_decryption_gate(secret, ctx, cfg.shamir, keys, cfg.aggregation)
    agg = build_aggregator(cfg.aggregation, num_classes=5)
    uploads = []
    for i, (cid, key) in enumerate(keys.items()):
        # Classes 0 and 4 pass the policy. Class 1 shares a ciphertext with 0.
        labels = np.array([0] * 4 + [4] * 4 + ([1] * 12 if i == 0 else []))
        x = np.full((len(labels), 16, 8, 8), i + 1, dtype=np.float32)
        uploads.append(agg.client_prepare(cid, x, labels, crypto, ctx, key, rng))

    with pytest.raises(NoEligibleClasses):
        agg.server_aggregate(uploads[:1], crypto, ctx, rng)
    result = agg.server_aggregate(uploads, crypto, ctx, rng)
    assert result.metadata["classes_per_ct"] == 4
    assert result.metadata["suppressed_classes"] == [1]
    assert len(result.encrypted_vectors) == 4

    def decrypt():
        return crypto.decrypt_batch_with_gate(
            result.encrypted_vectors, ctx, gate, result.manifest,
            verify_aggregate_fn=result.verify_aggregate_fn,
        )

    vectors = decrypt()
    np.testing.assert_allclose(vectors[0][1], 0, atol=1e-3)
    np.testing.assert_allclose(vectors[2][1], 0, atol=1e-3)
    dataset = agg.post_decrypt(vectors, result, rng)
    np.testing.assert_array_equal(dataset.hard_labels, np.repeat([0, 4], 51))
    np.testing.assert_allclose(dataset.activations[[0, 51]], 2, atol=1e-3)
    with pytest.raises(PolicyViolationError):
        decrypt()
