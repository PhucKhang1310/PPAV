"""Factory helpers for instantiating crypto backends and Shamir DecryptionGates."""

from __future__ import annotations

from ppav.config import AggregationConfig, CryptoConfig, ShamirConfig
from ppav.shamir.custodian import CustodianPolicy, DecryptionGate, KeyCustodian
from ppav.shamir.sss import split_secret
from ppav.shamir.threshold_paillier import split_paillier_private_key

from .base import ActivationCryptoBackend, PublicContext, SecretKeyMaterial
from .ckks_backend import CKKSBackend
from .paillier_backend import PaillierBackend
from .plaintext import PlaintextBackend
from .secagg_backend import SecAggBackend


def build_crypto_backend(cfg: CryptoConfig) -> ActivationCryptoBackend:
    """Instantiate the configured activation-layer encryption backend."""
    scheme = cfg.scheme.lower()
    if scheme == "none":
        return PlaintextBackend()
    if scheme == "secagg":
        return SecAggBackend()
    if scheme == "paillier":
        return PaillierBackend(
            key_size=cfg.paillier_key_size,
            precision_bits=cfg.paillier_precision_bits,
            num_workers=cfg.paillier_num_workers,
        )
    if scheme == "ckks":
        return CKKSBackend(
            poly_modulus_degree=cfg.ckks_poly_modulus_degree,
            coeff_mod_bit_sizes=cfg.ckks_coeff_mod_bit_sizes,
            global_scale_bits=cfg.ckks_global_scale_bits,
        )
    raise ValueError(f"Unknown crypto scheme: {cfg.scheme}")


def build_decryption_gate(
    secret: SecretKeyMaterial,
    pub_ctx: PublicContext,
    shamir_cfg: ShamirConfig,
    client_auth_keys: dict[str, bytes],
    agg_cfg: AggregationConfig | None = None,
) -> DecryptionGate | None:
    """Distribute private key material across `num_custodians` via Shamir's Secret Sharing."""
    if not shamir_cfg.enabled:
        return None

    policy = CustodianPolicy(
        min_contributors=shamir_cfg.min_contributors,
        require_attestations=True,
        min_class_contributors=agg_cfg.min_class_contributors if agg_cfg is not None else 1,
        min_class_samples=agg_cfg.min_class_samples if agg_cfg is not None else 1,
        max_client_class_share=agg_cfg.max_client_class_share if agg_cfg is not None else 1.0,
        require_ciphertext_binding=True,
        prevent_replay=shamir_cfg.prevent_replay,
    )

    use_threshold_partial = (
        shamir_cfg.mode == "threshold_partial" and pub_ctx.scheme == "paillier"
    )

    if use_threshold_partial:
        pub_key, priv_key = PaillierBackend.deserialize_private_key(secret.serialized)
        paillier_shares = split_paillier_private_key(
            n=pub_key.n,
            p=priv_key.p,
            q=priv_key.q,
            threshold=shamir_cfg.threshold,
            num_shares=shamir_cfg.num_custodians,
        )
        custodians = [
            KeyCustodian(
                custodian_id=share.index,
                policy=policy,
                client_auth_keys=client_auth_keys,
                paillier_share=share,
            )
            for share in paillier_shares
        ]
        return DecryptionGate(
            custodians=custodians,
            threshold=shamir_cfg.threshold,
            mode="threshold_partial",
            verify_aggregate=shamir_cfg.verify_aggregate,
        )

    # Unified GF(P) Shamir key_split mode (works identically for CKKS, Paillier, and Plaintext)
    key_shares = split_secret(
        secret=secret.serialized,
        threshold=shamir_cfg.threshold,
        num_shares=shamir_cfg.num_custodians,
    )
    custodians = [
        KeyCustodian(
            custodian_id=share.index,
            policy=policy,
            client_auth_keys=client_auth_keys,
            key_share=share,
        )
        for share in key_shares
    ]
    return DecryptionGate(
        custodians=custodians,
        threshold=shamir_cfg.threshold,
        mode="key_split",
        verify_aggregate=shamir_cfg.verify_aggregate,
    )
