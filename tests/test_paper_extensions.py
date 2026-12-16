"""Offline unit tests for IEEE SMC 2027 paper extensions (checkpoints, FedAvg, privacy, suite)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from ppav.aggregation.class_proto import ClassProtoAggregator
from ppav.config import (
    AggregationConfig,
    AmpereConfig,
    CryptoConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    ShamirConfig,
    load_config,
)
from ppav.data.datasets import DatasetBundle
from ppav.privacy.inversion import (
    FeatureInversionDecoder,
    audit_singleton_class_privacy,
    compute_psnr,
    compute_ssim,
)
from ppav.sfl.orchestrator import AmpereSFLOrchestrator
from ppav.shamir.custodian import PolicyViolationError


def _make_offline_bundle(
    num_clients: int = 3, num_classes: int = 4, dataset_name: str = "cifar10"
) -> DatasetBundle:
    gen = torch.Generator().manual_seed(77)
    train_loaders = {}
    extract_loaders = {}
    summary = {}
    for cid in range(num_clients):
        x = torch.randn(16, 3, 32, 32, generator=gen)
        y = torch.arange(num_classes).repeat(4)
        ds = TensorDataset(x, y)
        key = f"uav_{cid}"
        train_loaders[key] = DataLoader(ds, batch_size=8, shuffle=True)
        extract_loaders[key] = DataLoader(ds, batch_size=8, shuffle=False)
        summary[key] = {cls: 4 for cls in range(num_classes)}

    test_x = torch.randn(16, 3, 32, 32, generator=gen)
    test_y = torch.arange(num_classes).repeat(4)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=8, shuffle=False)

    return DatasetBundle(
        client_train_loaders=train_loaders,
        client_extract_loaders=extract_loaders,
        test_loader=test_loader,
        partition_summary=summary,
        num_classes=num_classes,
        dataset_name=dataset_name,
    )


def test_phase1_checkpoint_save_and_reuse(tmp_path: Path) -> None:
    bundle = _make_offline_bundle(num_clients=3, num_classes=4)
    ckpt_file = tmp_path / "p1.pt"

    base_kwargs = dict(
        seed=42,
        device="cpu",
        output_dir=str(tmp_path / "runs"),
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(client_rounds=1, client_local_epochs=1, server_epochs=1, server_batch_size=8),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
    )

    cfg_save = ExperimentConfig(
        **base_kwargs,
        experiment_tag="B04_plain_proto",
        phase1_checkpoint_save=str(ckpt_file),
        aggregation=AggregationConfig(method="class_proto", synthetic_samples_per_prototype=2),
    )
    t1 = AmpereSFLOrchestrator(cfg_save, data_bundle=bundle).run(save_outputs=True)
    assert ckpt_file.exists()
    assert not t1.phase1_reused_checkpoint
    assert t1.phase1_model_comm_bytes > 0
    assert t1.min_observed_class_contributors == 3

    cfg_load = ExperimentConfig(
        **base_kwargs,
        experiment_tag="B03_ampere_concat",
        phase1_checkpoint_load=str(ckpt_file),
        aggregation=AggregationConfig(method="concat"),
    )
    t2 = AmpereSFLOrchestrator(cfg_load, data_bundle=bundle).run(save_outputs=True)
    assert t2.phase1_reused_checkpoint
    assert t2.phase1_aux_test_acc == pytest.approx(t1.phase1_aux_test_acc)
    assert t2.phase1_aux_macro_f1 == pytest.approx(t1.phase1_aux_macro_f1)
    assert t2.phase1_model_comm_bytes == t1.phase1_model_comm_bytes

    # Mismatched seed must be rejected
    cfg_bad = ExperimentConfig(
        **{**base_kwargs, "seed": 43},
        phase1_checkpoint_load=str(ckpt_file),
        aggregation=AggregationConfig(method="concat"),
    )
    with pytest.raises(ValueError, match="signature mismatch"):
        AmpereSFLOrchestrator(cfg_bad, data_bundle=bundle).run(save_outputs=False)


def test_fedavg_baseline_mode(tmp_path: Path) -> None:
    bundle = _make_offline_bundle(num_clients=3, num_classes=4)
    cfg = ExperimentConfig(
        seed=42,
        device="cpu",
        output_dir=str(tmp_path / "runs"),
        training_mode="fedavg",
        experiment_tag="B02_fedavg",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3),
        ampere=AmpereConfig(client_rounds=1, client_local_epochs=1),
    )
    t = AmpereSFLOrchestrator(cfg, data_bundle=bundle).run(save_outputs=True)
    assert t.training_mode == "fedavg"
    assert t.aggregation_method == "fedavg"
    assert t.phase1_model_comm_bytes > 0
    assert 0.0 <= t.final_test_acc <= 1.0
    assert 0.0 <= t.final_macro_f1 <= 1.0


def test_singleton_privacy_audit_and_inversion_metrics() -> None:
    audit = audit_singleton_class_privacy(act_shape=(4, 4, 4), seed=42)
    assert audit["global_gate_rejected_single_client"] is True
    assert audit["unrestricted_singleton_l2_error"] < 1e-4
    assert audit["strict_singleton_suppressed"] is True
    assert audit["strict_suppressed_classes"] == [0]

    # Metric sanity: identical images -> high PSNR and SSIM == 1.0
    img = torch.rand(4, 3, 32, 32)
    psnr_id = compute_psnr(img, img)
    ssim_id = compute_ssim(img, img)
    assert torch.all(psnr_id > 50.0)
    assert torch.allclose(ssim_id, torch.ones_like(ssim_id), atol=1e-4)

    decoder = FeatureInversionDecoder(act_shape=(16, 8, 8), target_size=32)
    out = decoder(torch.randn(2, 16, 8, 8))
    assert out.shape == (2, 3, 32, 32)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_config_cifar100_auto_num_classes() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(
        [repo_root / "configs/base.yaml", repo_root / "configs/paper_smc2027.yaml"],
        overrides=["dataset.name=cifar100"],
    )
    assert cfg.dataset.name == "cifar100"
    assert cfg.dataset.num_classes == 100


def test_paper_suite_plan_generation() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_paper_suite  # type: ignore[import-not-found]

    plan = run_paper_suite.build_experiment_plan(
        suites=["p1", "e1", "p2", "p3", "e2", "p4"],
        seeds=[42, 43, 44],
        paillier_workers=8,
        skip_paillier=False,
        include_fedavg_noniid=False,
        cifar100_rounds=10,
        cifar100_pilot=False,
    )
    tags = {spec.tag for spec in plan}
    assert "B05_ppav_ckks_proto" in tags
    assert "B03_ampere_plain_concat" in tags
    assert "B02_fedavg_full_resnet18" in tags
    assert "E01_cut3_ckks_multi_proto" in tags
    assert "H01_alpha0.1_ppav_ckks_strict_k3" in tags
    assert "D1_cifar100_ppav_ckks" in tags
    assert "E02_scale_n10_ppav_ckks" in tags
    assert "E02_scale_n20_ppav_ckks" in tags


def test_class_proto_all_suppressed_raises() -> None:
    from ppav.crypto.registry import build_crypto_backend
    from ppav.shamir.custodian import DecryptionGate

    rng = np.random.default_rng(7)
    crypto = build_crypto_backend(CryptoConfig(scheme="none"))
    pub_ctx, _ = crypto.keygen()
    auth = DecryptionGate.generate_client_auth_keys(["uav_0"])
    agg = ClassProtoAggregator(num_classes=2, min_class_contributors=3)
    upload = agg.client_prepare(
        "uav_0",
        np.ones((2, 2, 2, 2), dtype=np.float32),
        np.array([0, 1], dtype=np.int64),
        crypto,
        pub_ctx,
        auth["uav_0"],
        rng,
    )
    with pytest.raises(PolicyViolationError):
        agg.server_aggregate([upload], crypto, pub_ctx, rng)


def test_cross_class_packing_and_homomorphic_suppression() -> None:
    from ppav.crypto.registry import build_crypto_backend
    from ppav.shamir.custodian import DecryptionGate

    rng = np.random.default_rng(123)
    client_ids = ["uav_0", "uav_1", "uav_2"]
    auth = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(CryptoConfig(scheme="none"))
    pub_ctx, secret = crypto.keygen()
    # Simulate 4,096 CKKS slots with 8-element activations -> 4 classes packed in 1 ct
    pub_ctx.metadata["slot_count"] = 32
    act_shape = (2, 2, 2)  # 8 dims -> 32 // 8 = 4 classes per ciphertext

    # Class 0 appears ONLY in uav_0; classes 1..5 appear in all 3 clients
    per_client: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_x, all_y = [], []
    for idx, cid in enumerate(client_ids):
        cls_list = [0, 1, 2, 3, 4, 5] if idx == 0 else [1, 2, 3, 4, 5]
        labels = np.repeat(np.array(cls_list, dtype=np.int64), 2)
        acts = np.stack(
            [rng.normal(loc=float(y) + 1.0, scale=0.1, size=act_shape).astype(np.float32) for y in labels],
            axis=0,
        )
        per_client[cid] = (acts, labels)
        all_x.append(acts)
        all_y.append(labels)
    cat_x = np.concatenate(all_x, axis=0)
    cat_y = np.concatenate(all_y, axis=0)

    agg = ClassProtoAggregator(
        num_classes=6,
        estimate_variance=True,
        synthetic_samples_per_prototype=0,
        min_class_contributors=3,
        pack_classes=True,
    )
    uploads = [
        agg.client_prepare(cid, *per_client[cid], crypto, pub_ctx, auth[cid], rng)
        for cid in client_ids
    ]
    # 6 classes packed 4 per ct -> 2 groups x 2 moments = 4 vectors per client
    assert len(uploads[0].payload["packed_sums"]) == 2
    enc_agg = agg.server_aggregate(uploads, crypto, pub_ctx, rng)
    assert enc_agg.metadata["packed"] is True
    assert enc_agg.metadata["suppressed_classes"] == [0]

    dec = crypto.decrypt_batch_from_key_bytes(enc_agg.encrypted_vectors, secret.serialized, pub_ctx)
    # Slot 0 (suppressed class 0) in group 0 must be cryptographically zeroed BEFORE decryption
    np.testing.assert_allclose(dec[0][0], np.zeros(act_shape, dtype=np.float32), atol=1e-6)

    ds = agg.post_decrypt(dec, enc_agg, rng)
    assert ds.hard_labels is not None
    assert sorted(ds.hard_labels.tolist()) == [1, 2, 3, 4, 5]
    for pos, cls in enumerate(ds.hard_labels.tolist()):
        np.testing.assert_allclose(ds.activations[pos], np.mean(cat_x[cat_y == cls], axis=0), atol=1e-4)


def test_cross_class_packing_with_ckks() -> None:
    pytest.importorskip("tenseal")
    from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
    from ppav.shamir.custodian import DecryptionGate

    rng = np.random.default_rng(7)
    client_ids = ["uav_0", "uav_1", "uav_2"]
    auth = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(
        CryptoConfig(
            scheme="ckks",
            ckks_poly_modulus_degree=8192,
            ckks_coeff_mod_bit_sizes=[60, 40, 40, 60],
            ckks_global_scale_bits=40,
        )
    )
    pub_ctx, secret = crypto.keygen()
    gate = build_decryption_gate(
        secret, pub_ctx, ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3), auth
    )

    act_shape = (16, 4, 4)  # 256 dims -> 2048 // 256 = 8 classes/ct
    agg_unpacked = ClassProtoAggregator(num_classes=6, synthetic_samples_per_prototype=0, pack_classes=False)
    agg_packed = ClassProtoAggregator(num_classes=6, synthetic_samples_per_prototype=0, pack_classes=True)

    per_client = {}
    for cid in client_ids:
        lbls = np.repeat(np.arange(6, dtype=np.int64), 2)
        acts = rng.normal(loc=1.0, scale=0.3, size=(len(lbls), *act_shape)).astype(np.float32)
        per_client[cid] = (acts, lbls)

    up_unp = [agg_unpacked.client_prepare(c, *per_client[c], crypto, pub_ctx, auth[c], rng) for c in client_ids]
    up_pck = [agg_packed.client_prepare(c, *per_client[c], crypto, pub_ctx, auth[c], rng) for c in client_ids]
    assert sum(u.total_bytes for u in up_pck) < sum(u.total_bytes for u in up_unp) / 3.0

    enc_agg = agg_packed.server_aggregate(up_pck, crypto, pub_ctx, rng)
    dec = crypto.decrypt_batch_with_gate(enc_agg.encrypted_vectors, pub_ctx=pub_ctx, gate=gate, manifest=enc_agg.manifest)
    ds = agg_packed.post_decrypt(dec, enc_agg, rng)
    assert ds.stats["packed_classes"] is True
    assert ds.stats["num_prototypes"] == 6


def test_secagg_pairwise_mask_cancellation_noniid() -> None:
    from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
    from ppav.shamir.custodian import DecryptionGate

    rng = np.random.default_rng(19)
    client_ids = ["uav_0", "uav_1", "uav_2"]
    auth = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(CryptoConfig(scheme="secagg"))
    pub_ctx, secret = crypto.keygen()
    pub_ctx.metadata["client_ids"] = list(client_ids)
    gate = build_decryption_gate(
        secret, pub_ctx, ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3), auth
    )

    act_shape = (2, 2, 2)
    # Deliberately omit class 0 on uav_2 to verify non-IID mask cancellation
    per_client = {
        "uav_0": (rng.normal(2.0, 0.2, (4, *act_shape)).astype(np.float32), np.array([0, 0, 1, 1])),
        "uav_1": (rng.normal(1.0, 0.2, (4, *act_shape)).astype(np.float32), np.array([0, 0, 1, 1])),
        "uav_2": (rng.normal(0.5, 0.2, (2, *act_shape)).astype(np.float32), np.array([1, 1])),
    }
    agg = ClassProtoAggregator(num_classes=2, estimate_variance=True, synthetic_samples_per_prototype=0)
    uploads = [
        agg.client_prepare(cid, *per_client[cid], crypto, pub_ctx, auth[cid], rng)
        for cid in client_ids
    ]
    # Individual masked upload must NOT equal plaintext sum
    raw_u0_cls0 = np.sum(per_client["uav_0"][0][:2], axis=0)
    decoded_u0_only = crypto.decrypt_tensor_from_key_bytes(uploads[0].payload["sums"][0], b"", pub_ctx)
    assert float(np.linalg.norm(decoded_u0_only - raw_u0_cls0)) > 1e3

    enc_agg = agg.server_aggregate(uploads, crypto, pub_ctx, rng)
    dec = crypto.decrypt_batch_with_gate(enc_agg.encrypted_vectors, pub_ctx=pub_ctx, gate=gate, manifest=enc_agg.manifest)
    ds = agg.post_decrypt(dec, enc_agg, rng)
    expected_c0 = np.mean(np.concatenate([per_client["uav_0"][0][:2], per_client["uav_1"][0][:2]], axis=0), axis=0)
    np.testing.assert_allclose(ds.activations[0], expected_c0, atol=1e-4)


def test_suppressed_class_aux_fallback_and_aux_pool_size(tmp_path: Path) -> None:
    bundle = _make_offline_bundle(num_clients=3, num_classes=4)
    # Remove class 0 from uav_1 and uav_2 so class 0 has only 1 contributor
    for cid in ("uav_1", "uav_2"):
        x = torch.randn(12, 3, 32, 32)
        y = torch.tensor([1, 2, 3] * 4, dtype=torch.long)
        ds = TensorDataset(x, y)
        bundle.client_train_loaders[cid] = DataLoader(ds, batch_size=6, shuffle=True)
        bundle.client_extract_loaders[cid] = DataLoader(ds, batch_size=6, shuffle=False)
        bundle.partition_summary[cid] = {0: 0, 1: 4, 2: 4, 3: 4}

    cfg = ExperimentConfig(
        seed=42,
        device="cpu",
        output_dir=str(tmp_path / "runs"),
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=6, num_workers=0),
        model=ModelConfig(
            backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=64, aux_pool_size=2
        ),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=1,
            server_batch_size=6,
            suppressed_class_fallback="aux_probs",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="class_proto",
            synthetic_samples_per_prototype=2,
            min_class_contributors=3,
        ),
    )
    t = AmpereSFLOrchestrator(cfg, data_bundle=bundle).run(save_outputs=True)
    assert t.suppressed_classes == [0]
    assert t.suppressed_class_fallback == "aux_probs"
    assert t.reconstructed_e2e_sec >= t.phase1_client_train_sec


def test_remaining_suites_plan_generation() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_paper_suite  # type: ignore[import-not-found]

    plan = run_paper_suite.build_experiment_plan(
        suites=["r1_pack", "r2_c100_synth", "r2_c100_diag", "r3_fallback", "r4_secagg", "r5_paillier"],
        seeds=[42, 43, 44],
        paillier_workers=8,
        skip_paillier=False,
        include_fedavg_noniid=False,
        cifar100_rounds=10,
        cifar100_pilot=False,
    )
    tags = {spec.tag for spec in plan}
    assert "R1_cifar10_ppav_ckks_packed" in tags
    assert "R1_cifar100_ppav_ckks_packed" in tags
    assert "R1_scale_n20_ppav_ckks_packed" in tags
    assert "R2_cifar100_ckks_packed_synth50" in tags
    assert "R2_cifar100_ckks_packed_synth100" in tags
    assert "R2_cifar100_ckks_packed_synth200" in tags
    assert "R2_cifar100_ckks_packed_synth300" in tags
    assert "R2_cifar100_auxp2_ppav_ckks_packed_synth200" in tags
    assert "R3_alpha0.1_strict_k3_aux_fallback" in tags
    assert "R4_cifar10_secagg_class_proto" in tags
    assert "R4_cifar100_secagg_class_proto" in tags
    assert "B06_paillier_class_proto" in tags

    f_plan = run_paper_suite.build_experiment_plan(
        suites=["f1_ampere_fresh", "f2_packed_strict"],
        seeds=[42, 43, 44],
        paillier_workers=8,
        skip_paillier=True,
        include_fedavg_noniid=False,
        cifar100_rounds=10,
        cifar100_pilot=False,
    )
    f_tags = {spec.tag for spec in f_plan}
    assert "F01_ampere_e2e_fresh" in f_tags
    assert "F02_alpha0.1_strict_k3_packed_no_fallback" in f_tags
    assert all(spec.ckpt_key is None for spec in f_plan if spec.tag == "F01_ampere_e2e_fresh")


def test_membership_inference_leakage_and_secagg_dropout_audit() -> None:
    from ppav.privacy.inversion import _evaluate_membership_leakage

    rng = np.random.default_rng(11)
    # Identically distributed members & non-members around 2 class means
    members = np.concatenate(
        [rng.normal(0.0, 1.0, (20, 4, 4, 4)), rng.normal(3.0, 1.0, (20, 4, 4, 4))], axis=0
    ).astype(np.float32)
    m_lbls = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    nonmembers = np.concatenate(
        [rng.normal(0.0, 1.0, (20, 4, 4, 4)), rng.normal(3.0, 1.0, (20, 4, 4, 4))], axis=0
    ).astype(np.float32)
    nm_lbls = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    class_means = {
        0: np.mean(members[m_lbls == 0], axis=0),
        1: np.mean(members[m_lbls == 1], axis=0),
    }

    mia = _evaluate_membership_leakage(members, m_lbls, nonmembers, nm_lbls, class_means)
    assert mia["individual_activation_mia_auc"] == pytest.approx(1.0)
    assert 0.25 <= mia["ppav_class_mean_mia_auc"] <= 0.75

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import audit_secagg_protocol  # type: ignore[import-not-found]

    proto = audit_secagg_protocol.compute_bonawitz_protocol_bytes(num_clients=5, num_classes=10)
    assert proto["interactive_rounds"] == 4
    assert proto["payload_only_mib"] == pytest.approx(0.78125, abs=1e-3)

    dropout = audit_secagg_protocol.run_live_dropout_comparison(
        num_clients=5, num_classes=4, act_shape=(2, 2, 2), seed=42
    )
    assert dropout["secagg_without_round3_recovery"]["catastrophic_mask_failure"] is True


def test_real_ckks_packed_suppression_zeros_suppressed_slot() -> None:
    pytest.importorskip("tenseal")
    from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
    from ppav.shamir.custodian import DecryptionGate

    rng = np.random.default_rng(55)
    client_ids = ["uav_0", "uav_1", "uav_2"]
    auth = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(
        CryptoConfig(
            scheme="ckks",
            ckks_poly_modulus_degree=8192,
            ckks_coeff_mod_bit_sizes=[60, 40, 40, 60],
            ckks_global_scale_bits=40,
        )
    )
    pub_ctx, secret = crypto.keygen()
    gate = build_decryption_gate(
        secret, pub_ctx, ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3), auth
    )

    act_shape = (8, 4, 4)  # 128 dims -> 2048 // 128 = 16 classes/ct (all 4 classes share 1 ct!)
    # Class 0 appears ONLY on uav_0; classes 1,2,3 appear on all 3 clients
    per_client = {}
    for idx, cid in enumerate(client_ids):
        cls_list = [0, 1, 2, 3] if idx == 0 else [1, 2, 3]
        lbls = np.repeat(np.array(cls_list, dtype=np.int64), 2)
        acts = rng.normal(loc=2.0, scale=0.2, size=(len(lbls), *act_shape)).astype(np.float32)
        per_client[cid] = (acts, lbls)

    agg = ClassProtoAggregator(
        num_classes=4,
        estimate_variance=True,
        synthetic_samples_per_prototype=0,
        min_class_contributors=3,
        pack_classes=True,
    )
    uploads = [agg.client_prepare(c, *per_client[c], crypto, pub_ctx, auth[c], rng) for c in client_ids]
    enc_agg = agg.server_aggregate(uploads, crypto, pub_ctx, rng)
    dec = crypto.decrypt_batch_with_gate(
        enc_agg.encrypted_vectors, pub_ctx=pub_ctx, gate=gate, manifest=enc_agg.manifest
    )
    # Suppressed class 0 shares group 0 with classes 1,2,3 -> slot 0 MUST decrypt to ~0
    assert float(np.max(np.abs(dec[0][0]))) < 1e-4
    assert float(np.max(np.abs(dec[1][0]))) < 1e-4
