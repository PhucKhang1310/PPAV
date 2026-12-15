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
