"""Unit tests for WP6: MobileNetV2 split compatibility, presets, and new suite plan."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from export_repro_manifest import validate_preset_configs  # noqa: E402
from run_paper_suite import build_experiment_plan  # noqa: E402
from ppav.config import (  # noqa: E402
    AggregationConfig,
    AmpereConfig,
    CryptoConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    ShamirConfig,
)
from ppav.data.datasets import DatasetBundle  # noqa: E402
from ppav.sfl.orchestrator import AmpereSFLOrchestrator  # noqa: E402


def test_experiment_preset_yaml_files_load_and_validate() -> None:
    validated = validate_preset_configs()
    assert len(validated) >= 7
    assert "deployments/ppav_efficient.yaml" in validated
    assert "deployments/ppav_verified.yaml" in validated
    assert "deployments/ppav_enhanced.yaml" in validated
    assert all(validated.values())


def test_new_tier_suites_plan_and_reuse_existing_checkpoints() -> None:
    plan = build_experiment_plan(
        suites=[
            "t1_baselines",
            "t1_verify_ablation",
            "t2_cov_shrinkage",
            "t2_covariance",
            "t3_mobilenet",
            "wp1_fusion",
            "wp2_classifiers",
            "wp3_deployments",
            "wp6_multiseed",
        ],
        seeds=[42, 43, 44],
        paillier_workers=4,
        skip_paillier=True,
        include_fedavg_noniid=False,
        cifar100_rounds=10,
        cifar100_pilot=False,
        cov_shrinkage=0.05,
    )
    tags = {spec.tag for spec in plan}
    for expected in [
        "T01_ampere_balanced_510",
        "T02_ampere_comm_matched_ckks",
        "T03_cifar10_stat_gaussian_nb",
        "T03b_cifar10_stat_linear_calib",
        "T06_ablation_packed_verify_on",
        "T06_ablation_packed_verify_off",
        "T08_shrink_cifar10_lam0p05",
        "T09_shrink_cifar100_lam0p05",
        "T08_cifar10_channel_cov",
        "T09_cifar100_channel_cov",
        "T10_alpha0.1_channel_cov",
        "T12_mobilenetv2_ampere_plain",
        "T13_mobilenetv2_ppav_ckks_packed",
        "T12_mobilenetv2_cifar100_ampere_plain",
        "T13c_mobilenetv2_cifar100_ppav_linear",
        "WP1_cifar10_fusion_fixed",
        "WP1_cifar10_fusion_confidence",
        "WP1_cifar10_fusion_class_specific",
        "WP1_cifar100_fusion_confidence",
        "WP1_alpha0.1_strict_ext_fusion_confidence",
        "WP2_cifar100_lda",
        "WP2_cifar100_qda",
        "WP2_cifar100_mlp",
        "WP2_cifar100_aux_kd_linear",
        "WP3_cifar10_secagg_linear",
        "WP3_cifar100_secagg_linear",
        "WP3_cifar10_alpha0.5_verified_strict_fallback",
        "WP3_ablation_alpha0.1_only_kmin3",
        "WP3_ablation_alpha0.1_only_rho08",
    ]:
        assert expected in tags

    # Verify Tier 1 & Tier 2 CIFAR-10 runs reuse canonical Phase 1 checkpoint naming
    t08_ckpts = {s.ckpt_key for s in plan if s.tag == "T08_cifar10_channel_cov"}
    assert t08_ckpts == {
        "cifar10_dir0.5_n5_cut3_bn16_r10_s42",
        "cifar10_dir0.5_n5_cut3_bn16_r10_s43",
        "cifar10_dir0.5_n5_cut3_bn16_r10_s44",
    }


def test_mobilenetv2_with_channel_covariance_smoke() -> None:
    gen = torch.Generator().manual_seed(17)
    train_loaders, extract_loaders, summary = {}, {}, {}
    for cid in range(3):
        x = torch.randn(16, 3, 32, 32, generator=gen)
        y = torch.arange(4).repeat(4)
        ds = TensorDataset(x, y)
        key = f"uav_{cid}"
        train_loaders[key] = DataLoader(ds, batch_size=8, shuffle=True)
        extract_loaders[key] = DataLoader(ds, batch_size=8, shuffle=False)
        summary[key] = {cls: 4 for cls in range(4)}
    test_loader = DataLoader(
        TensorDataset(torch.randn(16, 3, 32, 32, generator=gen), torch.arange(4).repeat(4)),
        batch_size=8,
        shuffle=False,
    )
    bundle = DatasetBundle(
        client_train_loaders=train_loaders,
        client_extract_loaders=extract_loaders,
        test_loader=test_loader,
        partition_summary=summary,
        num_classes=4,
    )
    cfg = ExperimentConfig(
        seed=42,
        device="cpu",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="mobilenet_v2", cut_layer=3, bottleneck_channels=16, aux_hidden_dim=32),
        ampere=AmpereConfig(client_rounds=1, client_local_epochs=1, server_epochs=1, server_batch_size=8),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="class_proto",
            estimate_variance=True,
            covariance_mode="channel_shared",
            synthetic_samples_per_prototype=2,
        ),
    )
    tel = AmpereSFLOrchestrator(cfg, data_bundle=bundle).run(save_outputs=False)
    assert tel.backbone == "mobilenet_v2"
    assert tel.covariance_mode == "channel_shared"
    assert tel.phase2_cov_upload_bytes > 0
    assert 0.0 <= tel.final_test_acc <= 1.0
