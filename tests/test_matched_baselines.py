"""Offline unit tests for WP2: Matched-budget Ampere concat & statistical classifier baselines."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from ppav.aggregation.concat import compute_balanced_client_quotas
from ppav.config import (
    AggregationConfig,
    AmpereConfig,
    CryptoConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    ShamirConfig,
)
from ppav.data.datasets import DatasetBundle
from ppav.sfl.orchestrator import AmpereSFLOrchestrator


def _make_noniid_bundle(num_clients: int = 3, num_classes: int = 4) -> DatasetBundle:
    gen = torch.Generator().manual_seed(123)
    train_loaders = {}
    extract_loaders = {}
    summary = {}
    # Skewed counts per client while every class has >= 12 samples globally
    per_client_class_counts = [
        {0: 10, 1: 2, 2: 6, 3: 2},
        {0: 2, 1: 10, 2: 2, 3: 6},
        {0: 4, 1: 4, 2: 8, 3: 8},
    ]
    for cid in range(num_clients):
        xs, ys = [], []
        for cls, cnt in per_client_class_counts[cid].items():
            xs.append(torch.randn(cnt, 3, 32, 32, generator=gen) + 0.5 * cls)
            ys.append(torch.full((cnt,), cls, dtype=torch.long))
        ds = TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0))
        key = f"uav_{cid}"
        train_loaders[key] = DataLoader(ds, batch_size=8, shuffle=True)
        extract_loaders[key] = DataLoader(ds, batch_size=8, shuffle=False)
        summary[key] = dict(per_client_class_counts[cid])

    test_x = torch.randn(16, 3, 32, 32, generator=gen)
    test_y = torch.arange(num_classes).repeat(4)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=8, shuffle=False)
    return DatasetBundle(
        client_train_loaders=train_loaders,
        client_extract_loaders=extract_loaders,
        test_loader=test_loader,
        partition_summary=summary,
        num_classes=num_classes,
        dataset_name="cifar10",
    )


def test_balanced_client_quotas_hit_exact_budget_and_balance() -> None:
    client_labels = {
        "uav_0": np.array([0] * 100 + [1] * 20 + [2] * 60 + [3] * 20),
        "uav_1": np.array([0] * 20 + [1] * 100 + [2] * 20 + [3] * 60),
        "uav_2": np.array([0] * 40 + [1] * 40 + [2] * 80 + [3] * 80),
    }
    quotas = compute_balanced_client_quotas(client_labels, num_classes=4, total_budget=100)
    total_selected = sum(sum(q.values()) for q in quotas.values())
    assert total_selected == 100
    for cls in range(4):
        cls_total = sum(quotas[cid][cls] for cid in quotas)
        assert cls_total == 25


def test_concat_balanced_budget_orchestrator_e2e() -> None:
    bundle = _make_noniid_bundle()
    cfg = ExperimentConfig(
        seed=42,
        device="cpu",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(client_rounds=1, client_local_epochs=1, server_epochs=2, server_batch_size=8),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="concat",
            concat_sampling="class_balanced",
            concat_total_budget=20,
        ),
    )
    tel = AmpereSFLOrchestrator(cfg, data_bundle=bundle).run(save_outputs=False)
    assert tel.aggregation_stats["num_training_samples"] == 20
    per_cls = tel.aggregation_stats["selected_samples_per_class"]
    assert all(per_cls[str(c)] == 5 for c in range(4))
    assert tel.total_upload_ciphertext_bytes == 20 * tel.activation_dim * 4


@pytest.mark.parametrize("clf_mode", ["gaussian_nb", "linear_calib"])
@pytest.mark.parametrize("cov_mode", ["diagonal", "channel_shared"])
def test_statistical_classifier_baselines_e2e(clf_mode: str, cov_mode: str) -> None:
    bundle = _make_noniid_bundle()
    cfg = ExperimentConfig(
        seed=42,
        device="cpu",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
            server_classifier_mode=clf_mode,
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="class_proto",
            estimate_variance=True,
            covariance_mode=cov_mode,
            synthetic_samples_per_prototype=4,
        ),
    )
    tel = AmpereSFLOrchestrator(cfg, data_bundle=bundle).run(save_outputs=False)
    assert tel.server_classifier_mode == clf_mode
    assert tel.covariance_mode == cov_mode
    assert 0.0 <= tel.final_test_acc <= 1.0
    if clf_mode == "gaussian_nb":
        assert tel.phase3_server_train_sec < 1.0


def test_linear_and_deep_ampere_select_identical_sample_ids_and_fresh_equals_loaded_ckpt(
    tmp_path,
) -> None:
    ckpt_file = tmp_path / "p1_ckpt.pt"
    bundle1 = _make_noniid_bundle()
    # Attach deterministic global sample IDs
    offset = 0
    for cid, loader in bundle1.client_extract_loaders.items():
        n = len(loader.dataset)
        bundle1.client_extract_sample_ids[cid] = list(range(offset, offset + n))
        offset += n

    cfg_deep_fresh = ExperimentConfig(
        seed=42,
        device="cpu",
        phase1_checkpoint_save=str(ckpt_file),
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
            server_classifier_mode="deep_tail",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="concat",
            concat_sampling="class_balanced",
            concat_total_budget=20,
        ),
    )
    tel_deep_fresh = AmpereSFLOrchestrator(cfg_deep_fresh, data_bundle=bundle1).run(save_outputs=False)
    assert ckpt_file.exists()

    # Load checkpoint -> deep_tail must match fresh Phase 1 run identically
    cfg_deep_loaded = ExperimentConfig(
        seed=42,
        device="cpu",
        phase1_checkpoint_load=str(ckpt_file),
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
            server_classifier_mode="deep_tail",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="concat",
            concat_sampling="class_balanced",
            concat_total_budget=20,
        ),
    )
    tel_deep_loaded = AmpereSFLOrchestrator(cfg_deep_loaded, data_bundle=bundle1).run(save_outputs=False)
    assert tel_deep_loaded.phase1_reused_checkpoint is True
    assert tel_deep_loaded.phase3_model_digest == tel_deep_fresh.phase3_model_digest
    assert tel_deep_loaded.final_test_acc == pytest.approx(tel_deep_fresh.final_test_acc, abs=1e-12)

    # Linear head control at exact same budget -> MUST select identical activation sample IDs
    cfg_linear = ExperimentConfig(
        seed=42,
        device="cpu",
        phase1_checkpoint_load=str(ckpt_file),
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
            server_classifier_mode="linear_calib",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="concat",
            concat_sampling="class_balanced",
            concat_total_budget=20,
        ),
    )
    tel_linear = AmpereSFLOrchestrator(cfg_linear, data_bundle=bundle1).run(save_outputs=False)
    assert tel_linear.server_classifier_mode == "linear_calib"
    assert (
        tel_linear.aggregation_stats["selected_sample_ids_sha256"]
        == tel_deep_loaded.aggregation_stats["selected_sample_ids_sha256"]
    )
    assert tel_linear.phase3_model_digest != tel_deep_loaded.phase3_model_digest


def test_same_model_dual_fallback_zero_suppressed_partial_and_all_blocked() -> None:
    bundle = _make_noniid_bundle()

    # Case A: permissive (0 suppressed) -> none == aux_probs and mean_recall_suppressed is None
    cfg_perm = ExperimentConfig(
        seed=42,
        device="cpu",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
            suppressed_class_fallback="none+aux_probs",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="class_proto",
            synthetic_samples_per_prototype=4,
            min_class_contributors=1,
            min_class_samples=1,
            max_client_class_share=1.0,
        ),
    )
    tel_perm = AmpereSFLOrchestrator(cfg_perm, data_bundle=bundle).run(save_outputs=False)
    assert tel_perm.dual_fallback_eval["policy_blocked_all_classes"] is False
    assert tel_perm.dual_fallback_eval["none"]["accuracy"] == pytest.approx(
        tel_perm.dual_fallback_eval["aux_probs"]["accuracy"], abs=1e-12
    )
    assert tel_perm.dual_fallback_eval["none"]["breakdown"]["mean_recall_suppressed"] is None
    assert tel_perm.dual_fallback_eval["phase3_model_digest"] == tel_perm.phase3_model_digest

    # Case B: partial suppression (classes 0 & 1 have max client share 10/16 = 0.625 > 0.55)
    cfg_part = ExperimentConfig(
        seed=42,
        device="cpu",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
            suppressed_class_fallback="none+aux_probs",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="class_proto",
            synthetic_samples_per_prototype=4,
            min_class_contributors=3,
            min_class_samples=10,
            max_client_class_share=0.55,
        ),
    )
    tel_part = AmpereSFLOrchestrator(cfg_part, data_bundle=bundle).run(save_outputs=False)
    assert len(tel_part.suppressed_classes) == 2
    assert tel_part.dual_fallback_eval["none"]["breakdown"]["mean_recall_suppressed"] is not None
    assert tel_part.dual_fallback_eval["aux_probs"]["breakdown"]["class_coverage_ratio"] == pytest.approx(0.5)

    # Case C: all classes blocked (min_class_samples=100 > max 16) -> policy refusal + aux_only_on_refusal
    cfg_all = ExperimentConfig(
        seed=42,
        device="cpu",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
            suppressed_class_fallback="none+aux_probs",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="class_proto",
            synthetic_samples_per_prototype=4,
            min_class_contributors=3,
            min_class_samples=100,
            max_client_class_share=0.8,
        ),
    )
    tel_all = AmpereSFLOrchestrator(cfg_all, data_bundle=bundle).run(save_outputs=False)
    assert tel_all.policy_blocked_all_classes is True
    assert tel_all.dual_fallback_eval["none"] is None
    assert tel_all.dual_fallback_eval["aux_only_on_refusal"]["accuracy"] == pytest.approx(
        tel_all.phase1_aux_test_acc
    )


def test_fedcgs_and_ccvr_orchestrator_e2e() -> None:
    bundle = _make_noniid_bundle()
    cfg_fed = ExperimentConfig(
        seed=42,
        device="cpu",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
            server_classifier_mode="fedcgs_global",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(method="fedcgs_global", covariance_mode="global_full"),
    )
    tel_fed = AmpereSFLOrchestrator(cfg_fed, data_bundle=bundle).run(save_outputs=False)
    assert tel_fed.aggregation_method == "fedcgs_global"
    assert tel_fed.server_training_examples == 0
    assert 0.0 <= tel_fed.final_test_acc <= 1.0

    cfg_ccvr = ExperimentConfig(
        seed=42,
        device="cpu",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
            server_classifier_mode="linear_calib",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="ccvr_full",
            covariance_mode="class_full",
            synthetic_samples_per_prototype=11,
        ),
    )
    tel_ccvr = AmpereSFLOrchestrator(cfg_ccvr, data_bundle=bundle).run(save_outputs=False)
    assert tel_ccvr.aggregation_method == "ccvr_full"
    assert tel_ccvr.server_training_examples == 44
    assert 0.0 <= tel_ccvr.final_test_acc <= 1.0
