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
