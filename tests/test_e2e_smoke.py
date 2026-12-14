"""Offline end-to-end smoke tests for the Ampere SFL Orchestrator."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from ppav.config import (
    AggregationConfig,
    AmpereConfig,
    CryptoConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    ShamirConfig,
)
from ppav.data.datasets import CIFAR10Bundle
from ppav.sfl.orchestrator import AmpereSFLOrchestrator


def _make_offline_cifar_bundle(num_clients: int = 3, num_classes: int = 4) -> CIFAR10Bundle:
    gen = torch.Generator().manual_seed(99)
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

    return CIFAR10Bundle(
        client_train_loaders=train_loaders,
        client_extract_loaders=extract_loaders,
        test_loader=test_loader,
        partition_summary=summary,
        num_classes=num_classes,
    )


@pytest.mark.parametrize(
    "scheme,method",
    [
        ("none", "concat"),
        ("none", "class_proto"),
        ("none", "multi_proto"),
        ("none", "mixup"),
        ("ckks", "multi_proto"),
        ("paillier", "class_proto"),
    ],
)
def test_e2e_ampere_orchestrator_smoke(scheme: str, method: str) -> None:
    if scheme == "ckks":
        pytest.importorskip("tenseal")
    if scheme == "paillier":
        pytest.importorskip("phe")

    bundle = _make_offline_cifar_bundle(num_clients=3, num_classes=4)
    cfg = ExperimentConfig(
        seed=42,
        device="cpu",
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(
            backbone="resnet18",
            cut_layer=3,
            # Compact bottleneck keeps Paillier unit smoke test fast
            bottleneck_channels=2 if scheme == "paillier" else 8,
            aux_hidden_dim=32,
        ),
        ampere=AmpereConfig(
            client_rounds=1,
            client_local_epochs=1,
            server_epochs=2,
            server_batch_size=8,
        ),
        crypto=CryptoConfig(
            scheme=scheme,
            paillier_key_size=512,
            ckks_poly_modulus_degree=4096,
            ckks_coeff_mod_bit_sizes=[30, 20, 20, 30],
            ckks_global_scale_bits=20,
        ),
        shamir=ShamirConfig(
            enabled=True,
            num_custodians=3,
            threshold=2,
            mode="threshold_partial" if scheme == "paillier" else "key_split",
            min_contributors=3,
        ),
        aggregation=AggregationConfig(
            method=method,
            prototypes_per_class=2,
            alignment="fed_kmeans" if method == "multi_proto" else "shared_anchors",
            fed_kmeans_rounds=1,
            estimate_variance=(scheme != "paillier"),
            synthetic_samples_per_prototype=2,
            mixup_num_samples=8,
            mixup_group_size=3,
        ),
    )

    orchestrator = AmpereSFLOrchestrator(cfg, data_bundle=bundle)
    telemetry = orchestrator.run(save_outputs=False)

    assert 0.0 <= telemetry.final_test_acc <= 1.0
    assert telemetry.total_upload_ciphertext_bytes > 0
    assert telemetry.total_plaintext_bytes > 0
