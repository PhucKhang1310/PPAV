"""Offline unit tests for WP1 (Adaptive Prediction Fusion) & WP2 (LDA, QDA, MLP, Aux-KD)."""

from __future__ import annotations

import numpy as np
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
from ppav.data.datasets import DatasetBundle
from ppav.sfl.fusion import (
    FusionParameters,
    calibrate_fusion_parameters,
    fuse_probabilities,
)
from ppav.sfl.orchestrator import AmpereSFLOrchestrator


def _make_bundle_with_val(num_clients: int = 3, num_classes: int = 4) -> DatasetBundle:
    gen = torch.Generator().manual_seed(2027)
    train_loaders, extract_loaders, summary = {}, {}, {}
    for cid in range(num_clients):
        xs, ys = [], []
        for cls in range(num_classes):
            xs.append(torch.randn(5, 3, 32, 32, generator=gen) + 0.4 * cls)
            ys.append(torch.full((5,), cls, dtype=torch.long))
        ds = TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0))
        key = f"uav_{cid}"
        train_loaders[key] = DataLoader(ds, batch_size=8, shuffle=True)
        extract_loaders[key] = DataLoader(ds, batch_size=8, shuffle=False)
        summary[key] = {cls: 5 for cls in range(num_classes)}

    val_x = torch.cat([torch.randn(4, 3, 32, 32, generator=gen) + 0.4 * c for c in range(num_classes)])
    val_y = torch.repeat_interleave(torch.arange(num_classes), 4)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=8, shuffle=False)

    test_x = torch.cat([torch.randn(4, 3, 32, 32, generator=gen) + 0.4 * c for c in range(num_classes)])
    test_y = torch.repeat_interleave(torch.arange(num_classes), 4)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=8, shuffle=False)

    return DatasetBundle(
        client_train_loaders=train_loaders,
        client_extract_loaders=extract_loaders,
        test_loader=test_loader,
        partition_summary=summary,
        num_classes=num_classes,
        dataset_name="cifar10",
        val_loader=val_loader,
    )


@pytest.mark.parametrize("fusion_mode", ["fixed", "confidence", "class_specific"])
def test_fusion_strictly_preserves_suppressed_class_probability_mass(fusion_mode: str) -> None:
    torch.manual_seed(42)
    aux_logits = torch.randn(12, 5)
    srv_logits = torch.randn(12, 5)
    # Give server huge logit on suppressed class 1 -> MUST NOT affect class 1's fused prob!
    srv_logits[:, 1] = 100.0
    params = FusionParameters(
        mode=fusion_mode,
        num_classes=5,
        suppressed_classes=[1, 3],
        temp_aux=1.2,
        temp_srv=0.9,
        fixed_weight=0.6,
        confidence_gamma=1.5,
        class_weights=[0.5, 0.0, 0.7, 0.0, 0.3],
    )
    probs = fuse_probabilities(aux_logits, srv_logits, params)
    p_aux_expected = torch.softmax(aux_logits / 1.2, dim=1)

    # Exact probability mass preservation on suppressed classes 1 & 3
    torch.testing.assert_close(probs[:, 1], p_aux_expected[:, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(probs[:, 3], p_aux_expected[:, 3], atol=1e-5, rtol=1e-5)
    # Total probabilities sum strictly to 1.0
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(12), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("fusion_mode", ["fixed", "confidence", "class_specific"])
def test_fusion_calibration_and_e2e_orchestrator(fusion_mode: str) -> None:
    bundle = _make_bundle_with_val()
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
            server_classifier_mode="linear_calib",
            prediction_fusion_mode=fusion_mode,
            fusion_calibration_source="auto",
            suppressed_class_fallback="aux_probs",
        ),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="class_proto",
            estimate_variance=True,
            synthetic_samples_per_prototype=4,
        ),
    )
    tel = AmpereSFLOrchestrator(cfg, data_bundle=bundle).run(save_outputs=False)
    assert tel.prediction_fusion_mode == fusion_mode
    assert tel.fusion_stats["mode"] == fusion_mode
    assert tel.fusion_stats["calibration_source"] == "val_loader"
    assert 0.0 <= tel.final_test_acc <= 1.0


@pytest.mark.parametrize(
    "clf_mode,cov_mode",
    [
        ("lda", "diagonal"),
        ("lda", "channel_shared"),
        ("qda", "diagonal"),
        ("qda", "channel_shared"),
        ("mlp_calib", "diagonal"),
        ("aux_kd_deep", "diagonal"),
        ("aux_kd_linear", "diagonal"),
    ],
)
def test_wp2_statistical_and_lightweight_classifiers_e2e(clf_mode: str, cov_mode: str) -> None:
    bundle = _make_bundle_with_val()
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
            stat_reg_alpha=0.15,
            mlp_hidden_dim=64,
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
    assert 0.0 <= tel.final_test_acc <= 1.0
    if clf_mode in {"aux_kd_deep", "aux_kd_linear"}:
        assert tel.aux_kd_alpha == pytest.approx(0.5)


def test_calibrate_fusion_parameters_synthetic_logits() -> None:
    torch.manual_seed(7)
    targets = torch.arange(4).repeat(15)
    # Make server accurate and aux noisy -> calibrated fixed weight should favor server (> 0.5)
    srv_logits = torch.nn.functional.one_hot(targets, num_classes=4).float() * 4.0 + 0.1 * torch.randn(60, 4)
    aux_logits = torch.randn(60, 4) * 0.5
    params = calibrate_fusion_parameters(
        mode="fixed",
        aux_logits=aux_logits,
        srv_logits=srv_logits,
        targets=targets,
        num_classes=4,
        suppressed_classes=[],
        calibration_source="val_loader",
    )
    assert params.fixed_weight >= 0.6
    assert params.val_acc_fusion >= params.val_acc_aux
