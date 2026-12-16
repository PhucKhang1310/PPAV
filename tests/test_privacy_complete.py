"""Offline unit tests for WP4: Complete-statistics privacy attacks, label-only baseline & MIA."""

from __future__ import annotations

from pathlib import Path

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
from ppav.privacy.inversion import (
    audit_singleton_class_privacy,
    evaluate_privacy_regimes,
)
from ppav.sfl.orchestrator import AmpereSFLOrchestrator


def _make_privacy_bundle(num_clients: int = 3, num_classes: int = 4) -> DatasetBundle:
    gen = torch.Generator().manual_seed(55)
    train_loaders, extract_loaders, summary = {}, {}, {}
    for cid in range(num_clients):
        x = torch.randn(24, 3, 32, 32, generator=gen)
        y = torch.arange(num_classes).repeat(6)
        ds = TensorDataset(x, y)
        key = f"uav_{cid}"
        train_loaders[key] = DataLoader(ds, batch_size=8, shuffle=True)
        extract_loaders[key] = DataLoader(ds, batch_size=8, shuffle=False)
        summary[key] = {cls: 6 for cls in range(num_classes)}

    test_x = torch.randn(40, 3, 32, 32, generator=gen)
    test_y = torch.arange(num_classes).repeat(10)
    test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=8, shuffle=False)
    return DatasetBundle(
        client_train_loaders=train_loaders,
        client_extract_loaders=extract_loaders,
        test_loader=test_loader,
        partition_summary=summary,
        num_classes=num_classes,
        dataset_name="cifar10",
    )


def test_singleton_audit_enforces_strict_policy() -> None:
    res = audit_singleton_class_privacy(act_shape=(8, 4, 4), seed=42)
    assert res["global_gate_rejected_single_client"] is True
    assert res["unrestricted_singleton_l2_error"] < 1e-5
    assert res["strict_singleton_suppressed"] is True
    assert res["strict_suppressed_classes"] == [0]


@pytest.mark.parametrize("cov_mode", ["diagonal", "channel_shared"])
def test_complete_stats_privacy_eval_and_disambiguated_mia(tmp_path: Path, cov_mode: str) -> None:
    pytest.importorskip("tenseal")
    bundle = _make_privacy_bundle()
    ckpt_file = tmp_path / "p1_priv.pt"
    cfg = ExperimentConfig(
        seed=42,
        device="cpu",
        output_dir=str(tmp_path / "runs"),
        phase1_checkpoint_save=str(ckpt_file),
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(client_rounds=1, client_local_epochs=1, server_epochs=1, server_batch_size=8),
        crypto=CryptoConfig(
            scheme="ckks",
            ckks_poly_modulus_degree=4096,
            ckks_coeff_mod_bit_sizes=[38, 25, 25, 38],
            ckks_global_scale_bits=25,
        ),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(
            method="class_proto",
            estimate_variance=True,
            covariance_mode=cov_mode,
            synthetic_samples_per_prototype=2,
            pack_classes=True,
        ),
    )
    AmpereSFLOrchestrator(cfg, data_bundle=bundle).run(save_outputs=False)
    assert ckpt_file.exists()

    report = evaluate_privacy_regimes(
        cfg=cfg,
        checkpoint_path=ckpt_file,
        bundle=bundle,
        device=torch.device("cpu"),
        num_targets_per_class=2,
        decoder_epochs=2,
        whitebox_refine_steps=2,
        synth_draws_per_target=2,
        covariance_mode=cov_mode,
        distmatch_steps=3,
        distmatch_batch_size=2,
    )
    regimes = report["regimes"]
    for key in [
        "P00a_class_label_only_empirical",
        "P00b_class_label_only_decoder",
        "P01_plaintext_ampere",
        "P02_decrypted_ckks_concat",
        "P03_ppav_class_proto_mean",
        "P03_ppav_class_proto_best_synth",
        "P03b_complete_stats_surrogate_decoder",
        "P03c_complete_stats_whitebox_distmatch_best",
    ]:
        assert key in regimes
        assert np.isfinite(regimes[key]["psnr_db"]["mean"])
        assert np.isfinite(regimes[key]["ssim"]["mean"])

    mia = report["membership_inference_audit"]
    assert 0.0 <= mia["individual_activation_mia_auc"] <= 1.0
    assert 0.0 <= mia["ppav_class_mean_mia_auc"] <= 1.0
    assert 0.0 <= mia["ppav_diag_gaussian_ll_mia_auc"] <= 1.0
    assert 0.0 <= mia["ppav_complete_stats_aux_lrt_mia_auc"] <= 1.0
    assert 0.0 <= mia["phase1_model_aux_loss_mia_auc"] <= 1.0
    if cov_mode == "channel_shared":
        assert 0.0 <= mia["ppav_channel_cov_ll_mia_auc"] <= 1.0
        assert 0.0 <= mia["ppav_channel_cov_aux_lrt_mia_auc"] <= 1.0

    mr = report["multi_release_cumulative_audit"]
    assert mr["differencing_blocked_by_scope_guard"] is True
    assert mr["unguarded_differencing_max_l2_err"] < 1e-4
    assert set(mr["cumulative_mia_by_releases"].keys()) == {"R_1", "R_2", "R_5"}
