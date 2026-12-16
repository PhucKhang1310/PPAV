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
    build_contributor_privacy_splits,
    evaluate_contributor_privacy_audit,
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
            ckks_poly_modulus_degree=8192,
            ckks_coeff_mod_bit_sizes=[60, 40, 40, 60],
            ckks_global_scale_bits=40,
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


def test_contributor_privacy_splits_disjoint_deterministic_and_absent_class() -> None:
    # Build synthetic bundle where class 3 is absent from training cohort (noncontributor)
    gen = torch.Generator().manual_seed(77)
    train_loaders, extract_loaders, summary, sample_ids = {}, {}, {}, {}
    offset = 0
    for cid in range(3):
        xs, ys = [], []
        c_hist = {}
        for cls in range(4):
            cnt = 0 if cls == 3 else (10 if (cls == 0 and cid == 0) else 4)
            c_hist[cls] = cnt
            if cnt > 0:
                xs.append(torch.randn(cnt, 3, 32, 32, generator=gen))
                ys.append(torch.full((cnt,), cls, dtype=torch.long))
        ds = TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0))
        key = f"uav_{cid}"
        train_loaders[key] = DataLoader(ds, batch_size=8, shuffle=True)
        extract_loaders[key] = DataLoader(ds, batch_size=8, shuffle=False)
        summary[key] = c_hist
        sample_ids[key] = list(range(offset, offset + len(ds)))
        offset += len(ds)

    test_x = torch.randn(40, 3, 32, 32, generator=gen)
    test_y = torch.arange(4).repeat(10)
    bundle = DatasetBundle(
        client_train_loaders=train_loaders,
        client_extract_loaders=extract_loaders,
        test_loader=DataLoader(TensorDataset(test_x, test_y), batch_size=8, shuffle=False),
        partition_summary=summary,
        num_classes=4,
        dataset_name="eurosat",
        client_extract_sample_ids=sample_ids,
        test_sample_ids=list(range(offset + 100, offset + 140)),
    )

    s1 = build_contributor_privacy_splits(bundle, num_targets_per_class=5, seed=42)
    s2 = build_contributor_privacy_splits(bundle, num_targets_per_class=5, seed=42)

    # Identical across repeated calls
    assert s1["split_digests"] == s2["split_digests"]
    assert s1["member_ids"] == s2["member_ids"]
    assert s1["nonmember_ids"] == s2["nonmember_ids"]
    assert s1["shadow_ids"] == s2["shadow_ids"]
    # Noncontributor class 3 disclosed & zero targets
    assert s1["noncontributor_classes"] == [3]
    assert s1["per_class_matched_counts"]["3"] == 0
    assert "3" in s1["shortages"]
    # Strict disjointness & 1:1 label alignment
    assert set(s1["member_ids"]).isdisjoint(set(s1["shadow_ids"]))
    assert set(s1["nonmember_ids"]).isdisjoint(set(s1["shadow_ids"]))
    assert set(s1["member_ids"]).isdisjoint(set(s1["nonmember_ids"]))
    assert torch.equal(s1["member_lbls"], s1["nonmember_lbls"])


def test_contributor_privacy_audit_permissive_vs_strict_masking_no_zero_imputation(
    tmp_path: Path,
) -> None:
    # Build bundle where class 0 & 1 pass strict (k>=3, N>=10, max_share<=0.8),
    # while class 2 fails strict (only 1 client holds all 12 samples -> share=1.0 > 0.8 & k=1 < 3)
    gen = torch.Generator().manual_seed(99)
    per_client = [
        {0: 5, 1: 4, 2: 12, 3: 0},
        {0: 5, 1: 4, 2: 0, 3: 0},
        {0: 5, 1: 4, 2: 0, 3: 0},
    ]
    train_loaders, extract_loaders, sample_ids = {}, {}, {}
    offset = 0
    for cid, hist in enumerate(per_client):
        xs, ys = [], []
        for cls, cnt in hist.items():
            if cnt > 0:
                xs.append(torch.randn(cnt, 3, 32, 32, generator=gen))
                ys.append(torch.full((cnt,), cls, dtype=torch.long))
        ds = TensorDataset(torch.cat(xs, dim=0), torch.cat(ys, dim=0))
        key = f"uav_{cid}"
        train_loaders[key] = DataLoader(ds, batch_size=8, shuffle=True)
        extract_loaders[key] = DataLoader(ds, batch_size=8, shuffle=False)
        sample_ids[key] = list(range(offset, offset + len(ds)))
        offset += len(ds)

    test_x = torch.randn(40, 3, 32, 32, generator=gen)
    test_y = torch.arange(4).repeat(10)
    bundle = DatasetBundle(
        client_train_loaders=train_loaders,
        client_extract_loaders=extract_loaders,
        test_loader=DataLoader(TensorDataset(test_x, test_y), batch_size=8, shuffle=False),
        partition_summary={f"uav_{i}": per_client[i] for i in range(3)},
        num_classes=4,
        dataset_name="cifar10",
        client_extract_sample_ids=sample_ids,
        test_sample_ids=list(range(1000, 1040)),
    )

    ckpt_path = tmp_path / "p1_contrib_priv.pt"
    cfg = ExperimentConfig(
        seed=42,
        device="cpu",
        phase1_checkpoint_save=str(ckpt_path),
        dataset=DatasetConfig(num_classes=4, num_clients=3, batch_size=8, num_workers=0),
        model=ModelConfig(backbone="resnet18", cut_layer=3, bottleneck_channels=8, aux_hidden_dim=32),
        ampere=AmpereConfig(client_rounds=1, client_local_epochs=1, server_epochs=1, server_batch_size=8),
        crypto=CryptoConfig(scheme="none"),
        shamir=ShamirConfig(enabled=True, num_custodians=3, threshold=2, min_contributors=3),
        aggregation=AggregationConfig(method="class_proto", synthetic_samples_per_prototype=2),
    )
    AmpereSFLOrchestrator(cfg, data_bundle=bundle).run(save_outputs=False)

    report = evaluate_contributor_privacy_audit(
        cfg=cfg,
        checkpoint_path=ckpt_path,
        bundle=bundle,
        device=torch.device("cpu"),
        num_targets_per_class=4,
        decoder_epochs=2,
        whitebox_refine_steps=2,
        synth_draws_per_target=2,
        distmatch_steps=2,
        distmatch_batch_size=2,
        policies=("permissive", "strict"),
        crypto_scheme="none",
    )

    assert report["target_population"] == "contributing_training_members"
    perm = report["policies"]["permissive"]
    strict = report["policies"]["strict"]

    assert perm["coverage"]["eligible_classes"] == [0, 1, 2]
    assert perm["coverage"]["suppressed_classes"] == []
    assert perm["coverage"]["noncontributor_classes"] == [3]

    # Strict policy MUST suppress class 2 without imputing or scoring it as 0
    assert strict["coverage"]["eligible_classes"] == [0, 1]
    assert strict["coverage"]["suppressed_classes"] == [2]
    assert strict["coverage"]["eligible_target_count"] == 8  # 4 targets each for class 0 & 1
    assert strict["coverage"]["suppressed_target_count"] == 4  # class 2 targets withheld

    reg_strict = strict["regimes_eligible_matched"]
    assert "P03_ppav_class_proto_single_draw" in reg_strict
    assert reg_strict["P03_ppav_class_proto_single_draw"]["selection_mode"] == "ordinary_single_draw"
    assert "P03_ppav_class_proto_best_synth_oracle" in reg_strict
    assert (
        reg_strict["P03_ppav_class_proto_best_synth_oracle"]["selection_mode"]
        == "target_selected_best_of_k_oracle_upper_bound"
    )
    assert np.isfinite(reg_strict["P03_ppav_class_proto_mean"]["psnr_db"]["mean"])
    assert 0.0 <= strict["membership_inference_eligible"]["ppav_class_mean_mia_auc"] <= 1.0
