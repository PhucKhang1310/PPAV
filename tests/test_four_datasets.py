"""Offline unit tests for 4-dataset support (GTSRB, EuroSAT) & 5-seed benchmark suite."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from run_paper_suite import build_experiment_plan  # noqa: E402
from ppav.config import load_config  # noqa: E402
from ppav.data.datasets import (  # noqa: E402
    build_fixed_stratified_split,
    get_dataset_normalization,
)


@pytest.mark.parametrize(
    "ds_name,expected_classes",
    [
        ("cifar10", 10),
        ("cifar100", 100),
        ("gtsrb", 43),
        ("eurosat", 10),
    ],
)
def test_config_auto_num_classes_and_normalization_for_all_four_datasets(
    ds_name: str, expected_classes: int
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(
        [repo_root / "configs/base.yaml", repo_root / "configs/paper_smc2027.yaml"],
        overrides=[f"dataset.name={ds_name}"],
    )
    assert cfg.dataset.name == ds_name
    assert cfg.dataset.num_classes == expected_classes

    mean, std = get_dataset_normalization(ds_name)
    assert len(mean) == 3 and len(std) == 3
    assert all(0.0 < s < 1.0 for s in std)


def test_eurosat_fixed_stratified_split_is_deterministic_and_disjoint() -> None:
    # 10 classes x 100 samples = 1,000 synthetic labels
    labels = np.repeat(np.arange(10, dtype=np.int64), 100)
    tr1, te1 = build_fixed_stratified_split(labels, num_classes=10, test_fraction=0.2, split_seed=2027)
    tr2, te2 = build_fixed_stratified_split(labels, num_classes=10, test_fraction=0.2, split_seed=2027)

    assert tr1 == tr2
    assert te1 == te2
    assert len(tr1) == 800
    assert len(te1) == 200
    assert set(tr1).isdisjoint(set(te1))
    # Every class has exact 80/20 stratified split
    for cls in range(10):
        assert int(np.sum(labels[tr1] == cls)) == 80
        assert int(np.sum(labels[te1] == cls)) == 20


def test_four_dataset_five_seed_suite_plan_and_budgets() -> None:
    seeds = [42, 43, 44, 45, 46]
    plan = build_experiment_plan(
        suites=["main_4ds_5seed", "main_4ds_stat_clf"],
        seeds=seeds,
        paillier_workers=4,
        skip_paillier=True,
        include_fedavg_noniid=False,
        cifar100_rounds=10,
        cifar100_pilot=False,
        cov_shrinkage=0.05,
    )
    tags = {s.tag for s in plan}
    # Verify all 4 datasets are represented across 5 seeds
    for expected in [
        "B02_fedavg_full_resnet18",
        "B03_ampere_plain_concat",
        "T01_ampere_balanced_510",
        "T02b_ampere_comm_matched_secagg",
        "T02_ampere_comm_matched_ckks",
        "D1_cifar100_fedavg",
        "M4_cifar100_ampere_secagg_matched",
        "M4_cifar100_ppav_ckks_verified",
        "M4_gtsrb_fedavg",
        "M4_gtsrb_ampere_full",
        "M4_gtsrb_ampere_workload_matched",
        "M4_gtsrb_ampere_secagg_matched",
        "M4_gtsrb_ampere_ckks_matched",
        "M4_gtsrb_ppav_secagg",
        "M4_gtsrb_ppav_ckks_verified",
        "M4_gtsrb_ppav_enhanced_fusion",
        "M4_gtsrb_stat_lda",
        "M4_eurosat_fedavg",
        "M4_eurosat_ampere_full",
        "M4_eurosat_ampere_secagg_matched",
        "M4_eurosat_ppav_secagg",
        "M4_eurosat_ppav_ckks_verified",
        "M4_eurosat_ppav_enhanced_fusion",
        "M4_eurosat_stat_lda",
    ]:
        assert expected in tags

    # Verify exact 5 seeds for GTSRB and EuroSAT main methods
    gtsrb_ckks = [s for s in plan if s.tag == "M4_gtsrb_ppav_ckks_verified"]
    eurosat_ckks = [s for s in plan if s.tag == "M4_eurosat_ppav_ckks_verified"]
    assert [s.seed for s in gtsrb_ckks] == seeds
    assert [s.seed for s in eurosat_ckks] == seeds
    assert {s.ckpt_key for s in gtsrb_ckks} == {
        f"gtsrb_dir0.5_n5_cut3_bn16_r10_s{s}" for s in seeds
    }
    assert {s.ckpt_key for s in eurosat_ckks} == {
        f"eurosat_dir0.5_n5_cut3_bn16_r10_s{s}" for s in seeds
    }


def test_run_smc_v2_typed_config_resolution_and_validation(tmp_path: Path) -> None:
    import importlib.util

    mod_path = Path(__file__).resolve().parents[1] / "scripts" / "run_smc_v2.py"
    spec = importlib.util.spec_from_file_location("run_smc_v2", mod_path)
    assert spec is not None and spec.loader is not None
    v2 = importlib.util.module_from_spec(spec)
    sys.modules["run_smc_v2"] = v2
    spec.loader.exec_module(v2)

    archive = tmp_path / "archive"
    (archive / "checkpoints").mkdir(parents=True)
    for ck in [
        "cifar10_dir0.5_n5_cut3_bn16_r10_s42.pt",
        "gtsrb_dir0.5_n5_cut3_bn16_r10_s42.pt",
        "cifar100_dir0.5_n5_cut3_bn16_r10_s42.pt",
    ]:
        (archive / "checkpoints" / ck).write_bytes(b"dummy")

    base_cfgs = [
        Path(__file__).resolve().parents[1] / "configs" / "base.yaml",
        Path(__file__).resolve().parents[1] / "configs" / "paper_smc2027.yaml",
    ]

    # Strict dual policy row on GTSRB: must apply matrix draw count 30 AFTER policy_strict!
    row_strict = {
        "block": "policy",
        "action": "new_run",
        "dataset": "gtsrb",
        "num_classes": "43",
        "alpha": "0.5",
        "seed": "42",
        "arm": "strict_dual",
        "tag": "V2_gtsrb_strict_dual",
        "backend": "ckks",
        "aggregation": "class_proto",
        "server_head": "deep_tail",
        "policy": "strict",
        "eval_fallback": "none+aux_probs",
        "ckks_packed": "yes",
        "ckks_verify": "yes",
        "covariance": "diagonal",
        "synthetic_draws_per_class": "30",
        "concat_rows": "",
        "checkpoint": "gtsrb_dir0.5_n5_cut3_bn16_r10_s42.pt",
        "archive_run": "",
    }
    v2.validate_matrix_row(row_strict, archive)
    cfg_s = v2.build_config_for_row(
        row_strict, base_configs=base_cfgs, archive_dir=archive, out_dir=tmp_path / "out"
    )
    assert cfg_s.dataset.name == "gtsrb"
    assert cfg_s.dataset.num_classes == 43
    assert cfg_s.aggregation.synthetic_samples_per_prototype == 30
    assert cfg_s.aggregation.min_class_contributors == 3
    assert cfg_s.aggregation.min_class_samples == 10
    assert cfg_s.aggregation.max_client_class_share == pytest.approx(0.8)
    assert cfg_s.ampere.suppressed_class_fallback == "none+aux_probs"
    assert cfg_s.ampere.prediction_fusion_mode == "none"
    assert cfg_s.aggregation.pack_classes is True
    assert cfg_s.shamir.verify_aggregate is True

    # Head-control linear Ampere row with 'na' policy/packing/covariance must resolve cleanly
    row_lin = {
        "block": "head_control",
        "action": "new_run",
        "dataset": "cifar100",
        "num_classes": "100",
        "alpha": "0.5",
        "seed": "42",
        "arm": "amp_sec_linear",
        "tag": "V2_cifar100_amp_sec_linear",
        "backend": "none",
        "aggregation": "concat",
        "server_head": "linear_calib",
        "policy": "na",
        "eval_fallback": "none",
        "ckks_packed": "na",
        "ckks_verify": "na",
        "covariance": "na",
        "synthetic_draws_per_class": "",
        "concat_rows": "2000",
        "checkpoint": "cifar100_dir0.5_n5_cut3_bn16_r10_s42.pt",
        "archive_run": "",
    }
    v2.validate_matrix_row(row_lin, archive)
    cfg_l = v2.build_config_for_row(
        row_lin, base_configs=base_cfgs, archive_dir=archive, out_dir=tmp_path / "out"
    )
    assert cfg_l.ampere.server_classifier_mode == "linear_calib"
    assert cfg_l.aggregation.concat_sampling == "class_balanced"
    assert cfg_l.aggregation.concat_total_budget == 2000

    # Reject unknown arm before GPU work
    bad_row = dict(row_lin, arm="nonexistent_arm")
    with pytest.raises(ValueError, match="Unknown matrix arm"):
        v2.validate_matrix_row(bad_row, archive)
