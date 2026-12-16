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
