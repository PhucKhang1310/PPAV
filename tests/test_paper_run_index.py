"""Phase 1 acceptance tests for run indexing, fingerprinting, conflicts, and atomic v2 writes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from ppav.metrics.run_index import (
    checkpoint_lock,
    compute_scientific_fingerprint,
    index_archive,
    load_v2_attempts,
    make_logical_key,
    reconcile_matrix,
    write_attempt_record,
    write_manifest_outputs,
)


def _make_legacy_run(
    root: Path,
    run_name: str,
    *,
    tag: str,
    seed: int = 42,
    dataset: str = "cifar10",
    num_classes: int = 10,
    alpha: float = 0.5,
    backend: str = "ckks",
    aggregation: str = "class_proto",
    server_head: str = "deep_tail",
    synth_draws: int = 50,
    min_k: int = 1,
    min_n: int = 1,
    max_share: float = 1.0,
    fallback: str = "none",
    suppressed: list[int] | None = None,
    pack_classes: bool = True,
    verify_agg: bool = True,
    cov_mode: str = "diagonal",
    aux_acc: float = 0.76,
    final_acc: float = 0.79,
    write_config: bool = True,
    write_metrics: bool = True,
) -> Path:
    rdir = root / run_name
    rdir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "seed": seed,
        "training_mode": "ampere",
        "experiment_tag": tag,
        "dataset": {
            "name": dataset,
            "num_classes": num_classes,
            "partition": "dirichlet",
            "dirichlet_alpha": alpha,
            "num_clients": 5,
            "batch_size": 64,
            "num_workers": 2,
        },
        "model": {
            "backbone": "resnet18",
            "cut_layer": 3,
            "bottleneck_channels": 16,
            "aux_hidden_dim": 128,
            "aux_pool_size": 1,
        },
        "ampere": {
            "client_rounds": 10,
            "client_local_epochs": 2,
            "server_epochs": 20,
            "server_batch_size": 64,
            "server_classifier_mode": server_head,
            "suppressed_class_fallback": fallback,
            "prediction_fusion_mode": "none",
            "aux_kd_alpha": 0.0,
        },
        "crypto": {"scheme": backend},
        "shamir": {"enabled": True, "verify_aggregate": verify_agg, "min_contributors": 3},
        "aggregation": {
            "method": aggregation,
            "pack_classes": pack_classes,
            "covariance_mode": cov_mode,
            "covariance_shrinkage": 0.05,
            "synthetic_samples_per_prototype": synth_draws,
            "min_class_contributors": min_k,
            "min_class_samples": min_n,
            "max_client_class_share": max_share,
            "concat_sampling": "per_client_random",
            "concat_total_budget": None,
        },
    }
    metrics = {
        "run_name": run_name,
        "experiment_tag": tag,
        "seed": seed,
        "dataset_name": dataset,
        "num_classes": num_classes,
        "partition": "dirichlet",
        "dirichlet_alpha": alpha,
        "backbone": "resnet18",
        "cut_layer": 3,
        "bottleneck_channels": 16,
        "crypto_scheme": backend,
        "aggregation_method": aggregation,
        "server_classifier_mode": server_head,
        "prediction_fusion_mode": "none",
        "aux_kd_alpha": 0.0,
        "suppressed_class_fallback": fallback,
        "pack_classes": pack_classes,
        "verify_aggregate_enabled": verify_agg,
        "covariance_mode": cov_mode,
        "covariance_shrinkage": 0.05,
        "synthetic_samples_per_prototype": synth_draws,
        "min_class_contributors": min_k,
        "min_class_samples": min_n,
        "max_client_class_share": max_share,
        "suppressed_classes": suppressed or [],
        "phase1_aux_test_acc": aux_acc,
        "final_test_acc": final_acc,
    }
    if write_config:
        (rdir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    if write_metrics:
        (rdir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return rdir


def test_fingerprint_ignores_hardware_and_paths_but_detects_draw_change() -> None:
    base_cfg: dict[str, Any] = {
        "seed": 42,
        "training_mode": "ampere",
        "output_dir": "/path/a",
        "dataset": {"name": "cifar100", "data_dir": "/data/a", "num_workers": 2},
        "model": {"backbone": "resnet18", "cut_layer": 3, "bottleneck_channels": 16},
        "ampere": {"server_classifier_mode": "deep_tail"},
        "crypto": {"scheme": "secagg", "paillier_num_workers": 0},
        "shamir": {"enabled": True},
        "aggregation": {"method": "class_proto", "synthetic_samples_per_prototype": 50},
    }
    same_scientific = {
        **base_cfg,
        "output_dir": "/path/b",
        "dataset": {"name": "cifar100", "data_dir": "/kaggle/data", "num_workers": 8},
        "crypto": {"scheme": "secagg", "paillier_num_workers": 4},
    }
    changed_draws = {
        **base_cfg,
        "aggregation": {"method": "class_proto", "synthetic_samples_per_prototype": 20},
    }

    assert compute_scientific_fingerprint(base_cfg) == compute_scientific_fingerprint(same_scientific)
    assert compute_scientific_fingerprint(base_cfg) != compute_scientific_fingerprint(changed_draws)


def test_archive_index_detects_conflicts_mixed_workloads_missing_cfg_and_interrupted(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "archive"
    (archive / "checkpoints").mkdir(parents=True)
    (archive / "checkpoints" / "cifar10_dir0.5_n5_cut3_bn16_r10_s42.pt").write_bytes(b"ckpt")

    # Conflicting seed 47 attempts with distinct aux_acc (74.18% vs 73.66%)
    _make_legacy_run(archive, "20261216_041100_R4_s47_a", tag="R4_cifar10_secagg_class_proto", seed=47, backend="secagg", aux_acc=0.7418)
    _make_legacy_run(archive, "20261216_041500_R4_s47_b", tag="R4_cifar10_secagg_class_proto", seed=47, backend="secagg", aux_acc=0.7366)

    # Mixed draw counts under one tag (50 vs 20)
    _make_legacy_run(archive, "20261215_c100_s42", tag="R4_cifar100_secagg_class_proto", seed=42, dataset="cifar100", num_classes=100, backend="secagg", synth_draws=50)
    _make_legacy_run(archive, "20261216_c100_s45", tag="R4_cifar100_secagg_class_proto", seed=45, dataset="cifar100", num_classes=100, backend="secagg", synth_draws=20)

    # Missing config.yaml
    _make_legacy_run(archive, "20261216_no_cfg", tag="T_missing_cfg", seed=42, write_config=False)

    # Interrupted output (no metrics.json)
    _make_legacy_run(archive, "20261216_interrupted", tag="T_interrupted", seed=42, write_metrics=False)

    idx = index_archive(archive)
    assert idx["total_attempts"] == 6
    assert idx["completed_attempts"] == 4
    assert idx["invalid_attempts"] == 2
    assert len(idx["tag_seed_conflicts"]) == 1
    assert idx["tag_seed_conflicts"][0]["conflict_type"] == "conflicting_phase1_or_config"
    assert len(idx["mixed_workload_tags"]) == 1
    assert idx["mixed_workload_tags"][0]["tag"] == "R4_cifar100_secagg_class_proto"


def test_reconcile_matrix_enforces_exact_dispositions_and_repeat_idempotency(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "archive"
    out = tmp_path / "smc2027_v2"
    (archive / "checkpoints").mkdir(parents=True)
    (archive / "checkpoints" / "cifar10_dir0.5_n5_cut3_bn16_r10_s42.pt").write_bytes(b"ckpt")
    (archive / "checkpoints" / "cifar100_dir0.5_n5_cut3_bn16_r10_s42.pt").write_bytes(b"ckpt")

    # Valid reusable run with T06 fallback=aux_probs but 0 suppressed classes -> allowed with advisory note
    _make_legacy_run(
        archive,
        "20261216_t06_on",
        tag="T06_ablation_packed_verify_on",
        seed=42,
        fallback="aux_probs",
        suppressed=[],
    )
    # Incompatible run: synth_draws=50 when matrix requires 20 -> must become replacement_required
    _make_legacy_run(
        archive,
        "20261215_c100_bad",
        tag="R4_cifar100_secagg_class_proto",
        seed=42,
        dataset="cifar100",
        num_classes=100,
        backend="secagg",
        synth_draws=50,
    )

    matrix_rows = [
        {
            "block": "reference",
            "action": "validate_reuse",
            "dataset": "cifar10",
            "num_classes": "10",
            "alpha": "0.5",
            "seed": "42",
            "arm": "he_deep",
            "tag": "T06_ablation_packed_verify_on",
            "backend": "ckks",
            "aggregation": "class_proto",
            "server_head": "deep_tail",
            "policy": "permissive",
            "eval_fallback": "none",
            "ckks_packed": "yes",
            "ckks_verify": "yes",
            "covariance": "diagonal",
            "synthetic_draws_per_class": "50",
            "concat_rows": "",
            "checkpoint": "cifar10_dir0.5_n5_cut3_bn16_r10_s42.pt",
            "archive_run": "20261216_t06_on",
        },
        {
            "block": "reference",
            "action": "validate_reuse",
            "dataset": "cifar100",
            "num_classes": "100",
            "alpha": "0.5",
            "seed": "42",
            "arm": "sec_deep",
            "tag": "R4_cifar100_secagg_class_proto",
            "backend": "secagg",
            "aggregation": "class_proto",
            "server_head": "deep_tail",
            "policy": "permissive",
            "eval_fallback": "none",
            "ckks_packed": "na",
            "ckks_verify": "na",
            "covariance": "diagonal",
            "synthetic_draws_per_class": "20",
            "concat_rows": "",
            "checkpoint": "cifar100_dir0.5_n5_cut3_bn16_r10_s42.pt",
            "archive_run": "20261215_c100_bad",
        },
        {
            "block": "prior_work",
            "action": "new_run",
            "dataset": "cifar10",
            "num_classes": "10",
            "alpha": "0.5",
            "seed": "42",
            "arm": "fedcgs",
            "tag": "V2_cifar10_fedcgs",
            "backend": "none",
            "aggregation": "fedcgs_global",
            "server_head": "fedcgs_global",
            "policy": "na",
            "eval_fallback": "none",
            "ckks_packed": "na",
            "ckks_verify": "na",
            "covariance": "global_full",
            "synthetic_draws_per_class": "",
            "concat_rows": "",
            "checkpoint": "cifar10_dir0.5_n5_cut3_bn16_r10_s42.pt",
            "archive_run": "",
        },
    ]

    idx = index_archive(archive)
    m1 = reconcile_matrix(matrix_rows=matrix_rows, archive_index=idx, v2_attempts=[])
    m2 = reconcile_matrix(matrix_rows=matrix_rows, archive_index=idx, v2_attempts=[])

    assert [e["disposition"] for e in m1["entries"]] == [
        "approved_reuse",
        "replacement_required",
        "needs_run",
    ]
    assert m1["entries"][0]["advisory_notes"]
    assert "synthetic_draws_mismatch" in m1["entries"][1]["reason"]
    # Repeat import idempotency
    assert [e["disposition"] for e in m1["entries"]] == [e["disposition"] for e in m2["entries"]]

    written = write_manifest_outputs(out, idx, m1)
    assert written["run_index"].exists()
    assert written["approved_manifest"].exists()
    assert written["exclusions"].exists()


def test_concurrent_atomic_attempt_writers_and_checkpoint_lock(tmp_path: Path) -> None:
    out = tmp_path / "v2_out"
    lk = make_logical_key(
        dataset="cifar10",
        partition="dirichlet",
        alpha=0.5,
        seed=42,
        backbone="resnet18",
        cut_layer=3,
        bottleneck_channels=16,
        arm="fedcgs",
    )

    def _write_one(i: int) -> Path:
        return write_attempt_record(
            out,
            job_id=f"job_{i}",
            logical_key=lk,
            terminal_state="completed",
            row={"dataset": "cifar10", "num_classes": 10, "alpha": 0.5, "seed": 42, "tag": "V2_cifar10_fedcgs"},
            scientific_fingerprint=f"fp_{i}",
            metrics={"final_test_acc": 0.75 + 0.001 * i},
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(_write_one, range(12)))

    assert len(set(paths)) == 12
    loaded = load_v2_attempts(out)
    assert len(loaded) == 12
    assert all(r["terminal_state"] == "completed" for r in loaded)

    # Remove one .complete marker -> must be treated as invalid on reload
    paths[0].with_suffix(".complete").unlink()
    reloaded = load_v2_attempts(out)
    invalid = [r for r in reloaded if r["terminal_state"] == "invalid"]
    assert len(invalid) == 1
    assert invalid[0]["invalid_reason"] == "missing_atomic_complete_marker"

    # Checkpoint lock prevents races and cleans up lockfile
    ckpt_file = tmp_path / "ckpt.pt"
    with checkpoint_lock(ckpt_file):
        assert Path(str(ckpt_file) + ".lock").exists()
        ckpt_file.write_bytes(b"ok")
    assert not Path(str(ckpt_file) + ".lock").exists()
