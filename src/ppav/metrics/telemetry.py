"""Experiment telemetry, timing, communication accounting, and result persistence."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ppav.config import ExperimentConfig

MIB = float(1024 * 1024)


@dataclass
class ExperimentTelemetry:
    """Comprehensive research metrics aligned with the PPAV multi-objective formulation."""

    run_name: str
    crypto_scheme: str
    aggregation_method: str
    shamir_enabled: bool
    shamir_mode: str
    shamir_threshold: int
    shamir_num_custodians: int
    backbone: str
    cut_layer: int
    activation_shape: list[int]
    activation_dim: int
    num_clients: int
    partition: str
    dirichlet_alpha: float

    # Experiment configuration metadata
    training_mode: str = "ampere"
    experiment_tag: str = ""
    seed: int = 42
    dataset_name: str = "cifar10"
    num_classes: int = 10
    bottleneck_channels: int | None = None
    client_rounds: int = 5
    client_local_epochs: int = 2
    server_epochs: int = 20
    max_activations_per_client: int | None = None
    synthetic_samples_per_prototype: int = 20
    min_contributors: int = 3
    min_class_contributors: int = 1
    min_class_samples: int = 1
    max_client_class_share: float = 1.0
    verify_aggregate_enabled: bool = True
    covariance_mode: str = "diagonal"
    covariance_shrinkage: float = 0.05
    concat_sampling: str = "per_client_random"
    concat_total_budget: int | None = None
    server_classifier_mode: str = "deep_tail"
    aux_kd_alpha: float = 0.0
    prediction_fusion_mode: str = "none"
    fusion_stats: dict[str, Any] = field(default_factory=dict)
    pack_classes: bool = False
    classes_per_ciphertext: int = 1
    cov_classes_per_ciphertext: int = 1
    suppressed_class_fallback: str = "none"
    phase1_reused_checkpoint: bool = False

    # Timing breakdown (seconds)
    phase1_client_train_sec: float = 0.0
    phase2_keygen_sec: float = 0.0
    phase2_extract_sec: float = 0.0
    phase2_encrypt_sec: float = 0.0
    phase2_aggregate_sec: float = 0.0
    phase2_custodian_verify_sec: float = 0.0
    phase2_key_reconstruct_sec: float = 0.0
    phase2_cov_estimate_sec: float = 0.0
    phase2_decrypt_sec: float = 0.0
    crypto_total_sec: float = 0.0
    phase3_server_train_sec: float = 0.0
    reconstructed_e2e_sec: float = 0.0
    total_runtime_sec: float = 0.0

    # Communication metrics (bytes & MiB)
    phase1_model_comm_bytes: int = 0
    phase1_model_comm_mib: float = 0.0
    total_plaintext_bytes: int = 0
    total_upload_ciphertext_bytes: int = 0
    phase2_cov_upload_bytes: int = 0
    phase2_cov_upload_mib: float = 0.0
    aggregate_ciphertext_bytes: int = 0
    total_plaintext_mib: float = 0.0
    total_upload_ciphertext_mib: float = 0.0
    avg_upload_mib_per_client: float = 0.0
    aggregate_ciphertext_mib: float = 0.0
    comm_ratio_vs_plaintext: float = 0.0
    total_protocol_comm_mib: float = 0.0

    # Utility & accuracy metrics (Phase 1 Aux + Phase 3 Final)
    phase1_aux_test_acc: float = 0.0
    phase1_aux_macro_f1: float = 0.0
    phase1_aux_class_acc_std: float = 0.0
    phase1_aux_worst_class_acc: float = 0.0
    phase1_aux_per_class_acc: dict[str, float] = field(default_factory=dict)

    final_test_acc: float = 0.0
    final_test_loss: float = 0.0
    final_macro_f1: float = 0.0
    per_class_acc_std: float = 0.0
    worst_class_acc: float = 0.0
    server_gain_acc: float = 0.0
    per_class_acc: dict[str, float] = field(default_factory=dict)

    # Non-IID & privacy diagnostics
    contributors_per_class: dict[str, int] = field(default_factory=dict)
    min_observed_class_contributors: int = 0
    suppressed_classes: list[int] = field(default_factory=list)
    aggregation_stats: dict[str, Any] = field(default_factory=dict)

    # V2 provenance, workload accounting, and same-model dual policy evaluation
    phase1_split_digest: str = ""
    phase1_checkpoint_sha256: str = ""
    phase3_model_digest: str = ""
    server_training_examples: int = 0
    server_batches_per_epoch: int = 0
    server_optimizer_steps: int = 0
    policy_blocked_all_classes: bool = False
    dual_fallback_eval: dict[str, Any] = field(default_factory=dict)

    def finalize_comm_metrics(self) -> None:
        self.phase1_model_comm_mib = self.phase1_model_comm_bytes / MIB
        self.total_plaintext_mib = self.total_plaintext_bytes / MIB
        self.total_upload_ciphertext_mib = self.total_upload_ciphertext_bytes / MIB
        self.phase2_cov_upload_mib = self.phase2_cov_upload_bytes / MIB
        self.avg_upload_mib_per_client = self.total_upload_ciphertext_mib / max(
            self.num_clients, 1
        )
        self.aggregate_ciphertext_mib = self.aggregate_ciphertext_bytes / MIB
        if self.total_plaintext_bytes > 0:
            self.comm_ratio_vs_plaintext = (
                self.total_upload_ciphertext_bytes / self.total_plaintext_bytes
            )
        self.total_protocol_comm_mib = self.phase1_model_comm_mib + self.total_upload_ciphertext_mib

    def finalize_timing_metrics(self) -> None:
        self.crypto_total_sec = (
            self.phase2_encrypt_sec + self.phase2_aggregate_sec + self.phase2_decrypt_sec
        )
        self.reconstructed_e2e_sec = (
            self.phase1_client_train_sec
            + self.phase2_extract_sec
            + self.crypto_total_sec
            + self.phase3_server_train_sec
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _append_csv_row_safe(csv_path: Path, row: dict[str, Any]) -> None:
    """Append a row to `csv_path`, upgrading the header cleanly if new columns were added."""
    new_fields = list(row.keys())
    if not csv_path.exists():
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=new_fields)
            writer.writeheader()
            writer.writerow(row)
        return

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        existing_fields = list(reader.fieldnames or [])
        if existing_fields == new_fields:
            existing_rows = None
        else:
            existing_rows = list(reader)

    if existing_rows is None:
        with csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=new_fields)
            writer.writerow(row)
        return

    merged_fields = list(existing_fields)
    for col in new_fields:
        if col not in merged_fields:
            merged_fields.append(col)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=merged_fields, extrasaction="ignore")
        writer.writeheader()
        for prev in existing_rows:
            writer.writerow(prev)
        writer.writerow(row)


def save_run_artifacts(
    output_dir: str | Path,
    cfg: ExperimentConfig,
    telemetry: ExperimentTelemetry,
    *,
    skip_summary_csv: bool = False,
) -> Path:
    """Persist config, detailed metrics JSON, and optionally append a row to summary.csv."""
    root = Path(output_dir)
    run_dir = root / telemetry.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)

    with (run_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(telemetry.to_dict(), fh, indent=2)

    summary_csv = root / "summary.csv"
    row = {
        "run_name": telemetry.run_name,
        "experiment_tag": telemetry.experiment_tag,
        "training_mode": telemetry.training_mode,
        "seed": telemetry.seed,
        "dataset": telemetry.dataset_name,
        "partition": telemetry.partition,
        "dirichlet_alpha": telemetry.dirichlet_alpha if telemetry.partition == "dirichlet" else "iid",
        "num_clients": telemetry.num_clients,
        "crypto": telemetry.crypto_scheme,
        "aggregation": telemetry.aggregation_method,
        "shamir_mode": telemetry.shamir_mode if telemetry.shamir_enabled else "disabled",
        "backbone": telemetry.backbone,
        "cut_layer": telemetry.cut_layer,
        "bottleneck_channels": (
            telemetry.bottleneck_channels if telemetry.bottleneck_channels is not None else "none"
        ),
        "act_dim": telemetry.activation_dim,
        "client_rounds": telemetry.client_rounds,
        "server_epochs": telemetry.server_epochs,
        "synth_per_proto": telemetry.synthetic_samples_per_prototype,
        "min_class_contrib_cfg": telemetry.min_class_contributors,
        "min_class_samples_cfg": telemetry.min_class_samples,
        "max_client_share_cfg": f"{telemetry.max_client_class_share:.2f}",
        "verify_agg": int(telemetry.verify_aggregate_enabled),
        "cov_mode": telemetry.covariance_mode,
        "cov_shrinkage": f"{telemetry.covariance_shrinkage:.3f}",
        "concat_sampling": telemetry.concat_sampling,
        "concat_budget": (
            telemetry.concat_total_budget if telemetry.concat_total_budget is not None else "all"
        ),
        "server_clf_mode": telemetry.server_classifier_mode,
        "aux_kd_alpha": f"{telemetry.aux_kd_alpha:.2f}",
        "fusion_mode": telemetry.prediction_fusion_mode,
        "min_obs_class_contrib": telemetry.min_observed_class_contributors,
        "suppressed_classes": len(telemetry.suppressed_classes),
        "pack_classes": int(telemetry.pack_classes),
        "classes_per_ct": telemetry.classes_per_ciphertext,
        "cov_classes_per_ct": telemetry.cov_classes_per_ciphertext,
        "suppressed_fallback": telemetry.suppressed_class_fallback,
        "reused_p1_ckpt": int(telemetry.phase1_reused_checkpoint),
        "aux_acc": f"{telemetry.phase1_aux_test_acc:.4f}",
        "aux_macro_f1": f"{telemetry.phase1_aux_macro_f1:.4f}",
        "aux_worst_acc": f"{telemetry.phase1_aux_worst_class_acc:.4f}",
        "final_acc": f"{telemetry.final_test_acc:.4f}",
        "final_macro_f1": f"{telemetry.final_macro_f1:.4f}",
        "server_gain_acc": f"{telemetry.server_gain_acc:.4f}",
        "class_acc_std": f"{telemetry.per_class_acc_std:.4f}",
        "worst_class_acc": f"{telemetry.worst_class_acc:.4f}",
        "p1_model_mib": f"{telemetry.phase1_model_comm_mib:.3f}",
        "plain_mib": f"{telemetry.total_plaintext_mib:.3f}",
        "upload_mib": f"{telemetry.total_upload_ciphertext_mib:.3f}",
        "cov_upload_mib": f"{telemetry.phase2_cov_upload_mib:.3f}",
        "total_proto_mib": f"{telemetry.total_protocol_comm_mib:.3f}",
        "comm_ratio": f"{telemetry.comm_ratio_vs_plaintext:.3f}",
        "phase1_sec": f"{telemetry.phase1_client_train_sec:.2f}",
        "keygen_sec": f"{telemetry.phase2_keygen_sec:.3f}",
        "extract_sec": f"{telemetry.phase2_extract_sec:.2f}",
        "enc_sec": f"{telemetry.phase2_encrypt_sec:.2f}",
        "agg_sec": f"{telemetry.phase2_aggregate_sec:.2f}",
        "verify_sec": f"{telemetry.phase2_custodian_verify_sec:.3f}",
        "reconstruct_sec": f"{telemetry.phase2_key_reconstruct_sec:.3f}",
        "cov_est_sec": f"{telemetry.phase2_cov_estimate_sec:.3f}",
        "dec_sec": f"{telemetry.phase2_decrypt_sec:.2f}",
        "crypto_sec": f"{telemetry.crypto_total_sec:.2f}",
        "server_sec": f"{telemetry.phase3_server_train_sec:.2f}",
        "e2e_sec": f"{telemetry.reconstructed_e2e_sec:.2f}",
        "total_sec": f"{telemetry.total_runtime_sec:.2f}",
    }
    if not skip_summary_csv:
        _append_csv_row_safe(summary_csv, row)

    return run_dir
