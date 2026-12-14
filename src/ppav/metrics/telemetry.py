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

    # Timing breakdown (seconds)
    phase1_client_train_sec: float = 0.0
    phase2_extract_sec: float = 0.0
    phase2_encrypt_sec: float = 0.0
    phase2_aggregate_sec: float = 0.0
    phase2_decrypt_sec: float = 0.0
    phase3_server_train_sec: float = 0.0
    total_runtime_sec: float = 0.0

    # Communication metrics (bytes & MiB)
    total_plaintext_bytes: int = 0
    total_upload_ciphertext_bytes: int = 0
    aggregate_ciphertext_bytes: int = 0
    total_plaintext_mib: float = 0.0
    total_upload_ciphertext_mib: float = 0.0
    avg_upload_mib_per_client: float = 0.0
    aggregate_ciphertext_mib: float = 0.0
    comm_ratio_vs_plaintext: float = 0.0

    # Utility & accuracy metrics
    phase1_aux_test_acc: float = 0.0
    final_test_acc: float = 0.0
    final_test_loss: float = 0.0
    per_class_acc_std: float = 0.0
    per_class_acc: dict[str, float] = field(default_factory=dict)
    aggregation_stats: dict[str, Any] = field(default_factory=dict)

    def finalize_comm_metrics(self) -> None:
        self.total_plaintext_mib = self.total_plaintext_bytes / MIB
        self.total_upload_ciphertext_mib = self.total_upload_ciphertext_bytes / MIB
        self.avg_upload_mib_per_client = self.total_upload_ciphertext_mib / max(
            self.num_clients, 1
        )
        self.aggregate_ciphertext_mib = self.aggregate_ciphertext_bytes / MIB
        if self.total_plaintext_bytes > 0:
            self.comm_ratio_vs_plaintext = (
                self.total_upload_ciphertext_bytes / self.total_plaintext_bytes
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_run_artifacts(
    output_dir: str | Path,
    cfg: ExperimentConfig,
    telemetry: ExperimentTelemetry,
) -> Path:
    """Persist config, detailed metrics JSON, and append a row to summary.csv."""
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
        "crypto": telemetry.crypto_scheme,
        "aggregation": telemetry.aggregation_method,
        "shamir_mode": telemetry.shamir_mode if telemetry.shamir_enabled else "disabled",
        "backbone": telemetry.backbone,
        "cut_layer": telemetry.cut_layer,
        "act_dim": telemetry.activation_dim,
        "aux_acc": f"{telemetry.phase1_aux_test_acc:.4f}",
        "final_acc": f"{telemetry.final_test_acc:.4f}",
        "class_acc_std": f"{telemetry.per_class_acc_std:.4f}",
        "plain_mib": f"{telemetry.total_plaintext_mib:.3f}",
        "upload_mib": f"{telemetry.total_upload_ciphertext_mib:.3f}",
        "comm_ratio": f"{telemetry.comm_ratio_vs_plaintext:.3f}",
        "enc_sec": f"{telemetry.phase2_encrypt_sec:.2f}",
        "agg_sec": f"{telemetry.phase2_aggregate_sec:.2f}",
        "dec_sec": f"{telemetry.phase2_decrypt_sec:.2f}",
        "total_sec": f"{telemetry.total_runtime_sec:.2f}",
    }
    write_header = not summary_csv.exists()
    with summary_csv.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return run_dir
