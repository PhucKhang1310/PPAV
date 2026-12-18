"""Typed configuration loading, deep-merging, and validation for PPAV."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DatasetConfig:
    name: str = "cifar10"
    data_dir: str = "./data"
    num_classes: int = 10
    partition: str = "dirichlet"  # "iid" | "dirichlet"
    dirichlet_alpha: float = 0.5
    num_clients: int = 5
    batch_size: int = 64
    num_workers: int = 2
    max_samples_per_client: int | None = None


@dataclass
class ModelConfig:
    backbone: str = "resnet18"  # "resnet18" | "mobilenet_v2"
    cut_layer: int = 2  # 1, 2, or 3
    bottleneck_channels: int | None = None
    aux_hidden_dim: int = 128


@dataclass
class AmpereConfig:
    client_rounds: int = 5
    client_local_epochs: int = 2
    client_lr: float = 0.01
    client_momentum: float = 0.9
    client_weight_decay: float = 5.0e-4
    suppressed_class_fallback: str = "none"
    server_epochs: int = 20
    server_batch_size: int = 64
    server_lr: float = 0.01
    server_momentum: float = 0.9
    server_weight_decay: float = 5.0e-4


@dataclass
class CryptoConfig:
    scheme: str = "none"  # "none" | "paillier" | "ckks"
    paillier_key_size: int = 2048
    paillier_precision_bits: int = 16
    paillier_num_workers: int = 0
    ckks_poly_modulus_degree: int = 8192
    ckks_coeff_mod_bit_sizes: list[int] = field(default_factory=lambda: [60, 40, 40, 60])
    ckks_global_scale_bits: int = 40


@dataclass
class ShamirConfig:
    enabled: bool = True
    num_custodians: int = 5
    threshold: int = 3
    mode: str = "key_split"  # "key_split" | "threshold_partial"
    min_contributors: int = 3
    verify_aggregate: bool = False
    prevent_replay: bool = True


@dataclass
class AggregationConfig:
    method: str = "concat"  # "concat" | "class_proto" | "multi_proto" | "mixup"
    max_activations_per_client: int | None = None
    prototypes_per_class: int = 5
    alignment: str = "shared_anchors"  # "shared_anchors" | "fed_kmeans"
    fed_kmeans_rounds: int = 2
    estimate_variance: bool = True
    synthetic_samples_per_prototype: int = 20
    pack_classes: bool = False
    min_class_contributors: int = 1
    min_class_samples: int = 1
    max_client_class_share: float = 1.0
    mixup_num_samples: int = 1000
    mixup_group_size: int = 3
    mixup_dirichlet_alpha: float = 1.0
    mixup_max_sample_reuse: int = 5


@dataclass
class ExperimentConfig:
    seed: int = 42
    device: str = "auto"
    output_dir: str = "outputs"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ampere: AmpereConfig = field(default_factory=AmpereConfig)
    crypto: CryptoConfig = field(default_factory=CryptoConfig)
    shamir: ShamirConfig = field(default_factory=ShamirConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)

    def validate(self) -> None:
        if self.dataset.partition not in {"iid", "dirichlet"}:
            raise ValueError(f"Unsupported partition: {self.dataset.partition}")
        if self.dataset.num_clients < 1:
            raise ValueError("dataset.num_clients must be >= 1")
        if self.model.backbone not in {"resnet18", "mobilenet_v2"}:
            raise ValueError(f"Unsupported backbone: {self.model.backbone}")
        if self.model.cut_layer not in {1, 2, 3}:
            raise ValueError("model.cut_layer must be 1, 2, or 3")
        if self.crypto.scheme not in {"none", "paillier", "ckks"}:
            raise ValueError(f"Unsupported crypto.scheme: {self.crypto.scheme}")
        if self.aggregation.method not in {"concat", "class_proto", "multi_proto", "mixup"}:
            raise ValueError(f"Unsupported aggregation.method: {self.aggregation.method}")
        if self.aggregation.alignment not in {"shared_anchors", "fed_kmeans"}:
            raise ValueError(f"Unsupported aggregation.alignment: {self.aggregation.alignment}")
        agg = self.aggregation
        if agg.min_class_samples < 1 or agg.min_class_contributors < 1:
            raise ValueError("Class release requires positive sample and contributor minima.")
        if not 0 < agg.max_client_class_share <= 1:
            raise ValueError("max_client_class_share must be in (0, 1].")
        if self.ampere.suppressed_class_fallback not in {"none", "aux_probs"}:
            raise ValueError("Unsupported suppressed_class_fallback.")
        if self.shamir.verify_aggregate and not (
            self.shamir.enabled and self.shamir.mode == "key_split"
            and self.crypto.scheme == "ckks" and agg.method == "class_proto"
        ):
            raise ValueError("Verified release requires CKKS class_proto and a Shamir key_split gate.")
        if self.shamir.enabled:
            if not (1 <= self.shamir.threshold <= self.shamir.num_custodians):
                raise ValueError(
                    f"shamir.threshold ({self.shamir.threshold}) must be in "
                    f"[1, shamir.num_custodians ({self.shamir.num_custodians})]"
                )
            if self.shamir.mode not in {"key_split", "threshold_partial"}:
                raise ValueError(f"Unsupported shamir.mode: {self.shamir.mode}")
            if self.shamir.mode == "threshold_partial" and self.crypto.scheme == "ckks":
                raise ValueError(
                    "shamir.mode='threshold_partial' is supported for Paillier only; "
                    "use shamir.mode='key_split' for CKKS (TenSEAL)."
                )
            if self.shamir.min_contributors < 1:
                raise ValueError("shamir.min_contributors must be >= 1")
        if self.aggregation.method == "mixup":
            if self.aggregation.mixup_group_size > self.dataset.num_clients:
                raise ValueError(
                    f"mixup_group_size ({self.aggregation.mixup_group_size}) cannot exceed "
                    f"num_clients ({self.dataset.num_clients})"
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _parse_scalar(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _apply_dot_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    result = dict(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected format 'section.key=value'.")
        key_path, raw_val = item.split("=", 1)
        parts = key_path.strip().split(".")
        cursor = result
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = _parse_scalar(raw_val.strip())
    return result


def load_config(
    config_paths: list[str | Path],
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    """Load and deep-merge one or more YAML files plus optional dot overrides."""
    merged: dict[str, Any] = {}
    for path in config_paths:
        p = Path(path)
        with p.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config file {p} must contain a YAML mapping.")
        merged = _deep_merge(merged, loaded)

    if overrides:
        merged = _apply_dot_overrides(merged, overrides)

    cfg = ExperimentConfig(
        seed=merged.get("seed", 42),
        device=merged.get("device", "auto"),
        output_dir=merged.get("output_dir", "outputs"),
        dataset=DatasetConfig(**merged.get("dataset", {})),
        model=ModelConfig(**merged.get("model", {})),
        ampere=AmpereConfig(**merged.get("ampere", {})),
        crypto=CryptoConfig(**merged.get("crypto", {})),
        shamir=ShamirConfig(**merged.get("shamir", {})),
        aggregation=AggregationConfig(**merged.get("aggregation", {})),
    )
    cfg.validate()
    return cfg
