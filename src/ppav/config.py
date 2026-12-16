"""Typed configuration loading, deep-merging, and validation for PPAV."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DatasetConfig:
    name: str = "cifar10"  # "cifar10" | "cifar100" | "gtsrb" | "eurosat"
    data_dir: str = "./data"
    num_classes: int = 10
    partition: str = "dirichlet"  # "iid" | "dirichlet"
    dirichlet_alpha: float = 0.5
    num_clients: int = 5
    batch_size: int = 64
    num_workers: int = 2
    max_samples_per_client: int | None = None
    val_fraction: float = 0.0  # Optional held-out validation split from training set (0.0 keeps legacy behavior)


@dataclass
class ModelConfig:
    backbone: str = "resnet18"  # "resnet18" | "mobilenet_v2"
    cut_layer: int = 2  # 1, 2, or 3
    bottleneck_channels: int | None = None
    aux_hidden_dim: int = 128
    aux_pool_size: int = 1  # Spatial output size of AdaptiveAvgPool2d in aux head


@dataclass
class AmpereConfig:
    client_rounds: int = 5
    client_local_epochs: int = 2
    client_lr: float = 0.01
    client_momentum: float = 0.9
    client_weight_decay: float = 5.0e-4
    server_epochs: int = 20
    server_batch_size: int = 64
    server_lr: float = 0.01
    server_momentum: float = 0.9
    server_weight_decay: float = 5.0e-4
    suppressed_class_fallback: str = "none"  # "none" | "aux_probs" | "aux_logits" | "none+aux_probs"
    server_classifier_mode: str = "deep_tail"  # "deep_tail" | "gaussian_nb" | "linear_calib" | "lda" | "qda" | "mlp_calib" | "aux_kd_deep" | "aux_kd_linear" | "fedcgs_global"
    aux_kd_alpha: float = 0.0  # Weight in [0, 1] for aux-head knowledge distillation loss
    aux_kd_temperature: float = 2.0  # Distillation temperature T > 0
    stat_reg_alpha: float = 0.1  # Shrinkage/regularization weight for LDA/QDA classifiers
    mlp_hidden_dim: int = 256  # Hidden width for lightweight mlp_calib classifier
    mlp_dropout: float = 0.2  # Dropout rate for mlp_calib classifier
    prediction_fusion_mode: str = "none"  # "none" | "fixed" | "confidence" | "class_specific"
    fusion_weight: float = 0.5  # Fixed server weight w in [0, 1] (or prior center for class_specific)
    fusion_calibration_source: str = "auto"  # "auto" | "val_loader" | "synthetic_val" | "none"
    fusion_confidence_gamma: float = 1.0  # Sharpness exponent for confidence-based fusion


@dataclass
class CryptoConfig:
    scheme: str = "none"  # "none" | "paillier" | "ckks" | "secagg"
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
    verify_aggregate: bool = True
    prevent_replay: bool = True


@dataclass
class AggregationConfig:
    method: str = "concat"  # "concat" | "class_proto" | "multi_proto" | "mixup" | "fedcgs_global" | "ccvr_full"
    max_activations_per_client: int | None = None
    concat_sampling: str = "per_client_random"  # "per_client_random" | "class_balanced"
    concat_total_budget: int | None = None
    prototypes_per_class: int = 5
    alignment: str = "shared_anchors"  # "shared_anchors" | "fed_kmeans"
    fed_kmeans_rounds: int = 2
    estimate_variance: bool = True
    covariance_mode: str = "diagonal"  # "diagonal" | "channel_shared" | "global_full" | "class_full"
    covariance_shrinkage: float = 0.05
    synthetic_samples_per_prototype: int = 20
    min_class_contributors: int = 1
    min_class_samples: int = 1
    max_client_class_share: float = 1.0
    pack_classes: bool = False
    mixup_num_samples: int = 1000
    mixup_group_size: int = 3
    mixup_dirichlet_alpha: float = 1.0
    mixup_max_sample_reuse: int = 5


@dataclass
class ExperimentConfig:
    seed: int = 42
    device: str = "auto"  # "auto", "cpu", "cuda", or comma-separated e.g. "cuda:0,cuda:1"
    use_multi_gpu: bool = True
    use_data_parallel: bool = True
    output_dir: str = "outputs"
    training_mode: str = "ampere"  # "ampere" | "fedavg"
    experiment_tag: str = ""
    phase1_checkpoint_load: str | None = None
    phase1_checkpoint_save: str | None = None
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ampere: AmpereConfig = field(default_factory=AmpereConfig)
    crypto: CryptoConfig = field(default_factory=CryptoConfig)
    shamir: ShamirConfig = field(default_factory=ShamirConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)

    def validate(self) -> None:
        if self.training_mode not in {"ampere", "fedavg"}:
            raise ValueError(f"Unsupported training_mode: {self.training_mode}")
        if self.dataset.name.lower() not in {"cifar10", "cifar100", "gtsrb", "eurosat"}:
            raise ValueError(f"Unsupported dataset.name: {self.dataset.name}")
        if self.dataset.partition not in {"iid", "dirichlet"}:
            raise ValueError(f"Unsupported partition: {self.dataset.partition}")
        if self.dataset.num_clients < 1:
            raise ValueError("dataset.num_clients must be >= 1")
        if self.model.backbone not in {"resnet18", "mobilenet_v2"}:
            raise ValueError(f"Unsupported backbone: {self.model.backbone}")
        if self.model.cut_layer not in {1, 2, 3}:
            raise ValueError("model.cut_layer must be 1, 2, or 3")
        if self.model.aux_pool_size < 1:
            raise ValueError("model.aux_pool_size must be >= 1")
        if not (0.0 <= self.dataset.val_fraction < 0.5):
            raise ValueError("dataset.val_fraction must be in [0.0, 0.5)")
        if self.ampere.suppressed_class_fallback not in {"none", "aux_probs", "aux_logits", "none+aux_probs"}:
            raise ValueError(
                f"Unsupported ampere.suppressed_class_fallback: {self.ampere.suppressed_class_fallback}"
            )
        valid_clf_modes = {
            "deep_tail",
            "gaussian_nb",
            "linear_calib",
            "lda",
            "qda",
            "mlp_calib",
            "aux_kd_deep",
            "aux_kd_linear",
            "fedcgs_global",
        }
        if self.ampere.server_classifier_mode not in valid_clf_modes:
            raise ValueError(
                f"Unsupported ampere.server_classifier_mode: {self.ampere.server_classifier_mode}"
            )
        if not (0.0 <= self.ampere.aux_kd_alpha <= 1.0):
            raise ValueError("ampere.aux_kd_alpha must be in [0.0, 1.0]")
        if self.ampere.aux_kd_temperature <= 0.0:
            raise ValueError("ampere.aux_kd_temperature must be > 0.0")
        if not (0.0 <= self.ampere.stat_reg_alpha <= 1.0):
            raise ValueError("ampere.stat_reg_alpha must be in [0.0, 1.0]")
        if self.ampere.prediction_fusion_mode not in {"none", "fixed", "confidence", "class_specific"}:
            raise ValueError(
                f"Unsupported ampere.prediction_fusion_mode: {self.ampere.prediction_fusion_mode}"
            )
        if not (0.0 <= self.ampere.fusion_weight <= 1.0):
            raise ValueError("ampere.fusion_weight must be in [0.0, 1.0]")
        if self.ampere.fusion_calibration_source not in {"auto", "val_loader", "synthetic_val", "none"}:
            raise ValueError(
                f"Unsupported ampere.fusion_calibration_source: {self.ampere.fusion_calibration_source}"
            )
        if self.crypto.scheme not in {"none", "paillier", "ckks", "secagg"}:
            raise ValueError(f"Unsupported crypto.scheme: {self.crypto.scheme}")
        if self.aggregation.method not in {
            "concat",
            "class_proto",
            "multi_proto",
            "mixup",
            "fedcgs_global",
            "ccvr_full",
        }:
            raise ValueError(f"Unsupported aggregation.method: {self.aggregation.method}")
        if self.training_mode == "ampere" and self.aggregation.method in {"fedcgs_global", "ccvr_full"}:
            if self.crypto.scheme != "none":
                raise ValueError(
                    f"aggregation.method='{self.aggregation.method}' is a plaintext matched-feature "
                    f"baseline and does not support crypto.scheme='{self.crypto.scheme}'."
                )
        if (
            self.training_mode == "ampere"
            and self.ampere.server_classifier_mode == "fedcgs_global"
            and self.aggregation.method != "fedcgs_global"
        ):
            raise ValueError(
                "ampere.server_classifier_mode='fedcgs_global' requires aggregation.method='fedcgs_global'."
            )
        if self.aggregation.concat_sampling not in {"per_client_random", "class_balanced"}:
            raise ValueError(
                f"Unsupported aggregation.concat_sampling: {self.aggregation.concat_sampling}"
            )
        if (
            self.aggregation.concat_total_budget is not None
            and self.aggregation.concat_total_budget < 1
        ):
            raise ValueError("aggregation.concat_total_budget must be >= 1 when set")
        if self.aggregation.covariance_mode not in {"diagonal", "channel_shared", "global_full", "class_full"}:
            raise ValueError(
                f"Unsupported aggregation.covariance_mode: {self.aggregation.covariance_mode}"
            )
        if not (0.0 <= self.aggregation.covariance_shrinkage <= 1.0):
            raise ValueError("aggregation.covariance_shrinkage must be in [0.0, 1.0]")
        if self.aggregation.min_class_contributors < 1:
            raise ValueError("aggregation.min_class_contributors must be >= 1")
        if self.aggregation.min_class_samples < 1:
            raise ValueError("aggregation.min_class_samples must be >= 1")
        if not (0.0 < self.aggregation.max_client_class_share <= 1.0):
            raise ValueError("aggregation.max_client_class_share must be in (0.0, 1.0]")
        if self.aggregation.alignment not in {"shared_anchors", "fed_kmeans"}:
            raise ValueError(f"Unsupported aggregation.alignment: {self.aggregation.alignment}")
        if self.shamir.enabled and self.training_mode == "ampere":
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
        if self.training_mode == "ampere" and self.aggregation.method == "mixup":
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

    dataset_dict = dict(merged.get("dataset", {}))
    ds_name = str(dataset_dict.get("name", "cifar10")).lower()
    default_classes_map = {"cifar10": 10, "cifar100": 100, "gtsrb": 43, "eurosat": 10}
    expected_num_classes = default_classes_map.get(ds_name, 10)
    explicit_num_classes = any(
        ov.split("=", 1)[0].strip() == "dataset.num_classes" for ov in (overrides or [])
    )
    if "num_classes" not in dataset_dict:
        dataset_dict["num_classes"] = expected_num_classes
    elif not explicit_num_classes and dataset_dict.get("num_classes") != expected_num_classes:
        # Handle overriding dataset.name=<other> on top of base.yaml (which sets num_classes=10)
        if ds_name in default_classes_map and dataset_dict.get("num_classes") == 10:
            dataset_dict["num_classes"] = expected_num_classes

    cfg = ExperimentConfig(
        seed=merged.get("seed", 42),
        device=merged.get("device", "auto"),
        use_multi_gpu=merged.get("use_multi_gpu", True),
        use_data_parallel=merged.get("use_data_parallel", True),
        output_dir=merged.get("output_dir", "outputs"),
        training_mode=merged.get("training_mode", "ampere"),
        experiment_tag=merged.get("experiment_tag", ""),
        phase1_checkpoint_load=merged.get("phase1_checkpoint_load", None),
        phase1_checkpoint_save=merged.get("phase1_checkpoint_save", None),
        dataset=DatasetConfig(**dataset_dict),
        model=ModelConfig(**merged.get("model", {})),
        ampere=AmpereConfig(**merged.get("ampere", {})),
        crypto=CryptoConfig(**merged.get("crypto", {})),
        shamir=ShamirConfig(**merged.get("shamir", {})),
        aggregation=AggregationConfig(**merged.get("aggregation", {})),
    )
    cfg.validate()
    return cfg
