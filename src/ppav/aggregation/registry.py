"""Factory for instantiating switchable activation aggregation strategies."""

from __future__ import annotations

from ppav.config import AggregationConfig

from .base import ActivationAggregator
from .class_proto import ClassProtoAggregator
from .concat import ConcatAggregator
from .full_stats import CCVRFullAggregator, FedCGSGlobalAggregator
from .mixup import MixupAggregator
from .multi_proto import MultiProtoAggregator


def build_aggregator(
    cfg: AggregationConfig,
    num_classes: int = 10,
    seed: int = 42,
) -> ActivationAggregator:
    """Instantiate the configured activation aggregation strategy."""
    method = cfg.method.lower()
    if method == "concat":
        return ConcatAggregator(
            max_activations_per_client=cfg.max_activations_per_client,
            concat_sampling=cfg.concat_sampling,
            concat_total_budget=cfg.concat_total_budget,
        )
    if method == "class_proto":
        return ClassProtoAggregator(
            num_classes=num_classes,
            estimate_variance=cfg.estimate_variance,
            synthetic_samples_per_prototype=cfg.synthetic_samples_per_prototype,
            min_class_contributors=cfg.min_class_contributors,
            min_class_samples=cfg.min_class_samples,
            max_client_class_share=cfg.max_client_class_share,
            pack_classes=cfg.pack_classes,
            covariance_mode=cfg.covariance_mode,
            covariance_shrinkage=cfg.covariance_shrinkage,
        )
    if method == "multi_proto":
        return MultiProtoAggregator(
            num_classes=num_classes,
            prototypes_per_class=cfg.prototypes_per_class,
            alignment=cfg.alignment,
            estimate_variance=cfg.estimate_variance,
            synthetic_samples_per_prototype=cfg.synthetic_samples_per_prototype,
            seed=seed,
        )
    if method == "mixup":
        return MixupAggregator(
            num_classes=num_classes,
            num_samples=cfg.mixup_num_samples,
            group_size=cfg.mixup_group_size,
            dirichlet_alpha=cfg.mixup_dirichlet_alpha,
            max_sample_reuse=cfg.mixup_max_sample_reuse,
            max_activations_per_client=cfg.max_activations_per_client,
        )
    if method == "fedcgs_global":
        return FedCGSGlobalAggregator(num_classes=num_classes)
    if method == "ccvr_full":
        return CCVRFullAggregator(
            num_classes=num_classes,
            virtual_samples_per_class=cfg.synthetic_samples_per_prototype,
        )
    raise ValueError(f"Unknown aggregation method: {cfg.method}")
