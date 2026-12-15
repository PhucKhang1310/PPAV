"""Privacy evaluation: feature-inversion reconstruction attacks & singleton protocol audit."""

from .inversion import (
    FeatureInversionDecoder,
    audit_singleton_class_privacy,
    compute_psnr,
    compute_ssim,
    evaluate_privacy_regimes,
    train_inversion_decoder,
)

__all__ = [
    "FeatureInversionDecoder",
    "audit_singleton_class_privacy",
    "compute_psnr",
    "compute_ssim",
    "evaluate_privacy_regimes",
    "train_inversion_decoder",
]
