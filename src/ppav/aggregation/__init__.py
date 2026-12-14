"""Switchable activation aggregation strategies for encrypted Ampere SFL."""

from .base import (
    ActivationAggregator,
    ClientUpload,
    DecryptedTrainingSet,
    EncryptedAggregate,
)
from .class_proto import ClassProtoAggregator
from .concat import ConcatAggregator
from .mixup import MixupAggregator
from .multi_proto import MultiProtoAggregator, initialize_shared_anchors
from .registry import build_aggregator

__all__ = [
    "ActivationAggregator",
    "ClassProtoAggregator",
    "ClientUpload",
    "ConcatAggregator",
    "DecryptedTrainingSet",
    "EncryptedAggregate",
    "MixupAggregator",
    "MultiProtoAggregator",
    "build_aggregator",
    "initialize_shared_anchors",
]
