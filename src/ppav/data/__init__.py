"""Dataset loading and non-IID UAV data partitioning."""

from .datasets import (
    CIFAR10Bundle,
    DatasetBundle,
    get_dataset_normalization,
    load_cifar10_splits,
    load_dataset_splits,
)
from .partition import compute_partition_summary, partition_dirichlet, partition_iid

__all__ = [
    "CIFAR10Bundle",
    "DatasetBundle",
    "compute_partition_summary",
    "get_dataset_normalization",
    "load_cifar10_splits",
    "load_dataset_splits",
    "partition_dirichlet",
    "partition_iid",
]
