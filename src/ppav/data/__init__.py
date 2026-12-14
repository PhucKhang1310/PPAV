"""Dataset loading and non-IID UAV data partitioning."""

from .datasets import CIFAR10Bundle, load_cifar10_splits
from .partition import compute_partition_summary, partition_dirichlet, partition_iid

__all__ = [
    "CIFAR10Bundle",
    "compute_partition_summary",
    "load_cifar10_splits",
    "partition_dirichlet",
    "partition_iid",
]
