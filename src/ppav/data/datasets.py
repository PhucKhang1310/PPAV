"""CIFAR-10 and CIFAR-100 dataset loaders with separate train/extract/test transforms."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from ppav.config import DatasetConfig

from .partition import compute_partition_summary, partition_dirichlet, partition_iid

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2561)


def get_dataset_normalization(dataset_name: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return channel-wise (mean, std) normalization constants for supported datasets."""
    name = dataset_name.lower()
    if name == "cifar10":
        return CIFAR10_MEAN, CIFAR10_STD
    if name == "cifar100":
        return CIFAR100_MEAN, CIFAR100_STD
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def compute_contributors_per_class(
    partition_summary: dict[str, dict[int, int]],
    num_classes: int,
) -> dict[int, int]:
    """Count how many distinct clients hold at least one sample of each class."""
    counts: dict[int, int] = {}
    for cls in range(num_classes):
        counts[cls] = sum(1 for hist in partition_summary.values() if int(hist.get(cls, 0)) > 0)
    return counts


@dataclass
class DatasetBundle:
    """DataLoaders for Phase 1 training, Phase 2 deterministic extraction, and evaluation."""

    client_train_loaders: dict[str, DataLoader]
    client_extract_loaders: dict[str, DataLoader]
    test_loader: DataLoader
    partition_summary: dict[str, dict[int, int]]
    num_classes: int = 10
    dataset_name: str = "cifar10"
    contributors_per_class: dict[int, int] = field(default_factory=dict)
    val_loader: DataLoader | None = None

    def __post_init__(self) -> None:
        if not self.contributors_per_class and self.partition_summary:
            self.contributors_per_class = compute_contributors_per_class(
                self.partition_summary, self.num_classes
            )


# Backward-compatible alias for existing imports and unit tests
CIFAR10Bundle = DatasetBundle


def load_dataset_splits(cfg: DatasetConfig, seed: int = 42) -> DatasetBundle:
    """Download/load CIFAR-10 or CIFAR-100 and partition across simulated UAV clients."""
    name = cfg.name.lower()
    mean, std = get_dataset_normalization(name)

    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    if name == "cifar10":
        ds_cls = datasets.CIFAR10
        expected_classes = 10
    elif name == "cifar100":
        ds_cls = datasets.CIFAR100
        expected_classes = 100
    else:
        raise ValueError(f"Unsupported dataset.name: {cfg.name}")

    num_classes = expected_classes if cfg.num_classes <= 0 else cfg.num_classes

    train_dataset_aug = ds_cls(
        root=cfg.data_dir, train=True, download=True, transform=train_tf
    )
    # Deterministic (non-augmented) view for clean one-shot Phase 2 activation extraction
    train_dataset_clean = ds_cls(
        root=cfg.data_dir, train=True, download=False, transform=eval_tf
    )
    test_dataset = ds_cls(
        root=cfg.data_dir, train=False, download=True, transform=eval_tf
    )

    labels = np.asarray(train_dataset_aug.targets, dtype=np.int64)

    # Optional stratified held-out validation split carved from train set (test set stays untouched)
    val_loader: DataLoader | None = None
    if cfg.val_fraction > 0.0:
        val_rng = np.random.default_rng(seed * 97 + 13)
        train_pool_indices: list[int] = []
        val_indices: list[int] = []
        for cls in range(num_classes):
            cls_idx = np.where(labels == cls)[0]
            perm = val_rng.permutation(cls_idx)
            n_val = max(1, int(round(len(perm) * cfg.val_fraction)))
            val_indices.extend(perm[:n_val].tolist())
            train_pool_indices.extend(perm[n_val:].tolist())
        train_pool_arr = np.asarray(sorted(train_pool_indices), dtype=np.int64)
        pool_labels = labels[train_pool_arr]
        if cfg.partition == "iid":
            rel_splits = partition_iid(
                pool_labels,
                num_clients=cfg.num_clients,
                seed=seed,
                max_samples_per_client=cfg.max_samples_per_client,
            )
        else:
            rel_splits = partition_dirichlet(
                pool_labels,
                num_clients=cfg.num_clients,
                alpha=cfg.dirichlet_alpha,
                seed=seed,
                max_samples_per_client=cfg.max_samples_per_client,
            )
        splits = [train_pool_arr[s] for s in rel_splits]
        val_loader = DataLoader(
            Subset(train_dataset_clean, sorted(val_indices)),
            batch_size=cfg.batch_size * 2,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
    elif cfg.partition == "iid":
        splits = partition_iid(
            labels,
            num_clients=cfg.num_clients,
            seed=seed,
            max_samples_per_client=cfg.max_samples_per_client,
        )
    else:
        splits = partition_dirichlet(
            labels,
            num_clients=cfg.num_clients,
            alpha=cfg.dirichlet_alpha,
            seed=seed,
            max_samples_per_client=cfg.max_samples_per_client,
        )

    summary = compute_partition_summary(labels, splits, num_classes=num_classes)
    contributors = compute_contributors_per_class(summary, num_classes=num_classes)

    client_train_loaders: dict[str, DataLoader] = {}
    client_extract_loaders: dict[str, DataLoader] = {}

    for cid, idx in enumerate(splits):
        client_id = f"uav_{cid}"
        idx_list = idx.tolist()
        loader_gen = torch.Generator()
        loader_gen.manual_seed(seed * 1009 + cid)
        client_train_loaders[client_id] = DataLoader(
            Subset(train_dataset_aug, idx_list),
            batch_size=cfg.batch_size,
            shuffle=True,
            generator=loader_gen,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
        client_extract_loaders[client_id] = DataLoader(
            Subset(train_dataset_clean, idx_list),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    return DatasetBundle(
        client_train_loaders=client_train_loaders,
        client_extract_loaders=client_extract_loaders,
        test_loader=test_loader,
        partition_summary=summary,
        num_classes=num_classes,
        dataset_name=name,
        contributors_per_class=contributors,
        val_loader=val_loader,
    )


def load_cifar10_splits(cfg: DatasetConfig, seed: int = 42) -> DatasetBundle:
    """Backward-compatible wrapper that dispatches to `load_dataset_splits`."""
    return load_dataset_splits(cfg, seed=seed)
