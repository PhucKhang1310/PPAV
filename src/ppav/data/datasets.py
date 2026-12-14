"""CIFAR-10 dataset loader with separate train/extract/test transforms for Ampere SFL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from ppav.config import DatasetConfig

from .partition import compute_partition_summary, partition_dirichlet, partition_iid

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


@dataclass
class CIFAR10Bundle:
    """DataLoaders for Phase 1 training, Phase 2 deterministic extraction, and evaluation."""

    client_train_loaders: dict[str, DataLoader]
    client_extract_loaders: dict[str, DataLoader]
    test_loader: DataLoader
    partition_summary: dict[str, dict[int, int]]
    num_classes: int = 10


def load_cifar10_splits(cfg: DatasetConfig, seed: int = 42) -> CIFAR10Bundle:
    """Download/load CIFAR-10 and partition across simulated UAV clients."""
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    train_dataset_aug = datasets.CIFAR10(
        root=cfg.data_dir, train=True, download=True, transform=train_tf
    )
    # Deterministic (non-augmented) view for clean one-shot Phase 2 activation extraction
    train_dataset_clean = datasets.CIFAR10(
        root=cfg.data_dir, train=True, download=False, transform=eval_tf
    )
    test_dataset = datasets.CIFAR10(
        root=cfg.data_dir, train=False, download=True, transform=eval_tf
    )

    labels = np.asarray(train_dataset_aug.targets, dtype=np.int64)

    if cfg.partition == "iid":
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

    summary = compute_partition_summary(labels, splits, num_classes=cfg.num_classes)

    client_train_loaders: dict[str, DataLoader] = {}
    client_extract_loaders: dict[str, DataLoader] = {}

    for cid, idx in enumerate(splits):
        client_id = f"uav_{cid}"
        idx_list = idx.tolist()
        client_train_loaders[client_id] = DataLoader(
            Subset(train_dataset_aug, idx_list),
            batch_size=cfg.batch_size,
            shuffle=True,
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

    return CIFAR10Bundle(
        client_train_loaders=client_train_loaders,
        client_extract_loaders=client_extract_loaders,
        test_loader=test_loader,
        partition_summary=summary,
        num_classes=cfg.num_classes,
    )
