"""CIFAR-10, CIFAR-100, GTSRB, and EuroSAT dataset loaders with deterministic splits.

All datasets are resized/formatted to (3, 32, 32) so the split ResNet-18 and MobileNetV2
backbones produce identical bottleneck activation geometry across all four visual domains:
  - CIFAR-10  (10 classes,  50,000 train / 10,000 test)
  - CIFAR-100 (100 classes, 50,000 train / 10,000 test)
  - GTSRB     (43 classes,  official train / test splits; no horizontal flip to preserve sign semantics)
  - EuroSAT   (10 classes,  27,000 RGB satellite tiles; fixed deterministic stratified 80/20
               train/test split persisted to `eurosat_fixed_split_s2027.json` for reproducibility)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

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

GTSRB_MEAN = (0.3403, 0.3121, 0.3214)
GTSRB_STD = (0.2724, 0.2608, 0.2669)

EUROSAT_MEAN = (0.3444, 0.3803, 0.4078)
EUROSAT_STD = (0.2037, 0.1366, 0.1148)

EUROSAT_CANONICAL_SPLIT_SEED = 2027
EUROSAT_TEST_FRACTION = 0.20


def get_dataset_normalization(
    dataset_name: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return channel-wise (mean, std) normalization constants for supported datasets."""
    name = dataset_name.lower()
    if name == "cifar10":
        return CIFAR10_MEAN, CIFAR10_STD
    if name == "cifar100":
        return CIFAR100_MEAN, CIFAR100_STD
    if name == "gtsrb":
        return GTSRB_MEAN, GTSRB_STD
    if name == "eurosat":
        return EUROSAT_MEAN, EUROSAT_STD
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


def _extract_gtsrb_labels(ds: Any) -> np.ndarray:
    """Extract integer class labels from torchvision.datasets.GTSRB without decoding images."""
    if hasattr(ds, "_samples"):
        return np.asarray([int(lbl) for _, lbl in ds._samples], dtype=np.int64)
    if hasattr(ds, "targets"):
        return np.asarray(ds.targets, dtype=np.int64)
    return np.asarray([int(ds[i][1]) for i in range(len(ds))], dtype=np.int64)


def build_fixed_stratified_split(
    labels: np.ndarray,
    num_classes: int,
    test_fraction: float = EUROSAT_TEST_FRACTION,
    split_seed: int = EUROSAT_CANONICAL_SPLIT_SEED,
) -> tuple[list[int], list[int]]:
    """Create a canonical deterministic stratified train/test split for datasets without one."""
    rng = np.random.default_rng(split_seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for cls in range(int(num_classes)):
        pos = np.where(labels == cls)[0]
        perm = rng.permutation(pos)
        n_test = max(1, int(round(len(perm) * float(test_fraction))))
        test_idx.extend(perm[:n_test].tolist())
        train_idx.extend(perm[n_test:].tolist())
    train_idx.sort()
    test_idx.sort()
    return train_idx, test_idx


def _load_or_create_eurosat_split(
    data_dir: str | Path,
    labels: np.ndarray,
    num_classes: int,
) -> tuple[list[int], list[int]]:
    """Persist and reuse the canonical EuroSAT 80/20 stratified train/test split."""
    split_file = Path(data_dir) / f"eurosat_fixed_split_s{EUROSAT_CANONICAL_SPLIT_SEED}.json"
    if split_file.exists():
        try:
            saved = json.loads(split_file.read_text(encoding="utf-8"))
            if (
                int(saved.get("num_samples", -1)) == len(labels)
                and int(saved.get("num_classes", -1)) == num_classes
            ):
                return [int(i) for i in saved["train_indices"]], [int(i) for i in saved["test_indices"]]
        except (OSError, ValueError, KeyError):
            pass

    train_idx, test_idx = build_fixed_stratified_split(
        labels=labels,
        num_classes=num_classes,
        test_fraction=EUROSAT_TEST_FRACTION,
        split_seed=EUROSAT_CANONICAL_SPLIT_SEED,
    )
    try:
        split_file.parent.mkdir(parents=True, exist_ok=True)
        split_file.write_text(
            json.dumps(
                {
                    "dataset": "eurosat",
                    "split_seed": EUROSAT_CANONICAL_SPLIT_SEED,
                    "test_fraction": EUROSAT_TEST_FRACTION,
                    "num_samples": int(len(labels)),
                    "num_classes": int(num_classes),
                    "num_train": len(train_idx),
                    "num_test": len(test_idx),
                    "train_indices": train_idx,
                    "test_indices": test_idx,
                }
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return train_idx, test_idx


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
    client_extract_sample_ids: dict[str, list[int]] = field(default_factory=dict)
    test_sample_ids: list[int] = field(default_factory=list)
    split_digest: str = ""

    def __post_init__(self) -> None:
        if not self.contributors_per_class and self.partition_summary:
            self.contributors_per_class = compute_contributors_per_class(
                self.partition_summary, self.num_classes
            )


# Backward-compatible alias for existing imports and unit tests
CIFAR10Bundle = DatasetBundle


def load_dataset_splits(cfg: DatasetConfig, seed: int = 42) -> DatasetBundle:
    """Download/load CIFAR-10, CIFAR-100, GTSRB, or EuroSAT and partition across UAV clients."""
    name = cfg.name.lower()
    mean, std = get_dataset_normalization(name)

    if name in {"cifar10", "cifar100"}:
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
        ds_cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
        expected_classes = 10 if name == "cifar10" else 100
        num_classes = expected_classes if cfg.num_classes <= 0 else cfg.num_classes

        train_dataset_aug: Any = ds_cls(
            root=cfg.data_dir, train=True, download=True, transform=train_tf
        )
        train_dataset_clean: Any = ds_cls(
            root=cfg.data_dir, train=True, download=False, transform=eval_tf
        )
        test_dataset: Any = ds_cls(
            root=cfg.data_dir, train=False, download=True, transform=eval_tf
        )
        labels = np.asarray(train_dataset_aug.targets, dtype=np.int64)

    elif name == "gtsrb":
        # Traffic signs: resize variable-size crops to 32x32; NO horizontal flip (preserves turn signs)
        train_tf = transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.RandomCrop(32, padding=4),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        eval_tf = transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        expected_classes = 43
        num_classes = expected_classes if cfg.num_classes <= 0 else cfg.num_classes
        train_dataset_aug = datasets.GTSRB(
            root=cfg.data_dir, split="train", download=True, transform=train_tf
        )
        train_dataset_clean = datasets.GTSRB(
            root=cfg.data_dir, split="train", download=False, transform=eval_tf
        )
        test_dataset = datasets.GTSRB(
            root=cfg.data_dir, split="test", download=True, transform=eval_tf
        )
        labels = _extract_gtsrb_labels(train_dataset_aug)

    elif name == "eurosat":
        # Remote sensing tiles (64x64 -> 32x32): horizontal & vertical flips are orientation-invariant
        train_tf = transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        eval_tf = transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        expected_classes = 10
        num_classes = expected_classes if cfg.num_classes <= 0 else cfg.num_classes
        full_aug = datasets.EuroSAT(root=cfg.data_dir, download=True, transform=train_tf)
        full_clean = datasets.EuroSAT(root=cfg.data_dir, download=False, transform=eval_tf)
        all_labels = np.asarray(full_aug.targets, dtype=np.int64)
        fixed_train_idx, fixed_test_idx = _load_or_create_eurosat_split(
            cfg.data_dir, all_labels, num_classes=num_classes
        )
        train_dataset_aug = Subset(full_aug, fixed_train_idx)
        train_dataset_clean = Subset(full_clean, fixed_train_idx)
        test_dataset = Subset(full_clean, fixed_test_idx)
        labels = all_labels[fixed_train_idx]
        orig_train_id_map: list[int] | None = [int(i) for i in fixed_train_idx]
        resolved_test_ids: list[int] = [int(i) for i in fixed_test_idx]

    else:
        raise ValueError(f"Unsupported dataset.name: {cfg.name}")

    if name != "eurosat":
        orig_train_id_map = None
        resolved_test_ids = list(range(len(test_dataset)))

    # Optional stratified held-out validation split carved from train set (test set stays untouched)
    val_loader: DataLoader | None = None
    if cfg.val_fraction > 0.0:
        val_rng = np.random.default_rng(seed * 97 + 13)
        train_pool_indices: list[int] = []
        val_indices: list[int] = []
        for cls in range(num_classes):
            cls_idx = np.where(labels == cls)[0]
            if len(cls_idx) == 0:
                continue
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
    client_extract_sample_ids: dict[str, list[int]] = {}

    for cid, idx in enumerate(splits):
        client_id = f"uav_{cid}"
        idx_list = [int(i) for i in idx.tolist()]
        if orig_train_id_map is not None:
            client_extract_sample_ids[client_id] = [orig_train_id_map[i] for i in idx_list]
        else:
            client_extract_sample_ids[client_id] = list(idx_list)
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

    split_payload = json.dumps(
        {
            "dataset": name,
            "num_classes": num_classes,
            "mean": mean,
            "std": std,
            "client_extract_sample_ids": client_extract_sample_ids,
            "test_sample_ids": resolved_test_ids,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    split_digest = hashlib.sha256(split_payload).hexdigest()

    return DatasetBundle(
        client_train_loaders=client_train_loaders,
        client_extract_loaders=client_extract_loaders,
        test_loader=test_loader,
        partition_summary=summary,
        num_classes=num_classes,
        dataset_name=name,
        contributors_per_class=contributors,
        val_loader=val_loader,
        client_extract_sample_ids=client_extract_sample_ids,
        test_sample_ids=resolved_test_ids,
        split_digest=split_digest,
    )


def load_cifar10_splits(cfg: DatasetConfig, seed: int = 42) -> DatasetBundle:
    """Backward-compatible wrapper that dispatches to `load_dataset_splits`."""
    return load_dataset_splits(cfg, seed=seed)
