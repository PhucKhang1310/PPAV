"""IID and Dirichlet non-IID dataset partitioning across simulated UAV clients."""

from __future__ import annotations

import numpy as np


def partition_iid(
    labels: np.ndarray,
    num_clients: int,
    seed: int = 42,
    max_samples_per_client: int | None = None,
) -> list[np.ndarray]:
    """Randomly split sample indices uniformly across `num_clients`."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(labels))
    splits = np.array_split(indices, num_clients)
    result: list[np.ndarray] = []
    for split in splits:
        arr = np.asarray(split, dtype=np.int64)
        if max_samples_per_client is not None and len(arr) > max_samples_per_client:
            arr = arr[:max_samples_per_client]
        result.append(arr)
    return result


def partition_dirichlet(
    labels: np.ndarray,
    num_clients: int,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples_per_client: int = 16,
    max_samples_per_client: int | None = None,
) -> list[np.ndarray]:
    """Partition dataset indices across clients using a Dirichlet(alpha) label distribution."""
    lbls = np.asarray(labels, dtype=np.int64)
    classes = np.unique(lbls)

    for attempt in range(50):
        rng = np.random.default_rng(seed + attempt)
        client_indices: list[list[int]] = [[] for _ in range(num_clients)]

        for cls in classes:
            cls_idx = np.where(lbls == cls)[0]
            rng.shuffle(cls_idx)
            proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
            # Convert proportions to integer split counts summing to len(cls_idx)
            counts = (proportions * len(cls_idx)).astype(int)
            remainder = len(cls_idx) - int(np.sum(counts))
            if remainder > 0:
                order = np.argsort(-(proportions * len(cls_idx) - counts))
                for idx in order[:remainder]:
                    counts[idx] += 1

            cursor = 0
            for cid, cnt in enumerate(counts):
                if cnt > 0:
                    client_indices[cid].extend(cls_idx[cursor : cursor + cnt].tolist())
                    cursor += cnt

        if min(len(ci) for ci in client_indices) >= min(min_samples_per_client, len(lbls) // num_clients):
            result: list[np.ndarray] = []
            for ci in client_indices:
                arr = np.asarray(ci, dtype=np.int64)
                rng.shuffle(arr)
                if max_samples_per_client is not None and len(arr) > max_samples_per_client:
                    arr = arr[:max_samples_per_client]
                result.append(arr)
            return result

    raise RuntimeError(
        f"Failed to generate Dirichlet(alpha={alpha}) partition with >= "
        f"{min_samples_per_client} samples per client after 50 attempts."
    )


def compute_partition_summary(
    labels: np.ndarray,
    client_splits: list[np.ndarray],
    num_classes: int,
) -> dict[str, dict[int, int]]:
    """Return per-client class count histograms for logging and reproducibility."""
    lbls = np.asarray(labels, dtype=np.int64)
    summary: dict[str, dict[int, int]] = {}
    for cid, indices in enumerate(client_splits):
        hist = {cls: int(np.sum(lbls[indices] == cls)) for cls in range(num_classes)}
        summary[f"uav_{cid}"] = hist
    return summary
