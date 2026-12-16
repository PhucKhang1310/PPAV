"""Method 1: Encrypted Activation Concatenation (Ampere baseline & budget-matched controls).

Supports:
  - Full activation transfer (`max_activations_per_client=None, concat_total_budget=None`)
  - Per-client random cap (`concat_sampling="per_client_random"`)
  - Class-balanced global budget (`concat_sampling="class_balanced"`, e.g. 510 total =
    51/class matched to PPAV's server workload, or 2,427 total matched to Packed CKKS
    communication budget), allocating deterministic per-client, per-class quotas so only
    budgeted activations are transmitted and counted in upload bytes.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from ppav.crypto.base import ActivationCryptoBackend, EncryptedVector, PublicContext

from .base import (
    ActivationAggregator,
    ClientUpload,
    DecryptedTrainingSet,
    EncryptedAggregate,
)


def compute_balanced_client_quotas(
    client_labels: Mapping[str, np.ndarray],
    num_classes: int,
    total_budget: int,
) -> dict[str, dict[int, int]]:
    """Allocate deterministic per-client, per-class integer quotas summing to <= total_budget.

    First distributes `total_budget` as evenly as possible across classes that have
    available samples, then splits each class target across clients proportionally
    to their local class counts (largest-remainder method), capping at each client's
    available count.
    """
    client_ids = sorted(client_labels.keys())
    avail: dict[str, dict[int, int]] = {cid: {} for cid in client_ids}
    class_totals: dict[int, int] = {cls: 0 for cls in range(num_classes)}

    for cid in client_ids:
        lbls = np.asarray(client_labels[cid], dtype=np.int64)
        for cls in range(num_classes):
            cnt = int(np.sum(lbls == cls))
            avail[cid][cls] = cnt
            class_totals[cls] += cnt

    total_available = sum(class_totals.values())
    target_total = min(int(total_budget), total_available)
    if target_total <= 0:
        return {cid: {cls: 0 for cls in range(num_classes)} for cid in client_ids}

    # Step 1: Balanced per-class targets summing to target_total
    class_targets: dict[int, int] = {cls: 0 for cls in range(num_classes)}
    remaining = target_total
    active_classes = [cls for cls in range(num_classes) if class_totals[cls] > 0]
    while remaining > 0 and active_classes:
        base = remaining // len(active_classes)
        rem = remaining % len(active_classes)
        next_active: list[int] = []
        progress = 0
        for idx, cls in enumerate(active_classes):
            want = base + (1 if idx < rem else 0)
            if want == 0:
                continue
            can_add = min(want, class_totals[cls] - class_targets[cls])
            class_targets[cls] += can_add
            progress += can_add
            if class_targets[cls] < class_totals[cls]:
                next_active.append(cls)
        remaining -= progress
        if progress == 0:
            break
        active_classes = next_active

    # Step 2: Proportional per-client allocation for each class (largest-remainder)
    quotas: dict[str, dict[int, int]] = {cid: {cls: 0 for cls in range(num_classes)} for cid in client_ids}
    for cls in range(num_classes):
        cls_target = class_targets[cls]
        cls_avail = class_totals[cls]
        if cls_target <= 0 or cls_avail <= 0:
            continue

        raw_shares = [(cid, cls_target * avail[cid][cls] / float(cls_avail)) for cid in client_ids]
        assigned = {cid: min(int(np.floor(s)), avail[cid][cls]) for cid, s in raw_shares}
        leftover = cls_target - sum(assigned.values())

        # Distribute remainders by descending fractional part (deterministic tie-break by cid)
        order = sorted(
            raw_shares,
            key=lambda item: (-(item[1] - np.floor(item[1])), item[0]),
        )
        while leftover > 0:
            added_any = False
            for cid, _ in order:
                if leftover <= 0:
                    break
                if assigned[cid] < avail[cid][cls]:
                    assigned[cid] += 1
                    leftover -= 1
                    added_any = True
            if not added_any:
                break

        for cid in client_ids:
            quotas[cid][cls] = assigned[cid]

    return quotas


class ConcatAggregator(ActivationAggregator):
    """Concatenates encrypted per-sample activations without homomorphic arithmetic."""

    method = "concat"

    def __init__(
        self,
        max_activations_per_client: int | None = None,
        concat_sampling: str = "per_client_random",
        concat_total_budget: int | None = None,
    ) -> None:
        self.max_activations_per_client = max_activations_per_client
        self.concat_sampling = str(concat_sampling)
        self.concat_total_budget = (
            int(concat_total_budget) if concat_total_budget is not None else None
        )

    def client_prepare(
        self,
        client_id: str,
        activations: np.ndarray,
        labels: np.ndarray,
        crypto: ActivationCryptoBackend,
        pub_ctx: PublicContext,
        auth_key: bytes,
        rng: np.random.Generator,
        shared_state: dict[str, Any] | None = None,
    ) -> ClientUpload:
        acts = np.asarray(activations, dtype=np.float32)
        lbls = np.asarray(labels, dtype=np.int64)
        session_id = str(
            (shared_state or {}).get("session_id")
            or pub_ctx.metadata.get("session_id", "")
        )

        raw_sample_ids_map = (shared_state or {}).get("client_sample_ids") or {}
        raw_ids: np.ndarray | None = None
        if client_id in raw_sample_ids_map and len(raw_sample_ids_map[client_id]) == len(acts):
            raw_ids = np.asarray(raw_sample_ids_map[client_id], dtype=np.int64)
        else:
            raw_ids = np.arange(len(acts), dtype=np.int64)

        quotas_all = (shared_state or {}).get("concat_class_quotas")
        if self.concat_sampling == "class_balanced" and quotas_all is not None and client_id in quotas_all:
            client_quota: Mapping[int, int] = quotas_all[client_id]
            selected_indices: list[int] = []
            for cls in sorted(client_quota.keys()):
                q = int(client_quota[cls])
                if q <= 0:
                    continue
                cls_pos = np.where(lbls == cls)[0]
                if len(cls_pos) == 0:
                    continue
                take = min(q, len(cls_pos))
                chosen = rng.choice(cls_pos, size=take, replace=False)
                selected_indices.extend(chosen.tolist())
            selected_indices.sort()
            if selected_indices:
                acts = acts[selected_indices]
                lbls = lbls[selected_indices]
                sel_ids = raw_ids[selected_indices]
            else:
                acts = acts[:0]
                lbls = lbls[:0]
                sel_ids = raw_ids[:0]
        elif (
            self.max_activations_per_client is not None
            and len(acts) > self.max_activations_per_client
        ):
            idx = np.sort(rng.choice(len(acts), size=self.max_activations_per_client, replace=False))
            acts = acts[idx]
            lbls = lbls[idx]
            sel_ids = raw_ids[idx]
        else:
            sel_ids = raw_ids

        enc_vectors: list[EncryptedVector] = [
            crypto.encrypt_tensor(acts[i], pub_ctx) for i in range(len(acts))
        ]
        total_bytes = sum(v.size_bytes for v in enc_vectors)
        plaintext_bytes = int(acts.nbytes)
        label_bytes = int(lbls.nbytes)
        attestation = self._build_attestation(
            client_id=client_id,
            vectors=enc_vectors,
            auth_key=auth_key,
            session_id=session_id,
        )

        return ClientUpload(
            client_id=client_id,
            method=self.method,
            payload={
                "vectors": enc_vectors,
                "labels": lbls,
                "selected_sample_ids": sel_ids,
                "label_bytes": label_bytes,
            },
            total_bytes=total_bytes,
            plaintext_bytes=plaintext_bytes,
            num_raw_samples=len(acts),
            attestation=attestation,
        )

    def server_aggregate(
        self,
        uploads: Sequence[ClientUpload],
        crypto: ActivationCryptoBackend,
        pub_ctx: PublicContext,
        rng: np.random.Generator,
    ) -> EncryptedAggregate:
        all_vectors: list[EncryptedVector] = []
        all_labels: list[np.ndarray] = []
        selected_ids_by_client: dict[str, list[int]] = {}
        total_label_bytes = 0
        for upload in uploads:
            all_vectors.extend(upload.payload["vectors"])
            all_labels.append(upload.payload["labels"])
            if "selected_sample_ids" in upload.payload:
                selected_ids_by_client[upload.client_id] = [
                    int(i) for i in np.asarray(upload.payload["selected_sample_ids"]).tolist()
                ]
            total_label_bytes += int(upload.payload.get("label_bytes", 0))

        concat_labels = (
            np.concatenate(all_labels, axis=0) if all_labels else np.zeros((0,), dtype=np.int64)
        )
        total_bytes = sum(v.size_bytes for v in all_vectors)
        ids_digest = hashlib.sha256(
            json.dumps(selected_ids_by_client, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        session_id = str(pub_ctx.metadata.get("session_id", ""))
        release_scope = str(pub_ctx.metadata.get("release_scope", ""))
        manifest = self._build_manifest(
            method=self.method,
            uploads=uploads,
            agg_vectors=all_vectors,
            metadata={
                "num_samples": len(all_vectors),
                "concat_sampling": self.concat_sampling,
                "concat_total_budget": self.concat_total_budget,
                "selected_sample_ids_sha256": ids_digest,
            },
            session_id=session_id,
            release_scope=release_scope,
        )

        return EncryptedAggregate(
            method=self.method,
            encrypted_vectors=all_vectors,
            metadata={
                "labels": concat_labels,
                "concat_sampling": self.concat_sampling,
                "concat_total_budget": self.concat_total_budget,
                "selected_sample_ids_by_client": selected_ids_by_client,
                "selected_sample_ids_sha256": ids_digest,
                "label_bytes": total_label_bytes,
                "activation_payload_bytes": total_bytes,
            },
            manifest=manifest,
            total_bytes=total_bytes,
        )

    def post_decrypt(
        self,
        decrypted_vectors: Sequence[np.ndarray],
        aggregate: EncryptedAggregate,
        rng: np.random.Generator,
    ) -> DecryptedTrainingSet:
        if not decrypted_vectors:
            raise ValueError("No decrypted activations received for concat aggregation.")
        acts = np.stack([np.asarray(v, dtype=np.float32) for v in decrypted_vectors], axis=0)
        labels = np.asarray(aggregate.metadata["labels"], dtype=np.int64)
        per_cls_counts = {
            str(int(c)): int(np.sum(labels == c)) for c in sorted(set(labels.tolist()))
        }
        target_budget = aggregate.metadata.get("concat_total_budget")
        act_dim = int(np.prod(acts.shape[1:]))
        realized_fp32_bytes = int(len(acts) * act_dim * 4)
        target_fp32_bytes = int(target_budget * act_dim * 4) if target_budget is not None else realized_fp32_bytes
        payload_dev_pct = (
            100.0 * (realized_fp32_bytes - target_fp32_bytes) / float(max(target_fp32_bytes, 1))
            if target_budget is not None
            else 0.0
        )
        return DecryptedTrainingSet(
            activations=acts,
            hard_labels=labels,
            soft_labels=None,
            stats={
                "num_training_samples": int(len(acts)),
                "concat_sampling": str(aggregate.metadata.get("concat_sampling", self.concat_sampling)),
                "concat_total_budget": target_budget,
                "selected_samples_per_class": per_cls_counts,
                "selected_sample_ids_sha256": aggregate.metadata.get("selected_sample_ids_sha256", ""),
                "realized_fp32_activation_bytes": realized_fp32_bytes,
                "target_fp32_activation_bytes": target_fp32_bytes,
                "payload_deviation_pct": float(payload_dev_pct),
                "label_bytes": int(aggregate.metadata.get("label_bytes", 0)),
            },
        )
