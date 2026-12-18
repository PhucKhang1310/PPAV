"""Class-conditional activation moments with verified packed CKKS release."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ppav.crypto.base import (
    ActivationCryptoBackend,
    EncryptedVector,
    PublicContext,
    compute_vectors_digest,
)
from ppav.shamir.custodian import PolicyViolationError, compute_class_eligibility

from .base import (
    ActivationAggregator,
    ClientUpload,
    DecryptedTrainingSet,
    EncryptedAggregate,
)


class NoEligibleClasses(PolicyViolationError):
    """No class is eligible. No ciphertext should reach the decryption gate."""


class ClassProtoAggregator(ActivationAggregator):
    """Homomorphically sums per-class activation moments across UAVs into global class statistics."""

    method = "class_proto"

    def __init__(
        self,
        num_classes: int = 10,
        estimate_variance: bool = True,
        synthetic_samples_per_prototype: int = 50,
        min_class_contributors: int = 1,
        min_class_samples: int = 1,
        max_client_class_share: float = 1.0,
        pack_classes: bool = False,
    ) -> None:
        self.num_classes = int(num_classes)
        self.estimate_variance = bool(estimate_variance)
        self.synthetic_samples_per_prototype = int(synthetic_samples_per_prototype)
        self.min_class_contributors = max(int(min_class_contributors), 1)
        self.min_class_samples = max(int(min_class_samples), 1)
        self.max_client_class_share = float(max_client_class_share)
        self.pack_classes = bool(pack_classes)

    def _compute_classes_per_ct(self, elem_dim: int, pub_ctx: PublicContext) -> int:
        if not self.pack_classes or elem_dim <= 0:
            return 1
        slot_count = int(pub_ctx.metadata.get("slot_count", 0))
        if slot_count <= 0:
            return 1
        return max(slot_count // elem_dim, 1)

    @staticmethod
    def _collect_upload_vectors(upload: ClientUpload) -> list[EncryptedVector]:
        """Deterministically recover the exact ordered EncryptedVector list for attestation check."""
        payload = upload.payload
        ordered: list[EncryptedVector] = []
        if payload.get("packed", False):
            for g_idx in sorted(payload["packed_sums"].keys()):
                ordered.append(payload["packed_sums"][g_idx])
                if g_idx in payload.get("packed_sq_sums", {}):
                    ordered.append(payload["packed_sq_sums"][g_idx])
        else:
            for cls in sorted(payload["sums"].keys()):
                ordered.append(payload["sums"][cls])
                if cls in payload.get("sq_sums", {}):
                    ordered.append(payload["sq_sums"][cls])

        return ordered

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
        act_shape = tuple(int(d) for d in acts.shape[1:])
        act_dim = int(np.prod(act_shape))
        classes_per_ct = self._compute_classes_per_ct(act_dim, pub_ctx)
        session_id = str(
            (shared_state or {}).get("session_id")
            or pub_ctx.metadata.get("session_id", "")
        )

        counts: dict[int, int] = {}
        all_vecs: list[EncryptedVector] = []
        payload: dict[str, Any] = {"act_shape": act_shape}

        if classes_per_ct > 1:
            groups = [
                list(range(start, min(start + classes_per_ct, self.num_classes)))
                for start in range(0, self.num_classes, classes_per_ct)
            ]
            packed_sums: dict[int, EncryptedVector] = {}
            packed_sq_sums: dict[int, EncryptedVector] = {}

            for g_idx, grp in enumerate(groups):
                grp_has_data = False
                p_sum = np.zeros((len(grp), *act_shape), dtype=np.float32)
                p_sq = (
                    np.zeros((len(grp), *act_shape), dtype=np.float32)
                    if self.estimate_variance
                    else None
                )
                for slot_i, cls in enumerate(grp):
                    mask = lbls == cls
                    cnt = int(np.sum(mask))
                    if cnt > 0:
                        grp_has_data = True
                        counts[cls] = cnt
                        cls_acts = acts[mask]
                        p_sum[slot_i] = np.sum(cls_acts, axis=0, dtype=np.float64).astype(np.float32)
                        if p_sq is not None:
                            p_sq[slot_i] = np.sum(
                                cls_acts.astype(np.float64) ** 2, axis=0
                            ).astype(np.float32)

                if not grp_has_data:
                    continue

                enc_s = crypto.encrypt_tensor(p_sum, pub_ctx)
                packed_sums[g_idx] = enc_s
                all_vecs.append(enc_s)

                if p_sq is not None:
                    enc_q = crypto.encrypt_tensor(p_sq, pub_ctx)
                    packed_sq_sums[g_idx] = enc_q
                    all_vecs.append(enc_q)

            payload.update(
                {
                    "packed": True,
                    "classes_per_ct": classes_per_ct,
                    "groups": groups,
                    "packed_sums": packed_sums,
                    "packed_sq_sums": packed_sq_sums,
                    "counts": counts,
                }
            )
        else:
            enc_sums: dict[int, EncryptedVector] = {}
            enc_sq_sums: dict[int, EncryptedVector] = {}

            for cls in range(self.num_classes):
                mask = lbls == cls
                count = int(np.sum(mask))
                if count == 0:
                    continue

                cls_acts = acts[mask]
                cls_sum = np.sum(cls_acts, axis=0, dtype=np.float64).astype(np.float32)
                counts[cls] = count
                enc_s = crypto.encrypt_tensor(cls_sum, pub_ctx)
                enc_sums[cls] = enc_s
                all_vecs.append(enc_s)

                if self.estimate_variance:
                    cls_sq_sum = np.sum(cls_acts.astype(np.float64) ** 2, axis=0).astype(np.float32)
                    enc_q = crypto.encrypt_tensor(cls_sq_sum, pub_ctx)
                    enc_sq_sums[cls] = enc_q
                    all_vecs.append(enc_q)

            payload.update(
                {
                    "packed": False,
                    "sums": enc_sums,
                    "sq_sums": enc_sq_sums,
                    "counts": counts,
                }
            )

        total_bytes = sum(v.size_bytes for v in all_vecs)
        attestation = self._build_attestation(
            client_id=client_id,
            vectors=all_vecs,
            auth_key=auth_key,
            session_id=session_id,
            class_counts=counts,
        )
        return ClientUpload(
            client_id=client_id,
            method=self.method,
            payload=payload,
            total_bytes=total_bytes,
            plaintext_bytes=int(acts.nbytes),
            num_raw_samples=len(acts),
            attestation=attestation,
        )

    def _aggregate_vectors_from_uploads(
        self,
        uploads: Sequence[ClientUpload],
        crypto: ActivationCryptoBackend,
        pub_ctx: PublicContext,
        elig: dict[str, Any],
    ) -> tuple[list[EncryptedVector], dict[str, Any]]:
        """Pure homomorphic aggregation helper shared by server and custodian verification."""
        class_mask: dict[int, bool] = elig["class_mask"]
        samples_per_class: dict[int, int] = elig["samples_per_class"]

        is_packed = any(bool(u.payload.get("packed", False)) for u in uploads)
        agg_sum_vecs: list[EncryptedVector] = []
        agg_sq_vecs: list[EncryptedVector] = []
        meta: dict[str, Any] = {
            "packed": is_packed,
            "has_variance": self.estimate_variance,
            "contributors_per_class": elig["contributors_per_class"],
            "samples_per_class": samples_per_class,
            "max_share_per_class": elig["max_share_per_class"],
            "suppressed_classes": list(elig["suppressed_classes"]),
            "suppression_reasons": dict(elig["suppression_reasons"]),
            "class_mask": dict(class_mask),
        }

        if is_packed:
            first_packed = next(u for u in uploads if u.payload.get("packed", False))
            act_shape: tuple[int, ...] = tuple(first_packed.payload["act_shape"])
            classes_per_ct = self._compute_classes_per_ct(int(np.prod(act_shape)), pub_ctx)
            groups = [
                list(range(start, min(start + classes_per_ct, self.num_classes)))
                for start in range(0, self.num_classes, classes_per_ct)
            ]
            for upload in uploads:
                payload = upload.payload
                expected = {c // classes_per_ct for c in payload["counts"]}
                if (
                    payload.get("groups") != groups
                    or payload["act_shape"] != act_shape
                    or set(payload["packed_sums"]) != expected
                    or (self.estimate_variance and set(payload["packed_sq_sums"]) != expected)
                ):
                    raise PolicyViolationError("Invalid class packing layout.")
            active_groups: list[dict[str, Any]] = []

            for g_idx, grp in enumerate(groups):
                grp_sum_cts = [
                    u.payload["packed_sums"][g_idx]
                    for u in uploads
                    if g_idx in u.payload["packed_sums"]
                ]
                if not grp_sum_cts:
                    continue

                allowed_slots = [
                    slot_i for slot_i, cls in enumerate(grp) if class_mask.get(cls, False)
                ]
                if not allowed_slots:
                    continue

                has_suppressed_in_group = len(allowed_slots) != len(grp)
                sum_agg = crypto.sum_vectors(grp_sum_cts, pub_ctx)
                if has_suppressed_in_group:
                    slot_mask = np.zeros((len(grp), *act_shape), dtype=np.float32)
                    for slot_i in allowed_slots:
                        slot_mask[slot_i] = 1.0
                    sum_agg = crypto.mul_plain(sum_agg, slot_mask, pub_ctx)
                agg_sum_vecs.append(sum_agg)

                if self.estimate_variance:
                    grp_sq_cts = [
                        u.payload["packed_sq_sums"][g_idx]
                        for u in uploads
                        if g_idx in u.payload["packed_sq_sums"]
                    ]
                    sq_agg = crypto.sum_vectors(grp_sq_cts, pub_ctx)
                    if has_suppressed_in_group:
                        sq_agg = crypto.mul_plain(sq_agg, slot_mask, pub_ctx)
                    agg_sq_vecs.append(sq_agg)

                active_groups.append(
                    {
                        "group_idx": g_idx,
                        "group_classes": grp,
                        "allowed_slots": allowed_slots,
                        "counts": [samples_per_class[grp[si]] for si in allowed_slots],
                    }
                )

            if not active_groups:
                raise NoEligibleClasses(
                    f"All classes violated contributor policy "
                    f"(k_min={self.min_class_contributors}, N_min={self.min_class_samples}, "
                    f"rho_max={self.max_client_class_share}; suppressed={elig['suppressed_classes']})."
                )
            meta["classes_per_ct"] = classes_per_ct
            meta["active_groups"] = active_groups
            meta["num_active_classes"] = sum(len(g["allowed_slots"]) for g in active_groups)
        else:
            active_classes: list[int] = []
            total_counts: list[int] = []
            for cls in range(self.num_classes):
                if not class_mask.get(cls, False):
                    continue
                cls_sum_cts = [u.payload["sums"][cls] for u in uploads if cls in u.payload["sums"]]
                if not cls_sum_cts:
                    continue
                active_classes.append(cls)
                total_counts.append(samples_per_class[cls])
                agg_sum_vecs.append(crypto.sum_vectors(cls_sum_cts, pub_ctx))
                if self.estimate_variance:
                    cls_sq_cts = [
                        u.payload["sq_sums"][cls] for u in uploads if cls in u.payload["sq_sums"]
                    ]
                    agg_sq_vecs.append(crypto.sum_vectors(cls_sq_cts, pub_ctx))

            if not active_classes:
                raise NoEligibleClasses(
                    f"All classes violated contributor policy "
                    f"(k_min={self.min_class_contributors}, N_min={self.min_class_samples}, "
                    f"rho_max={self.max_client_class_share}; suppressed={elig['suppressed_classes']})."
                )
            meta["classes_per_ct"] = 1
            meta["classes"] = active_classes
            meta["counts"] = total_counts
            meta["num_active_classes"] = len(active_classes)

        return agg_sum_vecs + agg_sq_vecs, meta

    def server_aggregate(
        self,
        uploads: Sequence[ClientUpload],
        crypto: ActivationCryptoBackend,
        pub_ctx: PublicContext,
        rng: np.random.Generator,
    ) -> EncryptedAggregate:
        client_class_counts: dict[str, dict[int, int]] = {
            u.client_id: {int(k): int(v) for k, v in u.payload["counts"].items()}
            for u in uploads
        }
        elig = compute_class_eligibility(
            client_class_counts=client_class_counts,
            num_classes=self.num_classes,
            min_class_contributors=self.min_class_contributors,
            min_class_samples=self.min_class_samples,
            max_client_class_share=self.max_client_class_share,
        )

        all_encrypted, meta = self._aggregate_vectors_from_uploads(uploads, crypto, pub_ctx, elig)
        total_bytes = sum(v.size_bytes for v in all_encrypted)

        session_id = str(pub_ctx.metadata.get("session_id", ""))
        release_scope = str(pub_ctx.metadata.get("release_scope", ""))
        manifest_meta = {
            "num_prototypes": int(meta["num_active_classes"]),
            "packed_classes": bool(meta["packed"]),
            "classes_per_ciphertext": int(meta["classes_per_ct"]),
            "min_class_contributors": self.min_class_contributors,
            "min_class_samples": self.min_class_samples,
            "max_client_class_share": self.max_client_class_share,
            "suppressed_classes": list(elig["suppressed_classes"]),
            "suppression_reasons": {
                str(k): list(v) for k, v in elig["suppression_reasons"].items()
            },
        }
        if meta["packed"]:
            manifest_meta["num_packed_groups"] = len(meta["active_groups"])

        manifest = self._build_manifest(
            method=self.method,
            uploads=uploads,
            agg_vectors=all_encrypted,
            metadata=manifest_meta,
            session_id=session_id,
            release_scope=release_scope,
            class_mask=elig["class_mask"],
            client_class_counts=client_class_counts,
        )

        # Build independent custodian verification callback bound to authenticated client uploads
        captured_uploads = list(uploads)

        def _verify_aggregate() -> str:
            if [up.attestation for up in captured_uploads] != manifest.attestations:
                raise PolicyViolationError("Client attestations differ from the release manifest.")
            for up in captured_uploads:
                if up.attestation.client_id != up.client_id:
                    raise PolicyViolationError("Upload contributor mismatch.")
                up_vecs = self._collect_upload_vectors(up)
                actual_up_digest = compute_vectors_digest(up_vecs)
                if actual_up_digest != up.attestation.payload_digest:
                    raise PolicyViolationError(
                        f"Client upload ciphertext digest mismatch for '{up.client_id}' "
                        f"during independent aggregate verification."
                    )
            re_counts = {
                up.client_id: {int(k): int(v) for k, v in up.payload["counts"].items()}
                for up in captured_uploads
            }
            re_elig = compute_class_eligibility(
                client_class_counts=re_counts,
                num_classes=self.num_classes,
                min_class_contributors=self.min_class_contributors,
                min_class_samples=self.min_class_samples,
                max_client_class_share=self.max_client_class_share,
            )
            if re_counts != manifest.client_class_counts or re_elig["class_mask"] != manifest.class_mask:
                raise PolicyViolationError("Release metadata differs from authenticated uploads.")
            re_vectors, _ = self._aggregate_vectors_from_uploads(
                captured_uploads, crypto, pub_ctx, re_elig
            )
            return compute_vectors_digest(re_vectors)

        return EncryptedAggregate(
            method=self.method,
            encrypted_vectors=all_encrypted,
            metadata=meta,
            manifest=manifest,
            total_bytes=total_bytes,
            verify_aggregate_fn=_verify_aggregate,
        )

    def post_decrypt(
        self,
        decrypted_vectors: Sequence[np.ndarray],
        aggregate: EncryptedAggregate,
        rng: np.random.Generator,
    ) -> DecryptedTrainingSet:
        meta = aggregate.metadata
        has_variance = meta["has_variance"]
        if meta["packed"]:
            groups = meta["active_groups"]
            classes, counts, sum_vecs, sq_vecs = [], [], [], []
            for pos, group in enumerate(groups):
                for slot, count in zip(group["allowed_slots"], group["counts"]):
                    classes.append(group["group_classes"][slot])
                    counts.append(count)
                    sum_vecs.append(decrypted_vectors[pos][slot])
                    if has_variance:
                        sq_vecs.append(decrypted_vectors[len(groups) + pos][slot])
        else:
            classes, counts = meta["classes"], meta["counts"]
            sum_vecs = decrypted_vectors[:len(classes)]
            sq_vecs = decrypted_vectors[len(classes):]
        n_proto = len(classes)

        out_acts: list[np.ndarray] = []
        out_labels: list[int] = []

        for idx, (cls, count) in enumerate(zip(classes, counts)):
            mean = (np.asarray(sum_vecs[idx], dtype=np.float32) / float(count)).astype(np.float32)
            out_acts.append(mean)
            out_labels.append(cls)

            if has_variance and self.synthetic_samples_per_prototype > 0 and count > 1:
                second_moment = np.asarray(sq_vecs[idx], dtype=np.float32) / float(count)
                var = np.maximum(second_moment - mean * mean, 1e-6)
                std = np.sqrt(var)
                noise = rng.normal(
                    loc=0.0,
                    scale=1.0,
                    size=(self.synthetic_samples_per_prototype, *mean.shape),
                ).astype(np.float32)
                synth = mean[None, ...] + noise * std[None, ...]
                for s_idx in range(self.synthetic_samples_per_prototype):
                    out_acts.append(synth[s_idx])
                    out_labels.append(cls)

        return DecryptedTrainingSet(
            activations=np.stack(out_acts, axis=0),
            hard_labels=np.asarray(out_labels, dtype=np.int64),
            soft_labels=None,
            stats={
                "num_prototypes": n_proto,
                "packed_classes": meta["packed"],
                "classes_per_ciphertext": meta["classes_per_ct"],
                "contributors_per_class": meta["contributors_per_class"],
                "samples_per_class": meta["samples_per_class"],
                "suppressed_classes": meta["suppressed_classes"],
                "suppression_reasons": meta["suppression_reasons"],
                "num_training_samples": len(out_acts),
                "has_variance_augmentation": has_variance
                and self.synthetic_samples_per_prototype > 0,
            },
        )
