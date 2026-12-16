"""Method 2: Class-wise Homomorphic Activation Aggregation (PPAV / FedProto-style).

Supports:
  - Optional cross-class SIMD ciphertext packing (`pack_classes=True`), packing
    `slot_count // act_dim` classes per CKKS ciphertext (e.g., 4 classes of 1,024-D into
    a 4,096-slot CKKS ciphertext) and `slot_count // cov_dim` classes of off-diagonal
    cross-channel moments per ciphertext (e.g., 34 classes of 120 elements into 1 CT).
  - Optional shared channel covariance estimation (`covariance_mode="channel_shared"`),
    aggregating additive cross-channel second moments T_{u,c}^{a,b} without ciphertext-
    ciphertext multiplication and reconstructing Sigma_{c,p} = D_{c,p} R_c D_{c,p}.
  - Expanded per-class contributor policies (`k_c >= min_class_contributors`,
    `N_c >= min_class_samples`, `max_u n_{u,c}/N_c <= max_client_class_share`), enforced
    homomorphically via `mul_plain` slot zeroing and independently verifiable by custodians.
  - Pairwise-masked Secure Aggregation (`scheme='secagg'`), emitting all class slots
    (zeros for absent classes) so pairwise additive masks cancel cleanly on the server.
"""

from __future__ import annotations

import time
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


def reconstruct_channel_correlation(
    mean: np.ndarray,
    second_moment: np.ndarray,
    cov_upper: np.ndarray,
    count: int,
    shrinkage: float = 0.05,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct regularized PSD channel correlation R_c and Cholesky factor L_c.

    Args:
        mean: Class mean activation tensor of shape (C_b, *spatial).
        second_moment: Class mean squared activation tensor E[Z^2] of shape (C_b, *spatial).
        cov_upper: Aggregated strict upper-triangular cross-channel sums T_c^{a,b} (a < b),
            length C_b * (C_b - 1) // 2.
        count: Total sample count N_c for class c.
        shrinkage: Shrinkage weight lambda in [0, 1] toward identity matrix.
        eps: Numerical floor for channel variance normalization.

    Returns:
        (corr_psd, chol_factor) each of shape (C_b, C_b) in float64.
    """
    c_b = int(mean.shape[0])
    mean_2d = np.asarray(mean, dtype=np.float64).reshape(c_b, -1)
    sec_2d = np.asarray(second_moment, dtype=np.float64).reshape(c_b, -1)
    spatial_size = max(int(mean_2d.shape[1]), 1)
    denom = float(max(count, 1)) * float(spatial_size)

    t_mat = np.zeros((c_b, c_b), dtype=np.float64)
    triu_i, triu_j = np.triu_indices(c_b, k=1)
    off_vals = np.asarray(cov_upper, dtype=np.float64).reshape(-1) / denom
    t_mat[triu_i, triu_j] = off_vals
    t_mat[triu_j, triu_i] = off_vals
    np.fill_diagonal(t_mat, np.mean(sec_2d, axis=1))

    # Exact spatially-averaged centered covariance:
    # Cov(a, b) = (1 / (N_c * P)) T_c^{a,b} - (1 / P) sum_p mu_c^{a,p} mu_c^{b,p}
    mean_outer = (mean_2d @ mean_2d.T) / float(spatial_size)
    cov_mat = 0.5 * ((t_mat - mean_outer) + (t_mat - mean_outer).T)

    # Under Sigma_{c,p} = D_{c,p} R_c D_{c,p}, E[Cov(a,b)] = ((1/P) sum_p std_{a,p} std_{b,p}) R_c^{a,b}.
    # Normalizing by the exact spatial std inner product avoids Cauchy-Schwarz attenuation bias.
    pos_var = np.maximum(sec_2d - mean_2d * mean_2d, eps)
    pos_std = np.sqrt(pos_var)
    std_inner = (pos_std @ pos_std.T) / float(spatial_size)
    diag_var = np.maximum(np.diag(cov_mat), eps)
    safe_floor = 0.1 * np.sqrt(np.outer(diag_var, diag_var)) + eps
    corr = cov_mat / np.maximum(std_inner, safe_floor)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    lam = float(np.clip(shrinkage, 0.0, 1.0))
    corr_reg = (1.0 - lam) * corr + lam * np.eye(c_b, dtype=np.float64)
    corr_reg = 0.5 * (corr_reg + corr_reg.T)

    eigvals, eigvecs = np.linalg.eigh(corr_reg)
    eigvals = np.maximum(eigvals, 1e-5)
    corr_psd = (eigvecs * eigvals[None, :]) @ eigvecs.T
    d_psd = np.sqrt(np.maximum(np.diag(corr_psd), 1e-8))
    corr_psd = corr_psd / np.outer(d_psd, d_psd)
    corr_psd = 0.5 * (corr_psd + corr_psd.T)
    np.fill_diagonal(corr_psd, 1.0)

    chol = np.linalg.cholesky(corr_psd)
    return corr_psd, chol


def sample_structured_gaussian(
    mean: np.ndarray,
    std: np.ndarray,
    chol: np.ndarray | None,
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw `num_samples` synthetic activations from N(mu_c, D_p R_c D_p) or diagonal N."""
    if num_samples <= 0:
        return np.empty((0, *mean.shape), dtype=np.float32)
    if chol is None:
        noise = rng.normal(
            loc=0.0,
            scale=1.0,
            size=(num_samples, *mean.shape),
        ).astype(np.float32)
        return (mean[None, ...] + noise * std[None, ...]).astype(np.float32)

    c_b = int(mean.shape[0])
    spatial_size = int(np.prod(mean.shape[1:]))
    eps = rng.normal(loc=0.0, scale=1.0, size=(num_samples, c_b, spatial_size)).astype(np.float64)
    corr_noise = np.einsum("ij,sjp->sip", chol, eps).reshape((num_samples, *mean.shape))
    return (mean[None, ...] + corr_noise.astype(np.float32) * std[None, ...]).astype(np.float32)


def extract_class_statistics(
    decrypted_vectors: Sequence[np.ndarray],
    aggregate: EncryptedAggregate,
    covariance_shrinkage: float = 0.05,
) -> dict[str, Any]:
    """Unpack decrypted aggregate vectors into per-class means, variances, stds, and R_c."""
    has_variance: bool = bool(aggregate.metadata["has_variance"])
    has_channel_cov: bool = bool(aggregate.metadata.get("has_channel_cov", False))
    is_packed: bool = bool(aggregate.metadata.get("packed", False))
    is_cov_packed: bool = bool(aggregate.metadata.get("cov_packed", False))

    classes: list[int] = []
    counts: list[int] = []
    sum_vecs: list[np.ndarray] = []
    sq_vecs: list[np.ndarray] = []
    cov_by_class: dict[int, np.ndarray] = {}

    cursor = 0
    if is_packed:
        active_groups: list[dict[str, Any]] = aggregate.metadata["active_groups"]
        n_grp = len(active_groups)
        grp_sums = decrypted_vectors[cursor : cursor + n_grp]
        cursor += n_grp
        grp_sqs = decrypted_vectors[cursor : cursor + n_grp] if has_variance else []
        if has_variance:
            cursor += n_grp

        for g_pos, g_meta in enumerate(active_groups):
            grp_classes: list[int] = g_meta["group_classes"]
            allowed_slots: list[int] = g_meta["allowed_slots"]
            slot_counts: list[int] = g_meta["counts"]
            g_sum_arr = np.asarray(grp_sums[g_pos], dtype=np.float32)
            g_sq_arr = (
                np.asarray(grp_sqs[g_pos], dtype=np.float32) if has_variance else None
            )
            for slot_i, cnt in zip(allowed_slots, slot_counts):
                classes.append(int(grp_classes[slot_i]))
                counts.append(int(cnt))
                sum_vecs.append(g_sum_arr[slot_i])
                if g_sq_arr is not None:
                    sq_vecs.append(g_sq_arr[slot_i])
    else:
        classes = [int(c) for c in aggregate.metadata["classes"]]
        counts = [int(cnt) for cnt in aggregate.metadata["counts"]]
        n_proto = len(classes)
        sum_vecs = [np.asarray(v, dtype=np.float32) for v in decrypted_vectors[cursor : cursor + n_proto]]
        cursor += n_proto
        if has_variance:
            sq_vecs = [
                np.asarray(v, dtype=np.float32) for v in decrypted_vectors[cursor : cursor + n_proto]
            ]
            cursor += n_proto

    if has_channel_cov:
        if is_cov_packed:
            active_cov_groups: list[dict[str, Any]] = aggregate.metadata["active_cov_groups"]
            n_cgrp = len(active_cov_groups)
            grp_covs = decrypted_vectors[cursor : cursor + n_cgrp]
            cursor += n_cgrp
            for cg_pos, cg_meta in enumerate(active_cov_groups):
                grp_classes = cg_meta["group_classes"]
                allowed_slots = cg_meta["allowed_slots"]
                g_cov_arr = np.asarray(grp_covs[cg_pos], dtype=np.float32)
                for slot_i in allowed_slots:
                    cov_by_class[int(grp_classes[slot_i])] = g_cov_arr[slot_i]
        else:
            cov_classes = [int(c) for c in aggregate.metadata.get("cov_classes", classes)]
            n_cov = len(cov_classes)
            raw_covs = decrypted_vectors[cursor : cursor + n_cov]
            cursor += n_cov
            for cls, vec in zip(cov_classes, raw_covs):
                cov_by_class[int(cls)] = np.asarray(vec, dtype=np.float32)

    means: dict[int, np.ndarray] = {}
    variances: dict[int, np.ndarray] = {}
    stds: dict[int, np.ndarray] = {}
    channel_corrs: dict[int, np.ndarray] = {}
    channel_chols: dict[int, np.ndarray] = {}
    count_map: dict[int, int] = {}

    for idx, (cls, count) in enumerate(zip(classes, counts)):
        count_map[cls] = int(count)
        mu = (sum_vecs[idx] / float(count)).astype(np.float32)
        means[cls] = mu
        if has_variance:
            second_moment = (sq_vecs[idx] / float(count)).astype(np.float32)
            var = np.maximum(second_moment - mu * mu, 1e-6).astype(np.float32)
            variances[cls] = var
            stds[cls] = np.sqrt(var).astype(np.float32)
            if has_channel_cov and cls in cov_by_class and count > 1 and mu.ndim >= 2 and mu.shape[0] > 1:
                corr_psd, chol = reconstruct_channel_correlation(
                    mean=mu,
                    second_moment=second_moment,
                    cov_upper=cov_by_class[cls],
                    count=count,
                    shrinkage=covariance_shrinkage,
                )
                channel_corrs[cls] = corr_psd
                channel_chols[cls] = chol

    return {
        "classes": classes,
        "counts": count_map,
        "means": means,
        "variances": variances,
        "stds": stds,
        "channel_corrs": channel_corrs,
        "channel_chols": channel_chols,
        "has_variance": has_variance,
        "has_channel_cov": has_channel_cov,
    }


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
        covariance_mode: str = "diagonal",
        covariance_shrinkage: float = 0.05,
    ) -> None:
        self.num_classes = int(num_classes)
        self.estimate_variance = bool(estimate_variance)
        self.synthetic_samples_per_prototype = int(synthetic_samples_per_prototype)
        self.min_class_contributors = max(int(min_class_contributors), 1)
        self.min_class_samples = max(int(min_class_samples), 1)
        self.max_client_class_share = float(max_client_class_share)
        self.pack_classes = bool(pack_classes)
        self.covariance_mode = str(covariance_mode)
        self.covariance_shrinkage = float(covariance_shrinkage)

    def _compute_classes_per_ct(self, elem_dim: int, pub_ctx: PublicContext) -> int:
        if not self.pack_classes or elem_dim <= 0:
            return 1
        slot_count = int(pub_ctx.metadata.get("slot_count", 0))
        if slot_count <= 0:
            return 1
        return max(slot_count // elem_dim, 1)

    def _use_channel_cov(self, act_shape: tuple[int, ...]) -> bool:
        return (
            self.estimate_variance
            and self.covariance_mode == "channel_shared"
            and len(act_shape) >= 2
            and int(act_shape[0]) > 1
        )

    @staticmethod
    def _compute_cross_channel_upper(cls_acts: np.ndarray) -> np.ndarray:
        """Compute strict upper-triangular cross-channel second moment sum T_{u,c}^{a,b}."""
        c_b = int(cls_acts.shape[1])
        flat_sp = cls_acts.astype(np.float64).reshape(len(cls_acts), c_b, -1)
        gram = np.einsum("ncp,ndp->cd", flat_sp, flat_sp)
        triu_i, triu_j = np.triu_indices(c_b, k=1)
        return gram[triu_i, triu_j].astype(np.float32)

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

        if payload.get("has_channel_cov", False):
            if payload.get("cov_packed", False):
                for cg_idx in sorted(payload["packed_cov_sums"].keys()):
                    ordered.append(payload["packed_cov_sums"][cg_idx])
            else:
                for cls in sorted(payload["cov_sums"].keys()):
                    ordered.append(payload["cov_sums"][cls])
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
        require_dense_cohort = crypto.scheme == "secagg"
        use_cov = self._use_channel_cov(act_shape)
        c_b = int(act_shape[0]) if use_cov else 0
        cov_dim = (c_b * (c_b - 1)) // 2 if use_cov else 0
        cov_classes_per_ct = self._compute_classes_per_ct(cov_dim, pub_ctx) if use_cov else 1
        session_id = str(
            (shared_state or {}).get("session_id")
            or pub_ctx.metadata.get("session_id", "")
        )

        counts: dict[int, int] = {}
        all_vecs: list[EncryptedVector] = []
        payload: dict[str, Any] = {
            "act_shape": act_shape,
            "has_channel_cov": use_cov,
            "cov_dim": cov_dim,
        }

        # ------------------------------------------------------------------
        # Part A: First and second coordinate-wise moments (packed or unpacked)
        # ------------------------------------------------------------------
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

                if not grp_has_data and not require_dense_cohort:
                    continue

                enc_s = crypto.encrypt_tensor_for_client(
                    p_sum, pub_ctx, client_id=client_id, tag=f"pack_sum_g{g_idx}"
                )
                packed_sums[g_idx] = enc_s
                all_vecs.append(enc_s)

                if p_sq is not None:
                    enc_q = crypto.encrypt_tensor_for_client(
                        p_sq, pub_ctx, client_id=client_id, tag=f"pack_sq_g{g_idx}"
                    )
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
                if count == 0 and not require_dense_cohort:
                    continue

                if count > 0:
                    cls_acts = acts[mask]
                    cls_sum = np.sum(cls_acts, axis=0, dtype=np.float64).astype(np.float32)
                    counts[cls] = count
                else:
                    cls_acts = None
                    cls_sum = np.zeros(act_shape, dtype=np.float32)

                enc_s = crypto.encrypt_tensor_for_client(
                    cls_sum, pub_ctx, client_id=client_id, tag=f"cls_sum_{cls}"
                )
                enc_sums[cls] = enc_s
                all_vecs.append(enc_s)

                if self.estimate_variance:
                    if cls_acts is not None:
                        cls_sq_sum = np.sum(
                            cls_acts.astype(np.float64) ** 2, axis=0
                        ).astype(np.float32)
                    else:
                        cls_sq_sum = np.zeros(act_shape, dtype=np.float32)
                    enc_q = crypto.encrypt_tensor_for_client(
                        cls_sq_sum, pub_ctx, client_id=client_id, tag=f"cls_sq_{cls}"
                    )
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

        # ------------------------------------------------------------------
        # Part B: Optional cross-channel second moments T_{u,c}^{a,b} (a < b)
        # ------------------------------------------------------------------
        cov_upload_bytes = 0
        cov_client_est_sec = 0.0
        if use_cov:
            t_cov_c = time.perf_counter()
            if cov_classes_per_ct > 1:
                cov_groups = [
                    list(range(start, min(start + cov_classes_per_ct, self.num_classes)))
                    for start in range(0, self.num_classes, cov_classes_per_ct)
                ]
                packed_cov_sums: dict[int, EncryptedVector] = {}
                for cg_idx, c_grp in enumerate(cov_groups):
                    grp_has_data = False
                    p_cov = np.zeros((len(c_grp), cov_dim), dtype=np.float32)
                    for slot_i, cls in enumerate(c_grp):
                        mask = lbls == cls
                        if int(np.sum(mask)) > 0:
                            grp_has_data = True
                            p_cov[slot_i] = self._compute_cross_channel_upper(acts[mask])
                    if not grp_has_data and not require_dense_cohort:
                        continue
                    enc_cov = crypto.encrypt_tensor_for_client(
                        p_cov, pub_ctx, client_id=client_id, tag=f"pack_cov_g{cg_idx}"
                    )
                    packed_cov_sums[cg_idx] = enc_cov
                    cov_upload_bytes += enc_cov.size_bytes
                    all_vecs.append(enc_cov)

                payload.update(
                    {
                        "cov_packed": True,
                        "cov_classes_per_ct": cov_classes_per_ct,
                        "cov_groups": cov_groups,
                        "packed_cov_sums": packed_cov_sums,
                    }
                )
            else:
                cov_sums: dict[int, EncryptedVector] = {}
                for cls in range(self.num_classes):
                    mask = lbls == cls
                    cnt = int(np.sum(mask))
                    if cnt == 0 and not require_dense_cohort:
                        continue
                    cls_cov = (
                        self._compute_cross_channel_upper(acts[mask])
                        if cnt > 0
                        else np.zeros((cov_dim,), dtype=np.float32)
                    )
                    enc_cov = crypto.encrypt_tensor_for_client(
                        cls_cov, pub_ctx, client_id=client_id, tag=f"cls_cov_{cls}"
                    )
                    cov_sums[cls] = enc_cov
                    cov_upload_bytes += enc_cov.size_bytes
                    all_vecs.append(enc_cov)

                payload.update(
                    {
                        "cov_packed": False,
                        "cov_classes_per_ct": 1,
                        "cov_sums": cov_sums,
                    }
                )
            cov_client_est_sec = time.perf_counter() - t_cov_c

        payload["cov_upload_bytes"] = int(cov_upload_bytes)
        payload["cov_client_est_sec"] = float(cov_client_est_sec)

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
        suppressed_set = set(elig["suppressed_classes"])

        is_packed = any(bool(u.payload.get("packed", False)) for u in uploads)
        has_channel_cov = any(bool(u.payload.get("has_channel_cov", False)) for u in uploads)
        is_cov_packed = any(bool(u.payload.get("cov_packed", False)) for u in uploads)

        agg_sum_vecs: list[EncryptedVector] = []
        agg_sq_vecs: list[EncryptedVector] = []
        agg_cov_vecs: list[EncryptedVector] = []
        meta: dict[str, Any] = {
            "packed": is_packed,
            "has_variance": self.estimate_variance,
            "has_channel_cov": has_channel_cov,
            "cov_packed": is_cov_packed,
            "covariance_mode": self.covariance_mode if has_channel_cov else "diagonal",
            "covariance_shrinkage": self.covariance_shrinkage,
            "contributors_per_class": elig["contributors_per_class"],
            "samples_per_class": samples_per_class,
            "max_share_per_class": elig["max_share_per_class"],
            "suppressed_classes": list(elig["suppressed_classes"]),
            "suppression_reasons": dict(elig["suppression_reasons"]),
            "class_mask": dict(class_mask),
        }

        if is_packed:
            first_packed = next(u for u in uploads if u.payload.get("packed", False))
            groups: list[list[int]] = first_packed.payload["groups"]
            act_shape: tuple[int, ...] = tuple(first_packed.payload["act_shape"])
            classes_per_ct = int(first_packed.payload["classes_per_ct"])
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

                has_suppressed_in_group = any(cls in suppressed_set for cls in grp)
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
                raise PolicyViolationError(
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
                raise PolicyViolationError(
                    f"All classes violated contributor policy "
                    f"(k_min={self.min_class_contributors}, N_min={self.min_class_samples}, "
                    f"rho_max={self.max_client_class_share}; suppressed={elig['suppressed_classes']})."
                )
            meta["classes_per_ct"] = 1
            meta["classes"] = active_classes
            meta["counts"] = total_counts
            meta["num_active_classes"] = len(active_classes)

        # Aggregate optional cross-channel covariance moments
        if has_channel_cov:
            if is_cov_packed:
                first_cov = next(u for u in uploads if u.payload.get("cov_packed", False))
                cov_groups: list[list[int]] = first_cov.payload["cov_groups"]
                cov_dim = int(first_cov.payload["cov_dim"])
                cov_classes_per_ct = int(first_cov.payload["cov_classes_per_ct"])
                active_cov_groups: list[dict[str, Any]] = []

                for cg_idx, c_grp in enumerate(cov_groups):
                    grp_cov_cts = [
                        u.payload["packed_cov_sums"][cg_idx]
                        for u in uploads
                        if cg_idx in u.payload.get("packed_cov_sums", {})
                    ]
                    if not grp_cov_cts:
                        continue
                    allowed_slots = [
                        slot_i for slot_i, cls in enumerate(c_grp) if class_mask.get(cls, False)
                    ]
                    if not allowed_slots:
                        continue
                    has_sup = any(cls in suppressed_set for cls in c_grp)
                    cov_agg = crypto.sum_vectors(grp_cov_cts, pub_ctx)
                    if has_sup:
                        cov_mask = np.zeros((len(c_grp), cov_dim), dtype=np.float32)
                        for slot_i in allowed_slots:
                            cov_mask[slot_i] = 1.0
                        cov_agg = crypto.mul_plain(cov_agg, cov_mask, pub_ctx)
                    agg_cov_vecs.append(cov_agg)
                    active_cov_groups.append(
                        {
                            "group_idx": cg_idx,
                            "group_classes": c_grp,
                            "allowed_slots": allowed_slots,
                        }
                    )
                meta["cov_classes_per_ct"] = cov_classes_per_ct
                meta["active_cov_groups"] = active_cov_groups
            else:
                cov_classes: list[int] = []
                for cls in range(self.num_classes):
                    if not class_mask.get(cls, False):
                        continue
                    cls_cov_cts = [
                        u.payload["cov_sums"][cls]
                        for u in uploads
                        if cls in u.payload.get("cov_sums", {})
                    ]
                    if not cls_cov_cts:
                        continue
                    cov_classes.append(cls)
                    agg_cov_vecs.append(crypto.sum_vectors(cls_cov_cts, pub_ctx))
                meta["cov_classes_per_ct"] = 1
                meta["cov_classes"] = cov_classes

        all_encrypted = agg_sum_vecs + agg_sq_vecs + agg_cov_vecs
        meta["cov_upload_bytes"] = int(
            sum(int(u.payload.get("cov_upload_bytes", 0)) for u in uploads)
        )
        meta["cov_client_est_sec"] = float(
            sum(float(u.payload.get("cov_client_est_sec", 0.0)) for u in uploads)
        )
        meta["cov_aggregate_bytes"] = int(sum(v.size_bytes for v in agg_cov_vecs))
        return all_encrypted, meta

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
            "has_channel_cov": bool(meta["has_channel_cov"]),
            "cov_classes_per_ciphertext": int(meta.get("cov_classes_per_ct", 1)),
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
            for up in captured_uploads:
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
        t_est = time.perf_counter()
        stats_bundle = extract_class_statistics(
            decrypted_vectors,
            aggregate,
            covariance_shrinkage=self.covariance_shrinkage,
        )
        cov_server_est_sec = time.perf_counter() - t_est
        classes: list[int] = stats_bundle["classes"]
        counts: dict[int, int] = stats_bundle["counts"]
        means: dict[int, np.ndarray] = stats_bundle["means"]
        stds: dict[int, np.ndarray] = stats_bundle["stds"]
        channel_chols: dict[int, np.ndarray] = stats_bundle["channel_chols"]
        channel_corrs: dict[int, np.ndarray] = stats_bundle["channel_corrs"]
        has_variance: bool = bool(stats_bundle["has_variance"])
        has_channel_cov: bool = bool(stats_bundle["has_channel_cov"])

        out_acts: list[np.ndarray] = []
        out_labels: list[int] = []

        for cls in classes:
            mean = means[cls]
            count = counts[cls]
            out_acts.append(mean)
            out_labels.append(cls)

            if has_variance and self.synthetic_samples_per_prototype > 0 and count > 1:
                chol = channel_chols.get(cls) if has_channel_cov else None
                synth = sample_structured_gaussian(
                    mean=mean,
                    std=stds[cls],
                    chol=chol,
                    num_samples=self.synthetic_samples_per_prototype,
                    rng=rng,
                )
                for s_idx in range(len(synth)):
                    out_acts.append(synth[s_idx])
                    out_labels.append(cls)

        mean_abs_offdiag_corr = 0.0
        if channel_corrs:
            vals = []
            for r_mat in channel_corrs.values():
                c_b = r_mat.shape[0]
                ti, tj = np.triu_indices(c_b, k=1)
                vals.append(float(np.mean(np.abs(r_mat[ti, tj]))))
            mean_abs_offdiag_corr = float(np.mean(vals))

        return DecryptedTrainingSet(
            activations=np.stack(out_acts, axis=0),
            hard_labels=np.asarray(out_labels, dtype=np.int64),
            soft_labels=None,
            stats={
                "num_prototypes": len(classes),
                "num_training_samples": len(out_acts),
                "has_variance_augmentation": has_variance
                and self.synthetic_samples_per_prototype > 0,
                "covariance_mode": "channel_shared" if has_channel_cov else "diagonal",
                "covariance_shrinkage": self.covariance_shrinkage,
                "mean_abs_channel_corr": mean_abs_offdiag_corr,
                "packed_classes": bool(aggregate.metadata.get("packed", False)),
                "classes_per_ciphertext": int(aggregate.metadata.get("classes_per_ct", 1)),
                "cov_packed": bool(aggregate.metadata.get("cov_packed", False)),
                "cov_classes_per_ciphertext": int(aggregate.metadata.get("cov_classes_per_ct", 1)),
                "min_class_contributors": self.min_class_contributors,
                "min_class_samples": self.min_class_samples,
                "max_client_class_share": self.max_client_class_share,
                "contributors_per_class": {
                    str(k): int(v)
                    for k, v in aggregate.metadata.get("contributors_per_class", {}).items()
                },
                "samples_per_class": {
                    str(k): int(v)
                    for k, v in aggregate.metadata.get("samples_per_class", {}).items()
                },
                "suppressed_classes": list(aggregate.metadata.get("suppressed_classes", [])),
                "suppression_reasons": {
                    str(k): list(v)
                    for k, v in aggregate.metadata.get("suppression_reasons", {}).items()
                },
                "cov_upload_bytes": int(aggregate.metadata.get("cov_upload_bytes", 0)),
                "cov_aggregate_bytes": int(aggregate.metadata.get("cov_aggregate_bytes", 0)),
                "cov_client_est_sec": float(aggregate.metadata.get("cov_client_est_sec", 0.0)),
                "cov_server_est_sec": float(cov_server_est_sec),
                "cov_total_est_sec": float(
                    aggregate.metadata.get("cov_client_est_sec", 0.0) + cov_server_est_sec
                ),
            },
            class_statistics=stats_bundle,
        )
