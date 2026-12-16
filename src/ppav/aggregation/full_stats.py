"""Matched-feature prior-work statistical baselines: FedCGS (global) and CCVR (class-wise).

Both baselines operate on the exact same frozen PPAV cut activations in plaintext (`crypto="none"`):
  1. `FedCGSGlobalAggregator` (`fedcgs_global`):
     Follows FedCGS Algorithm 1 & Eqs. 6-10: each client transmits per-class counts & feature sums
     plus a single global uncentered Gram matrix (packed as symmetric FP32 upper triangle). The
     server forms the global mean and total empirical covariance (including between-class variation)
     in float64 and solves the closed-form Gaussian discriminant `Sigma w_c = mu_c`,
     `b_c = log(pi_c) - 0.5 * mu_c^T w_c` with a prespecified numerical ridge.
  2. `CCVRFullAggregator` (`ccvr_full`):
     Follows CCVR class-wise Gaussian estimation & virtual feature calibration: each client sends
     per-class counts, local means, and local centered scatter matrices (packed as symmetric FP32
     upper triangles). The server streams class-by-class in float64, merges with the exact
     between-client mean correction to obtain unbiased full class covariances, applies prespecified
     PSD stabilization, and draws the exact matched virtual feature budget per class.

Neither baseline provides cryptographic protection; encrypted backends are explicitly rejected.
"""

from __future__ import annotations

import time
import tracemalloc
from typing import Any, Sequence

import numpy as np

from ppav.crypto.base import ActivationCryptoBackend, EncryptedVector, PublicContext

from .base import (
    ActivationAggregator,
    ClientUpload,
    DecryptedTrainingSet,
    EncryptedAggregate,
)


def pack_symmetric_upper(mat: np.ndarray) -> np.ndarray:
    """Pack a symmetric (D, D) matrix into its float32 upper-triangular 1D vector of length D*(D+1)//2."""
    d = int(mat.shape[0])
    iu = np.triu_indices(d)
    return np.asarray(mat[iu], dtype=np.float32)


def unpack_symmetric_upper(vec: np.ndarray, dim: int) -> np.ndarray:
    """Unpack a 1D upper-triangular vector into a full symmetric float64 (dim, dim) matrix."""
    out = np.zeros((dim, dim), dtype=np.float64)
    iu = np.triu_indices(dim)
    arr = np.asarray(vec, dtype=np.float64)
    out[iu] = arr
    out.T[iu] = arr
    return out


def _prespecified_ridge(sym_cov: np.ndarray, rel_scale: float = 1e-6, abs_floor: float = 1e-6) -> float:
    """Prespecified numerical ridge: 1e-6 * mean(diag(Sigma)) + 1e-6 (never tuned on test data)."""
    mean_diag = float(np.mean(np.maximum(np.diag(sym_cov), 0.0))) if sym_cov.size else 0.0
    return float(rel_scale * mean_diag + abs_floor)


def _stabilize_psd_matrix(
    mat: np.ndarray,
    *,
    rel_scale: float = 1e-6,
    abs_floor: float = 1e-6,
) -> tuple[np.ndarray, float, float, int]:
    """Symmetrize, apply prespecified ridge, and clip any non-positive eigenvalues.

    Returns `(stabilized_cov_f64, ridge_used, min_eig_before, num_eig_clipped)`.
    """
    sym = 0.5 * (mat + mat.T)
    ridge = _prespecified_ridge(sym, rel_scale=rel_scale, abs_floor=abs_floor)
    eigvals, eigvecs = np.linalg.eigh(sym)
    min_eig_before = float(eigvals[0]) if eigvals.size else 0.0
    clipped_mask = eigvals < 0.0
    num_clipped = int(np.sum(clipped_mask))
    eigvals_psd = np.maximum(eigvals, 0.0) + ridge
    stabilized = (eigvecs * eigvals_psd[None, :]) @ eigvecs.T
    stabilized = 0.5 * (stabilized + stabilized.T)
    return stabilized, ridge, min_eig_before, num_clipped


def _reject_encrypted_backend(crypto: ActivationCryptoBackend, method: str) -> None:
    if str(getattr(crypto, "scheme", "")).lower() != "none":
        raise ValueError(
            f"Aggregation method '{method}' is a plaintext matched-feature baseline and does not "
            f"support encrypted backend '{crypto.scheme}'. Use crypto.scheme='none'."
        )


def _get_rss_mib() -> float:
    """Return current process RSS in MiB (best-effort cross-platform)."""
    try:
        import resource  # Linux/macOS

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:  # noqa: BLE001
        return 0.0


class FedCGSGlobalAggregator(ActivationAggregator):
    """Matched-feature FedCGS global statistical estimator (Algorithm 1, Eqs. 6-10)."""

    method = "fedcgs_global"

    def __init__(
        self,
        num_classes: int = 10,
        ridge_rel: float = 1e-6,
        ridge_floor: float = 1e-6,
    ) -> None:
        self.num_classes = int(num_classes)
        self.ridge_rel = float(ridge_rel)
        self.ridge_floor = float(ridge_floor)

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
        _reject_encrypted_backend(crypto, self.method)
        t0 = time.perf_counter()

        acts = np.asarray(activations, dtype=np.float32)
        lbls = np.asarray(labels, dtype=np.int64)
        act_shape = tuple(int(d) for d in acts.shape[1:])
        dim = int(np.prod(act_shape))
        flat64 = acts.reshape(len(acts), dim).astype(np.float64, copy=False)

        counts = np.zeros((self.num_classes,), dtype=np.int64)
        class_sums: dict[int, np.ndarray] = {}
        for cls in range(self.num_classes):
            mask = lbls == cls
            cnt = int(np.sum(mask))
            if cnt > 0:
                counts[cls] = cnt
                # Accumulate in float64, serialize FP32
                class_sums[cls] = np.sum(flat64[mask], axis=0, dtype=np.float64).astype(np.float32)

        # Single global uncentered Gram matrix G_u = Z_u^T Z_u in float64 -> FP32 upper triangle
        if len(flat64) > 0:
            gram64 = flat64.T @ flat64
        else:
            gram64 = np.zeros((dim, dim), dtype=np.float64)
        gram_upper_f32 = pack_symmetric_upper(gram64)

        # Wrap into EncryptedVector (scheme="none") for uniform attestation/digest tracking
        present_classes = sorted(class_sums.keys())
        enc_vectors: list[EncryptedVector] = []
        for cls in present_classes:
            enc_vectors.append(crypto.encrypt_tensor(class_sums[cls], pub_ctx))
        enc_vectors.append(crypto.encrypt_tensor(gram_upper_f32, pub_ctx))

        # Exact serialized payload accounting: FP32 sums + FP32 upper triangle + int64 counts
        sums_bytes = len(present_classes) * dim * 4
        gram_bytes = int(gram_upper_f32.nbytes)
        counts_bytes = int(counts.nbytes)  # explicit int64 counts
        total_bytes = sums_bytes + gram_bytes + counts_bytes
        plaintext_bytes = int(acts.nbytes)

        session_id = str(
            (shared_state or {}).get("session_id")
            or pub_ctx.metadata.get("session_id", "")
        )
        cls_count_map = {c: int(counts[c]) for c in range(self.num_classes) if counts[c] > 0}
        attestation = self._build_attestation(
            client_id=client_id,
            vectors=enc_vectors,
            auth_key=auth_key,
            session_id=session_id,
            class_counts=cls_count_map,
        )

        return ClientUpload(
            client_id=client_id,
            method=self.method,
            payload={
                "present_classes": present_classes,
                "class_sums": class_sums,
                "gram_upper": gram_upper_f32,
                "counts": counts,
                "act_shape": act_shape,
                "act_dim": dim,
                "client_est_sec": time.perf_counter() - t0,
                "serialized_layout": {
                    "sums_bytes": sums_bytes,
                    "gram_upper_bytes": gram_bytes,
                    "counts_bytes": counts_bytes,
                    "count_dtype": "int64",
                    "stat_dtype": "float32",
                    "total_bytes": total_bytes,
                },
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
        _reject_encrypted_backend(crypto, self.method)
        if not uploads:
            raise ValueError("No client uploads received for FedCGS global aggregation.")

        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            act_shape = tuple(int(d) for d in uploads[0].payload["act_shape"])
            dim = int(uploads[0].payload["act_dim"])
            tri_len = dim * (dim + 1) // 2

            # Stream client payloads into float64 accumulators (never hold all clients' matrices)
            total_counts = np.zeros((self.num_classes,), dtype=np.int64)
            global_sums = np.zeros((self.num_classes, dim), dtype=np.float64)
            global_gram_upper = np.zeros((tri_len,), dtype=np.float64)
            contributors_per_class = {c: 0 for c in range(self.num_classes)}
            client_class_counts: dict[str, dict[int, int]] = {}
            total_sums_bytes = 0
            total_gram_bytes = 0
            total_counts_bytes = 0

            for u in uploads:
                u_counts = np.asarray(u.payload["counts"], dtype=np.int64)
                total_counts += u_counts
                c_map: dict[int, int] = {}
                for cls in u.payload["present_classes"]:
                    c = int(cls)
                    c_map[c] = int(u_counts[c])
                    contributors_per_class[c] += 1
                    global_sums[c] += np.asarray(u.payload["class_sums"][cls], dtype=np.float64)
                client_class_counts[u.client_id] = c_map
                global_gram_upper += np.asarray(u.payload["gram_upper"], dtype=np.float64)
                layout = u.payload["serialized_layout"]
                total_sums_bytes += int(layout["sums_bytes"])
                total_gram_bytes += int(layout["gram_upper_bytes"])
                total_counts_bytes += int(layout["counts_bytes"])

            present_classes = [c for c in range(self.num_classes) if int(total_counts[c]) > 0]
            agg_vectors: list[EncryptedVector] = []
            # Pack float64 vectors directly for zero-loss handoff to post_decrypt (scheme="none")
            for c in present_classes:
                agg_vectors.append(crypto.encrypt_tensor(global_sums[c], pub_ctx))
            agg_vectors.append(crypto.encrypt_tensor(global_gram_upper, pub_ctx))

            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        agg_sec = time.perf_counter() - t0
        agg_bytes = len(present_classes) * dim * 4 + tri_len * 4 + int(total_counts.nbytes)
        session_id = str(pub_ctx.metadata.get("session_id", ""))
        release_scope = str(pub_ctx.metadata.get("release_scope", ""))
        class_mask = {c: (int(total_counts[c]) > 0) for c in range(self.num_classes)}

        manifest = self._build_manifest(
            method=self.method,
            uploads=uploads,
            agg_vectors=agg_vectors,
            metadata={
                "present_classes": present_classes,
                "num_total_samples": int(np.sum(total_counts)),
            },
            session_id=session_id,
            release_scope=release_scope,
            class_mask=class_mask,
            client_class_counts=client_class_counts,
        )

        return EncryptedAggregate(
            method=self.method,
            encrypted_vectors=agg_vectors,
            metadata={
                "act_shape": act_shape,
                "act_dim": dim,
                "present_classes": present_classes,
                "total_counts": total_counts,
                "contributors_per_class": contributors_per_class,
                "server_agg_sec": agg_sec,
                "agg_peak_tracemalloc_mib": float(peak_bytes) / (1024.0 * 1024.0),
                "upload_layout_bytes": {
                    "sums_bytes": total_sums_bytes,
                    "gram_upper_bytes": total_gram_bytes,
                    "counts_bytes": total_counts_bytes,
                    "total_bytes": total_sums_bytes + total_gram_bytes + total_counts_bytes,
                },
            },
            manifest=manifest,
            total_bytes=agg_bytes,
        )

    def post_decrypt(
        self,
        decrypted_vectors: Sequence[np.ndarray],
        aggregate: EncryptedAggregate,
        rng: np.random.Generator,
    ) -> DecryptedTrainingSet:
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            act_shape = tuple(int(d) for d in aggregate.metadata["act_shape"])
            dim = int(aggregate.metadata["act_dim"])
            present_classes: list[int] = [int(c) for c in aggregate.metadata["present_classes"]]
            total_counts = np.asarray(aggregate.metadata["total_counts"], dtype=np.int64)
            total_n = int(np.sum(total_counts))

            if len(decrypted_vectors) != len(present_classes) + 1:
                raise ValueError(
                    f"Expected {len(present_classes) + 1} decrypted vectors for FedCGS, got {len(decrypted_vectors)}"
                )

            class_means: dict[int, np.ndarray] = {}
            global_sum = np.zeros((dim,), dtype=np.float64)
            for idx, cls in enumerate(present_classes):
                s_c = np.asarray(decrypted_vectors[idx], dtype=np.float64).reshape(dim)
                global_sum += s_c
                class_means[cls] = s_c / float(total_counts[cls])

            gram_upper = np.asarray(decrypted_vectors[-1], dtype=np.float64)
            gram_mat = unpack_symmetric_upper(gram_upper, dim)

            weights = np.zeros((self.num_classes, dim), dtype=np.float64)
            biases = np.full((self.num_classes,), -1e9, dtype=np.float64)
            active_mask = np.zeros((self.num_classes,), dtype=bool)

            singleton_fallback = total_n <= 1
            ridge_used = 0.0
            min_eig_before = 0.0
            num_eig_clipped = 0
            cov_diag_mean = 0.0

            if total_n > 0:
                global_mean = global_sum / float(total_n)
                if singleton_fallback:
                    # Global singleton: mean-only fallback (identity covariance)
                    for cls in present_classes:
                        active_mask[cls] = True
                        mu_c = class_means[cls]
                        weights[cls] = mu_c
                        biases[cls] = -0.5 * float(np.dot(mu_c, mu_c))
                else:
                    # Total empirical covariance including between-class variation (Eq. 8)
                    scatter_total = gram_mat - float(total_n) * np.outer(global_mean, global_mean)
                    cov_total = scatter_total / float(total_n - 1)
                    cov_reg, ridge_used, min_eig_before, num_eig_clipped = _stabilize_psd_matrix(
                        cov_total,
                        rel_scale=self.ridge_rel,
                        abs_floor=self.ridge_floor,
                    )
                    cov_diag_mean = float(np.mean(np.diag(cov_reg)))
                    # Solve Sigma_reg @ W^T = M^T once via Cholesky for numerical stability
                    chol = np.linalg.cholesky(cov_reg)
                    for cls in present_classes:
                        active_mask[cls] = True
                        mu_c = class_means[cls]
                        # Solve L y = mu_c, then L^T w_c = y
                        y = np.linalg.solve(chol, mu_c)
                        w_c = np.linalg.solve(chol.T, y)
                        prior_c = float(total_counts[cls]) / float(total_n)
                        b_c = float(np.log(max(prior_c, 1e-12)) - 0.5 * np.dot(mu_c, w_c))
                        weights[cls] = w_c
                        biases[cls] = b_c

            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        solve_sec = time.perf_counter() - t0
        counts_map = {c: int(total_counts[c]) for c in present_classes}
        absent_classes = [c for c in range(self.num_classes) if int(total_counts[c]) == 0]

        class_statistics = {
            "estimator": "fedcgs_global",
            "classes": present_classes,
            "absent_classes": absent_classes,
            "means": {c: class_means[c].reshape(act_shape).astype(np.float32) for c in present_classes},
            "counts": counts_map,
            "fedcgs_weights": weights.astype(np.float32),
            "fedcgs_bias": biases.astype(np.float32),
            "active_mask": active_mask,
            "act_shape": act_shape,
            "act_dim": dim,
            "ridge": ridge_used,
            "min_eig_before": min_eig_before,
            "num_eig_clipped": num_eig_clipped,
            "singleton_mean_only_fallback": singleton_fallback,
        }

        return DecryptedTrainingSet(
            activations=np.zeros((0, *act_shape), dtype=np.float32),
            hard_labels=np.zeros((0,), dtype=np.int64),
            soft_labels=None,
            stats={
                "estimator": "fedcgs_global",
                "num_training_samples": 0,
                "num_classes_covered": len(present_classes),
                "absent_classes": absent_classes,
                "suppressed_classes": absent_classes,
                "contributors_per_class": dict(aggregate.metadata["contributors_per_class"]),
                "cov_total_est_sec": float(aggregate.metadata["server_agg_sec"]) + solve_sec,
                "solve_sec": solve_sec,
                "ridge": ridge_used,
                "cov_diag_mean": cov_diag_mean,
                "min_eig_before": min_eig_before,
                "num_eig_clipped": num_eig_clipped,
                "singleton_mean_only_fallback": singleton_fallback,
                "peak_tracemalloc_mib": max(
                    float(aggregate.metadata["agg_peak_tracemalloc_mib"]),
                    float(peak_bytes) / (1024.0 * 1024.0),
                ),
                "peak_rss_mib": _get_rss_mib(),
                "upload_layout_bytes": dict(aggregate.metadata["upload_layout_bytes"]),
            },
            class_statistics=class_statistics,
        )


class CCVRFullAggregator(ActivationAggregator):
    """Matched-feature CCVR class-wise full covariance estimator & virtual feature generator."""

    method = "ccvr_full"

    def __init__(
        self,
        num_classes: int = 10,
        virtual_samples_per_class: int = 51,
        ridge_rel: float = 1e-6,
        ridge_floor: float = 1e-6,
    ) -> None:
        self.num_classes = int(num_classes)
        self.virtual_samples_per_class = int(virtual_samples_per_class)
        self.ridge_rel = float(ridge_rel)
        self.ridge_floor = float(ridge_floor)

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
        _reject_encrypted_backend(crypto, self.method)
        t0 = time.perf_counter()

        acts = np.asarray(activations, dtype=np.float32)
        lbls = np.asarray(labels, dtype=np.int64)
        act_shape = tuple(int(d) for d in acts.shape[1:])
        dim = int(np.prod(act_shape))
        tri_len = dim * (dim + 1) // 2
        flat64 = acts.reshape(len(acts), dim).astype(np.float64, copy=False)

        counts = np.zeros((self.num_classes,), dtype=np.int64)
        local_means: dict[int, np.ndarray] = {}
        local_scatter_upper: dict[int, np.ndarray] = {}
        enc_vectors: list[EncryptedVector] = []

        for cls in range(self.num_classes):
            mask = lbls == cls
            cnt = int(np.sum(mask))
            if cnt <= 0:
                continue
            counts[cls] = cnt
            z_c = flat64[mask]
            mu_c = np.mean(z_c, axis=0, dtype=np.float64)
            if cnt > 1:
                centered = z_c - mu_c[None, :]
                scatter = centered.T @ centered
            else:
                scatter = np.zeros((dim, dim), dtype=np.float64)
            mu_f32 = mu_c.astype(np.float32)
            sc_upper_f32 = pack_symmetric_upper(scatter)
            local_means[cls] = mu_f32
            local_scatter_upper[cls] = sc_upper_f32
            enc_vectors.append(crypto.encrypt_tensor(mu_f32, pub_ctx))
            enc_vectors.append(crypto.encrypt_tensor(sc_upper_f32, pub_ctx))

        present_classes = sorted(local_means.keys())
        means_bytes = len(present_classes) * dim * 4
        covs_bytes = len(present_classes) * tri_len * 4
        counts_bytes = int(counts.nbytes)
        total_bytes = means_bytes + covs_bytes + counts_bytes
        plaintext_bytes = int(acts.nbytes)

        session_id = str(
            (shared_state or {}).get("session_id")
            or pub_ctx.metadata.get("session_id", "")
        )
        cls_count_map = {c: int(counts[c]) for c in present_classes}
        attestation = self._build_attestation(
            client_id=client_id,
            vectors=enc_vectors,
            auth_key=auth_key,
            session_id=session_id,
            class_counts=cls_count_map,
        )

        return ClientUpload(
            client_id=client_id,
            method=self.method,
            payload={
                "present_classes": present_classes,
                "counts": counts,
                "local_means": local_means,
                "local_scatter_upper": local_scatter_upper,
                "act_shape": act_shape,
                "act_dim": dim,
                "client_est_sec": time.perf_counter() - t0,
                "serialized_layout": {
                    "means_bytes": means_bytes,
                    "scatter_upper_bytes": covs_bytes,
                    "counts_bytes": counts_bytes,
                    "count_dtype": "int64",
                    "stat_dtype": "float32",
                    "total_bytes": total_bytes,
                },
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
        """Stream class-by-class merge in float64 to avoid materializing all client matrices."""
        _reject_encrypted_backend(crypto, self.method)
        if not uploads:
            raise ValueError("No client uploads received for CCVR full aggregation.")

        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            act_shape = tuple(int(d) for d in uploads[0].payload["act_shape"])
            dim = int(uploads[0].payload["act_dim"])
            tri_len = dim * (dim + 1) // 2

            total_counts = np.zeros((self.num_classes,), dtype=np.int64)
            contributors_per_class = {c: 0 for c in range(self.num_classes)}
            client_class_counts: dict[str, dict[int, int]] = {}
            total_means_bytes = 0
            total_covs_bytes = 0
            total_counts_bytes = 0

            for u in uploads:
                u_counts = np.asarray(u.payload["counts"], dtype=np.int64)
                total_counts += u_counts
                c_map: dict[int, int] = {}
                for c in u.payload["present_classes"]:
                    ci = int(c)
                    c_map[ci] = int(u_counts[ci])
                    contributors_per_class[ci] += 1
                client_class_counts[u.client_id] = c_map
                layout = u.payload["serialized_layout"]
                total_means_bytes += int(layout["means_bytes"])
                total_covs_bytes += int(layout["scatter_upper_bytes"])
                total_counts_bytes += int(layout["counts_bytes"])

            present_classes = [c for c in range(self.num_classes) if int(total_counts[c]) > 0]
            agg_vectors: list[EncryptedVector] = []

            # Stream one class at a time: compute global mean, then parallel covariance merge
            for cls in present_classes:
                n_c = int(total_counts[cls])
                mu_c = np.zeros((dim,), dtype=np.float64)
                for u in uploads:
                    if cls in u.payload["local_means"]:
                        n_uc = int(u.payload["counts"][cls])
                        mu_c += float(n_uc) * np.asarray(u.payload["local_means"][cls], dtype=np.float64)
                mu_c /= float(n_c)

                scatter_c_upper = np.zeros((tri_len,), dtype=np.float64)
                iu = np.triu_indices(dim)
                for u in uploads:
                    if cls in u.payload["local_means"]:
                        n_uc = int(u.payload["counts"][cls])
                        mu_uc = np.asarray(u.payload["local_means"][cls], dtype=np.float64)
                        diff = mu_uc - mu_c
                        # Local centered scatter + n_uc * (mu_uc - mu_c)(mu_uc - mu_c)^T
                        scatter_c_upper += np.asarray(u.payload["local_scatter_upper"][cls], dtype=np.float64)
                        between = float(n_uc) * (diff[iu[0]] * diff[iu[1]])
                        scatter_c_upper += between

                agg_vectors.append(crypto.encrypt_tensor(mu_c, pub_ctx))
                agg_vectors.append(crypto.encrypt_tensor(scatter_c_upper, pub_ctx))

            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        agg_sec = time.perf_counter() - t0
        agg_bytes = len(present_classes) * (dim * 4 + tri_len * 4) + int(total_counts.nbytes)
        session_id = str(pub_ctx.metadata.get("session_id", ""))
        release_scope = str(pub_ctx.metadata.get("release_scope", ""))
        class_mask = {c: (int(total_counts[c]) > 0) for c in range(self.num_classes)}

        manifest = self._build_manifest(
            method=self.method,
            uploads=uploads,
            agg_vectors=agg_vectors,
            metadata={
                "present_classes": present_classes,
                "num_total_samples": int(np.sum(total_counts)),
            },
            session_id=session_id,
            release_scope=release_scope,
            class_mask=class_mask,
            client_class_counts=client_class_counts,
        )

        return EncryptedAggregate(
            method=self.method,
            encrypted_vectors=agg_vectors,
            metadata={
                "act_shape": act_shape,
                "act_dim": dim,
                "present_classes": present_classes,
                "total_counts": total_counts,
                "contributors_per_class": contributors_per_class,
                "server_agg_sec": agg_sec,
                "agg_peak_tracemalloc_mib": float(peak_bytes) / (1024.0 * 1024.0),
                "upload_layout_bytes": {
                    "means_bytes": total_means_bytes,
                    "scatter_upper_bytes": total_covs_bytes,
                    "counts_bytes": total_counts_bytes,
                    "total_bytes": total_means_bytes + total_covs_bytes + total_counts_bytes,
                },
            },
            manifest=manifest,
            total_bytes=agg_bytes,
        )

    def post_decrypt(
        self,
        decrypted_vectors: Sequence[np.ndarray],
        aggregate: EncryptedAggregate,
        rng: np.random.Generator,
    ) -> DecryptedTrainingSet:
        """Unbiased full covariance per class -> Cholesky sampling of exact virtual feature budget."""
        t0 = time.perf_counter()
        tracemalloc.start()
        try:
            act_shape = tuple(int(d) for d in aggregate.metadata["act_shape"])
            dim = int(aggregate.metadata["act_dim"])
            present_classes: list[int] = [int(c) for c in aggregate.metadata["present_classes"]]
            total_counts = np.asarray(aggregate.metadata["total_counts"], dtype=np.int64)

            if len(decrypted_vectors) != 2 * len(present_classes):
                raise ValueError(
                    f"Expected {2 * len(present_classes)} decrypted vectors for CCVR, got {len(decrypted_vectors)}"
                )

            all_acts: list[np.ndarray] = []
            all_labels: list[np.ndarray] = []
            class_means: dict[int, np.ndarray] = {}
            class_vars: dict[int, np.ndarray] = {}
            singleton_classes: list[int] = []
            eig_corrections: dict[str, int] = {}
            min_eigs: dict[str, float] = {}
            ridges: dict[str, float] = {}
            mean_l2_diffs: dict[str, float] = {}

            k_draws = max(self.virtual_samples_per_class, 1)

            for idx, cls in enumerate(present_classes):
                n_c = int(total_counts[cls])
                mu_c = np.asarray(decrypted_vectors[2 * idx], dtype=np.float64).reshape(dim)
                scatter_upper = np.asarray(decrypted_vectors[2 * idx + 1], dtype=np.float64)
                class_means[cls] = mu_c.reshape(act_shape).astype(np.float32)

                if n_c <= 1:
                    # Global singleton: mean-only fallback
                    singleton_classes.append(cls)
                    class_vars[cls] = np.zeros(act_shape, dtype=np.float32)
                    draws = np.repeat(mu_c[None, :], k_draws, axis=0)
                    eig_corrections[str(cls)] = 0
                    min_eigs[str(cls)] = 0.0
                    ridges[str(cls)] = 0.0
                else:
                    scatter_mat = unpack_symmetric_upper(scatter_upper, dim)
                    cov_unbiased = scatter_mat / float(n_c - 1)
                    cov_reg, ridge_c, min_eig_c, n_clip_c = _stabilize_psd_matrix(
                        cov_unbiased,
                        rel_scale=self.ridge_rel,
                        abs_floor=self.ridge_floor,
                    )
                    class_vars[cls] = np.maximum(np.diag(cov_reg), 0.0).reshape(act_shape).astype(np.float32)
                    eig_corrections[str(cls)] = n_clip_c
                    min_eigs[str(cls)] = min_eig_c
                    ridges[str(cls)] = ridge_c

                    chol = np.linalg.cholesky(cov_reg)
                    eps = rng.standard_normal(size=(k_draws, dim))
                    draws = mu_c[None, :] + eps @ chol.T

                sample_mean = np.mean(draws, axis=0)
                mean_l2_diffs[str(cls)] = float(np.linalg.norm(sample_mean - mu_c))

                all_acts.append(draws.reshape(k_draws, *act_shape).astype(np.float32))
                all_labels.append(np.full((k_draws,), cls, dtype=np.int64))

            if all_acts:
                acts_arr = np.concatenate(all_acts, axis=0)
                lbls_arr = np.concatenate(all_labels, axis=0)
            else:
                acts_arr = np.zeros((0, *act_shape), dtype=np.float32)
                lbls_arr = np.zeros((0,), dtype=np.int64)

            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        sample_sec = time.perf_counter() - t0
        absent_classes = [c for c in range(self.num_classes) if int(total_counts[c]) == 0]
        counts_map = {c: int(total_counts[c]) for c in present_classes}

        class_statistics = {
            "estimator": "ccvr_full",
            "classes": present_classes,
            "absent_classes": absent_classes,
            "means": class_means,
            "variances": class_vars,
            "counts": counts_map,
            "singleton_classes": singleton_classes,
        }

        return DecryptedTrainingSet(
            activations=acts_arr,
            hard_labels=lbls_arr,
            soft_labels=None,
            stats={
                "estimator": "ccvr_full",
                "num_training_samples": int(len(acts_arr)),
                "virtual_samples_per_class": k_draws,
                "num_classes_covered": len(present_classes),
                "absent_classes": absent_classes,
                "suppressed_classes": absent_classes,
                "singleton_classes": singleton_classes,
                "contributors_per_class": dict(aggregate.metadata["contributors_per_class"]),
                "cov_total_est_sec": float(aggregate.metadata["server_agg_sec"]) + sample_sec,
                "sample_sec": sample_sec,
                "eigenvalue_corrections_total": int(sum(eig_corrections.values())),
                "eigenvalue_corrections_per_class": eig_corrections,
                "min_eig_before_min": float(min(min_eigs.values())) if min_eigs else 0.0,
                "drawn_vs_deterministic_mean_l2_mean": (
                    float(np.mean(list(mean_l2_diffs.values()))) if mean_l2_diffs else 0.0
                ),
                "peak_tracemalloc_mib": max(
                    float(aggregate.metadata["agg_peak_tracemalloc_mib"]),
                    float(peak_bytes) / (1024.0 * 1024.0),
                ),
                "peak_rss_mib": _get_rss_mib(),
                "upload_layout_bytes": dict(aggregate.metadata["upload_layout_bytes"]),
            },
            class_statistics=class_statistics,
        )
