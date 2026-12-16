"""Empirical distribution fidelity metrics (Sliced Wasserstein Distance & RBF-MMD).

Supports Section 8.2 empirical validation comparing real client activation distributions
P_c = p(z | y = c) against PPAV synthetic approximations Q_c (diagonal Gaussian vs.
shared channel-covariance Gaussian).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _wasserstein_1d(u: np.ndarray, v: np.ndarray) -> float:
    """Exact 1D Wasserstein-1 distance between two unweighted empirical samples."""
    u_sorted = np.sort(np.asarray(u, dtype=np.float64))
    v_sorted = np.sort(np.asarray(v, dtype=np.float64))
    if len(u_sorted) == 0 or len(v_sorted) == 0:
        return 0.0
    if len(u_sorted) == len(v_sorted):
        return float(np.mean(np.abs(u_sorted - v_sorted)))

    # Exact piecewise-constant CDF integration on sorted union of support points
    all_vals = np.concatenate([u_sorted, v_sorted])
    all_vals.sort(kind="mergesort")
    deltas = np.diff(all_vals)
    if len(deltas) == 0:
        return 0.0
    u_cdf = np.searchsorted(u_sorted, all_vals[:-1], side="right") / float(len(u_sorted))
    v_cdf = np.searchsorted(v_sorted, all_vals[:-1], side="right") / float(len(v_sorted))
    return float(np.sum(np.abs(u_cdf - v_cdf) * deltas))


def sliced_wasserstein_distance(
    x_real: np.ndarray,
    x_synth: np.ndarray,
    num_projections: int = 128,
    seed: int = 42,
) -> float:
    """Compute Sliced Wasserstein-1 distance between two sample sets in R^D."""
    a = np.asarray(x_real, dtype=np.float64).reshape(len(x_real), -1)
    b = np.asarray(x_synth, dtype=np.float64).reshape(len(x_synth), -1)
    if len(a) == 0 or len(b) == 0:
        return 0.0
    dim = int(a.shape[1])
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(dim, int(num_projections)))
    norms = np.linalg.norm(dirs, axis=0, keepdims=True)
    dirs = dirs / np.maximum(norms, 1e-12)

    proj_a = a @ dirs  # (N_a, K)
    proj_b = b @ dirs  # (N_b, K)
    dists = [_wasserstein_1d(proj_a[:, k], proj_b[:, k]) for k in range(int(num_projections))]
    return float(np.mean(dists))


def rbf_mmd_squared(
    x_real: np.ndarray,
    x_synth: np.ndarray,
    bandwidths: list[float] | None = None,
    max_samples: int = 512,
    seed: int = 42,
) -> float:
    """Compute multi-scale unbiased RBF-kernel Maximum Mean Discrepancy (MMD^2)."""
    a = np.asarray(x_real, dtype=np.float64).reshape(len(x_real), -1)
    b = np.asarray(x_synth, dtype=np.float64).reshape(len(x_synth), -1)
    if len(a) < 2 or len(b) < 2:
        return 0.0

    rng = np.random.default_rng(seed)
    if len(a) > max_samples:
        a = a[rng.choice(len(a), size=max_samples, replace=False)]
    if len(b) > max_samples:
        b = b[rng.choice(len(b), size=max_samples, replace=False)]

    a_sq = np.sum(a * a, axis=1)
    b_sq = np.sum(b * b, axis=1)
    d_aa = np.maximum(a_sq[:, None] + a_sq[None, :] - 2.0 * (a @ a.T), 0.0)
    d_bb = np.maximum(b_sq[:, None] + b_sq[None, :] - 2.0 * (b @ b.T), 0.0)
    d_ab = np.maximum(a_sq[:, None] + b_sq[None, :] - 2.0 * (a @ b.T), 0.0)

    if bandwidths is None:
        med = float(np.median(d_ab))
        if med <= 1e-12:
            med = float(np.mean(d_ab)) + 1e-6
        bandwidths = [med * m for m in (0.25, 0.5, 1.0, 2.0, 4.0)]

    n_a = float(len(a))
    n_b = float(len(b))
    mmd_vals: list[float] = []
    for bw in bandwidths:
        gamma = 1.0 / max(2.0 * float(bw), 1e-12)
        k_aa = np.exp(-gamma * d_aa)
        k_bb = np.exp(-gamma * d_bb)
        k_ab = np.exp(-gamma * d_ab)
        # Unbiased estimator (exclude diagonals of k_aa and k_bb)
        term_aa = (float(np.sum(k_aa)) - n_a) / (n_a * (n_a - 1.0))
        term_bb = (float(np.sum(k_bb)) - n_b) / (n_b * (n_b - 1.0))
        term_ab = float(np.mean(k_ab))
        mmd_vals.append(max(term_aa + term_bb - 2.0 * term_ab, 0.0))

    return float(np.mean(mmd_vals))


def evaluate_class_distribution_fidelity(
    real_acts: np.ndarray,
    real_labels: np.ndarray,
    synth_acts: np.ndarray,
    synth_labels: np.ndarray,
    num_classes: int,
    num_projections: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-class and prior-weighted SWD and RBF-MMD between P_c and Q_c."""
    per_class_swd: dict[str, float] = {}
    per_class_mmd: dict[str, float] = {}
    class_weights: dict[int, float] = {}

    total_real = float(max(len(real_labels), 1))
    weighted_swd = 0.0
    weighted_mmd = 0.0
    weight_sum = 0.0

    for cls in range(int(num_classes)):
        r_mask = real_labels == cls
        s_mask = synth_labels == cls
        if not np.any(r_mask) or not np.any(s_mask):
            continue
        r_cls = real_acts[r_mask]
        s_cls = synth_acts[s_mask]
        pi_c = float(len(r_cls)) / total_real

        swd = sliced_wasserstein_distance(
            r_cls, s_cls, num_projections=num_projections, seed=seed + cls
        )
        mmd = float(np.sqrt(max(rbf_mmd_squared(r_cls, s_cls, seed=seed + cls), 0.0)))
        per_class_swd[str(cls)] = swd
        per_class_mmd[str(cls)] = mmd
        class_weights[cls] = pi_c
        weighted_swd += pi_c * swd
        weighted_mmd += pi_c * mmd
        weight_sum += pi_c

    if weight_sum > 0:
        weighted_swd /= weight_sum
        weighted_mmd /= weight_sum

    swd_vals = list(per_class_swd.values())
    mmd_vals = list(per_class_mmd.values())
    return {
        "num_evaluated_classes": len(swd_vals),
        "prior_weighted_swd": float(weighted_swd),
        "mean_class_swd": float(np.mean(swd_vals)) if swd_vals else 0.0,
        "prior_weighted_mmd": float(weighted_mmd),
        "mean_class_mmd": float(np.mean(mmd_vals)) if mmd_vals else 0.0,
        "per_class_swd": per_class_swd,
        "per_class_mmd": per_class_mmd,
    }
