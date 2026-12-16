#!/usr/bin/env python3
"""Automated, resumable experiment suite for the PPAV IEEE SMC 2027 paper.

Suites available via `--suites`:
  - p1: Priority 1 Matched Baselines on CIFAR-10 (B01 via ckpt, B02 FedAvg, B03 Ampere,
        B04 Plaintext Proto, B05 PPAV CKKS, B06 Paillier, A01 Bottleneck Ablation,
        A02 Synthetic Sample Sensitivity).
  - p2: Priority 2 Non-IID Heterogeneity Sweep (Dirichlet alpha in {0.1, 1.0} + IID;
        alpha=0.5 reused from p1; includes strict min_class_contributors=3 check at alpha=0.1).
  - p3: Priority 3 Second Dataset Evaluation on CIFAR-100 (B01, B02, B03, B04, B05).
  - p4: Priority 4 Privacy & Feature Inversion Evaluation (P01-P04 using p1 seed-42 ckpt).
  - e1: Matched Cut-3 Aggregation Ablation (ckks + multi_proto, mixup, concat caps)
        reusing p1 Phase 1 checkpoints.
  - e2: Client Scalability / Stability Suite (num_clients in {10, 20}, CIFAR-10 alpha=0.5,
        B01/B03/B05 with Phase 1 checkpoint reuse).
  - r1_pack: Cross-Class CKKS SIMD Packing (4 classes/ciphertext) on CIFAR-10, CIFAR-100,
             N=10, and N=20 reusing existing Phase 1 checkpoints.
  - r2_c100_synth: CIFAR-100 synthetic sample sweep (synth in {50, 100, 200, 300}) reusing
                   existing CIFAR-100 Phase 1 checkpoints with packed CKKS.
  - r2_c100_diag: CIFAR-100 root-cause diagnostic testing spatial aux pooling (aux_pool_size=2,
                  aux_hidden_dim=256) to isolate the 16-scalar aux pooling bottleneck.
  - r3_fallback: Privacy-policy auxiliary fallback (aux_probs) for suppressed classes under
                 Dirichlet alpha=0.1 with min_class_contributors=3 (reuses H01 checkpoints).
  - r4_secagg: Mask-based Secure Aggregation (SecAgg) baseline on CIFAR-10 & CIFAR-100.
  - r5_paillier: Standalone B06 Threshold Paillier baseline (3 seeds, reuses p1 checkpoints).
  - r6_privacy_multi: Multi-seed privacy & feature-inversion benchmark (seeds 42, 43, 44).
  - f1_ampere_fresh: Fresh 3-seed end-to-end Ampere runs (no Phase 1 ckpt reuse) for exact
                     phase-specific wall-clock timing validation.
  - f2_packed_strict: Packed CKKS strict policy (min_class_contributors=3) WITHOUT fallback
                      on Dirichlet alpha=0.1 (isolates fallback gain from ciphertext packing).
  - f1_privacy_whitebox: Multi-seed white-box refined inversion (refine_steps=50) + MIA AUC
                         + visual reconstruction grid across seeds 42, 43, 44.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.config import load_config  # noqa: E402
from ppav.data.datasets import load_dataset_splits  # noqa: E402
from ppav.privacy.inversion import evaluate_privacy_regimes  # noqa: E402
from ppav.sfl.orchestrator import AmpereSFLOrchestrator, resolve_device, set_global_seed  # noqa: E402
from ppav.shamir.custodian import PolicyViolationError  # noqa: E402


@dataclass
class RunSpec:
    suite: str
    tag: str
    seed: int
    crypto_cfg: str | None  # "none" | "ckks" | "paillier" | None (for fedavg)
    agg_cfg: str | None  # "concat" | "class_proto" | "multi_proto" | "mixup" | None
    overrides: list[str] = field(default_factory=list)
    ckpt_key: str | None = None  # Logical Phase 1 checkpoint key for save/reuse


def _ckpt_path(output_dir: Path, ckpt_key: str) -> Path:
    return output_dir / "checkpoints" / f"{ckpt_key}.pt"


def _discover_completed(output_dir: Path) -> set[tuple[str, int]]:
    """Scan existing `metrics.json` files to enable safe resume across sessions."""
    done: set[tuple[str, int]] = set()
    if not output_dir.exists():
        return done
    for metrics_file in output_dir.glob("*/metrics.json"):
        try:
            with metrics_file.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            tag = str(data.get("experiment_tag", ""))
            seed = int(data.get("seed", -1))
            if tag and seed >= 0:
                done.add((tag, seed))
        except (OSError, ValueError, TypeError):
            continue
    return done


def _discover_completed_fingerprints(output_dir: Path) -> dict[tuple[str, int], set[str]]:
    """Map (tag, seed) -> set of completed scientific config fingerprints for strict resume."""
    import yaml
    from ppav.metrics.run_index import compute_scientific_fingerprint

    fps: dict[tuple[str, int], set[str]] = {}
    if not output_dir.exists():
        return fps
    for metrics_file in output_dir.glob("*/metrics.json"):
        cfg_file = metrics_file.parent / "config.yaml"
        if not cfg_file.exists():
            continue
        try:
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            cfg_dict = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            tag = str(data.get("experiment_tag", ""))
            seed = int(data.get("seed", -1))
            if tag and seed >= 0 and isinstance(cfg_dict, dict):
                fp = compute_scientific_fingerprint(cfg_dict, eval_protocol="suite")
                fps.setdefault((tag, seed), set()).add(fp)
        except (OSError, ValueError, TypeError):
            continue
    return fps


def build_experiment_plan(
    suites: list[str],
    seeds: list[int],
    paillier_workers: int,
    skip_paillier: bool,
    include_fedavg_noniid: bool,
    cifar100_rounds: int,
    cifar100_pilot: bool,
    cov_shrinkage: float = 0.05,
) -> list[RunSpec]:
    plan: list[RunSpec] = []

    # ------------------------------------------------------------------
    # Priority 1: Matched Baselines + Bottleneck & Server-Gain Ablations
    # ------------------------------------------------------------------
    if "p1" in suites:
        for seed in seeds:
            ck = f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}"
            # B05 runs first so its Phase 1 creates and saves the canonical checkpoint
            plan.append(
                RunSpec(
                    suite="p1",
                    tag="B05_ppav_ckks_proto",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=["aggregation.synthetic_samples_per_prototype=50"],
                    ckpt_key=ck,
                )
            )
            # B03: Full plaintext Ampere (all activations, matched Cut-3 + BN-16 + 10 rounds)
            plan.append(
                RunSpec(
                    suite="p1",
                    tag="B03_ampere_plain_concat",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=["aggregation.max_activations_per_client=null"],
                    ckpt_key=ck,
                )
            )
            # B04: Plaintext class prototypes (isolates statistical approximation vs CKKS)
            plan.append(
                RunSpec(
                    suite="p1",
                    tag="B04_plain_class_proto",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="class_proto",
                    overrides=["aggregation.synthetic_samples_per_prototype=50"],
                    ckpt_key=ck,
                )
            )
            # B02: Standard FedAvg (full unsplit ResNet-18, matched 10 rounds)
            plan.append(
                RunSpec(
                    suite="p1",
                    tag="B02_fedavg_full_resnet18",
                    seed=seed,
                    crypto_cfg=None,
                    agg_cfg=None,
                    overrides=["training_mode=fedavg"],
                    ckpt_key=None,
                )
            )
            # A02: Synthetic sample sensitivity on the exact same Phase 1 checkpoint
            for synth in (200, 500):
                plan.append(
                    RunSpec(
                        suite="p1",
                        tag=f"A02_ppav_ckks_synth{synth}",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=[f"aggregation.synthetic_samples_per_prototype={synth}"],
                        ckpt_key=ck,
                    )
                )
            # A01: Bottleneck ablation (Cut 3, no bottleneck -> 16,384-D, matched 10 rounds)
            ck_nobn = f"cifar10_dir0.5_n5_cut3_bnNone_r10_s{seed}"
            plan.append(
                RunSpec(
                    suite="p1",
                    tag="A01_cut3_no_bottleneck_ckks",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "model.bottleneck_channels=null",
                        "aggregation.synthetic_samples_per_prototype=50",
                    ],
                    ckpt_key=ck_nobn,
                )
            )
            # B06: Threshold Paillier class prototypes (reuses Phase 1 ckpt to save ~5 min/seed)
            if not skip_paillier:
                plan.append(
                    RunSpec(
                        suite="p1",
                        tag="B06_paillier_class_proto",
                        seed=seed,
                        crypto_cfg="paillier",
                        agg_cfg="class_proto",
                        overrides=[
                            "aggregation.synthetic_samples_per_prototype=50",
                            f"crypto.paillier_num_workers={paillier_workers}",
                        ],
                        ckpt_key=ck,
                    )
                )

    # ------------------------------------------------------------------
    # Extension 1: Matched Cut-3 Aggregation Ablation (reuses p1 ckpts)
    # ------------------------------------------------------------------
    if "e1" in suites:
        for seed in seeds:
            ck = f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}"
            plan.append(
                RunSpec(
                    suite="e1",
                    tag="E01_cut3_ckks_multi_proto",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="multi_proto",
                    overrides=[
                        "aggregation.prototypes_per_class=5",
                        "aggregation.synthetic_samples_per_prototype=20",
                    ],
                    ckpt_key=ck,
                )
            )
            plan.append(
                RunSpec(
                    suite="e1",
                    tag="E01_cut3_ckks_mixup",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="mixup",
                    overrides=[
                        "aggregation.max_activations_per_client=500",
                        "aggregation.mixup_num_samples=1000",
                    ],
                    ckpt_key=ck,
                )
            )
            plan.append(
                RunSpec(
                    suite="e1",
                    tag="E01_cut3_ckks_concat_cap200",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="concat",
                    overrides=["aggregation.max_activations_per_client=200"],
                    ckpt_key=ck,
                )
            )
            plan.append(
                RunSpec(
                    suite="e1",
                    tag="E01_cut3_ckks_concat_cap1000",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="concat",
                    overrides=["aggregation.max_activations_per_client=1000"],
                    ckpt_key=ck,
                )
            )

    # ------------------------------------------------------------------
    # Priority 2: Data Heterogeneity (Non-IID) Evaluation
    # (alpha=0.5 already covered by p1)
    # ------------------------------------------------------------------
    if "p2" in suites:
        regimes: list[tuple[str, str, list[str]]] = [
            ("H01_alpha0.1", "dir0.1", ["dataset.partition=dirichlet", "dataset.dirichlet_alpha=0.1"]),
            ("H03_alpha1.0", "dir1.0", ["dataset.partition=dirichlet", "dataset.dirichlet_alpha=1.0"]),
            ("H04_iid", "iid", ["dataset.partition=iid"]),
        ]
        for seed in seeds:
            for prefix, ck_part, part_ov in regimes:
                ck = f"cifar10_{ck_part}_n5_cut3_bn16_r10_s{seed}"
                plan.append(
                    RunSpec(
                        suite="p2",
                        tag=f"{prefix}_ppav_ckks",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=part_ov + ["aggregation.synthetic_samples_per_prototype=50"],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="p2",
                        tag=f"{prefix}_ampere_plain",
                        seed=seed,
                        crypto_cfg="none",
                        agg_cfg="concat",
                        overrides=part_ov + ["aggregation.max_activations_per_client=null"],
                        ckpt_key=ck,
                    )
                )
                if prefix == "H01_alpha0.1":
                    # Explicit privacy guardrail check under extreme non-IID (min_class_contributors=3)
                    plan.append(
                        RunSpec(
                            suite="p2",
                            tag="H01_alpha0.1_ppav_ckks_strict_k3",
                            seed=seed,
                            crypto_cfg="ckks",
                            agg_cfg="class_proto",
                            overrides=part_ov
                            + [
                                "aggregation.synthetic_samples_per_prototype=50",
                                "aggregation.min_class_contributors=3",
                            ],
                            ckpt_key=ck,
                        )
                    )
                if include_fedavg_noniid and prefix in {"H01_alpha0.1", "H04_iid"}:
                    plan.append(
                        RunSpec(
                            suite="p2",
                            tag=f"{prefix}_fedavg",
                            seed=seed,
                            crypto_cfg=None,
                            agg_cfg=None,
                            overrides=part_ov + ["training_mode=fedavg"],
                            ckpt_key=None,
                        )
                    )

    # ------------------------------------------------------------------
    # Priority 3: Second Dataset Evaluation (CIFAR-100)
    # ------------------------------------------------------------------
    if "p3" in suites:
        c100_seeds = seeds[:1] if cifar100_pilot else seeds
        c100_base = [
            "dataset.name=cifar100",
            "dataset.num_classes=100",
            f"ampere.client_rounds={cifar100_rounds}",
        ]
        for seed in c100_seeds:
            ck = f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}"
            plan.append(
                RunSpec(
                    suite="p3",
                    tag="D1_cifar100_ppav_ckks",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=c100_base + ["aggregation.synthetic_samples_per_prototype=20"],
                    ckpt_key=ck,
                )
            )
            plan.append(
                RunSpec(
                    suite="p3",
                    tag="D1_cifar100_ampere_plain",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=c100_base + ["aggregation.max_activations_per_client=null"],
                    ckpt_key=ck,
                )
            )
            plan.append(
                RunSpec(
                    suite="p3",
                    tag="D1_cifar100_plain_proto",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="class_proto",
                    overrides=c100_base + ["aggregation.synthetic_samples_per_prototype=20"],
                    ckpt_key=ck,
                )
            )
            plan.append(
                RunSpec(
                    suite="p3",
                    tag="D1_cifar100_fedavg",
                    seed=seed,
                    crypto_cfg=None,
                    agg_cfg=None,
                    overrides=c100_base + ["training_mode=fedavg"],
                    ckpt_key=None,
                )
            )

    # ------------------------------------------------------------------
    # Extension 2: Client Scalability / Stability Suite (N = 10, 20)
    # (N = 5 already covered by p1)
    # ------------------------------------------------------------------
    if "e2" in suites:
        for num_clients in (10, 20):
            for seed in seeds:
                ck = f"cifar10_dir0.5_n{num_clients}_cut3_bn16_r10_s{seed}"
                n_ov = [f"dataset.num_clients={num_clients}"]
                plan.append(
                    RunSpec(
                        suite="e2",
                        tag=f"E02_scale_n{num_clients}_ppav_ckks",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=n_ov + ["aggregation.synthetic_samples_per_prototype=50"],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="e2",
                        tag=f"E02_scale_n{num_clients}_ampere_plain",
                        seed=seed,
                        crypto_cfg="none",
                        agg_cfg="concat",
                        overrides=n_ov + ["aggregation.max_activations_per_client=null"],
                        ckpt_key=ck,
                    )
                )

    # ------------------------------------------------------------------
    # R1: Cross-Class CKKS SIMD Packing (reuses existing Phase 1 ckpts)
    # ------------------------------------------------------------------
    if "r1_pack" in suites:
        for seed in seeds:
            # CIFAR-10 (N=5, alpha=0.5)
            plan.append(
                RunSpec(
                    suite="r1_pack",
                    tag="R1_cifar10_ppav_ckks_packed",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                    ],
                    ckpt_key=f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}",
                )
            )
            # CIFAR-100 (N=5, alpha=0.5)
            plan.append(
                RunSpec(
                    suite="r1_pack",
                    tag="R1_cifar100_ppav_ckks_packed",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.name=cifar100",
                        "dataset.num_classes=100",
                        f"ampere.client_rounds={cifar100_rounds}",
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=20",
                    ],
                    ckpt_key=f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}",
                )
            )
            # Scalability N=10 and N=20
            for num_clients in (10, 20):
                plan.append(
                    RunSpec(
                        suite="r1_pack",
                        tag=f"R1_scale_n{num_clients}_ppav_ckks_packed",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=[
                            f"dataset.num_clients={num_clients}",
                            "aggregation.pack_classes=true",
                            "aggregation.synthetic_samples_per_prototype=50",
                        ],
                        ckpt_key=f"cifar10_dir0.5_n{num_clients}_cut3_bn16_r10_s{seed}",
                    )
                )

    # ------------------------------------------------------------------
    # R2a: CIFAR-100 Synthetic Sample Sweep (synth = 50, 100, 200, 300)
    # ------------------------------------------------------------------
    if "r2_c100_synth" in suites:
        c100_base = [
            "dataset.name=cifar100",
            "dataset.num_classes=100",
            f"ampere.client_rounds={cifar100_rounds}",
            "aggregation.pack_classes=true",
        ]
        for seed in seeds:
            ck = f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}"
            for synth in (50, 100, 200, 300):
                plan.append(
                    RunSpec(
                        suite="r2_c100_synth",
                        tag=f"R2_cifar100_ckks_packed_synth{synth}",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=c100_base
                        + [f"aggregation.synthetic_samples_per_prototype={synth}"],
                        ckpt_key=ck,
                    )
                )

    # ------------------------------------------------------------------
    # R2b: CIFAR-100 Root-Cause Diagnostic (spatial aux_pool_size=2)
    # ------------------------------------------------------------------
    if "r2_c100_diag" in suites:
        diag_base = [
            "dataset.name=cifar100",
            "dataset.num_classes=100",
            f"ampere.client_rounds={cifar100_rounds}",
            "model.aux_pool_size=2",
            "model.aux_hidden_dim=256",
        ]
        for seed in seeds:
            ck = f"cifar100_dir0.5_n5_cut3_bn16_auxp2_h256_r{cifar100_rounds}_s{seed}"
            plan.append(
                RunSpec(
                    suite="r2_c100_diag",
                    tag="R2_cifar100_auxp2_ppav_ckks_packed_synth200",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=diag_base
                    + [
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=200",
                    ],
                    ckpt_key=ck,
                )
            )
            plan.append(
                RunSpec(
                    suite="r2_c100_diag",
                    tag="R2_cifar100_auxp2_ampere_plain",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=diag_base + ["aggregation.max_activations_per_client=null"],
                    ckpt_key=ck,
                )
            )

    # ------------------------------------------------------------------
    # R3: Privacy-Policy Aux Fallback under Dirichlet alpha=0.1 (k_min=3)
    # ------------------------------------------------------------------
    if "r3_fallback" in suites:
        for seed in seeds:
            ck = f"cifar10_dir0.1_n5_cut3_bn16_r10_s{seed}"
            plan.append(
                RunSpec(
                    suite="r3_fallback",
                    tag="R3_alpha0.1_strict_k3_aux_fallback",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.partition=dirichlet",
                        "dataset.dirichlet_alpha=0.1",
                        "aggregation.pack_classes=true",
                        "aggregation.min_class_contributors=3",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.suppressed_class_fallback=aux_probs",
                    ],
                    ckpt_key=ck,
                )
            )

    # ------------------------------------------------------------------
    # R4: Mask-Based Secure Aggregation (SecAgg) Baseline
    # ------------------------------------------------------------------
    if "r4_secagg" in suites:
        for seed in seeds:
            plan.append(
                RunSpec(
                    suite="r4_secagg",
                    tag="R4_cifar10_secagg_class_proto",
                    seed=seed,
                    crypto_cfg="secagg",
                    agg_cfg="class_proto",
                    overrides=["aggregation.synthetic_samples_per_prototype=50"],
                    ckpt_key=f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}",
                )
            )
            plan.append(
                RunSpec(
                    suite="r4_secagg",
                    tag="R4_cifar100_secagg_class_proto",
                    seed=seed,
                    crypto_cfg="secagg",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.name=cifar100",
                        "dataset.num_classes=100",
                        f"ampere.client_rounds={cifar100_rounds}",
                        "aggregation.synthetic_samples_per_prototype=50",
                    ],
                    ckpt_key=f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}",
                )
            )

    # ------------------------------------------------------------------
    # R5: Standalone B06 Threshold Paillier (reuses p1 Phase 1 ckpts)
    # ------------------------------------------------------------------
    if "r5_paillier" in suites and not skip_paillier:
        for seed in seeds:
            plan.append(
                RunSpec(
                    suite="r5_paillier",
                    tag="B06_paillier_class_proto",
                    seed=seed,
                    crypto_cfg="paillier",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.synthetic_samples_per_prototype=50",
                        f"crypto.paillier_num_workers={paillier_workers}",
                    ],
                    ckpt_key=f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}",
                )
            )

    # ------------------------------------------------------------------
    # F1 (High): Fresh 3-Seed End-to-End Ampere Timing (NO ckpt reuse)
    # ------------------------------------------------------------------
    if "f1_ampere_fresh" in suites:
        for seed in seeds:
            plan.append(
                RunSpec(
                    suite="f1_ampere_fresh",
                    tag="F01_ampere_e2e_fresh",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=["aggregation.max_activations_per_client=null"],
                    ckpt_key=None,
                )
            )

    # ------------------------------------------------------------------
    # F2 (High): Packed CKKS Strict Policy (k_min=3) WITHOUT Fallback
    # ------------------------------------------------------------------
    if "f2_packed_strict" in suites:
        for seed in seeds:
            plan.append(
                RunSpec(
                    suite="f2_packed_strict",
                    tag="F02_alpha0.1_strict_k3_packed_no_fallback",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.partition=dirichlet",
                        "dataset.dirichlet_alpha=0.1",
                        "aggregation.pack_classes=true",
                        "aggregation.min_class_contributors=3",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.suppressed_class_fallback=none",
                    ],
                    ckpt_key=f"cifar10_dir0.1_n5_cut3_bn16_r10_s{seed}",
                )
            )

    # ------------------------------------------------------------------
    # Tier 1: Matched-Budget Ampere & Statistical Classifier Baselines (T01-T03)
    # ------------------------------------------------------------------
    if "t1_baselines" in suites:
        for seed in seeds:
            ck10 = f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}"
            ck100 = f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}"
            # T01: Matched server workload (510 balanced real activations = 51/class)
            plan.append(
                RunSpec(
                    suite="t1_baselines",
                    tag="T01_ampere_balanced_510",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=[
                        "aggregation.concat_sampling=class_balanced",
                        "aggregation.concat_total_budget=510",
                    ],
                    ckpt_key=ck10,
                )
            )
            # T02: Communication-matched Ampere (2,427 FP32 activations ~= 9.48 MiB Packed CKKS)
            plan.append(
                RunSpec(
                    suite="t1_baselines",
                    tag="T02_ampere_comm_matched_ckks",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=[
                        "aggregation.concat_sampling=class_balanced",
                        "aggregation.concat_total_budget=2427",
                    ],
                    ckpt_key=ck10,
                )
            )
            # T02b: Communication-matched Ampere vs SecAgg (200 FP32 activations ~= 0.78 MiB)
            plan.append(
                RunSpec(
                    suite="t1_baselines",
                    tag="T02b_ampere_comm_matched_secagg",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=[
                        "aggregation.concat_sampling=class_balanced",
                        "aggregation.concat_total_budget=200",
                    ],
                    ckpt_key=ck10,
                )
            )
            # T03: Statistical classifier baselines (Gaussian NB + Linear Calibration) on CIFAR-10
            plan.append(
                RunSpec(
                    suite="t1_baselines",
                    tag="T03_cifar10_stat_gaussian_nb",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.server_classifier_mode=gaussian_nb",
                    ],
                    ckpt_key=ck10,
                )
            )
            plan.append(
                RunSpec(
                    suite="t1_baselines",
                    tag="T03b_cifar10_stat_linear_calib",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.server_classifier_mode=linear_calib",
                    ],
                    ckpt_key=ck10,
                )
            )
            # T03 on CIFAR-100
            c100_ov = [
                "dataset.name=cifar100",
                "dataset.num_classes=100",
                f"ampere.client_rounds={cifar100_rounds}",
                "aggregation.pack_classes=true",
                "aggregation.synthetic_samples_per_prototype=20",
            ]
            plan.append(
                RunSpec(
                    suite="t1_baselines",
                    tag="T03_cifar100_stat_gaussian_nb",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=c100_ov + ["ampere.server_classifier_mode=gaussian_nb"],
                    ckpt_key=ck100,
                )
            )
            plan.append(
                RunSpec(
                    suite="t1_baselines",
                    tag="T03b_cifar100_stat_linear_calib",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=c100_ov + ["ampere.server_classifier_mode=linear_calib"],
                    ckpt_key=ck100,
                )
            )

    # ------------------------------------------------------------------
    # Tier 1: Custodian Verification Ablation & Strict Policy Control (T06)
    # ------------------------------------------------------------------
    if "t1_verify_ablation" in suites:
        for seed in seeds:
            ck10 = f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}"
            plan.append(
                RunSpec(
                    suite="t1_verify_ablation",
                    tag="T06_ablation_packed_verify_on",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "shamir.verify_aggregate=true",
                    ],
                    ckpt_key=ck10,
                )
            )
            plan.append(
                RunSpec(
                    suite="t1_verify_ablation",
                    tag="T06_ablation_packed_verify_off",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "shamir.verify_aggregate=false",
                    ],
                    ckpt_key=ck10,
                )
            )
            plan.append(
                RunSpec(
                    suite="t1_verify_ablation",
                    tag="T06_alpha0.1_strict_k3_n10_rho08_fallback",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.partition=dirichlet",
                        "dataset.dirichlet_alpha=0.1",
                        "aggregation.pack_classes=true",
                        "aggregation.min_class_contributors=3",
                        "aggregation.min_class_samples=10",
                        "aggregation.max_client_class_share=0.8",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.suppressed_class_fallback=aux_probs",
                    ],
                    ckpt_key=f"cifar10_dir0.1_n5_cut3_bn16_r10_s{seed}",
                )
            )

    # ------------------------------------------------------------------
    # Tier 2a: Seed-42 Shrinkage Sweep (lambda in {0.0, 0.05, 0.1})
    # Note: Run scripts/select_cov_shrinkage.py first for leak-free val selection.
    # ------------------------------------------------------------------
    if "t2_cov_shrinkage" in suites:
        s42 = seeds[0]
        for lam in (0.0, 0.05, 0.1):
            lam_tag = str(lam).replace(".", "p")
            plan.append(
                RunSpec(
                    suite="t2_cov_shrinkage",
                    tag=f"T08_shrink_cifar10_lam{lam_tag}",
                    seed=s42,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.covariance_mode=channel_shared",
                        f"aggregation.covariance_shrinkage={lam}",
                        "aggregation.synthetic_samples_per_prototype=50",
                    ],
                    ckpt_key=f"cifar10_dir0.5_n5_cut3_bn16_r10_s{s42}",
                )
            )
            plan.append(
                RunSpec(
                    suite="t2_cov_shrinkage",
                    tag=f"T09_shrink_cifar100_lam{lam_tag}",
                    seed=s42,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.name=cifar100",
                        "dataset.num_classes=100",
                        f"ampere.client_rounds={cifar100_rounds}",
                        "aggregation.pack_classes=true",
                        "aggregation.covariance_mode=channel_shared",
                        f"aggregation.covariance_shrinkage={lam}",
                        "aggregation.synthetic_samples_per_prototype=20",
                    ],
                    ckpt_key=f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{s42}",
                )
            )

    # ------------------------------------------------------------------
    # Tier 2b: Shared Channel Covariance (T08, T09, T10)
    # ------------------------------------------------------------------
    if "t2_covariance" in suites:
        for seed in seeds:
            # T08: CIFAR-10 dir0.5 channel covariance
            plan.append(
                RunSpec(
                    suite="t2_covariance",
                    tag="T08_cifar10_channel_cov",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.covariance_mode=channel_shared",
                        f"aggregation.covariance_shrinkage={cov_shrinkage}",
                        "aggregation.synthetic_samples_per_prototype=50",
                    ],
                    ckpt_key=f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}",
                )
            )
            # T09: CIFAR-100 dir0.5 channel covariance (synth=20 matched to R1 + synth=200)
            c100_cov_base = [
                "dataset.name=cifar100",
                "dataset.num_classes=100",
                f"ampere.client_rounds={cifar100_rounds}",
                "aggregation.pack_classes=true",
                "aggregation.covariance_mode=channel_shared",
                f"aggregation.covariance_shrinkage={cov_shrinkage}",
            ]
            plan.append(
                RunSpec(
                    suite="t2_covariance",
                    tag="T09_cifar100_channel_cov",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=c100_cov_base + ["aggregation.synthetic_samples_per_prototype=20"],
                    ckpt_key=f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}",
                )
            )
            plan.append(
                RunSpec(
                    suite="t2_covariance",
                    tag="T09b_cifar100_channel_cov_synth200",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=c100_cov_base + ["aggregation.synthetic_samples_per_prototype=200"],
                    ckpt_key=f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}",
                )
            )
            # T10: Severe non-IID (alpha=0.1) channel covariance (permissive control + strict fallback)
            plan.append(
                RunSpec(
                    suite="t2_covariance",
                    tag="T10_alpha0.1_channel_cov",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.partition=dirichlet",
                        "dataset.dirichlet_alpha=0.1",
                        "aggregation.pack_classes=true",
                        "aggregation.covariance_mode=channel_shared",
                        f"aggregation.covariance_shrinkage={cov_shrinkage}",
                        "aggregation.synthetic_samples_per_prototype=50",
                    ],
                    ckpt_key=f"cifar10_dir0.1_n5_cut3_bn16_r10_s{seed}",
                )
            )
            plan.append(
                RunSpec(
                    suite="t2_covariance",
                    tag="T10b_alpha0.1_channel_cov_strict_fallback",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.partition=dirichlet",
                        "dataset.dirichlet_alpha=0.1",
                        "aggregation.pack_classes=true",
                        "aggregation.covariance_mode=channel_shared",
                        f"aggregation.covariance_shrinkage={cov_shrinkage}",
                        "aggregation.min_class_contributors=3",
                        "aggregation.min_class_samples=10",
                        "aggregation.max_client_class_share=0.8",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.suppressed_class_fallback=aux_probs",
                    ],
                    ckpt_key=f"cifar10_dir0.1_n5_cut3_bn16_r10_s{seed}",
                )
            )

    # ------------------------------------------------------------------
    # Tier 3 (OPTIONAL & SEPARATE): MobileNetV2 Backbone Generalization (CIFAR-10 & CIFAR-100)
    # ------------------------------------------------------------------
    if "t3_mobilenet" in suites:
        for seed in seeds:
            ck_mb10 = f"cifar10_dir0.5_n5_mobilenetv2_cut3_bn16_r10_s{seed}"
            mb_base = ["model.backbone=mobilenet_v2", "model.cut_layer=3", "model.bottleneck_channels=16"]
            plan.append(
                RunSpec(
                    suite="t3_mobilenet",
                    tag="T13_mobilenetv2_ppav_ckks_packed",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=mb_base
                    + [
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                    ],
                    ckpt_key=ck_mb10,
                )
            )
            plan.append(
                RunSpec(
                    suite="t3_mobilenet",
                    tag="T13c_mobilenetv2_cifar10_ppav_linear",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=mb_base
                    + [
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.server_classifier_mode=linear_calib",
                    ],
                    ckpt_key=ck_mb10,
                )
            )
            plan.append(
                RunSpec(
                    suite="t3_mobilenet",
                    tag="T12_mobilenetv2_ampere_plain",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=mb_base + ["aggregation.max_activations_per_client=null"],
                    ckpt_key=ck_mb10,
                )
            )
            # MobileNetV2 on CIFAR-100
            ck_mb100 = f"cifar100_dir0.5_n5_mobilenetv2_cut3_bn16_r{cifar100_rounds}_s{seed}"
            mb100_base = mb_base + [
                "dataset.name=cifar100",
                "dataset.num_classes=100",
                f"ampere.client_rounds={cifar100_rounds}",
            ]
            plan.append(
                RunSpec(
                    suite="t3_mobilenet",
                    tag="T13_mobilenetv2_cifar100_ppav_ckks_packed",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=mb100_base
                    + [
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=20",
                    ],
                    ckpt_key=ck_mb100,
                )
            )
            plan.append(
                RunSpec(
                    suite="t3_mobilenet",
                    tag="T13c_mobilenetv2_cifar100_ppav_linear",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=mb100_base
                    + [
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=20",
                        "ampere.server_classifier_mode=linear_calib",
                    ],
                    ckpt_key=ck_mb100,
                )
            )
            plan.append(
                RunSpec(
                    suite="t3_mobilenet",
                    tag="T12_mobilenetv2_cifar100_ampere_plain",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=mb100_base + ["aggregation.max_activations_per_client=null"],
                    ckpt_key=ck_mb100,
                )
            )

    # ------------------------------------------------------------------
    # WP1: Policy-Aware Adaptive Prediction Fusion (Fixed, Confidence, Class-Specific)
    # ------------------------------------------------------------------
    if "wp1_fusion" in suites:
        for seed in seeds:
            ck10 = f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}"
            ck100 = f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}"
            ck01 = f"cifar10_dir0.1_n5_cut3_bn16_r10_s{seed}"

            for f_mode in ("fixed", "confidence", "class_specific"):
                # CIFAR-10 (deep_tail + verified packed CKKS)
                plan.append(
                    RunSpec(
                        suite="wp1_fusion",
                        tag=f"WP1_cifar10_fusion_{f_mode}",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=[
                            "aggregation.pack_classes=true",
                            "aggregation.synthetic_samples_per_prototype=50",
                            "ampere.server_classifier_mode=deep_tail",
                            f"ampere.prediction_fusion_mode={f_mode}",
                            "ampere.suppressed_class_fallback=aux_probs",
                        ],
                        ckpt_key=ck10,
                    )
                )
                # CIFAR-100 (linear_calib + verified packed CKKS)
                plan.append(
                    RunSpec(
                        suite="wp1_fusion",
                        tag=f"WP1_cifar100_fusion_{f_mode}",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=[
                            "dataset.name=cifar100",
                            "dataset.num_classes=100",
                            f"ampere.client_rounds={cifar100_rounds}",
                            "aggregation.pack_classes=true",
                            "aggregation.synthetic_samples_per_prototype=20",
                            "ampere.server_classifier_mode=linear_calib",
                            f"ampere.prediction_fusion_mode={f_mode}",
                            "ampere.suppressed_class_fallback=aux_probs",
                        ],
                        ckpt_key=ck100,
                    )
                )

            # Severe non-IID alpha=0.1: permissive & extended strict policy with confidence fusion
            plan.append(
                RunSpec(
                    suite="wp1_fusion",
                    tag="WP1_alpha0.1_fusion_confidence",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.partition=dirichlet",
                        "dataset.dirichlet_alpha=0.1",
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.prediction_fusion_mode=confidence",
                        "ampere.suppressed_class_fallback=aux_probs",
                    ],
                    ckpt_key=ck01,
                )
            )
            plan.append(
                RunSpec(
                    suite="wp1_fusion",
                    tag="WP1_alpha0.1_strict_ext_fusion_confidence",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.partition=dirichlet",
                        "dataset.dirichlet_alpha=0.1",
                        "aggregation.pack_classes=true",
                        "aggregation.min_class_contributors=3",
                        "aggregation.min_class_samples=10",
                        "aggregation.max_client_class_share=0.8",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.prediction_fusion_mode=confidence",
                        "ampere.suppressed_class_fallback=aux_probs",
                    ],
                    ckpt_key=ck01,
                )
            )

    # ------------------------------------------------------------------
    # WP2: Better Statistical & Lightweight Classifiers (LDA, QDA, MLP, Aux-KD)
    # ------------------------------------------------------------------
    if "wp2_classifiers" in suites:
        clf_specs = [
            ("lda", "lda", "diagonal"),
            ("qda", "qda", "channel_shared"),
            ("mlp", "mlp_calib", "diagonal"),
            ("aux_kd_deep", "aux_kd_deep", "diagonal"),
            ("aux_kd_linear", "aux_kd_linear", "diagonal"),
        ]
        for seed in seeds:
            ck10 = f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}"
            ck100 = f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}"
            for short_name, clf_mode, cov_m in clf_specs:
                plan.append(
                    RunSpec(
                        suite="wp2_classifiers",
                        tag=f"WP2_cifar10_{short_name}",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=[
                            "aggregation.pack_classes=true",
                            f"aggregation.covariance_mode={cov_m}",
                            f"aggregation.covariance_shrinkage={cov_shrinkage}",
                            "aggregation.synthetic_samples_per_prototype=50",
                            f"ampere.server_classifier_mode={clf_mode}",
                        ],
                        ckpt_key=ck10,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="wp2_classifiers",
                        tag=f"WP2_cifar100_{short_name}",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=[
                            "dataset.name=cifar100",
                            "dataset.num_classes=100",
                            f"ampere.client_rounds={cifar100_rounds}",
                            "aggregation.pack_classes=true",
                            f"aggregation.covariance_mode={cov_m}",
                            f"aggregation.covariance_shrinkage={cov_shrinkage}",
                            "aggregation.synthetic_samples_per_prototype=20",
                            f"ampere.server_classifier_mode={clf_mode}",
                        ],
                        ckpt_key=ck100,
                    )
                )

    # ------------------------------------------------------------------
    # WP3: Definitive Protected Deployments & Contributor Constraint Ablations
    # ------------------------------------------------------------------
    if "wp3_deployments" in suites:
        for seed in seeds:
            ck10 = f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}"
            ck100 = f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}"
            ck01 = f"cifar10_dir0.1_n5_cut3_bn16_r10_s{seed}"

            # 1. CIFAR-10 SecAgg + Linear Classifier (PPAV-Efficient)
            plan.append(
                RunSpec(
                    suite="wp3_deployments",
                    tag="WP3_cifar10_secagg_linear",
                    seed=seed,
                    crypto_cfg="secagg",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.server_classifier_mode=linear_calib",
                    ],
                    ckpt_key=ck10,
                )
            )
            # 2. CIFAR-100 SecAgg + Linear Classifier (PPAV-Efficient)
            plan.append(
                RunSpec(
                    suite="wp3_deployments",
                    tag="WP3_cifar100_secagg_linear",
                    seed=seed,
                    crypto_cfg="secagg",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.name=cifar100",
                        "dataset.num_classes=100",
                        f"ampere.client_rounds={cifar100_rounds}",
                        "aggregation.synthetic_samples_per_prototype=20",
                        "ampere.server_classifier_mode=linear_calib",
                    ],
                    ckpt_key=ck100,
                )
            )
            # 3. Verified Packed CKKS with extended strict policy at alpha=0.5 (PPAV-Verified)
            plan.append(
                RunSpec(
                    suite="wp3_deployments",
                    tag="WP3_cifar10_alpha0.5_verified_strict_fallback",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.min_class_contributors=3",
                        "aggregation.min_class_samples=10",
                        "aggregation.max_client_class_share=0.8",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.suppressed_class_fallback=aux_probs",
                    ],
                    ckpt_key=ck10,
                )
            )
            # 4. Individual contributor constraint ablations at alpha=0.1
            constraint_ablations = [
                ("only_kmin3", 3, 1, 1.0),
                ("only_nmin10", 1, 10, 1.0),
                ("only_rho08", 1, 1, 0.8),
                ("kmin3_nmin10", 3, 10, 1.0),
            ]
            for ab_name, k_min, n_min, rho_max in constraint_ablations:
                plan.append(
                    RunSpec(
                        suite="wp3_deployments",
                        tag=f"WP3_ablation_alpha0.1_{ab_name}",
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=[
                            "dataset.partition=dirichlet",
                            "dataset.dirichlet_alpha=0.1",
                            "aggregation.pack_classes=true",
                            f"aggregation.min_class_contributors={k_min}",
                            f"aggregation.min_class_samples={n_min}",
                            f"aggregation.max_client_class_share={rho_max}",
                            "aggregation.synthetic_samples_per_prototype=50",
                            "ampere.suppressed_class_fallback=aux_probs",
                        ],
                        ckpt_key=ck01,
                    )
                )

    # ------------------------------------------------------------------
    # WP6: Multi-Seed Statistical Reliability (10 seeds for matched 0.781 MiB, 5 for key configs)
    # ------------------------------------------------------------------
    if "wp6_multiseed" in suites:
        seeds_10 = list(seeds)
        seeds_5 = list(seeds[:5])
        for seed in seeds_10:
            ck10 = f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}"
            # Matched 0.781 MiB budget comparison across all provided seeds (e.g., 10 seeds)
            plan.append(
                RunSpec(
                    suite="wp6_multiseed",
                    tag="R4_cifar10_secagg_class_proto",
                    seed=seed,
                    crypto_cfg="secagg",
                    agg_cfg="class_proto",
                    overrides=["aggregation.synthetic_samples_per_prototype=50"],
                    ckpt_key=ck10,
                )
            )
            plan.append(
                RunSpec(
                    suite="wp6_multiseed",
                    tag="T02b_ampere_comm_matched_secagg",
                    seed=seed,
                    crypto_cfg="none",
                    agg_cfg="concat",
                    overrides=[
                        "aggregation.concat_sampling=class_balanced",
                        "aggregation.concat_total_budget=200",
                    ],
                    ckpt_key=ck10,
                )
            )
            plan.append(
                RunSpec(
                    suite="wp6_multiseed",
                    tag="WP3_cifar10_secagg_linear",
                    seed=seed,
                    crypto_cfg="secagg",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.server_classifier_mode=linear_calib",
                    ],
                    ckpt_key=ck10,
                )
            )
        for seed in seeds_5:
            ck10 = f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}"
            ck100 = f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}"
            plan.append(
                RunSpec(
                    suite="wp6_multiseed",
                    tag="T06_ablation_packed_verify_on",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "shamir.verify_aggregate=true",
                    ],
                    ckpt_key=ck10,
                )
            )
            plan.append(
                RunSpec(
                    suite="wp6_multiseed",
                    tag="WP1_cifar10_fusion_confidence",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.prediction_fusion_mode=confidence",
                        "ampere.suppressed_class_fallback=aux_probs",
                    ],
                    ckpt_key=ck10,
                )
            )
            plan.append(
                RunSpec(
                    suite="wp6_multiseed",
                    tag="WP3_cifar10_alpha0.5_verified_strict_fallback",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "aggregation.pack_classes=true",
                        "aggregation.min_class_contributors=3",
                        "aggregation.min_class_samples=10",
                        "aggregation.max_client_class_share=0.8",
                        "aggregation.synthetic_samples_per_prototype=50",
                        "ampere.suppressed_class_fallback=aux_probs",
                    ],
                    ckpt_key=ck10,
                )
            )
            plan.append(
                RunSpec(
                    suite="wp6_multiseed",
                    tag="WP3_cifar100_secagg_linear",
                    seed=seed,
                    crypto_cfg="secagg",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.name=cifar100",
                        "dataset.num_classes=100",
                        f"ampere.client_rounds={cifar100_rounds}",
                        "aggregation.synthetic_samples_per_prototype=20",
                        "ampere.server_classifier_mode=linear_calib",
                    ],
                    ckpt_key=ck100,
                )
            )
            plan.append(
                RunSpec(
                    suite="wp6_multiseed",
                    tag="T03b_cifar100_stat_linear_calib",
                    seed=seed,
                    crypto_cfg="ckks",
                    agg_cfg="class_proto",
                    overrides=[
                        "dataset.name=cifar100",
                        "dataset.num_classes=100",
                        f"ampere.client_rounds={cifar100_rounds}",
                        "aggregation.pack_classes=true",
                        "aggregation.synthetic_samples_per_prototype=20",
                        "ampere.server_classifier_mode=linear_calib",
                    ],
                    ckpt_key=ck100,
                )
            )

    # ------------------------------------------------------------------
    # 4-Dataset x 5-Seed Main Benchmark Suite (CIFAR-10, CIFAR-100, GTSRB, EuroSAT)
    # Reuses existing CIFAR-10/CIFAR-100 tags so seeds 42-44 skip automatically!
    # ------------------------------------------------------------------
    if "main_4ds_5seed" in suites:
        ds_specs = [
            {
                "name": "cifar10",
                "num_classes": 10,
                "rounds": 10,
                "synth": 50,
                "work_budget": 510,
                "secagg_budget": 200,
                "ckks_budget": 2427,
                "enhanced_clf": "deep_tail",
                "tags": {
                    "fedavg": "B02_fedavg_full_resnet18",
                    "ampere_full": "B03_ampere_plain_concat",
                    "ampere_work": "T01_ampere_balanced_510",
                    "ampere_secagg": "T02b_ampere_comm_matched_secagg",
                    "ampere_ckks": "T02_ampere_comm_matched_ckks",
                    "plain_proto": "B04_plain_class_proto",
                    "ppav_secagg": "R4_cifar10_secagg_class_proto",
                    "ppav_secagg_lin": "WP3_cifar10_secagg_linear",
                    "ppav_ckks_ver": "T06_ablation_packed_verify_on",
                    "ppav_enhanced": "WP1_cifar10_fusion_confidence",
                },
            },
            {
                "name": "cifar100",
                "num_classes": 100,
                "rounds": cifar100_rounds,
                "synth": 20,
                "work_budget": 2100,
                "secagg_budget": 2000,
                "ckks_budget": 20225,
                "enhanced_clf": "linear_calib",
                "tags": {
                    "fedavg": "D1_cifar100_fedavg",
                    "ampere_full": "D1_cifar100_ampere_plain",
                    "ampere_work": "M4_cifar100_ampere_workload_matched",
                    "ampere_secagg": "M4_cifar100_ampere_secagg_matched",
                    "ampere_ckks": "M4_cifar100_ampere_ckks_matched",
                    "plain_proto": "D1_cifar100_plain_proto",
                    "ppav_secagg": "R4_cifar100_secagg_class_proto",
                    "ppav_secagg_lin": "WP3_cifar100_secagg_linear",
                    "ppav_ckks_ver": "M4_cifar100_ppav_ckks_verified",
                    "ppav_enhanced": "WP1_cifar100_fusion_confidence",
                },
            },
            {
                "name": "gtsrb",
                "num_classes": 43,
                "rounds": 10,
                "synth": 30,
                "work_budget": 1333,
                "secagg_budget": 860,
                "ckks_budget": 8899,
                "enhanced_clf": "linear_calib",
                "tags": {
                    "fedavg": "M4_gtsrb_fedavg",
                    "ampere_full": "M4_gtsrb_ampere_full",
                    "ampere_work": "M4_gtsrb_ampere_workload_matched",
                    "ampere_secagg": "M4_gtsrb_ampere_secagg_matched",
                    "ampere_ckks": "M4_gtsrb_ampere_ckks_matched",
                    "plain_proto": "M4_gtsrb_plain_proto",
                    "ppav_secagg": "M4_gtsrb_ppav_secagg",
                    "ppav_secagg_lin": "M4_gtsrb_ppav_secagg_linear",
                    "ppav_ckks_ver": "M4_gtsrb_ppav_ckks_verified",
                    "ppav_enhanced": "M4_gtsrb_ppav_enhanced_fusion",
                },
            },
            {
                "name": "eurosat",
                "num_classes": 10,
                "rounds": 10,
                "synth": 50,
                "work_budget": 510,
                "secagg_budget": 200,
                "ckks_budget": 2427,
                "enhanced_clf": "deep_tail",
                "tags": {
                    "fedavg": "M4_eurosat_fedavg",
                    "ampere_full": "M4_eurosat_ampere_full",
                    "ampere_work": "M4_eurosat_ampere_workload_matched",
                    "ampere_secagg": "M4_eurosat_ampere_secagg_matched",
                    "ampere_ckks": "M4_eurosat_ampere_ckks_matched",
                    "plain_proto": "M4_eurosat_plain_proto",
                    "ppav_secagg": "M4_eurosat_ppav_secagg",
                    "ppav_secagg_lin": "M4_eurosat_ppav_secagg_linear",
                    "ppav_ckks_ver": "M4_eurosat_ppav_ckks_verified",
                    "ppav_enhanced": "M4_eurosat_ppav_enhanced_fusion",
                },
            },
        ]

        for ds in ds_specs:
            ds_name = str(ds["name"])
            ds_base = [
                f"dataset.name={ds_name}",
                f"dataset.num_classes={ds['num_classes']}",
                f"ampere.client_rounds={ds['rounds']}",
            ]
            tags = ds["tags"]
            for seed in seeds:
                ck = f"{ds_name}_dir0.5_n5_cut3_bn16_r{ds['rounds']}_s{seed}"
                # Run PPAV-CKKS-Verified first so it creates/reuses the canonical Phase 1 checkpoint
                # (Auxiliary classifier metrics are automatically recorded from this shared ckpt!)
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["ppav_ckks_ver"],
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=ds_base
                        + [
                            "aggregation.pack_classes=true",
                            f"aggregation.synthetic_samples_per_prototype={ds['synth']}",
                            "shamir.verify_aggregate=true",
                            "ampere.suppressed_class_fallback=aux_probs",
                        ],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["ppav_enhanced"],
                        seed=seed,
                        crypto_cfg="ckks",
                        agg_cfg="class_proto",
                        overrides=ds_base
                        + [
                            "aggregation.pack_classes=true",
                            f"aggregation.synthetic_samples_per_prototype={ds['synth']}",
                            "shamir.verify_aggregate=true",
                            f"ampere.server_classifier_mode={ds['enhanced_clf']}",
                            "ampere.prediction_fusion_mode=confidence",
                            "ampere.suppressed_class_fallback=aux_probs",
                        ],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["ppav_secagg"],
                        seed=seed,
                        crypto_cfg="secagg",
                        agg_cfg="class_proto",
                        overrides=ds_base
                        + [f"aggregation.synthetic_samples_per_prototype={ds['synth']}"],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["ppav_secagg_lin"],
                        seed=seed,
                        crypto_cfg="secagg",
                        agg_cfg="class_proto",
                        overrides=ds_base
                        + [
                            f"aggregation.synthetic_samples_per_prototype={ds['synth']}",
                            "ampere.server_classifier_mode=linear_calib",
                        ],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["plain_proto"],
                        seed=seed,
                        crypto_cfg="none",
                        agg_cfg="class_proto",
                        overrides=ds_base
                        + [f"aggregation.synthetic_samples_per_prototype={ds['synth']}"],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["ampere_full"],
                        seed=seed,
                        crypto_cfg="none",
                        agg_cfg="concat",
                        overrides=ds_base + ["aggregation.max_activations_per_client=null"],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["ampere_work"],
                        seed=seed,
                        crypto_cfg="none",
                        agg_cfg="concat",
                        overrides=ds_base
                        + [
                            "aggregation.concat_sampling=class_balanced",
                            f"aggregation.concat_total_budget={ds['work_budget']}",
                        ],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["ampere_secagg"],
                        seed=seed,
                        crypto_cfg="none",
                        agg_cfg="concat",
                        overrides=ds_base
                        + [
                            "aggregation.concat_sampling=class_balanced",
                            f"aggregation.concat_total_budget={ds['secagg_budget']}",
                        ],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["ampere_ckks"],
                        seed=seed,
                        crypto_cfg="none",
                        agg_cfg="concat",
                        overrides=ds_base
                        + [
                            "aggregation.concat_sampling=class_balanced",
                            f"aggregation.concat_total_budget={ds['ckks_budget']}",
                        ],
                        ckpt_key=ck,
                    )
                )
                plan.append(
                    RunSpec(
                        suite="main_4ds_5seed",
                        tag=tags["fedavg"],
                        seed=seed,
                        crypto_cfg=None,
                        agg_cfg=None,
                        overrides=ds_base + ["training_mode=fedavg"],
                        ckpt_key=None,
                    )
                )

    # ------------------------------------------------------------------
    # Statistical Classifiers Across New Datasets (GTSRB & EuroSAT, 5 seeds)
    # ------------------------------------------------------------------
    if "main_4ds_stat_clf" in suites:
        new_ds_list = [
            ("gtsrb", 43, 10, 30),
            ("eurosat", 10, 10, 50),
        ]
        stat_modes = [
            ("gaussian_nb", "gaussian_nb"),
            ("lda", "lda"),
            ("linear", "linear_calib"),
            ("mlp", "mlp_calib"),
            ("aux_kd_linear", "aux_kd_linear"),
        ]
        for ds_name, n_cls, rounds, synth in new_ds_list:
            ds_base = [
                f"dataset.name={ds_name}",
                f"dataset.num_classes={n_cls}",
                f"ampere.client_rounds={rounds}",
                "aggregation.pack_classes=true",
                f"aggregation.synthetic_samples_per_prototype={synth}",
            ]
            for seed in seeds:
                ck = f"{ds_name}_dir0.5_n5_cut3_bn16_r{rounds}_s{seed}"
                for short_m, clf_mode in stat_modes:
                    plan.append(
                        RunSpec(
                            suite="main_4ds_stat_clf",
                            tag=f"M4_{ds_name}_stat_{short_m}",
                            seed=seed,
                            crypto_cfg="ckks",
                            agg_cfg="class_proto",
                            overrides=ds_base + [f"ampere.server_classifier_mode={clf_mode}"],
                            ckpt_key=ck,
                        )
                    )

    return plan


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the controlled IEEE SMC 2027 PPAV experiment suites with checkpoint reuse."
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["p1", "e1", "p2", "p3", "e2", "p4"],
        choices=[
            "p1",
            "p2",
            "p3",
            "p4",
            "e1",
            "e2",
            "r1_pack",
            "r2_c100_synth",
            "r2_c100_diag",
            "r3_fallback",
            "r4_secagg",
            "r5_paillier",
            "r6_privacy_multi",
            "f1_ampere_fresh",
            "f2_packed_strict",
            "f1_privacy_whitebox",
            "t1_baselines",
            "t1_verify_ablation",
            "t1_privacy_complete",
            "t2_cov_shrinkage",
            "t2_covariance",
            "t2_privacy_cov",
            "t3_mobilenet",
            "wp1_fusion",
            "wp2_classifiers",
            "wp3_deployments",
            "wp6_multiseed",
            "main_4ds_5seed",
            "main_4ds_stat_clf",
            "privacy_eurosat",
        ],
        help="Experiment suites to run (t3_mobilenet is optional and separate from core tiers).",
    )
    parser.add_argument(
        "--cov-shrinkage",
        type=float,
        default=0.05,
        help="Channel covariance shrinkage lambda for t2_covariance & t2_privacy_cov (default: 0.05).",
    )
    parser.add_argument(
        "--base-configs",
        nargs="+",
        default=["configs/base.yaml", "configs/paper_smc2027.yaml"],
        help="Base YAML config files (add configs/dual_gpu.yaml on Kaggle T4 x2).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/paper_smc2027",
        help="Root directory for run artifacts, summary.csv, and Phase 1 checkpoints.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Independent random seeds (default: 42 43 44).",
    )
    parser.add_argument(
        "--paillier-workers",
        type=int,
        default=8,
        help="Multiprocessing workers for Paillier threshold decryption (default: 8).",
    )
    parser.add_argument(
        "--skip-paillier",
        action="store_true",
        help="Skip B06 Paillier runs (useful to run fast GPU suites first).",
    )
    parser.add_argument(
        "--skip-ckks",
        action="store_true",
        help="Skip CKKS runs (useful on Python 3.13 / offline GPU hosts without tenseal; still saves Phase 1 checkpoints for reuse).",
    )
    parser.add_argument(
        "--only-datasets",
        nargs="+",
        default=None,
        choices=["cifar10", "cifar100", "gtsrb", "eurosat"],
        help="Optional dataset filter to split work across multiple GPU hosts.",
    )
    parser.add_argument(
        "--include-fedavg-noniid",
        action="store_true",
        help="Also run FedAvg on alpha=0.1 and IID in suite p2.",
    )
    parser.add_argument(
        "--cifar100-rounds",
        type=int,
        default=10,
        help="Phase 1 client rounds for CIFAR-100 (default: 10; try 15 if needed after pilot).",
    )
    parser.add_argument(
        "--cifar100-pilot",
        action="store_true",
        help="Run only the first seed for CIFAR-100 as a quick convergence/sizing pilot.",
    )
    parser.add_argument(
        "--privacy-decoder-epochs",
        type=int,
        default=25,
        help="Decoder training epochs for suite p4 privacy evaluation (default: 25).",
    )
    parser.add_argument(
        "--privacy-refine-steps",
        type=int,
        default=0,
        help="Optional white-box refinement steps for suite p4 (default: 0).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run experiments even if (experiment_tag, seed) already exists in output-dir.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned runs and checkpoint reuse map without executing.",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Extra dot-notation overrides applied to every run.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    completed = set() if args.no_resume else _discover_completed(out_dir)

    plan = build_experiment_plan(
        suites=args.suites,
        seeds=args.seeds,
        paillier_workers=args.paillier_workers,
        skip_paillier=args.skip_paillier,
        include_fedavg_noniid=args.include_fedavg_noniid,
        cifar100_rounds=args.cifar100_rounds,
        cifar100_pilot=args.cifar100_pilot,
        cov_shrinkage=args.cov_shrinkage,
    )

    if args.skip_ckks:
        plan = [spec for spec in plan if spec.crypto_cfg != "ckks"]

    if args.only_datasets:
        allowed_ds = set(args.only_datasets)

        def _spec_dataset(spec: RunSpec) -> str:
            for ov in spec.overrides:
                if ov.startswith("dataset.name="):
                    return ov.split("=", 1)[1].strip().lower()
            return "cifar10"

        plan = [spec for spec in plan if _spec_dataset(spec) in allowed_ds]

    unique_ckpts = {r.ckpt_key for r in plan if r.ckpt_key is not None}
    print("=" * 78)
    print(f"PPAV IEEE SMC 2027 SUITE | suites={args.suites} | seeds={args.seeds}")
    print(
        f"Planned training runs: {len(plan)} | Unique Phase 1 checkpoints: {len(unique_ckpts)} | "
        f"Already completed: {len(completed)}"
    )
    print("=" * 78)

    for idx, spec in enumerate(plan, start=1):
        already_done = (spec.tag, spec.seed) in completed
        status = "SKIP (done)" if already_done else "RUN"
        ckpt_info = f"ckpt={spec.ckpt_key}" if spec.ckpt_key else "full-model"
        print(
            f"[{idx:02d}/{len(plan):02d}] [{status}] suite={spec.suite} | "
            f"tag={spec.tag} | seed={spec.seed} | {ckpt_info}"
        )
        if args.dry_run or already_done:
            continue

        cfg_paths: list[Path] = [Path(p) for p in args.base_configs]
        if spec.crypto_cfg is not None:
            cfg_paths.append(Path(f"configs/crypto/{spec.crypto_cfg}.yaml"))
        if spec.agg_cfg is not None:
            cfg_paths.append(Path(f"configs/aggregation/{spec.agg_cfg}.yaml"))

        overrides = [
            f"seed={spec.seed}",
            f"output_dir={out_dir.as_posix()}",
            f"experiment_tag={spec.tag}",
            *spec.overrides,
        ]
        if spec.ckpt_key is not None:
            ck_file = _ckpt_path(out_dir, spec.ckpt_key)
            overrides.append(f"phase1_checkpoint_save={ck_file.as_posix()}")
            overrides.append(f"phase1_checkpoint_load={ck_file.as_posix()}")
        overrides.extend(args.override)

        cfg = load_config(cfg_paths, overrides=overrides)
        orchestrator = AmpereSFLOrchestrator(cfg)
        try:
            orchestrator.run(save_outputs=True)
            completed.add((spec.tag, spec.seed))
        except PolicyViolationError as exc:
            if cfg.aggregation.min_class_contributors > 1:
                print(
                    f"[WARN] {spec.tag} (seed={spec.seed}) blocked by strict per-class policy: {exc}",
                    flush=True,
                )
            else:
                raise

    # ------------------------------------------------------------------
    # Priority 4 / R6 / F1 / T04-T05 / T11 / EuroSAT: Privacy & Feature Inversion
    # ------------------------------------------------------------------
    privacy_modes: list[tuple[str, str, int, list[int], int, str]] = []
    if not args.skip_ckks:
        if "p4" in args.suites:
            privacy_modes.append(("single", "cifar10", 10, [args.seeds[0]], args.privacy_refine_steps, "diagonal"))
        if "r6_privacy_multi" in args.suites:
            privacy_modes.append(("multi", "cifar10", 10, list(args.seeds), args.privacy_refine_steps, "diagonal"))
        if "f1_privacy_whitebox" in args.suites:
            wb_steps = args.privacy_refine_steps if args.privacy_refine_steps > 0 else 50
            privacy_modes.append(("whitebox", "cifar10", 10, list(args.seeds), wb_steps, "diagonal"))
        if "t1_privacy_complete" in args.suites:
            wb_steps = args.privacy_refine_steps if args.privacy_refine_steps > 0 else 50
            privacy_modes.append(("complete_diag", "cifar10", 10, list(args.seeds), wb_steps, "diagonal"))
        if "t2_privacy_cov" in args.suites:
            wb_steps = args.privacy_refine_steps if args.privacy_refine_steps > 0 else 50
            privacy_modes.append(("complete_cov", "cifar10", 10, list(args.seeds), wb_steps, "channel_shared"))
        if "privacy_eurosat" in args.suites:
            wb_steps = args.privacy_refine_steps if args.privacy_refine_steps > 0 else 50
            privacy_modes.append(("eurosat_diag", "eurosat", 10, list(args.seeds), wb_steps, "diagonal"))

    for mode_name, priv_ds, priv_ncls, priv_seeds, refine_steps, cov_mode in privacy_modes:
        per_seed_reports: list[dict[str, Any]] = []
        for priv_seed in priv_seeds:
            if mode_name == "single":
                priv_json = out_dir / "privacy_eval.json"
                priv_fig = out_dir / "privacy_reconstructions.png"
            elif mode_name == "whitebox":
                priv_json = out_dir / f"privacy_eval_whitebox_s{priv_seed}.json"
                priv_fig = out_dir / f"privacy_reconstructions_whitebox_s{priv_seed}.png"
            elif mode_name == "complete_diag":
                priv_json = out_dir / f"privacy_eval_complete_diag_s{priv_seed}.json"
                priv_fig = out_dir / f"privacy_reconstructions_complete_diag_s{priv_seed}.png"
            elif mode_name == "complete_cov":
                priv_json = out_dir / f"privacy_eval_complete_cov_s{priv_seed}.json"
                priv_fig = out_dir / f"privacy_reconstructions_complete_cov_s{priv_seed}.png"
            elif mode_name == "eurosat_diag":
                priv_json = out_dir / f"privacy_eval_eurosat_s{priv_seed}.json"
                priv_fig = out_dir / f"privacy_reconstructions_eurosat_s{priv_seed}.png"
            else:
                priv_json = out_dir / f"privacy_eval_s{priv_seed}.json"
                priv_fig = out_dir / f"privacy_reconstructions_s{priv_seed}.png"

            p1_ckpt = _ckpt_path(out_dir, f"{priv_ds}_dir0.5_n5_cut3_bn16_r10_s{priv_seed}")
            if args.dry_run:
                print(
                    f"[P4-{mode_name}] Would run privacy evaluation (ds={priv_ds}, seed={priv_seed}, "
                    f"cov={cov_mode}, refine_steps={refine_steps}) using {p1_ckpt} -> {priv_json}"
                )
                continue
            if not args.no_resume and priv_json.exists():
                print(f"[P4-{mode_name}] SKIP (done): {priv_json} already exists.")
                with priv_json.open("r", encoding="utf-8") as fh:
                    per_seed_reports.append(json.load(fh))
                continue
            if not p1_ckpt.exists():
                raise FileNotFoundError(
                    f"Privacy suite requires Phase 1 checkpoint {p1_ckpt}. Run main suite first."
                )
            cfg_paths = [
                *(Path(p) for p in args.base_configs),
                Path("configs/crypto/ckks.yaml"),
                Path("configs/aggregation/class_proto.yaml"),
            ]
            cfg = load_config(
                cfg_paths,
                overrides=[
                    f"seed={priv_seed}",
                    f"dataset.name={priv_ds}",
                    f"dataset.num_classes={priv_ncls}",
                    *args.override,
                ],
            )
            set_global_seed(cfg.seed)
            device = resolve_device(cfg.device)
            bundle = load_dataset_splits(cfg.dataset, seed=cfg.seed)
            report: dict[str, Any] = evaluate_privacy_regimes(
                cfg=cfg,
                checkpoint_path=p1_ckpt,
                bundle=bundle,
                device=device,
                num_targets_per_class=10,
                decoder_epochs=args.privacy_decoder_epochs,
                whitebox_refine_steps=refine_steps,
                save_visual_path=priv_fig,
                covariance_mode=cov_mode,
                covariance_shrinkage=args.cov_shrinkage,
                evaluate_complete_stats=True,
            )
            report["seed"] = priv_seed
            priv_json.parent.mkdir(parents=True, exist_ok=True)
            with priv_json.open("w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
            per_seed_reports.append(report)
            print(f"[P4-{mode_name}] Saved privacy evaluation report to {priv_json}")

        if mode_name in {"multi", "whitebox", "complete_diag", "complete_cov", "eurosat_diag"} and not args.dry_run and per_seed_reports:
            import numpy as _np

            agg_regimes: dict[str, Any] = {}
            for reg_key in per_seed_reports[0]["regimes"].keys():
                psnr_means = [r["regimes"][reg_key]["psnr_db"]["mean"] for r in per_seed_reports]
                ssim_means = [r["regimes"][reg_key]["ssim"]["mean"] for r in per_seed_reports]
                ddof = 1 if len(per_seed_reports) > 1 else 0
                agg_regimes[reg_key] = {
                    "psnr_db_mean_across_seeds": float(_np.mean(psnr_means)),
                    "psnr_db_sd_across_seeds": float(_np.std(psnr_means, ddof=ddof)),
                    "ssim_mean_across_seeds": float(_np.mean(ssim_means)),
                    "ssim_sd_across_seeds": float(_np.std(ssim_means, ddof=ddof)),
                }
            mia_summary: dict[str, Any] = {}
            if all("membership_inference_audit" in r for r in per_seed_reports):
                ddof = 1 if len(per_seed_reports) > 1 else 0
                mia_keys = [
                    k
                    for k, v in per_seed_reports[0]["membership_inference_audit"].items()
                    if isinstance(v, (int, float)) and k.endswith("_auc")
                ]
                for mk in mia_keys:
                    vals = [
                        float(r["membership_inference_audit"][mk])
                        for r in per_seed_reports
                        if mk in r["membership_inference_audit"]
                    ]
                    if vals:
                        mia_summary[f"{mk}_mean"] = float(_np.mean(vals))
                        mia_summary[f"{mk}_sd"] = float(_np.std(vals, ddof=ddof))

            multi_name_map = {
                "whitebox": "privacy_eval_whitebox_multiseed.json",
                "complete_diag": "privacy_eval_complete_diag_multiseed.json",
                "complete_cov": "privacy_eval_complete_cov_multiseed.json",
                "eurosat_diag": "privacy_eval_eurosat_multiseed.json",
                "multi": "privacy_eval_multiseed.json",
            }
            multi_path = out_dir / multi_name_map[mode_name]
            with multi_path.open("w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "mode": mode_name,
                        "dataset": priv_ds,
                        "covariance_mode": cov_mode,
                        "covariance_shrinkage": args.cov_shrinkage,
                        "whitebox_refine_steps": refine_steps,
                        "seeds": priv_seeds,
                        "regimes": agg_regimes,
                        "membership_inference": mia_summary,
                        "per_seed": per_seed_reports,
                    },
                    fh,
                    indent=2,
                )
            print(f"[P4-{mode_name}] Saved multi-seed privacy summary to {multi_path}")


if __name__ == "__main__":
    main()
