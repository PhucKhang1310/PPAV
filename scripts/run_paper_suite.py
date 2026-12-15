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


def build_experiment_plan(
    suites: list[str],
    seeds: list[int],
    paillier_workers: int,
    skip_paillier: bool,
    include_fedavg_noniid: bool,
    cifar100_rounds: int,
    cifar100_pilot: bool,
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

    return plan


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the controlled IEEE SMC 2027 PPAV experiment suites with checkpoint reuse."
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["p1", "e1", "p2", "p3", "e2", "p4"],
        choices=["p1", "p2", "p3", "p4", "e1", "e2"],
        help="Experiment suites to run (default: all suites in recommended order).",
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
    )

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
    # Priority 4: Privacy & Feature Inversion Evaluation (P01-P04)
    # ------------------------------------------------------------------
    if "p4" in args.suites:
        priv_json = out_dir / "privacy_eval.json"
        priv_fig = out_dir / "privacy_reconstructions.png"
        priv_seed = args.seeds[0]
        p1_ckpt = _ckpt_path(out_dir, f"cifar10_dir0.5_n5_cut3_bn16_r10_s{priv_seed}")
        if args.dry_run:
            print(
                f"[P4] Would run privacy evaluation (P01-P04) using checkpoint {p1_ckpt} -> {priv_json}"
            )
        elif not args.no_resume and priv_json.exists():
            print(f"[P4] SKIP (done): {priv_json} already exists.")
        else:
            if not p1_ckpt.exists():
                raise FileNotFoundError(
                    f"Suite p4 requires Phase 1 checkpoint {p1_ckpt}. Run suite p1 first."
                )
            cfg_paths = [
                *(Path(p) for p in args.base_configs),
                Path("configs/crypto/ckks.yaml"),
                Path("configs/aggregation/class_proto.yaml"),
            ]
            cfg = load_config(cfg_paths, overrides=[f"seed={priv_seed}", *args.override])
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
                whitebox_refine_steps=args.privacy_refine_steps,
                save_visual_path=priv_fig,
            )
            priv_json.parent.mkdir(parents=True, exist_ok=True)
            with priv_json.open("w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2)
            print(f"[P4] Saved privacy evaluation report to {priv_json}")


if __name__ == "__main__":
    main()
