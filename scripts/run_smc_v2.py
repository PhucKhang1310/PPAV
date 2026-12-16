#!/usr/bin/env python3
"""Manifest-driven v2 experiment runner for IEEE SMC 2027 (`remaining_experiments.csv`).

Features:
  - Validates all matrix rows, typed overrides (never passes "na"), and required checkpoints
    before any GPU work begins.
  - Reconciles against a read-only historical archive and atomic v2 attempts so validated
    reusable runs and completed v2 runs are skipped automatically.
  - Writes isolated per-attempt JSON + `.complete` markers under `<out>/attempts/` (bypassing
    shared `summary.csv`) so concurrent workers on Kaggle / 3090 VPS never conflict.
  - Supports `--dry-run`, `--verify-only`, `--seeds`, `--datasets`, `--blocks`, `--arms`,
    `--skip-ckks`, and `--only-ckks` for clean multi-host execution.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import traceback
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ppav.config import ExperimentConfig, load_config  # noqa: E402
from ppav.data.datasets import load_dataset_splits  # noqa: E402
from ppav.metrics.run_index import (  # noqa: E402
    compute_scientific_fingerprint,
    index_archive,
    load_matrix_csv,
    load_v2_attempts,
    reconcile_matrix,
    sha256_file,
    write_attempt_record,
    write_manifest_outputs,
)
from ppav.privacy.inversion import evaluate_contributor_privacy_audit  # noqa: E402
from ppav.sfl.orchestrator import (  # noqa: E402
    AmpereSFLOrchestrator,
    resolve_device,
    set_global_seed,
)

VALID_DATASETS = {"cifar10", "cifar100", "gtsrb", "eurosat"}
VALID_BACKENDS = {"none", "secagg", "ckks", "paillier"}
VALID_AGGREGATIONS = {"concat", "class_proto", "multi_proto", "mixup", "fedcgs_global", "ccvr_full"}
VALID_HEADS = {"deep_tail", "linear_calib", "fedcgs_global", "gaussian_nb", "lda", "qda", "mlp_calib", "na"}
VALID_ARMS = {
    "amp_full",
    "amp_sec",
    "amp_he",
    "amp_sec_linear",
    "amp_he_linear",
    "sec_deep",
    "he_deep",
    "sec_linear",
    "he_linear",
    "plain_linear",
    "fedcgs",
    "ccvr",
    "strict_dual",
    "member_audit",
    "verify_off",
    "channel_cov",
}


def _is_na(val: str | None) -> bool:
    return val is None or str(val).strip().lower() in {"", "na", "none"}


def _parse_yes_no(val: str) -> bool | None:
    v = str(val).strip().lower()
    if v in {"yes", "true", "1"}:
        return True
    if v in {"no", "false", "0"}:
        return False
    if v in {"", "na", "none"}:
        return None
    raise ValueError(f"Expected yes/no/na, got '{val}'")


def validate_matrix_row(row: Mapping[str, str], archive_dir: Path) -> None:
    """Reject unknown arms, invalid types, unsupported combos, or missing checkpoints."""
    ds = str(row["dataset"]).strip().lower()
    if ds not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset in matrix: '{ds}'")
    arm = str(row["arm"]).strip()
    if arm not in VALID_ARMS:
        raise ValueError(f"Unknown matrix arm: '{arm}'")
    backend = str(row["backend"]).strip().lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend: '{backend}'")
    agg = str(row["aggregation"]).strip().lower()
    if agg not in VALID_AGGREGATIONS:
        raise ValueError(f"Unknown aggregation: '{agg}'")
    head = str(row["server_head"]).strip().lower()
    if head not in VALID_HEADS:
        raise ValueError(f"Unknown server_head: '{head}'")
    if agg in {"fedcgs_global", "ccvr_full"} and backend != "none":
        raise ValueError(f"Unsupported encrypted combo: aggregation={agg} with backend={backend}")
    if head == "fedcgs_global" and agg != "fedcgs_global":
        raise ValueError(f"server_head='fedcgs_global' requires aggregation='fedcgs_global', got {agg}")
    ckpt = str(row.get("checkpoint", "")).strip()
    if not ckpt:
        raise ValueError(f"Matrix row {row.get('tag')} s{row.get('seed')} missing checkpoint filename")
    ckpt_path = archive_dir / "checkpoints" / ckpt
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Required Phase 1 checkpoint missing from archive: {ckpt_path}"
        )


def build_config_for_row(
    row: Mapping[str, str],
    *,
    base_configs: list[Path],
    archive_dir: Path,
    out_dir: Path,
    data_dir: str | None = None,
    num_workers: int | None = None,
) -> ExperimentConfig:
    """Resolve one matrix row into a validated typed ExperimentConfig (no 'na' placeholders)."""
    backend = str(row["backend"]).strip().lower()
    agg = str(row["aggregation"]).strip().lower()
    policy = str(row["policy"]).strip().lower()
    dataset = str(row["dataset"]).strip().lower()
    num_classes = int(row["num_classes"])
    alpha = float(row["alpha"])
    seed = int(row["seed"])
    tag = str(row["tag"]).strip()
    ckpt_path = archive_dir / "checkpoints" / str(row["checkpoint"]).strip()

    cfg_paths: list[Path] = list(base_configs)
    crypto_yaml = ROOT / "configs" / "crypto" / f"{backend}.yaml"
    if not crypto_yaml.exists():
        raise FileNotFoundError(f"Missing crypto config: {crypto_yaml}")
    cfg_paths.append(crypto_yaml)

    if agg in {"concat", "class_proto", "multi_proto", "mixup"}:
        agg_yaml = ROOT / "configs" / "aggregation" / f"{agg}.yaml"
        if agg_yaml.exists():
            cfg_paths.append(agg_yaml)

    # Apply strict policy layer after base/paper/crypto/agg, BEFORE matrix-specific draws
    if policy == "strict":
        cfg_paths.append(ROOT / "configs" / "policy_strict.yaml")

    overrides: list[str] = [
        f"seed={seed}",
        f"output_dir={out_dir}",
        f"experiment_tag={tag}",
        f"dataset.name={dataset}",
        f"dataset.num_classes={num_classes}",
        "dataset.partition=dirichlet",
        f"dataset.dirichlet_alpha={alpha}",
        "dataset.num_clients=5",
        "dataset.val_fraction=0.0",
        "model.backbone=resnet18",
        "model.cut_layer=3",
        "model.bottleneck_channels=16",
        "ampere.client_rounds=10",
        "ampere.client_local_epochs=2",
        "ampere.server_epochs=20",
        "ampere.server_batch_size=64",
        "ampere.prediction_fusion_mode=none",
        "ampere.aux_kd_alpha=0.0",
        f"aggregation.method={agg}",
        f"phase1_checkpoint_load={ckpt_path}",
    ]
    if data_dir:
        overrides.append(f"dataset.data_dir={data_dir}")
    if num_workers is not None:
        overrides.append(f"dataset.num_workers={int(num_workers)}")

    # Server head
    head = str(row["server_head"]).strip().lower()
    if not _is_na(head):
        overrides.append(f"ampere.server_classifier_mode={head}")

    # Policy thresholds (explicit permissive vs strict; never pass 'na')
    if policy == "permissive":
        overrides.extend(
            [
                "aggregation.min_class_contributors=1",
                "aggregation.min_class_samples=1",
                "aggregation.max_client_class_share=1.0",
            ]
        )
    elif policy == "strict":
        overrides.extend(
            [
                "shamir.enabled=true",
                "shamir.num_custodians=5",
                "shamir.threshold=3",
                "shamir.min_contributors=3",
                "shamir.verify_aggregate=true",
                "shamir.prevent_replay=true",
                "aggregation.min_class_contributors=3",
                "aggregation.min_class_samples=10",
                "aggregation.max_client_class_share=0.8",
            ]
        )

    # Fallback mode
    fb = str(row["eval_fallback"]).strip().lower()
    if not _is_na(fb):
        overrides.append(f"ampere.suppressed_class_fallback={fb}")
    else:
        overrides.append("ampere.suppressed_class_fallback=none")

    # CKKS packing & verification
    packed = _parse_yes_no(row["ckks_packed"])
    if packed is not None:
        overrides.append(f"aggregation.pack_classes={'true' if packed else 'false'}")
    verify = _parse_yes_no(row["ckks_verify"])
    if verify is not None:
        overrides.append(f"shamir.verify_aggregate={'true' if verify else 'false'}")

    # Covariance mode
    cov = str(row["covariance"]).strip().lower()
    if not _is_na(cov):
        overrides.append(f"aggregation.covariance_mode={cov}")
        if cov == "channel_shared":
            overrides.append("aggregation.covariance_shrinkage=0.05")

    # Matrix-specific synthetic draws applied LAST (overrides policy_strict / defaults)
    draws_raw = str(row["synthetic_draws_per_class"]).strip()
    if not _is_na(draws_raw):
        overrides.append(f"aggregation.synthetic_samples_per_prototype={int(draws_raw)}")

    # Concat budget
    concat_raw = str(row["concat_rows"]).strip().lower()
    if concat_raw == "all":
        overrides.extend(
            [
                "aggregation.concat_sampling=per_client_random",
                "aggregation.concat_total_budget=null",
                "aggregation.max_activations_per_client=null",
            ]
        )
    elif not _is_na(concat_raw):
        overrides.extend(
            [
                "aggregation.concat_sampling=class_balanced",
                f"aggregation.concat_total_budget={int(concat_raw)}",
                "aggregation.max_activations_per_client=null",
            ]
        )

    return load_config(cfg_paths, overrides=overrides)


def _matches_filters(
    row: Mapping[str, str],
    *,
    seeds: set[int] | None,
    datasets: set[str] | None,
    blocks: set[str] | None,
    arms: set[str] | None,
    skip_ckks: bool,
    only_ckks: bool,
) -> bool:
    if seeds is not None and int(row["seed"]) not in seeds:
        return False
    if datasets is not None and str(row["dataset"]).strip().lower() not in datasets:
        return False
    if blocks is not None and str(row["block"]).strip().lower() not in blocks:
        return False
    if arms is not None and str(row["arm"]).strip() not in arms:
        return False
    is_ckks = str(row["backend"]).strip().lower() == "ckks"
    if skip_ckks and is_ckks:
        return False
    if only_ckks and not is_ckks:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Manifest-driven v2 runner for IEEE SMC 2027 remaining_experiments.csv."
    )
    parser.add_argument("--matrix", required=True, help="Path to remaining_experiments.csv.")
    parser.add_argument(
        "--archive",
        required=True,
        help="Read-only staged archive directory containing historical runs & checkpoints/.",
    )
    parser.add_argument(
        "--out",
        default="outputs/smc2027_v2",
        help="Output directory for isolated v2 attempts and manifests.",
    )
    parser.add_argument(
        "--base-configs",
        nargs="+",
        default=["configs/base.yaml", "configs/paper_smc2027.yaml"],
        help="Base YAML configs.",
    )
    parser.add_argument("--data-dir", default=None, help="Override dataset.data_dir.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Hardware-only DataLoader num_workers override (does not change scientific fingerprint).",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Filter by seed(s).")
    parser.add_argument("--datasets", nargs="+", default=None, help="Filter by dataset(s).")
    parser.add_argument("--blocks", nargs="+", default=None, help="Filter by matrix block(s).")
    parser.add_argument("--arms", nargs="+", default=None, help="Filter by matrix arm(s).")
    parser.add_argument("--skip-ckks", action="store_true", help="Skip rows requiring CKKS (for Kaggle).")
    parser.add_argument("--only-ckks", action="store_true", help="Run only rows requiring CKKS (for 3090).")
    parser.add_argument("--dry-run", action="store_true", help="Validate & preview execution queue without GPU work.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Exit 0 iff every matching matrix row has an approved result; nonzero otherwise.",
    )
    parser.add_argument(
        "--no-write-index",
        action="store_true",
        help="Skip writing shared manifest files (use when running parallel workers on one host).",
    )
    parser.add_argument(
        "--privacy-decoder-epochs",
        type=int,
        default=25,
        help="Fixed privacy inversion decoder epochs (default: 25).",
    )
    parser.add_argument(
        "--privacy-refine-steps",
        type=int,
        default=50,
        help="Fixed privacy white-box refinement steps (default: 50).",
    )
    parser.add_argument(
        "--privacy-distmatch-steps",
        type=int,
        default=60,
        help="Fixed privacy complete-stats distribution-matching steps (default: 60).",
    )
    args = parser.parse_args()

    if args.skip_ckks and args.only_ckks:
        raise SystemExit("Cannot specify both --skip-ckks and --only-ckks.")

    archive_dir = Path(args.archive)
    out_dir = Path(args.out)
    base_configs = [Path(p) if Path(p).is_absolute() else (ROOT / p) for p in args.base_configs]

    matrix_rows = load_matrix_csv(args.matrix)
    archive_index = index_archive(archive_dir)
    v2_attempts = load_v2_attempts(out_dir)
    manifest = reconcile_matrix(
        matrix_rows=matrix_rows,
        archive_index=archive_index,
        v2_attempts=v2_attempts,
    )

    seed_f = set(args.seeds) if args.seeds else None
    ds_f = {d.lower() for d in args.datasets} if args.datasets else None
    blk_f = {b.lower() for b in args.blocks} if args.blocks else None
    arm_f = set(args.arms) if args.arms else None

    filtered_entries = [
        e
        for e in manifest["entries"]
        if _matches_filters(
            e["matrix_row"],
            seeds=seed_f,
            datasets=ds_f,
            blocks=blk_f,
            arms=arm_f,
            skip_ckks=args.skip_ckks,
            only_ckks=args.only_ckks,
        )
    ]

    pending = [
        e for e in filtered_entries if e["disposition"] in {"needs_run", "replacement_required"}
    ]
    approved = [
        e for e in filtered_entries if e["disposition"] in {"approved_reuse", "approved_v2"}
    ]

    # Pre-flight validate EVERY pending row before touching the GPU!
    resolved_configs: list[tuple[dict[str, Any], ExperimentConfig]] = []
    for entry in pending:
        row = entry["matrix_row"]
        validate_matrix_row(row, archive_dir)
        cfg = build_config_for_row(
            row,
            base_configs=base_configs,
            archive_dir=archive_dir,
            out_dir=out_dir,
            data_dir=args.data_dir,
            num_workers=args.num_workers,
        )
        resolved_configs.append((entry, cfg))

    print("=" * 82)
    print(
        f"PPAV SMC 2027 V2 RUNNER | matched_rows={len(filtered_entries)}/{len(matrix_rows)} | "
        f"approved={len(approved)} | pending={len(pending)}"
    )
    print("=" * 82)
    for idx, (entry, cfg) in enumerate(resolved_configs, start=1):
        row = entry["matrix_row"]
        print(
            f"[{idx:03d}/{len(resolved_configs):03d}] [{entry['disposition'].upper()}] "
            f"block={row['block']} | ds={row['dataset']} a={row['alpha']} s={row['seed']} | "
            f"arm={row['arm']} | backend={cfg.crypto.scheme} agg={cfg.aggregation.method} "
            f"head={cfg.ampere.server_classifier_mode} fb={cfg.ampere.suppressed_class_fallback}"
        )

    if args.verify_only:
        if pending:
            print(f"[VERIFY FAILED] {len(pending)} matching matrix rows still pending/unapproved.")
            raise SystemExit(1)
        print(f"[VERIFY PASSED] All {len(filtered_entries)} matching matrix rows have approved results.")
        return

    if args.dry_run:
        print(f"[DRY RUN] Pre-flight validation passed for all {len(resolved_configs)} pending jobs.")
        return

    # Cache loaded DatasetBundles by (dataset, alpha, seed) to avoid redundant disk reads
    bundle_cache: dict[tuple[str, float, int], Any] = {}
    ckpt_sha_cache: dict[str, str] = {}

    for idx, (entry, cfg) in enumerate(resolved_configs, start=1):
        row = entry["matrix_row"]
        lk = entry["logical_key"]
        job_id = f"{row['block']}_{row['dataset']}_a{row['alpha']}_s{row['seed']}_{row['arm']}"
        ckpt_path = archive_dir / "checkpoints" / str(row["checkpoint"]).strip()
        if str(ckpt_path) not in ckpt_sha_cache:
            ckpt_sha_cache[str(ckpt_path)] = sha256_file(ckpt_path)
        ckpt_sha = ckpt_sha_cache[str(ckpt_path)]

        bkey = (cfg.dataset.name.lower(), float(cfg.dataset.dirichlet_alpha), int(cfg.seed))
        if bkey not in bundle_cache:
            bundle_cache[bkey] = load_dataset_splits(cfg.dataset, seed=cfg.seed)
        bundle = bundle_cache[bkey]

        eval_proto = (
            "contributor_dual_privacy_v2"
            if row["action"] == "new_audit"
            else ("dual_fallback_v2" if row["eval_fallback"] == "none+aux_probs" else "standard_v2")
        )
        sci_fp = compute_scientific_fingerprint(
            cfg.to_dict(),
            checkpoint_sha256=ckpt_sha,
            split_digest=bundle.split_digest,
            eval_protocol=eval_proto,
        )

        print(
            f"\n[{idx:03d}/{len(resolved_configs):03d}] >>> Running {job_id} "
            f"(ckpt={ckpt_path.name}, fp={sci_fp[:12]})",
            flush=True,
        )
        try:
            if row["action"] == "new_audit":
                set_global_seed(cfg.seed)
                device = resolve_device(cfg.device)
                report = evaluate_contributor_privacy_audit(
                    cfg=cfg,
                    checkpoint_path=ckpt_path,
                    bundle=bundle,
                    device=device,
                    num_targets_per_class=10,
                    decoder_epochs=args.privacy_decoder_epochs,
                    whitebox_refine_steps=args.privacy_refine_steps,
                    synth_draws_per_target=5,
                    covariance_mode=cfg.aggregation.covariance_mode,
                    covariance_shrinkage=cfg.aggregation.covariance_shrinkage,
                    evaluate_complete_stats=True,
                    distmatch_steps=args.privacy_distmatch_steps,
                    policies=("permissive", "strict"),
                    crypto_scheme=cfg.crypto.scheme,
                )
                att_path = write_attempt_record(
                    out_dir,
                    job_id=job_id,
                    logical_key=lk,
                    terminal_state="completed",
                    row=row,
                    scientific_fingerprint=sci_fp,
                    metrics=report,
                    config=cfg.to_dict(),
                    extra={"checkpoint_sha256": ckpt_sha, "split_digest": bundle.split_digest},
                )
                print(f"[V2] Saved contributor privacy audit -> {att_path}", flush=True)
            else:
                orch = AmpereSFLOrchestrator(cfg, data_bundle=bundle)
                tel = orch.run(save_outputs=False, skip_summary_csv=True)
                term_state = "blocked_by_policy" if tel.policy_blocked_all_classes else "completed"
                att_path = write_attempt_record(
                    out_dir,
                    job_id=job_id,
                    logical_key=lk,
                    terminal_state=term_state,
                    row=row,
                    scientific_fingerprint=sci_fp,
                    metrics=tel.to_dict(),
                    config=cfg.to_dict(),
                    extra={"checkpoint_sha256": ckpt_sha, "split_digest": bundle.split_digest},
                )
                print(
                    f"[V2] Saved {term_state} attempt -> {att_path} "
                    f"(acc={tel.final_test_acc:.4f}, upload={tel.total_upload_ciphertext_mib:.3f} MiB)",
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            tb = traceback.format_exc()
            print(f"[V2 ERROR] {job_id} failed: {exc}\n{tb}", file=sys.stderr, flush=True)
            write_attempt_record(
                out_dir,
                job_id=job_id,
                logical_key=lk,
                terminal_state="failed",
                row=row,
                scientific_fingerprint=sci_fp,
                config=cfg.to_dict(),
                error_message=f"{type(exc).__name__}: {exc}",
            )

    if not args.no_write_index:
        updated_attempts = load_v2_attempts(out_dir)
        updated_manifest = reconcile_matrix(
            matrix_rows=matrix_rows,
            archive_index=archive_index,
            v2_attempts=updated_attempts,
        )
        write_manifest_outputs(out_dir, archive_index, updated_manifest)
        print(f"[V2] Updated manifest counts: {updated_manifest['disposition_counts']}", flush=True)


if __name__ == "__main__":
    main()
