#!/usr/bin/env python3
"""Run Priority 4 Privacy & Feature Inversion Evaluation (P01–P04)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.config import load_config  # noqa: E402
from ppav.data.datasets import load_dataset_splits  # noqa: E402
from ppav.privacy.inversion import (  # noqa: E402
    evaluate_contributor_privacy_audit,
    evaluate_privacy_regimes,
)
from ppav.sfl.orchestrator import resolve_device, set_global_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate feature-inversion reconstruction privacy (P01–P04) for PPAV."
    )
    parser.add_argument(
        "-c",
        "--configs",
        nargs="+",
        default=["configs/base.yaml", "configs/crypto/ckks.yaml", "configs/aggregation/class_proto.yaml"],
        help="YAML config files matching the trained Phase 1 checkpoint.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to saved Phase 1 client checkpoint (.pt).",
    )
    parser.add_argument(
        "--output-json",
        default="outputs/paper_smc2027/privacy_eval.json",
        help="Destination JSON report path.",
    )
    parser.add_argument(
        "--output-figure",
        default="outputs/paper_smc2027/privacy_reconstructions.png",
        help="Destination visual comparison grid path.",
    )
    parser.add_argument(
        "--targets-per-class",
        type=int,
        default=10,
        help="Number of disjoint target test images per class to invert (default: 10).",
    )
    parser.add_argument(
        "--decoder-epochs",
        type=int,
        default=25,
        help="Training epochs for the inversion decoder on shadow images (default: 25).",
    )
    parser.add_argument(
        "--whitebox-refine-steps",
        type=int,
        default=0,
        help="Optional white-box gradient refinement steps per image (default: 0; e.g. 50 for stronger attack).",
    )
    parser.add_argument(
        "--covariance-mode",
        choices=["diagonal", "channel_shared"],
        default="diagonal",
        help="Statistical representation to audit (default: diagonal; use channel_shared for T11).",
    )
    parser.add_argument(
        "--covariance-shrinkage",
        type=float,
        default=0.05,
        help="Shrinkage lambda for channel_shared covariance (default: 0.05).",
    )
    parser.add_argument(
        "--distmatch-steps",
        type=int,
        default=60,
        help="Optimization steps for complete-statistics white-box distribution matching (default: 60).",
    )
    parser.add_argument(
        "--protocol",
        choices=["legacy_test", "contributor_dual"],
        default="legacy_test",
        help="Privacy evaluation protocol: legacy_test (generalization check) or contributor_dual (primary member + permissive/strict).",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Additional dot-notation config overrides.",
    )
    args = parser.parse_args()

    cfg = load_config([Path(p) for p in args.configs], overrides=args.override)
    set_global_seed(cfg.seed)
    device = resolve_device(cfg.device)
    bundle = load_dataset_splits(cfg.dataset, seed=cfg.seed)

    if args.protocol == "contributor_dual":
        report = evaluate_contributor_privacy_audit(
            cfg=cfg,
            checkpoint_path=args.checkpoint,
            bundle=bundle,
            device=device,
            num_targets_per_class=args.targets_per_class,
            decoder_epochs=args.decoder_epochs,
            whitebox_refine_steps=args.whitebox_refine_steps if args.whitebox_refine_steps > 0 else 50,
            covariance_mode=args.covariance_mode,
            covariance_shrinkage=args.covariance_shrinkage,
            distmatch_steps=args.distmatch_steps,
            crypto_scheme=cfg.crypto.scheme,
        )
    else:
        report = evaluate_privacy_regimes(
            cfg=cfg,
            checkpoint_path=args.checkpoint,
            bundle=bundle,
            device=device,
            num_targets_per_class=args.targets_per_class,
            decoder_epochs=args.decoder_epochs,
            whitebox_refine_steps=args.whitebox_refine_steps,
            save_visual_path=args.output_figure,
            covariance_mode=args.covariance_mode,
            covariance_shrinkage=args.covariance_shrinkage,
            distmatch_steps=args.distmatch_steps,
        )

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("\n" + "=" * 72)
    print("PRIVACY & FEATURE INVERSION SUMMARY")
    print("=" * 72)
    if args.protocol == "contributor_dual":
        for pol_name, pol_res in report["policies"].items():
            cov = pol_res["coverage"]
            print(
                f"  Policy={pol_name} | eligible={len(cov['eligible_classes'])}/{cfg.dataset.num_classes} "
                f"| suppressed={len(cov['suppressed_classes'])} | targets={cov['eligible_target_count']}"
            )
            for name, stats in pol_res.get("regimes_eligible_matched", {}).items():
                psnr = stats["psnr_db"]
                ssim = stats["ssim"]
                print(
                    f"    {name:<42} | PSNR={psnr['mean']:6.2f} ± {psnr['std']:4.2f} dB "
                    f"| SSIM={ssim['mean']:.4f}"
                )
    else:
        for name, stats in report["regimes"].items():
            psnr = stats["psnr_db"]
            ssim = stats["ssim"]
            print(
                f"  {name:<34} | PSNR={psnr['mean']:6.2f} ± {psnr['std']:4.2f} dB "
                f"| SSIM={ssim['mean']:.4f} ± {ssim['std']:.4f}"
            )
        print("-" * 72)
        print(
            f"  PSNR drop (Ampere -> PPAV): {report['psnr_drop_ampere_to_ppav_db']:+.2f} dB | "
            f"SSIM drop: {report['ssim_drop_ampere_to_ppav']:+.4f}"
        )
        audit = report["P04_singleton_audit"]
        print(
            f"  P04 Singleton Audit: global_Kmin_rejected={audit['global_gate_rejected_single_client']} | "
            f"unrestricted_L2_err={audit['unrestricted_singleton_l2_error']:.2e} | "
            f"strict_suppressed={audit['strict_singleton_suppressed']}"
        )
    print(f"Saved privacy report to {out_json}")


if __name__ == "__main__":
    main()
