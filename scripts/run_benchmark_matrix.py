#!/usr/bin/env python3
"""Run a matrix of encryption schemes x activation aggregation methods on CIFAR-10."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.config import load_config  # noqa: E402
from ppav.sfl.orchestrator import AmpereSFLOrchestrator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark PPAV across switchable crypto schemes and aggregation methods."
    )
    parser.add_argument(
        "--base-config",
        default="configs/base.yaml",
        help="Base YAML configuration file.",
    )
    parser.add_argument(
        "--cryptos",
        nargs="+",
        default=["none", "ckks"],
        choices=["none", "paillier", "ckks"],
        help="Encryption backends to benchmark.",
    )
    parser.add_argument(
        "--aggregations",
        nargs="+",
        default=["concat", "class_proto", "multi_proto", "mixup"],
        choices=["concat", "class_proto", "multi_proto", "mixup"],
        help="Activation aggregation strategies to benchmark.",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Additional dot-notation overrides applied to every matrix cell.",
    )
    args = parser.parse_args()

    results = []
    for crypto_name in args.cryptos:
        for agg_name in args.aggregations:
            print("=" * 72)
            print(f"[MATRIX] Running crypto={crypto_name} | aggregation={agg_name}")
            print("=" * 72)
            cfg_paths = [
                Path(args.base_config),
                Path(f"configs/crypto/{crypto_name}.yaml"),
                Path(f"configs/aggregation/{agg_name}.yaml"),
            ]
            cfg = load_config(cfg_paths, overrides=args.override)
            orchestrator = AmpereSFLOrchestrator(cfg)
            telemetry = orchestrator.run(save_outputs=True)
            results.append(telemetry)

    print("\n" + "=" * 72)
    print("BENCHMARK SUMMARY")
    print("=" * 72)
    header = (
        f"{'Crypto':<10} {'Agg':<13} {'FinalAcc':>9} {'AuxAcc':>8} "
        f"{'UploadMiB':>10} {'Ratio':>8} {'Enc(s)':>8} {'Agg(s)':>8} {'Dec(s)':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.crypto_scheme:<10} {r.aggregation_method:<13} "
            f"{r.final_test_acc:>9.4f} {r.phase1_aux_test_acc:>8.4f} "
            f"{r.total_upload_ciphertext_mib:>10.3f} {r.comm_ratio_vs_plaintext:>7.2f}x "
            f"{r.phase2_encrypt_sec:>8.2f} {r.phase2_aggregate_sec:>8.2f} "
            f"{r.phase2_decrypt_sec:>8.2f}"
        )


if __name__ == "__main__":
    main()
