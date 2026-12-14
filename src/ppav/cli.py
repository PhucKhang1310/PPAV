"""Command-line entry point for running PPAV Ampere SFL experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from ppav.config import load_config
from ppav.sfl.orchestrator import AmpereSFLOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Privacy-Preserving Ampere Split Federated Learning (PPAV)."
    )
    parser.add_argument(
        "-c",
        "--configs",
        nargs="+",
        default=["configs/base.yaml"],
        help="One or more YAML config files merged in order (e.g., base.yaml ckks.yaml multi_proto.yaml).",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Dot-notation config override (e.g., -o crypto.scheme=ckks -o aggregation.method=mixup).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving run outputs to disk.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_paths = [Path(p) for p in args.configs]
    cfg = load_config(config_paths, overrides=args.override)
    orchestrator = AmpereSFLOrchestrator(cfg)
    orchestrator.run(save_outputs=not args.no_save)


if __name__ == "__main__":
    main()
