#!/usr/bin/env python3
"""Read-only archive indexer & matrix reconciler for IEEE SMC 2027 v2 experiments.

Usage:
    python scripts/index_paper_runs.py \
        --archive /path/to/paper_smc2027 \
        --out outputs/smc2027_v2 \
        --matrix /path/to/paper_smc2027/remaining_experiments.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ppav.metrics.run_index import (  # noqa: E402
    index_archive,
    load_matrix_csv,
    load_v2_attempts,
    reconcile_matrix,
    write_manifest_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build read-only run index and reconciled v2 manifest."
    )
    parser.add_argument(
        "--archive",
        required=True,
        help="Read-only historical archive directory (e.g., outputs/paper_smc2027).",
    )
    parser.add_argument(
        "--out",
        default="outputs/smc2027_v2",
        help="Output directory for run_index.json, approved_manifest.json, and exclusions.csv.",
    )
    parser.add_argument(
        "--matrix",
        default=None,
        help="Path to remaining_experiments.csv (defaults to <archive>/remaining_experiments.csv if present).",
    )
    args = parser.parse_args()

    archive_path = Path(args.archive)
    out_path = Path(args.out)

    archive_index = index_archive(archive_path)
    print(
        f"[Index] Archive={archive_path} | attempts={archive_index['total_attempts']} "
        f"(completed={archive_index['completed_attempts']}, invalid={archive_index['invalid_attempts']}) | "
        f"distinct (tag,seed)={archive_index['distinct_tag_seed_pairs']} | "
        f"conflicts={len(archive_index['tag_seed_conflicts'])} | "
        f"mixed_workloads={len(archive_index['mixed_workload_tags'])} | "
        f"checkpoints={len(archive_index['checkpoints'])}"
    )

    for conf in archive_index["tag_seed_conflicts"]:
        print(
            f"  [Conflict] {conf['tag']} seed={conf['seed']} ({conf['conflict_type']}): "
            f"runs={conf['run_names']} aux_accs={conf['aux_accs']}"
        )
    for mw in archive_index["mixed_workload_tags"]:
        print(f"  [Mixed Workload] {mw['tag']}: draws->seeds={mw['draws_to_seeds']}")

    matrix_path: Path | None = None
    if args.matrix:
        matrix_path = Path(args.matrix)
    elif (archive_path / "remaining_experiments.csv").exists():
        matrix_path = archive_path / "remaining_experiments.csv"

    manifest = None
    if matrix_path is not None and matrix_path.exists():
        rows = load_matrix_csv(matrix_path)
        v2_attempts = load_v2_attempts(out_path)
        manifest = reconcile_matrix(
            matrix_rows=rows,
            archive_index=archive_index,
            v2_attempts=v2_attempts,
        )
        print(
            f"[Manifest] Reconciled {manifest['total_matrix_rows']} matrix rows: "
            f"{manifest['disposition_counts']} | exclusions={len(manifest['exclusions'])}"
        )
        for entry in manifest["entries"]:
            if entry["disposition"] == "replacement_required":
                print(
                    f"  [Replace] {entry['logical_key']}: {entry['reason']}"
                )
            elif entry["advisory_notes"]:
                print(
                    f"  [Note] {entry['logical_key']}: {'; '.join(entry['advisory_notes'])}"
                )

    written = write_manifest_outputs(out_path, archive_index, manifest)
    for label, p in written.items():
        print(f"[Index] Wrote {label}: {p}")


if __name__ == "__main__":
    main()
