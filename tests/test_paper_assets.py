"""Phase 7 tests for approved-manifest paper assets, Holm correction, zero-variance stats, and stale-artifact isolation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from ppav.metrics.run_index import make_logical_key, write_attempt_record


def _load_assets_module():
    mod_path = Path(__file__).resolve().parents[1] / "scripts" / "generate_paper_assets.py"
    spec = importlib.util.spec_from_file_location("generate_paper_assets", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["generate_paper_assets"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_holm_bonferroni_and_zero_variance_paired_stats() -> None:
    mod = _load_assets_module()

    # Exact step-down Holm-Bonferroni check
    raw_p = [0.01, 0.04, 0.03, 0.005]
    # Sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> max(0.06,0.04)=0.06)
    adj = mod.holm_bonferroni_adjust(raw_p)
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02], atol=1e-12)

    # Zero-variance all-zero differences -> p=1.0, t=0.0
    z0 = mod.compute_paired_summary([0.0, 0.0, 0.0, 0.0, 0.0], [42, 43, 44, 45, 46])
    assert z0["zero_variance"] is True
    assert z0["t_stat"] == 0.0
    assert z0["p_value_two_sided"] == 1.0

    # Zero-variance constant nonzero differences -> p=0.0, nonzero mean preserved
    zc = mod.compute_paired_summary([1.5, 1.5, 1.5, 1.5, 1.5], [42, 43, 44, 45, 46])
    assert zc["zero_variance"] is True
    assert zc["mean_pp"] == pytest.approx(1.5)
    assert zc["p_value_two_sided"] == 0.0

    # Cross-check nonzero p-value against SciPy when installed
    deltas = [1.46, 0.29, 0.85, 1.12, 0.64]
    res = mod.compute_paired_summary(deltas, [42, 43, 44, 45, 46])
    assert 0.0 < res["p_value_two_sided"] < 1.0
    try:
        from scipy import stats

        sp = stats.ttest_1samp(deltas, 0.0)
        assert res["t_stat"] == pytest.approx(float(sp.statistic), rel=1e-6)
        assert res["p_value_two_sided"] == pytest.approx(float(sp.pvalue), rel=1e-4)
    except ImportError:
        pass


def test_approved_manifest_ignores_stale_unindexed_files_and_formats_dynamic_caption(
    tmp_path: Path,
) -> None:
    mod = _load_assets_module()
    out = tmp_path / "v2"
    entries = []

    # Create 5 approved seeds for sec_linear and amp_sec_linear on cifar10
    for idx, seed in enumerate([42, 43, 44, 45, 46]):
        for arm, acc in [("sec_linear", 0.79 + 0.002 * idx), ("amp_sec_linear", 0.77 + 0.001 * idx)]:
            lk = make_logical_key(
                dataset="cifar10",
                partition="dirichlet",
                alpha=0.5,
                seed=seed,
                backbone="resnet18",
                cut_layer=3,
                bottleneck_channels=16,
                arm=arm,
            )
            row = {
                "block": "reference" if arm == "sec_linear" else "head_control",
                "action": "new_run",
                "dataset": "cifar10",
                "num_classes": "10",
                "alpha": "0.5",
                "seed": str(seed),
                "arm": arm,
                "tag": f"V2_cifar10_{arm}",
                "backend": "secagg" if arm == "sec_linear" else "none",
                "aggregation": "class_proto" if arm == "sec_linear" else "concat",
                "server_head": "linear_calib",
                "policy": "permissive",
                "eval_fallback": "none",
                "ckks_packed": "na",
                "ckks_verify": "na",
                "covariance": "diagonal",
                "synthetic_draws_per_class": "50",
                "concat_rows": "" if arm == "sec_linear" else "200",
                "checkpoint": f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}.pt",
                "archive_run": "",
            }
            p = write_attempt_record(
                out,
                job_id=f"{arm}_s{seed}",
                logical_key=lk,
                terminal_state="completed",
                row=row,
                scientific_fingerprint=f"fp_{arm}_{seed}",
                metrics={
                    "phase1_aux_test_acc": 0.76,
                    "final_test_acc": acc,
                    "final_macro_f1": acc - 0.005,
                    "worst_class_acc": acc - 0.1,
                    "total_upload_ciphertext_mib": 0.781,
                    "total_protocol_comm_mib": 100.0,
                    "phase3_server_train_sec": 0.5,
                    "suppressed_classes": [],
                },
            )
            entries.append(
                {
                    "row_index": len(entries),
                    "logical_key": lk,
                    "matrix_row": row,
                    "disposition": "approved_v2",
                    "source_version": "smc2027_v2",
                    "attempt_id": p.stem,
                    "attempt_path": str(p),
                    "terminal_state": "completed",
                    "checkpoint_present": True,
                    "reason": "completed_v2_attempt",
                }
            )

    # Plant a stale unindexed metrics.json file in the directory — MUST be ignored!
    stale_dir = out / "20250101_stale_junk"
    stale_dir.mkdir(parents=True)
    (stale_dir / "metrics.json").write_text(
        json.dumps({"experiment_tag": "STALE", "seed": 99, "final_test_acc": 0.99}), encoding="utf-8"
    )

    manifest_path = out / "approved_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "smc2027_v2_manifest_1.0",
                "total_matrix_rows": len(entries),
                "disposition_counts": {"approved_v2": len(entries)},
                "entries": entries,
                "exclusions": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    assets_dir = out / "assets_v2"
    claims = mod.generate_assets_from_approved_manifest(
        manifest_path=manifest_path, assets_dir=assets_dir, require_plots=False
    )

    assert claims["inclusion_counts"]["approved_utility_cells"] == 10
    assert claims["inclusion_counts"]["missing_or_pending_cells"] == 0
    # Dynamic LaTeX caption must say "5 Seeds" (NOT hardcoded "3 Seeds"!)
    tex = (assets_dir / "v2_table_main_4ds.tex").read_text(encoding="utf-8")
    assert "over 5 Seeds" in tex
    assert "over 3 Seeds" not in tex
    assert "STALE" not in tex
    # Primary comparison for cifar10 must have n=5 and positive delta_pp
    c10_prim = [r for r in claims["primary_family_holm"] if r["dataset"] == "cifar10"][0]
    assert c10_prim["n_paired"] == 5
    assert c10_prim["mean_pp"] > 0.0
    assert c10_prim["p_value_holm_primary_family"] is not None
