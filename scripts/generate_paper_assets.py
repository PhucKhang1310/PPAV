#!/usr/bin/env python3
"""Aggregate IEEE SMC 2027 run artifacts into summary CSVs, LaTeX tables, and figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _load_runs(results_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for metrics_path in sorted(results_dir.glob("*/metrics.json")):
        with metrics_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data["_metrics_path"] = str(metrics_path)
        runs.append(data)
    return runs


def _fmt_mean_std(vals: list[float], scale: float = 1.0, decimals: int = 2) -> str:
    if not vals:
        return "--"
    arr = np.asarray(vals, dtype=np.float64) * scale
    if len(arr) == 1:
        return f"{arr[0]:.{decimals}f}"
    return f"{np.mean(arr):.{decimals}f} ± {np.std(arr, ddof=1):.{decimals}f}"


def _fmt_tex_mean_std(vals: list[float], scale: float = 1.0, decimals: int = 2) -> str:
    if not vals:
        return "--"
    arr = np.asarray(vals, dtype=np.float64) * scale
    if len(arr) == 1:
        return f"{arr[0]:.{decimals}f}"
    return f"${np.mean(arr):.{decimals}f} \\pm {np.std(arr, ddof=1):.{decimals}f}$"


def _reconstructed_e2e_sec(r: dict[str, Any]) -> float:
    return (
        float(r.get("phase1_client_train_sec", 0.0))
        + float(r.get("phase2_extract_sec", 0.0))
        + float(r.get("phase2_encrypt_sec", 0.0))
        + float(r.get("phase2_aggregate_sec", 0.0))
        + float(r.get("phase2_decrypt_sec", 0.0))
        + float(r.get("phase3_server_train_sec", 0.0))
    )


def _aggregate_by_tag(runs: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        tag = str(r.get("experiment_tag") or r.get("run_name"))
        grouped[tag].append(r)
    return dict(grouped)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _generate_tables(
    grouped: dict[str, list[dict[str, Any]]],
    privacy_report: dict[str, Any] | None,
    assets_dir: Path,
) -> None:
    # Table II: Matched Baselines (CIFAR-10 & CIFAR-100)
    baseline_specs = [
        ("CIFAR-10", "B01: Aux Classifier Only", "B05_ppav_ckks_proto", True),
        ("CIFAR-10", "B02: Standard FedAvg", "B02_fedavg_full_resnet18", False),
        ("CIFAR-10", "B03: Ampere (Plain Concat)", "B03_ampere_plain_concat", False),
        ("CIFAR-10", "B04: Plaintext Class Proto", "B04_plain_class_proto", False),
        ("CIFAR-10", "\\textbf{B05: PPAV (CKKS Proto)}", "B05_ppav_ckks_proto", False),
        ("CIFAR-10", "\\textbf{R1: PPAV (CKKS Packed)}", "R1_cifar10_ppav_ckks_packed", False),
        ("CIFAR-10", "R4: SecAgg Class Proto", "R4_cifar10_secagg_class_proto", False),
        ("CIFAR-10", "B06: Paillier Class Proto", "B06_paillier_class_proto", False),
        ("CIFAR-100", "B01: Aux Classifier Only", "D1_cifar100_ppav_ckks", True),
        ("CIFAR-100", "B02: Standard FedAvg", "D1_cifar100_fedavg", False),
        ("CIFAR-100", "B03: Ampere (Plain Concat)", "D1_cifar100_ampere_plain", False),
        ("CIFAR-100", "B04: Plaintext Class Proto", "D1_cifar100_plain_proto", False),
        ("CIFAR-100", "\\textbf{B05: PPAV (CKKS Proto)}", "D1_cifar100_ppav_ckks", False),
        ("CIFAR-100", "\\textbf{R1: PPAV (CKKS Packed)}", "R1_cifar100_ppav_ckks_packed", False),
        ("CIFAR-100", "R4: SecAgg Class Proto", "R4_cifar100_secagg_class_proto", False),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Matched Baseline Comparison Across Datasets (Mean $\\pm$ SD over 3 Seeds).}",
        "\\label{tab:baselines}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Dataset & Method & Acc. (\\%) & Macro-F1 (\\%) & Worst-Cls (\\%) & Act. Upload (MiB) & Total Comm. (MiB) \\\\",
        "\\midrule",
    ]
    prev_ds = None
    for ds_label, name, tag, is_aux in baseline_specs:
        items = grouped.get(tag, [])
        if not items:
            continue
        if prev_ds is not None and ds_label != prev_ds:
            lines.append("\\midrule")
        prev_ds = ds_label
        if is_aux:
            acc = _fmt_tex_mean_std([x["phase1_aux_test_acc"] for x in items], 100.0)
            f1 = _fmt_tex_mean_std([x.get("phase1_aux_macro_f1", 0.0) for x in items], 100.0)
            worst = _fmt_tex_mean_std([x.get("phase1_aux_worst_class_acc", 0.0) for x in items], 100.0)
            act_up = "0.00"
            tot_comm = _fmt_tex_mean_std([x.get("phase1_model_comm_mib", 0.0) for x in items], 1.0)
        else:
            acc = _fmt_tex_mean_std([x["final_test_acc"] for x in items], 100.0)
            f1 = _fmt_tex_mean_std([x.get("final_macro_f1", 0.0) for x in items], 100.0)
            worst = _fmt_tex_mean_std([x.get("worst_class_acc", 0.0) for x in items], 100.0)
            act_up = _fmt_tex_mean_std([x["total_upload_ciphertext_mib"] for x in items], 1.0)
            tot_comm = _fmt_tex_mean_std([x.get("total_protocol_comm_mib", 0.0) for x in items], 1.0)
        lines.append(f"{ds_label} & {name} & {acc} & {f1} & {worst} & {act_up} & {tot_comm} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])
    (assets_dir / "table_ii_baselines.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table III: Matched Cut-3 Aggregation, Bottleneck & Crypto Ablations
    abl_specs = [
        ("CKKS + Class Proto (BN=16, 1,024-D)", "B05_ppav_ckks_proto"),
        ("CKKS + Class Proto (No BN, 16,384-D)", "A01_cut3_no_bottleneck_ckks"),
        ("CKKS + Class Proto (Synth=200)", "A02_ppav_ckks_synth200"),
        ("CKKS + Class Proto (Synth=500)", "A02_ppav_ckks_synth500"),
        ("CKKS + Multi-Proto (5/class)", "E01_cut3_ckks_multi_proto"),
        ("CKKS + Mixup (cap=500)", "E01_cut3_ckks_mixup"),
        ("CKKS + Concat (cap=200/client)", "E01_cut3_ckks_concat_cap200"),
        ("CKKS + Concat (cap=1,000/client)", "E01_cut3_ckks_concat_cap1000"),
        ("Paillier + Class Proto (Threshold)", "B06_paillier_class_proto"),
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Matched Cut-3 Aggregation, Bottleneck, and Cryptographic Ablations (CIFAR-10, 10 Rounds).}",
        "\\label{tab:ablations}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Configuration & Final Acc. (\\%) & $\\Delta$ vs. Aux (pp) & Cls SD (pp) & Upload (MiB) & Crypto Time (s) \\\\",
        "\\midrule",
    ]
    for label, tag in abl_specs:
        items = grouped.get(tag, [])
        if not items:
            continue
        acc = _fmt_tex_mean_std([x["final_test_acc"] for x in items], 100.0)
        gain = _fmt_tex_mean_std([x.get("server_gain_acc", 0.0) for x in items], 100.0)
        sd = _fmt_tex_mean_std([x["per_class_acc_std"] for x in items], 100.0)
        up = _fmt_tex_mean_std([x["total_upload_ciphertext_mib"] for x in items], 1.0)
        crypto_t = _fmt_tex_mean_std(
            [
                x["phase2_encrypt_sec"] + x["phase2_aggregate_sec"] + x["phase2_decrypt_sec"]
                for x in items
            ],
            1.0,
        )
        lines.append(f"{label} & {acc} & {gain} & {sd} & {up} & {crypto_t} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])
    (assets_dir / "table_iii_cut3_ablations.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table IV: Privacy Inversion Results
    if privacy_report is not None:
        regimes = privacy_report.get("regimes", {})
        plines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Feature Inversion Reconstruction Quality Across Exposure Regimes (CIFAR-10, Cut 3, 1,024-D).}",
            "\\label{tab:privacy}",
            "\\begin{tabular}{lcc}",
            "\\toprule",
            "Adversarial Exposure Regime & PSNR (dB) $\\downarrow$ & SSIM $\\downarrow$ \\\\",
            "\\midrule",
        ]
        pretty = [
            ("P01: Plaintext Ampere (Individual $z_i$)", "P01_plaintext_ampere"),
            ("P02: Decrypted CKKS Concat ($\\hat{z}_i$)", "P02_decrypted_ckks_concat"),
            ("P03: PPAV Global Class Mean ($\\mu_c$)", "P03_ppav_class_proto_mean"),
            ("P03: PPAV Best-of-$K$ Synthetic Draw", "P03_ppav_class_proto_best_synth"),
        ]
        for label, key in pretty:
            if key not in regimes:
                continue
            psnr = regimes[key]["psnr_db"]
            ssim = regimes[key]["ssim"]
            plines.append(
                f"{label} & ${psnr['mean']:.2f} \\pm {psnr['std']:.2f}$ & "
                f"${ssim['mean']:.4f} \\pm {ssim['std']:.4f}$ \\\\"
            )
        plines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
        (assets_dir / "table_privacy.tex").write_text("\n".join(plines), encoding="utf-8")


def _generate_figures(grouped: dict[str, list[dict[str, Any]]], assets_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Assets] matplotlib not installed; skipping figure generation.")
        return

    # Figure 3: Accuracy vs. Activation Upload Trade-off (Cut-3 matched CIFAR-10)
    tradeoff_tags = [
        ("PPAV Packed CKKS (R1)", "R1_cifar10_ppav_ckks_packed", "o"),
        ("PPAV SecAgg (R4)", "R4_cifar10_secagg_class_proto", "p"),
        ("PPAV Unpacked CKKS (B05)", "B05_ppav_ckks_proto", "h"),
        ("Plaintext Proto (B04)", "B04_plain_class_proto", "s"),
        ("Ampere Plain Full (B03)", "B03_ampere_plain_concat", "^"),
        ("CKKS No-BN 16,384-D (A01)", "A01_cut3_no_bottleneck_ckks", "D"),
        ("CKKS Multi-Proto (E01)", "E01_cut3_ckks_multi_proto", "v"),
        ("CKKS Mixup (E01)", "E01_cut3_ckks_mixup", "P"),
        ("CKKS Concat cap=200 (E01)", "E01_cut3_ckks_concat_cap200", "<"),
        ("CKKS Concat cap=1k (E01)", "E01_cut3_ckks_concat_cap1000", "X"),
        ("Threshold Paillier (B06)", "B06_paillier_class_proto", "*"),
    ]
    pts = []
    for label, tag, marker in tradeoff_tags:
        items = grouped.get(tag, [])
        if not items:
            continue
        x = float(np.mean([i["total_upload_ciphertext_mib"] for i in items]))
        y = float(np.mean([i["final_test_acc"] for i in items]) * 100.0)
        yerr = float(np.std([i["final_test_acc"] for i in items], ddof=1 if len(items) > 1 else 0) * 100.0)
        pts.append((label, x, y, yerr, marker))

    if pts:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for label, x, y, yerr, marker in pts:
            ax.errorbar(
                max(x, 0.1), y, yerr=yerr, fmt=marker, markersize=8, capsize=3, label=label
            )
        ax.set_xscale("log")
        ax.set_ylim(74.2, 85.0)
        ax.set_xlabel("Activation Upload Volume (MiB, log scale)")
        ax.set_ylabel("Final Test Accuracy (%)")
        ax.set_title("Accuracy vs. Communication Trade-off (CIFAR-10, Cut 3, 3 Seeds)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=6.5, ncol=2, loc="upper left", framealpha=0.92)
        fig.tight_layout()
        fig.savefig(assets_dir / "fig3_acc_vs_comm.png", dpi=250)
        fig.savefig(assets_dir / "fig3_acc_vs_comm.pdf")
        plt.close(fig)

    # Figure 4: Heterogeneity Sweep (alpha = 0.1, 0.5, 1.0, IID)
    het_x_labels = ["Dir(0.1)", "Dir(0.5)", "Dir(1.0)", "IID"]
    het_ppav_tags = [
        "H01_alpha0.1_ppav_ckks",
        "B05_ppav_ckks_proto",
        "H03_alpha1.0_ppav_ckks",
        "H04_iid_ppav_ckks",
    ]
    het_amp_tags = [
        "H01_alpha0.1_ampere_plain",
        "B03_ampere_plain_concat",
        "H03_alpha1.0_ampere_plain",
        "H04_iid_ampere_plain",
    ]
    if any(t in grouped for t in het_ppav_tags):
        x_idx = np.arange(len(het_x_labels))
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for series_name, tags, is_aux in [
            ("B01: Aux Classifier", het_ppav_tags, True),
            ("B03: Ampere (Plain Full)", het_amp_tags, False),
            ("B05: PPAV (CKKS Proto)", het_ppav_tags, False),
        ]:
            means, stds, valid_x = [], [], []
            for i, tag in enumerate(tags):
                items = grouped.get(tag, [])
                if not items:
                    continue
                vals = [
                    (it["phase1_aux_test_acc"] if is_aux else it["final_test_acc"]) * 100.0
                    for it in items
                ]
                valid_x.append(x_idx[i])
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)))
            if valid_x:
                ax.errorbar(valid_x, means, yerr=stds, marker="o", capsize=4, label=series_name)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(het_x_labels)
        ax.set_xlabel("Client Data Distribution")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title("Performance Across Non-IID Regimes (CIFAR-10, 3 Seeds)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(assets_dir / "fig4_heterogeneity.png", dpi=250)
        fig.savefig(assets_dir / "fig4_heterogeneity.pdf")
        plt.close(fig)

    # Figure 5: Client Scalability / Stability (N = 5, 10, 20)
    scale_x = [5, 10, 20]
    scale_ppav = ["B05_ppav_ckks_proto", "E02_scale_n10_ppav_ckks", "E02_scale_n20_ppav_ckks"]
    scale_packed = [
        "R1_cifar10_ppav_ckks_packed",
        "R1_scale_n10_ppav_ckks_packed",
        "R1_scale_n20_ppav_ckks_packed",
    ]
    scale_amp = ["B03_ampere_plain_concat", "E02_scale_n10_ampere_plain", "E02_scale_n20_ampere_plain"]
    if any(t in grouped for t in scale_ppav[1:]):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
        for label, tags, is_aux in [
            ("B01: Aux Classifier", scale_ppav, True),
            ("B03: Ampere (Plain Full)", scale_amp, False),
            ("R1: PPAV Packed CKKS", scale_packed, False),
        ]:
            xs, ys, yerrs = [], [], []
            for n_val, tag in zip(scale_x, tags):
                items = grouped.get(tag, [])
                if not items:
                    continue
                vals = [
                    (it["phase1_aux_test_acc"] if is_aux else it["final_test_acc"]) * 100.0
                    for it in items
                ]
                xs.append(n_val)
                ys.append(float(np.mean(vals)))
                yerrs.append(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)))
            if xs:
                ax1.errorbar(xs, ys, yerr=yerrs, marker="o", capsize=4, label=label)
        ax1.set_xticks(scale_x)
        ax1.set_xlabel("Number of Clients (K)")
        ax1.set_ylabel("Test Accuracy (%)")
        ax1.set_title("Accuracy vs. Client Count")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(fontsize=7.5)

        for label, tags in [
            ("B03: Ampere (Plain Full)", scale_amp),
            ("B05: PPAV Unpacked CKKS", scale_ppav),
            ("R1: PPAV Packed CKKS", scale_packed),
        ]:
            xs, ups = [], []
            for n_val, tag in zip(scale_x, tags):
                items = grouped.get(tag, [])
                if not items:
                    continue
                xs.append(n_val)
                ups.append(float(np.mean([it["total_upload_ciphertext_mib"] for it in items])))
            if xs:
                ax2.plot(xs, ups, marker="s", label=label)
        ax2.set_xticks(scale_x)
        ax2.set_xlabel("Number of Clients (K)")
        ax2.set_ylabel("Total Activation Upload (MiB)")
        ax2.set_title("Activation Upload vs. Client Count")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(fontsize=7.5)

        fig.tight_layout()
        fig.savefig(assets_dir / "fig5_scalability.png", dpi=250)
        fig.savefig(assets_dir / "fig5_scalability.pdf")
        plt.close(fig)


def _print_hypothesis_checks(grouped: dict[str, list[dict[str, Any]]]) -> None:
    print("\n" + "=" * 78)
    print("PLANNED HYPOTHESIS CHECKS (PAIRED ACROSS SEEDS)")
    print("=" * 78)

    def _paired_diff(tag_a: str, tag_b: str, field_a: str = "final_test_acc", field_b: str = "final_test_acc") -> str:
        by_seed_a = {int(x["seed"]): float(x[field_a]) for x in grouped.get(tag_a, [])}
        by_seed_b = {int(x["seed"]): float(x[field_b]) for x in grouped.get(tag_b, [])}
        common = sorted(set(by_seed_a) & set(by_seed_b))
        if not common:
            return "not enough matched seeds yet"
        diffs = [(by_seed_b[s] - by_seed_a[s]) * 100.0 for s in common]
        return (
            f"mean={np.mean(diffs):+.2f} ± {np.std(diffs):.2f} pp "
            f"(seeds {common}: {[round(d, 2) for d in diffs]})"
        )

    print(
        "  1. Server Training Gain (B05 - B01 Aux):     "
        + _paired_diff("B05_ppav_ckks_proto", "B05_ppav_ckks_proto", "phase1_aux_test_acc", "final_test_acc")
    )
    print(
        "  2. Statistical Approx. (B04 - B03 Ampere):   "
        + _paired_diff("B03_ampere_plain_concat", "B04_plain_class_proto")
    )
    print(
        "  3. CKKS Precision Loss (B05 - B04 Plain):    "
        + _paired_diff("B04_plain_class_proto", "B05_ppav_ckks_proto")
    )
    print(
        "  4. Crypto Parity (B05 CKKS - B06 Paillier):  "
        + _paired_diff("B06_paillier_class_proto", "B05_ppav_ckks_proto")
    )
    print(
        "  5. Bottleneck Impact (B05 BN=16 - A01 NoBN): "
        + _paired_diff("A01_cut3_no_bottleneck_ckks", "B05_ppav_ckks_proto")
    )
    print(
        "  6. CIFAR-100 Server Gain (D1 B05 - Aux):     "
        + _paired_diff("D1_cifar100_ppav_ckks", "D1_cifar100_ppav_ckks", "phase1_aux_test_acc", "final_test_acc")
    )
    print(
        "  7. Strict Fallback Gain (R3 - F02 Packed):   "
        + _paired_diff("F02_alpha0.1_strict_k3_packed_no_fallback", "R3_alpha0.1_strict_k3_aux_fallback")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate CSV summaries, LaTeX tables, and publication figures from PPAV runs."
    )
    parser.add_argument(
        "--results-dir",
        default="outputs/paper_smc2027",
        help="Directory containing completed run subdirectories and optional privacy_eval.json.",
    )
    parser.add_argument(
        "--assets-dir",
        default=None,
        help="Destination directory for generated tables & figures (default: <results-dir>/paper_assets).",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir) if args.assets_dir else results_dir / "paper_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    runs = _load_runs(results_dir)
    if not runs:
        print(f"[Assets] No metrics.json runs found under {results_dir}.")
        return

    grouped = _aggregate_by_tag(runs)

    # Master per-run CSV
    master_rows = [
        {
            "experiment_tag": r.get("experiment_tag", ""),
            "run_name": r["run_name"],
            "seed": r.get("seed", ""),
            "dataset": r.get("dataset_name", "cifar10"),
            "partition": r.get("partition", ""),
            "alpha": r.get("dirichlet_alpha", ""),
            "num_clients": r.get("num_clients", ""),
            "crypto": r.get("crypto_scheme", ""),
            "aggregation": r.get("aggregation_method", ""),
            "cov_mode": r.get("covariance_mode", "diagonal"),
            "cov_shrinkage": r.get("covariance_shrinkage", 0.05),
            "verify_agg": int(bool(r.get("verify_aggregate_enabled", True))),
            "server_clf_mode": r.get("server_classifier_mode", "deep_tail"),
            "concat_budget": r.get("concat_total_budget", ""),
            "cut_layer": r.get("cut_layer", ""),
            "bottleneck_channels": r.get("bottleneck_channels", ""),
            "client_rounds": r.get("client_rounds", ""),
            "aux_acc": r.get("phase1_aux_test_acc", 0.0),
            "final_acc": r.get("final_test_acc", 0.0),
            "server_gain_acc": r.get("server_gain_acc", 0.0),
            "final_macro_f1": r.get("final_macro_f1", 0.0),
            "class_acc_std": r.get("per_class_acc_std", 0.0),
            "worst_class_acc": r.get("worst_class_acc", 0.0),
            "min_obs_class_contrib": r.get("min_observed_class_contributors", 0),
            "suppressed_classes": len(r.get("suppressed_classes", [])),
            "p1_model_mib": r.get("phase1_model_comm_mib", 0.0),
            "upload_mib": r.get("total_upload_ciphertext_mib", 0.0),
            "cov_upload_mib": r.get("phase2_cov_upload_mib", 0.0),
            "total_proto_mib": r.get("total_protocol_comm_mib", 0.0),
            "phase1_sec": r.get("phase1_client_train_sec", 0.0),
            "keygen_sec": r.get("phase2_keygen_sec", 0.0),
            "extract_sec": r.get("phase2_extract_sec", 0.0),
            "verify_sec": r.get("phase2_custodian_verify_sec", 0.0),
            "reconstruct_sec": r.get("phase2_key_reconstruct_sec", 0.0),
            "cov_est_sec": r.get("phase2_cov_estimate_sec", 0.0),
            "crypto_sec": r.get("phase2_encrypt_sec", 0.0)
            + r.get("phase2_aggregate_sec", 0.0)
            + r.get("phase2_decrypt_sec", 0.0),
            "server_sec": r.get("phase3_server_train_sec", 0.0),
            "e2e_sec": _reconstructed_e2e_sec(r),
            "total_sec": r.get("total_runtime_sec", 0.0),
        }
        for r in runs
    ]
    _write_csv(assets_dir / "paper_master_summary.csv", master_rows)

    # Aggregated mean +/- SD CSV
    agg_rows = []
    for tag, items in sorted(grouped.items()):
        first = items[0]
        agg_rows.append(
            {
                "experiment_tag": tag,
                "n_seeds": len(items),
                "dataset": first.get("dataset_name", "cifar10"),
                "partition": first.get("partition", ""),
                "alpha": first.get("dirichlet_alpha", ""),
                "num_clients": first.get("num_clients", ""),
                "crypto": first.get("crypto_scheme", ""),
                "aggregation": first.get("aggregation_method", ""),
                "aux_acc_pct": _fmt_mean_std([x["phase1_aux_test_acc"] for x in items], 100.0),
                "final_acc_pct": _fmt_mean_std([x["final_test_acc"] for x in items], 100.0),
                "server_gain_pp": _fmt_mean_std([x.get("server_gain_acc", 0.0) for x in items], 100.0),
                "macro_f1_pct": _fmt_mean_std([x.get("final_macro_f1", 0.0) for x in items], 100.0),
                "worst_class_pct": _fmt_mean_std([x.get("worst_class_acc", 0.0) for x in items], 100.0),
                "class_sd_pp": _fmt_mean_std([x["per_class_acc_std"] for x in items], 100.0),
                "upload_mib": _fmt_mean_std([x["total_upload_ciphertext_mib"] for x in items], 1.0),
                "cov_upload_mib": _fmt_mean_std(
                    [x.get("phase2_cov_upload_mib", 0.0) for x in items], 1.0, decimals=3
                ),
                "total_proto_mib": _fmt_mean_std(
                    [x.get("total_protocol_comm_mib", 0.0) for x in items], 1.0
                ),
                "keygen_sec": _fmt_mean_std(
                    [x.get("phase2_keygen_sec", 0.0) for x in items], 1.0, decimals=3
                ),
                "verify_sec": _fmt_mean_std(
                    [x.get("phase2_custodian_verify_sec", 0.0) for x in items], 1.0, decimals=3
                ),
                "cov_est_sec": _fmt_mean_std(
                    [x.get("phase2_cov_estimate_sec", 0.0) for x in items], 1.0, decimals=3
                ),
                "crypto_sec": _fmt_mean_std(
                    [
                        x["phase2_encrypt_sec"] + x["phase2_aggregate_sec"] + x["phase2_decrypt_sec"]
                        for x in items
                    ],
                    1.0,
                ),
                "server_sec": _fmt_mean_std(
                    [x.get("phase3_server_train_sec", 0.0) for x in items], 1.0
                ),
                "e2e_sec": _fmt_mean_std([_reconstructed_e2e_sec(x) for x in items], 1.0),
            }
        )
    _write_csv(assets_dir / "paper_aggregated_stats.csv", agg_rows)
    _generate_paired_comparisons(grouped, assets_dir)

    privacy_path = results_dir / "privacy_eval.json"
    privacy_report = None
    if privacy_path.exists():
        with privacy_path.open("r", encoding="utf-8") as fh:
            privacy_report = json.load(fh)

    _generate_tables(grouped, privacy_report, assets_dir)
    _generate_figures(grouped, assets_dir)
    _print_hypothesis_checks(grouped)
    print(f"\n[Assets] Generated CSVs, LaTeX tables, and figures under {assets_dir}")


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value using regularized incomplete beta (no scipy needed)."""
    if df < 1:
        return 1.0
    if not math.isfinite(t_stat):
        return 0.0
    x = float(df) / (float(df) + float(t_stat) * float(t_stat))
    a = 0.5 * float(df)
    b = 0.5
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        ib = bt * _betacf(a, b, x) / a
    else:
        ib = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return float(max(0.0, min(1.0, ib)))


def _generate_paired_comparisons(
    grouped: dict[str, list[dict[str, Any]]],
    assets_dir: Path,
) -> None:
    """P08 & WP6: Paired per-seed deltas, 95% t-CIs, Cohen's d_z effect sizes & exact p-values."""
    pairs = [
        ("R4_cifar10_secagg_class_proto", "T02b_ampere_comm_matched_secagg", "CIFAR-10 PPAV-SecAgg vs Ampere-200 (0.781 MiB)"),
        ("WP3_cifar10_secagg_linear", "T02b_ampere_comm_matched_secagg", "CIFAR-10 SecAgg-Linear vs Ampere-200 (0.781 MiB)"),
        ("WP3_cifar100_secagg_linear", "R1_cifar100_ppav_ckks_packed", "CIFAR-100 SecAgg-Linear vs CKKS-DeepTail"),
        ("T08_cifar10_channel_cov", "R1_cifar10_ppav_ckks_packed", "CIFAR-10 ChannelCov vs Diagonal"),
        ("T09_cifar100_channel_cov", "R1_cifar100_ppav_ckks_packed", "CIFAR-100 ChannelCov vs Diagonal"),
        ("T10_alpha0.1_channel_cov", "H01_alpha0.1_ppav_ckks", "Alpha=0.1 ChannelCov vs Diagonal"),
        ("R1_cifar10_ppav_ckks_packed", "T01_ampere_balanced_510", "PPAV Packed vs Ampere-510"),
        ("R1_cifar10_ppav_ckks_packed", "T02_ampere_comm_matched_ckks", "PPAV Packed vs Ampere-2427"),
        ("R1_cifar10_ppav_ckks_packed", "T03_cifar10_stat_gaussian_nb", "PPAV DeepTail vs GaussianNB"),
        ("R1_cifar10_ppav_ckks_packed", "T03b_cifar10_stat_linear_calib", "PPAV DeepTail vs LinearCalib"),
        ("T06_ablation_packed_verify_on", "T06_ablation_packed_verify_off", "Custodian Verify ON vs OFF"),
        ("WP1_cifar10_fusion_fixed", "T06_ablation_packed_verify_on", "CIFAR-10 Fusion-Fixed vs Verified DeepTail"),
        ("WP1_cifar10_fusion_confidence", "T06_ablation_packed_verify_on", "CIFAR-10 Fusion-Confidence vs Verified DeepTail"),
        ("WP1_cifar10_fusion_class_specific", "T06_ablation_packed_verify_on", "CIFAR-10 Fusion-ClassSpecific vs Verified DeepTail"),
        ("WP1_cifar100_fusion_fixed", "T03b_cifar100_stat_linear_calib", "CIFAR-100 Fusion-Fixed vs LinearCalib"),
        ("WP1_cifar100_fusion_confidence", "T03b_cifar100_stat_linear_calib", "CIFAR-100 Fusion-Confidence vs LinearCalib"),
        ("WP1_cifar100_fusion_class_specific", "T03b_cifar100_stat_linear_calib", "CIFAR-100 Fusion-ClassSpecific vs LinearCalib"),
        ("WP1_alpha0.1_strict_ext_fusion_confidence", "T06_alpha0.1_strict_k3_n10_rho08_fallback", "Alpha=0.1 Strict Fusion vs Fallback"),
        ("WP2_cifar100_lda", "R1_cifar100_ppav_ckks_packed", "CIFAR-100 LDA vs DeepTail"),
        ("WP2_cifar100_mlp", "R1_cifar100_ppav_ckks_packed", "CIFAR-100 MLP vs DeepTail"),
        ("WP2_cifar100_aux_kd_linear", "T03b_cifar100_stat_linear_calib", "CIFAR-100 Aux-KD Linear vs LinearCalib"),
        ("T13_mobilenetv2_ppav_ckks_packed", "T12_mobilenetv2_ampere_plain", "MobileNetV2 CIFAR-10 PPAV vs Ampere"),
        ("T13c_mobilenetv2_cifar100_ppav_linear", "T12_mobilenetv2_cifar100_ampere_plain", "MobileNetV2 CIFAR-100 PPAV-Linear vs Ampere"),
        # 4-Dataset Main Benchmark Paired Comparisons (CIFAR-100, GTSRB, EuroSAT)
        ("WP3_cifar100_secagg_linear", "M4_cifar100_ampere_secagg_matched", "CIFAR-100 SecAgg-Linear vs Ampere-SecAgg-Budget"),
        ("M4_cifar100_ppav_ckks_verified", "M4_cifar100_ampere_ckks_matched", "CIFAR-100 CKKS-Verified vs Ampere-CKKS-Budget"),
        ("WP1_cifar100_fusion_confidence", "M4_cifar100_ppav_ckks_verified", "CIFAR-100 PPAV-Enhanced vs CKKS-Verified"),
        ("M4_gtsrb_ppav_secagg", "M4_gtsrb_ampere_secagg_matched", "GTSRB PPAV-SecAgg vs Ampere-SecAgg-Budget (860)"),
        ("M4_gtsrb_ppav_secagg_linear", "M4_gtsrb_ampere_secagg_matched", "GTSRB SecAgg-Linear vs Ampere-SecAgg-Budget (860)"),
        ("M4_gtsrb_ppav_ckks_verified", "M4_gtsrb_ampere_ckks_matched", "GTSRB CKKS-Verified vs Ampere-CKKS-Budget (8,899)"),
        ("M4_gtsrb_ppav_ckks_verified", "M4_gtsrb_ampere_workload_matched", "GTSRB CKKS-Verified vs Ampere-Workload-Matched (1,333)"),
        ("M4_gtsrb_ppav_enhanced_fusion", "M4_gtsrb_ppav_ckks_verified", "GTSRB PPAV-Enhanced vs CKKS-Verified"),
        ("M4_eurosat_ppav_secagg", "M4_eurosat_ampere_secagg_matched", "EuroSAT PPAV-SecAgg vs Ampere-SecAgg-Budget (200)"),
        ("M4_eurosat_ppav_secagg_linear", "M4_eurosat_ampere_secagg_matched", "EuroSAT SecAgg-Linear vs Ampere-SecAgg-Budget (200)"),
        ("M4_eurosat_ppav_ckks_verified", "M4_eurosat_ampere_ckks_matched", "EuroSAT CKKS-Verified vs Ampere-CKKS-Budget (2,427)"),
        ("M4_eurosat_ppav_ckks_verified", "M4_eurosat_ampere_workload_matched", "EuroSAT CKKS-Verified vs Ampere-Workload-Matched (510)"),
        ("M4_eurosat_ppav_enhanced_fusion", "M4_eurosat_ppav_ckks_verified", "EuroSAT PPAV-Enhanced vs CKKS-Verified"),
    ]
    # Exact two-sided 95% t critical values for df = 1..15
    t_crit_95 = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    }

    rows: list[dict[str, Any]] = []
    json_out: list[dict[str, Any]] = []
    for tag_a, tag_b, label in pairs:
        runs_a = {int(r["seed"]): r for r in grouped.get(tag_a, []) if "seed" in r}
        runs_b = {int(r["seed"]): r for r in grouped.get(tag_b, []) if "seed" in r}
        common_seeds = sorted(set(runs_a.keys()) & set(runs_b.keys()))
        if not common_seeds:
            continue
        deltas_acc = np.array(
            [(runs_a[s]["final_test_acc"] - runs_b[s]["final_test_acc"]) * 100.0 for s in common_seeds],
            dtype=np.float64,
        )
        deltas_f1 = np.array(
            [
                (runs_a[s].get("final_macro_f1", 0.0) - runs_b[s].get("final_macro_f1", 0.0)) * 100.0
                for s in common_seeds
            ],
            dtype=np.float64,
        )
        deltas_worst = np.array(
            [
                (runs_a[s].get("worst_class_acc", 0.0) - runs_b[s].get("worst_class_acc", 0.0)) * 100.0
                for s in common_seeds
            ],
            dtype=np.float64,
        )
        n = len(common_seeds)
        mean_d = float(np.mean(deltas_acc))
        sd_d = float(np.std(deltas_acc, ddof=1)) if n > 1 else 0.0
        se_d = sd_d / np.sqrt(n) if n > 1 else 0.0
        t_val = mean_d / se_d if se_d > 1e-12 else 0.0
        cohens_dz = mean_d / sd_d if sd_d > 1e-12 else 0.0
        p_val = _student_t_two_sided_pvalue(t_val, n - 1) if n > 1 else 1.0
        ci_half = t_crit_95.get(n - 1, 1.96) * se_d if n > 1 else 0.0

        row = {
            "comparison": label,
            "method_a": tag_a,
            "method_b": tag_b,
            "n_paired": n,
            "paired_seeds": ",".join(str(s) for s in common_seeds),
            "delta_acc_pp_mean": f"{mean_d:+.2f}",
            "delta_acc_pp_sd": f"{sd_d:.2f}",
            "ci95_low_pp": f"{mean_d - ci_half:+.2f}",
            "ci95_high_pp": f"{mean_d + ci_half:+.2f}",
            "cohens_dz": f"{cohens_dz:+.3f}",
            "paired_t_stat": f"{t_val:+.3f}",
            "p_value_two_sided": f"{p_val:.4f}",
            "delta_macro_f1_pp_mean": f"{float(np.mean(deltas_f1)):+.2f}",
            "delta_worst_cls_pp_mean": f"{float(np.mean(deltas_worst)):+.2f}",
        }
        rows.append(row)
        json_out.append(
            {
                **row,
                "per_seed_delta_acc_pp": {
                    str(s): float(d) for s, d in zip(common_seeds, deltas_acc.tolist())
                },
            }
        )

    if rows:
        _write_csv(assets_dir / "paired_comparisons.csv", rows)
        with (assets_dir / "paired_comparisons.json").open("w", encoding="utf-8") as fh:
            json.dump(json_out, fh, indent=2)


if __name__ == "__main__":
    main()
