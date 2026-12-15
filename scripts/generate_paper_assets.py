#!/usr/bin/env python3
"""Aggregate IEEE SMC 2027 run artifacts into summary CSVs, LaTeX tables, and figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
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
        ("PPAV (CKKS Proto)", "B05_ppav_ckks_proto", "o"),
        ("Plaintext Proto", "B04_plain_class_proto", "s"),
        ("Ampere (Plain Full)", "B03_ampere_plain_concat", "^"),
        ("CKKS No-BN (16,384-D)", "A01_cut3_no_bottleneck_ckks", "D"),
        ("CKKS Multi-Proto", "E01_cut3_ckks_multi_proto", "v"),
        ("CKKS Mixup", "E01_cut3_ckks_mixup", "P"),
        ("CKKS Concat (cap=1k)", "E01_cut3_ckks_concat_cap1000", "X"),
        ("Paillier Proto", "B06_paillier_class_proto", "*"),
    ]
    pts = []
    for label, tag, marker in tradeoff_tags:
        items = grouped.get(tag, [])
        if not items:
            continue
        x = float(np.mean([i["total_upload_ciphertext_mib"] for i in items]))
        y = float(np.mean([i["final_test_acc"] for i in items]) * 100.0)
        yerr = float(np.std([i["final_test_acc"] for i in items]) * 100.0)
        pts.append((label, x, y, yerr, marker))

    if pts:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for label, x, y, yerr, marker in pts:
            ax.errorbar(
                max(x, 0.1), y, yerr=yerr, fmt=marker, markersize=8, capsize=3, label=label
            )
        ax.set_xscale("log")
        ax.set_xlabel("Activation Upload Volume (MiB, log scale)")
        ax.set_ylabel("Final Test Accuracy (%)")
        ax.set_title("Accuracy vs. Communication Trade-off (CIFAR-10, Cut 3, 10 Rounds)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.5, loc="best")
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
                stds.append(float(np.std(vals)))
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
    scale_amp = ["B03_ampere_plain_concat", "E02_scale_n10_ampere_plain", "E02_scale_n20_ampere_plain"]
    if any(t in grouped for t in scale_ppav[1:]):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
        for label, tags, is_aux in [
            ("B01: Aux Classifier", scale_ppav, True),
            ("B03: Ampere (Plain Full)", scale_amp, False),
            ("B05: PPAV (CKKS Proto)", scale_ppav, False),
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
                yerrs.append(float(np.std(vals)))
            if xs:
                ax1.errorbar(xs, ys, yerr=yerrs, marker="o", capsize=4, label=label)
        ax1.set_xticks(scale_x)
        ax1.set_xlabel("Number of Clients (N)")
        ax1.set_ylabel("Test Accuracy (%)")
        ax1.set_title("Accuracy vs. Client Count")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(fontsize=7.5)

        for label, tags in [("B03: Ampere (Plain Full)", scale_amp), ("B05: PPAV (CKKS Proto)", scale_ppav)]:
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
        ax2.set_xlabel("Number of Clients (N)")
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
            "total_proto_mib": r.get("total_protocol_comm_mib", 0.0),
            "phase1_sec": r.get("phase1_client_train_sec", 0.0),
            "extract_sec": r.get("phase2_extract_sec", 0.0),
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
                "total_proto_mib": _fmt_mean_std(
                    [x.get("total_protocol_comm_mib", 0.0) for x in items], 1.0
                ),
                "crypto_sec": _fmt_mean_std(
                    [
                        x["phase2_encrypt_sec"] + x["phase2_aggregate_sec"] + x["phase2_decrypt_sec"]
                        for x in items
                    ],
                    1.0,
                ),
                "e2e_sec": _fmt_mean_std([_reconstructed_e2e_sec(x) for x in items], 1.0),
            }
        )
    _write_csv(assets_dir / "paper_aggregated_stats.csv", agg_rows)

    privacy_path = results_dir / "privacy_eval.json"
    privacy_report = None
    if privacy_path.exists():
        with privacy_path.open("r", encoding="utf-8") as fh:
            privacy_report = json.load(fh)

    _generate_tables(grouped, privacy_report, assets_dir)
    _generate_figures(grouped, assets_dir)
    _print_hypothesis_checks(grouped)
    print(f"\n[Assets] Generated CSVs, LaTeX tables, and figures under {assets_dir}")


if __name__ == "__main__":
    main()
