#!/usr/bin/env python3
"""Section 8.2 Empirical Validation: Distribution Fidelity (SWD & RBF-MMD).

Compares real client activation distributions P_c against synthetic approximations Q_c
produced by Diagonal Gaussian vs. Shared Channel-Covariance Gaussian (Packed CKKS)
using saved Phase 1 checkpoints on CIFAR-10 and CIFAR-100.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.aggregation.class_proto import ClassProtoAggregator  # noqa: E402
from ppav.config import load_config  # noqa: E402
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate  # noqa: E402
from ppav.data.datasets import load_dataset_splits  # noqa: E402
from ppav.metrics.distribution import evaluate_class_distribution_fidelity  # noqa: E402
from ppav.models.split_backbone import build_split_model  # noqa: E402
from ppav.sfl.orchestrator import resolve_device, set_global_seed  # noqa: E402
from ppav.shamir.custodian import DecryptionGate  # noqa: E402


def evaluate_fidelity_for_seed(
    dataset: str,
    seed: int,
    base_configs: list[Path],
    ckpt_dir: Path,
    shrinkage: float = 0.05,
    synth_per_class: int = 200,
    num_projections: int = 128,
    cifar100_rounds: int = 10,
) -> dict[str, Any]:
    ckpt_name = (
        f"cifar10_dir0.5_n5_cut3_bn16_r10_s{seed}.pt"
        if dataset == "cifar10"
        else f"cifar100_dir0.5_n5_cut3_bn16_r{cifar100_rounds}_s{seed}.pt"
    )
    ckpt_path = ckpt_dir / ckpt_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing Phase 1 checkpoint: {ckpt_path}")

    overrides = [f"seed={seed}", f"dataset.name={dataset}"]
    if dataset == "cifar100":
        overrides.append("dataset.num_classes=100")

    cfg = load_config(
        [*base_configs, Path("configs/crypto/ckks.yaml"), Path("configs/aggregation/class_proto.yaml")],
        overrides=overrides,
    )
    set_global_seed(seed)
    device = resolve_device(cfg.device)
    bundle = load_dataset_splits(cfg.dataset, seed=seed)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    split_model = build_split_model(cfg.model, num_classes=bundle.num_classes)
    split_model.client_net.load_state_dict(ckpt["client_state"])
    client_net = split_model.client_net.to(device).eval()

    client_ids = list(bundle.client_extract_loaders.keys())
    per_client_acts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_x, all_y = [], []
    with torch.no_grad():
        for cid in client_ids:
            xs, ys = [], []
            for imgs, lbls in bundle.client_extract_loaders[cid]:
                xs.append(client_net(imgs.to(device)).detach().cpu().numpy().astype(np.float32))
                ys.append(lbls.numpy().astype(np.int64))
            cx = np.concatenate(xs, axis=0)
            cy = np.concatenate(ys, axis=0)
            per_client_acts[cid] = (cx, cy)
            all_x.append(cx)
            all_y.append(cy)

    real_acts = np.concatenate(all_x, axis=0)
    real_lbls = np.concatenate(all_y, axis=0)

    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(cfg.crypto)
    pub_ctx, secret = crypto.keygen()
    pub_ctx.metadata["client_ids"] = list(client_ids)

    mode_results: dict[str, Any] = {}
    for cov_mode in ("diagonal", "channel_shared"):
        rng = np.random.default_rng(seed)
        pub_ctx.metadata["session_id"] = f"fid_{dataset}_{cov_mode}_{seed}"
        pub_ctx.metadata["release_scope"] = f"fid_scope_{dataset}_{cov_mode}_{seed}"
        gate = build_decryption_gate(secret, pub_ctx, cfg.shamir, auth_keys)
        agg = ClassProtoAggregator(
            num_classes=bundle.num_classes,
            estimate_variance=True,
            synthetic_samples_per_prototype=synth_per_class,
            min_class_contributors=1,
            pack_classes=True,
            covariance_mode=cov_mode,
            covariance_shrinkage=shrinkage,
        )
        uploads = [
            agg.client_prepare(cid, *per_client_acts[cid], crypto, pub_ctx, auth_keys[cid], rng)
            for cid in client_ids
        ]
        enc_agg = agg.server_aggregate(uploads, crypto, pub_ctx, rng)
        dec_vecs = crypto.decrypt_batch_with_gate(
            enc_agg.encrypted_vectors,
            pub_ctx=pub_ctx,
            gate=gate,
            manifest=enc_agg.manifest,
            verify_aggregate_fn=enc_agg.verify_aggregate_fn,
        )
        ds = agg.post_decrypt(dec_vecs, enc_agg, rng)
        assert ds.hard_labels is not None
        fid = evaluate_class_distribution_fidelity(
            real_acts=real_acts,
            real_labels=real_lbls,
            synth_acts=ds.activations,
            synth_labels=ds.hard_labels,
            num_classes=bundle.num_classes,
            num_projections=num_projections,
            seed=seed,
        )
        mode_results[cov_mode] = {
            "prior_weighted_swd": fid["prior_weighted_swd"],
            "mean_class_swd": fid["mean_class_swd"],
            "prior_weighted_mmd": fid["prior_weighted_mmd"],
            "mean_class_mmd": fid["mean_class_mmd"],
            "mean_abs_channel_corr": float(ds.stats.get("mean_abs_channel_corr", 0.0)),
            "upload_mib": float(sum(u.total_bytes for u in uploads) / (1024 * 1024)),
        }

    return {
        "dataset": dataset,
        "seed": int(seed),
        "shrinkage": float(shrinkage),
        "diagonal": mode_results["diagonal"],
        "channel_shared": mode_results["channel_shared"],
        "swd_reduction_pct": float(
            100.0
            * (mode_results["diagonal"]["prior_weighted_swd"] - mode_results["channel_shared"]["prior_weighted_swd"])
            / max(mode_results["diagonal"]["prior_weighted_swd"], 1e-12)
        ),
        "mmd_reduction_pct": float(
            100.0
            * (mode_results["diagonal"]["prior_weighted_mmd"] - mode_results["channel_shared"]["prior_weighted_mmd"])
            / max(mode_results["diagonal"]["prior_weighted_mmd"], 1e-12)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SWD & RBF-MMD distribution fidelity (Diagonal vs. Shared Channel Covariance)."
    )
    parser.add_argument(
        "--base-configs",
        nargs="+",
        default=["configs/base.yaml", "configs/paper_smc2027.yaml"],
    )
    parser.add_argument("--results-dir", default="outputs/paper_smc2027")
    parser.add_argument("--datasets", nargs="+", default=["cifar10", "cifar100"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--shrinkage", type=float, default=0.05)
    parser.add_argument("--synth-per-class", type=int, default=200)
    parser.add_argument("--num-projections", type=int, default=128)
    parser.add_argument("--cifar100-rounds", type=int, default=10)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ckpt_dir = results_dir / "checkpoints"
    base_cfgs = [Path(p) for p in args.base_configs]

    all_reports: dict[str, Any] = {}
    for ds in args.datasets:
        per_seed = []
        for s in args.seeds:
            try:
                per_seed.append(
                    evaluate_fidelity_for_seed(
                        dataset=ds,
                        seed=s,
                        base_configs=base_cfgs,
                        ckpt_dir=ckpt_dir,
                        shrinkage=args.shrinkage,
                        synth_per_class=args.synth_per_class,
                        num_projections=args.num_projections,
                        cifar100_rounds=args.cifar100_rounds,
                    )
                )
            except FileNotFoundError as exc:
                print(f"[SKIP] {exc}")
        if per_seed:
            ddof = 1 if len(per_seed) > 1 else 0
            diag_swd = [r["diagonal"]["prior_weighted_swd"] for r in per_seed]
            cov_swd = [r["channel_shared"]["prior_weighted_swd"] for r in per_seed]
            diag_mmd = [r["diagonal"]["prior_weighted_mmd"] for r in per_seed]
            cov_mmd = [r["channel_shared"]["prior_weighted_mmd"] for r in per_seed]
            all_reports[ds] = {
                "diagonal_swd_mean": float(np.mean(diag_swd)),
                "diagonal_swd_sd": float(np.std(diag_swd, ddof=ddof)),
                "channel_cov_swd_mean": float(np.mean(cov_swd)),
                "channel_cov_swd_sd": float(np.std(cov_swd, ddof=ddof)),
                "diagonal_mmd_mean": float(np.mean(diag_mmd)),
                "diagonal_mmd_sd": float(np.std(diag_mmd, ddof=ddof)),
                "channel_cov_mmd_mean": float(np.mean(cov_mmd)),
                "channel_cov_mmd_sd": float(np.std(cov_mmd, ddof=ddof)),
                "per_seed": per_seed,
            }

    out_path = results_dir / "distribution_fidelity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(all_reports, fh, indent=2)

    print("=" * 76)
    print("DISTRIBUTION FIDELITY SUMMARY (SWD & RBF-MMD)")
    print("=" * 76)
    for ds, rep in all_reports.items():
        print(
            f"  {ds:9s} | SWD: diag={rep['diagonal_swd_mean']:.4f} ± {rep['diagonal_swd_sd']:.4f} "
            f"-> cov={rep['channel_cov_swd_mean']:.4f} ± {rep['channel_cov_swd_sd']:.4f} | "
            f"MMD: diag={rep['diagonal_mmd_mean']:.4f} -> cov={rep['channel_cov_mmd_mean']:.4f}"
        )
    print(f"Saved distribution fidelity report to {out_path}")


if __name__ == "__main__":
    main()
