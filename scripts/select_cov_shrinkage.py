#!/usr/bin/env python3
"""Leak-Free Validation Selection of Channel Covariance Shrinkage lambda in {0.0, 0.05, 0.1}.

Uses seed 42 saved Phase 1 checkpoints on CIFAR-10 and CIFAR-100.
To avoid tuning hyperparameters on the test set:
  1. Deterministically splits each client's extracted training activations into 80%
     statistics-estimation data and 20% held-out validation activations (stratified per class).
  2. Runs real Packed CKKS `channel_shared` aggregation on the 80% split for each
     lambda in {0.0, 0.05, 0.1} (plus diagonal baseline reference).
  3. Trains a fresh server tail (`server_net`) on the synthetic activations from each lambda.
  4. Evaluates validation accuracy, macro-F1, worst-class accuracy, and SWD/MMD on the
     held-out 20% real activations (never touching the CIFAR test set).
  5. Recommends the selected lambda* per dataset before running seeds 43 and 44.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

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
from ppav.sfl.training_server import TrainingServer  # noqa: E402
from ppav.shamir.custodian import DecryptionGate  # noqa: E402


def _stratified_val_split(
    acts: np.ndarray,
    lbls: np.ndarray,
    val_fraction: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_idx: list[int] = []
    val_idx: list[int] = []
    for cls in sorted(set(lbls.tolist())):
        pos = np.where(lbls == cls)[0]
        perm = rng.permutation(pos)
        n_val = int(round(len(perm) * val_fraction)) if len(perm) >= 5 else 0
        val_idx.extend(perm[:n_val].tolist())
        train_idx.extend(perm[n_val:].tolist())
    train_idx.sort()
    val_idx.sort()
    return acts[train_idx], lbls[train_idx], acts[val_idx], lbls[val_idx]


@torch.no_grad()
def _eval_server_on_activations(
    server_net: torch.nn.Module,
    val_acts: np.ndarray,
    val_lbls: np.ndarray,
    device: torch.device,
    num_classes: int,
    batch_size: int = 128,
) -> dict[str, float]:
    server_net.to(device).eval()
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(val_acts.astype(np.float32)),
            torch.from_numpy(val_lbls.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=False,
    )
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    all_preds, all_targets = [], []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = server_net(x)
        total_loss += float(criterion(logits, y).item())
        all_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
        all_targets.append(y.detach().cpu().numpy())
    summary = TrainingServer._summarize_predictions(all_preds, all_targets, total_loss, num_classes)
    return {
        "val_acc": float(summary["accuracy"]),
        "val_macro_f1": float(summary["macro_f1"]),
        "val_worst_class_acc": float(summary["worst_class_acc"]),
        "val_loss": float(summary["loss"]),
    }


def select_shrinkage_for_dataset(
    dataset: str,
    seed: int,
    lambdas: list[float],
    val_fraction: float,
    base_configs: list[Path],
    ckpt_dir: Path,
    cifar100_rounds: int = 10,
) -> dict[str, Any]:
    rounds = 10 if dataset == "cifar10" else cifar100_rounds
    ckpt_path = ckpt_dir / f"{dataset}_dir0.5_n5_cut3_bn16_r{rounds}_s{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing Phase 1 seed-{seed} checkpoint: {ckpt_path}")

    synth_n = 50 if dataset == "cifar10" else 20
    overrides = [
        f"seed={seed}",
        f"dataset.name={dataset}",
        f"aggregation.synthetic_samples_per_prototype={synth_n}",
    ]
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
    split_rng = np.random.default_rng(seed * 31 + 7)
    train_splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    val_x_list, val_y_list = [], []

    with torch.no_grad():
        for cid in client_ids:
            xs, ys = [], []
            for imgs, lbls in bundle.client_extract_loaders[cid]:
                xs.append(client_net(imgs.to(device)).detach().cpu().numpy().astype(np.float32))
                ys.append(lbls.numpy().astype(np.int64))
            cx = np.concatenate(xs, axis=0)
            cy = np.concatenate(ys, axis=0)
            tx, ty, vx, vy = _stratified_val_split(cx, cy, val_fraction=val_fraction, rng=split_rng)
            train_splits[cid] = (tx, ty)
            if len(vx) > 0:
                val_x_list.append(vx)
                val_y_list.append(vy)

    val_acts = np.concatenate(val_x_list, axis=0)
    val_lbls = np.concatenate(val_y_list, axis=0)

    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)
    crypto = build_crypto_backend(cfg.crypto)
    pub_ctx, secret = crypto.keygen()
    pub_ctx.metadata["client_ids"] = list(client_ids)

    candidates: list[dict[str, Any]] = []
    # Evaluate diagonal reference + each channel_shared lambda
    eval_grid: list[tuple[str, float]] = [("diagonal", 1.0)] + [
        ("channel_shared", lam) for lam in lambdas
    ]

    for cov_mode, lam in eval_grid:
        set_global_seed(seed)
        rng = np.random.default_rng(seed)
        pub_ctx.metadata["session_id"] = f"valsel_{dataset}_{cov_mode}_{lam}_{seed}"
        pub_ctx.metadata["release_scope"] = f"valsel_scope_{dataset}_{cov_mode}_{lam}_{seed}"
        gate = build_decryption_gate(secret, pub_ctx, cfg.shamir, auth_keys)
        agg = ClassProtoAggregator(
            num_classes=bundle.num_classes,
            estimate_variance=True,
            synthetic_samples_per_prototype=synth_n,
            min_class_contributors=1,
            pack_classes=True,
            covariance_mode=cov_mode,
            covariance_shrinkage=lam,
        )
        uploads = [
            agg.client_prepare(cid, *train_splits[cid], crypto, pub_ctx, auth_keys[cid], rng)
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

        # Train fresh server tail from scratch
        fresh_split = build_split_model(cfg.model, num_classes=bundle.num_classes)
        ts = TrainingServer(server_net=fresh_split.server_net, num_classes=bundle.num_classes)
        ts.train_on_activations(ds, cfg.ampere, device, gpu_ids=None)
        val_metrics = _eval_server_on_activations(
            ts.server_net, val_acts, val_lbls, device, bundle.num_classes
        )
        fid = evaluate_class_distribution_fidelity(
            real_acts=val_acts,
            real_labels=val_lbls,
            synth_acts=ds.activations,
            synth_labels=ds.hard_labels,
            num_classes=bundle.num_classes,
            num_projections=64,
            seed=seed,
        )
        candidates.append(
            {
                "covariance_mode": cov_mode,
                "shrinkage": float(lam),
                **val_metrics,
                "val_swd": float(fid["prior_weighted_swd"]),
                "val_mmd": float(fid["prior_weighted_mmd"]),
                "cov_est_sec": float(ds.stats.get("cov_total_est_sec", 0.0)),
                "upload_mib": float(sum(u.total_bytes for u in uploads) / (1024 * 1024)),
            }
        )

    cov_only = [c for c in candidates if c["covariance_mode"] == "channel_shared"]
    best = max(cov_only, key=lambda c: (c["val_acc"], c["val_macro_f1"], -c["val_swd"]))
    return {
        "dataset": dataset,
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "num_val_samples": int(len(val_lbls)),
        "selected_lambda": float(best["shrinkage"]),
        "selected_val_acc": float(best["val_acc"]),
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validation-based selection of channel covariance shrinkage lambda in {0.0, 0.05, 0.1}."
    )
    parser.add_argument(
        "--base-configs",
        nargs="+",
        default=["configs/base.yaml", "configs/paper_smc2027.yaml"],
    )
    parser.add_argument("--results-dir", default="outputs/paper_smc2027")
    parser.add_argument("--datasets", nargs="+", default=["cifar10", "cifar100"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.05, 0.1])
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--cifar100-rounds", type=int, default=10)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    ckpt_dir = results_dir / "checkpoints"
    base_cfgs = [Path(p) for p in args.base_configs]

    report: dict[str, Any] = {}
    for ds in args.datasets:
        report[ds] = select_shrinkage_for_dataset(
            dataset=ds,
            seed=args.seed,
            lambdas=args.lambdas,
            val_fraction=args.val_fraction,
            base_configs=base_cfgs,
            ckpt_dir=ckpt_dir,
            cifar100_rounds=args.cifar100_rounds,
        )

    out_path = results_dir / "cov_shrinkage_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print("=" * 76)
    print("CHANNEL COVARIANCE SHRINKAGE VALIDATION SELECTION (SEED 42, HELD-OUT VAL)")
    print("=" * 76)
    for ds, rep in report.items():
        print(f"  [{ds}] Selected lambda* = {rep['selected_lambda']} (val_acc={rep['selected_val_acc']:.4f})")
        for cand in rep["candidates"]:
            print(
                f"    - {cand['covariance_mode']:14s} lam={cand['shrinkage']:.2f} | "
                f"val_acc={cand['val_acc']:.4f} | val_f1={cand['val_macro_f1']:.4f} | "
                f"val_swd={cand['val_swd']:.4f}"
            )
    print(f"Saved shrinkage validation report to {out_path}")


if __name__ == "__main__":
    main()
