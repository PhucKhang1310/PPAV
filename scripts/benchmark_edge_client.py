#!/usr/bin/env python3
"""T14 (Optional): CPU-Only Edge Client Microbenchmark (ResNet-18 & MobileNetV2).

Measures single-client edge workload on constrained CPU thread budgets (1, 2, 4 threads):
  - Phase 2 deterministic activation extraction (10,000 samples = 1 UAV share of CIFAR-10)
  - Packed CKKS encryption (Diagonal vs. Shared Channel Covariance)
  - Bonawitz SecAgg pairwise + self masking
  - Peak process RSS memory (MiB) where supported by OS

Outputs `outputs/paper_smc2027/edge_client_benchmark.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.aggregation.class_proto import ClassProtoAggregator  # noqa: E402
from ppav.config import CryptoConfig, ModelConfig  # noqa: E402
from ppav.crypto.registry import build_crypto_backend  # noqa: E402
from ppav.models.split_backbone import build_split_model  # noqa: E402
from ppav.shamir.custodian import DecryptionGate  # noqa: E402


def _peak_rss_mib() -> float | None:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes
        if sys.platform == "darwin":
            return float(usage / (1024.0 * 1024.0))
        return float(usage / 1024.0)
    except ImportError:
        return None


def benchmark_client_profile(
    backbone: str,
    num_threads: int,
    num_samples: int = 1000,
    num_classes: int = 10,
    batch_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    torch.set_num_threads(int(num_threads))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model_cfg = ModelConfig(backbone=backbone, cut_layer=3, bottleneck_channels=16)
    split = build_split_model(model_cfg, num_classes=num_classes)
    client_net = split.client_net.to("cpu").eval()
    client_params = sum(p.numel() for p in client_net.parameters())

    images = torch.randn(num_samples, 3, 32, 32)
    labels = np.arange(num_samples, dtype=np.int64) % num_classes

    # 1. Measure activation extraction latency on CPU
    t_ext = time.perf_counter()
    acts_parts = []
    with torch.no_grad():
        for start in range(0, num_samples, batch_size):
            acts_parts.append(client_net(images[start : start + batch_size]).numpy().astype(np.float32))
    acts = np.concatenate(acts_parts, axis=0)
    extract_sec = time.perf_counter() - t_ext
    ext_ms_per_img = (extract_sec / max(num_samples, 1)) * 1000.0

    auth_keys = DecryptionGate.generate_client_auth_keys(["uav_0", "uav_1", "uav_2", "uav_3", "uav_4"])

    # 2. Packed CKKS (Diagonal and Shared Channel Covariance)
    ckks_diag: dict[str, Any] = {"available": False}
    ckks_cov: dict[str, Any] = {"available": False}
    try:
        ckks = build_crypto_backend(
            CryptoConfig(
                scheme="ckks",
                ckks_poly_modulus_degree=8192,
                ckks_coeff_mod_bit_sizes=[60, 40, 40, 60],
                ckks_global_scale_bits=40,
            )
        )
        pub_ctx, _ = ckks.keygen()
        pub_ctx.metadata["client_ids"] = list(auth_keys.keys())
        pub_ctx.metadata["session_id"] = f"edge_{backbone}_{num_threads}"

        for mode_name, target_dict in (("diagonal", ckks_diag), ("channel_shared", ckks_cov)):
            agg = ClassProtoAggregator(
                num_classes=num_classes,
                estimate_variance=True,
                synthetic_samples_per_prototype=0,
                pack_classes=True,
                covariance_mode=mode_name,
            )
            t_enc = time.perf_counter()
            up = agg.client_prepare("uav_0", acts, labels, ckks, pub_ctx, auth_keys["uav_0"], rng)
            enc_sec = time.perf_counter() - t_enc
            target_dict.update(
                {
                    "available": True,
                    "encrypt_sec": float(enc_sec),
                    "upload_mib": float(up.total_bytes / (1024.0 * 1024.0)),
                    "cov_upload_mib": float(up.payload.get("cov_upload_bytes", 0) / (1024.0 * 1024.0)),
                }
            )
    except ImportError as exc:
        ckks_diag["reason"] = str(exc)
        ckks_cov["reason"] = str(exc)

    # 3. SecAgg pairwise masking
    secagg = build_crypto_backend(CryptoConfig(scheme="secagg"))
    sa_pub, _ = secagg.keygen()
    sa_pub.metadata["client_ids"] = list(auth_keys.keys())
    sa_agg = ClassProtoAggregator(
        num_classes=num_classes,
        estimate_variance=True,
        synthetic_samples_per_prototype=0,
        pack_classes=False,
    )
    t_sa = time.perf_counter()
    sa_up = sa_agg.client_prepare("uav_0", acts, labels, secagg, sa_pub, auth_keys["uav_0"], rng)
    sa_sec = time.perf_counter() - t_sa

    return {
        "backbone": backbone,
        "cpu_threads": int(num_threads),
        "client_params": int(client_params),
        "activation_shape": list(split.activation_shape),
        "activation_dim": int(split.activation_dim),
        "num_samples": int(num_samples),
        "extract_sec": float(extract_sec),
        "extract_ms_per_image": float(ext_ms_per_img),
        "extrapolated_10k_extract_sec": float(ext_ms_per_img * 10.0),
        "ckks_packed_diagonal": ckks_diag,
        "ckks_packed_channel_cov": ckks_cov,
        "secagg_masking": {
            "mask_sec": float(sa_sec),
            "upload_mib": float(sa_up.total_bytes / (1024.0 * 1024.0)),
        },
        "peak_rss_mib": _peak_rss_mib(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="T14: CPU-only single-client edge microbenchmark for ResNet-18 and MobileNetV2."
    )
    parser.add_argument("--results-dir", default="outputs/paper_smc2027")
    parser.add_argument("--backbones", nargs="+", default=["resnet18", "mobilenet_v2"])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--num-samples", type=int, default=1000)
    args = parser.parse_args()

    rows = []
    for bb in args.backbones:
        for th in args.threads:
            rows.append(
                benchmark_client_profile(backbone=bb, num_threads=th, num_samples=args.num_samples)
            )

    out_path = Path(args.results_dir) / "edge_client_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump({"benchmarks": rows}, fh, indent=2)

    print("=" * 82)
    print("T14: CPU EDGE CLIENT MICROBENCHMARK")
    print("=" * 82)
    for r in rows:
        ck_d = r["ckks_packed_diagonal"]
        ck_c = r["ckks_packed_channel_cov"]
        ck_str = (
            f"diag={ck_d['encrypt_sec']:.3f}s ({ck_d['upload_mib']:.2f}MiB) | "
            f"cov={ck_c['encrypt_sec']:.3f}s ({ck_c['upload_mib']:.2f}MiB)"
            if ck_d.get("available")
            else "CKKS N/A"
        )
        print(
            f"  {r['backbone']:12s} th={r['cpu_threads']} | shape={r['activation_shape']} | "
            f"ext={r['extract_ms_per_image']:.2f}ms/img | {ck_str} | "
            f"secagg={r['secagg_masking']['mask_sec']:.3f}s"
        )
    print(f"Saved edge client benchmark to {out_path}")


if __name__ == "__main__":
    main()
