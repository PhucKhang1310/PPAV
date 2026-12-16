#!/usr/bin/env python3
"""T14 & WP5-A: CPU-Only Edge Client Microbenchmark (Ampere vs. PPAV-SecAgg vs. PPAV-CKKS).

Measures single-client edge execution on constrained CPU thread budgets (1, 2, 4 threads)
for ResNet-18 and MobileNetV2, cleanly separating every WP5-A metric:
  - Feature extraction: ms/image and throughput (images/sec)
  - Moment estimation: time per 1,000 samples (mean + diagonal second moment)
  - Covariance estimation: additional computation time per 1,000 samples
  - Cryptographic processing: encryption (CKKS) or masking (SecAgg) duration
  - Memory consumption: peak resident set size (MiB)
  - Model complexity: client parameters and exact forward FLOPs (MFLOPs/image)
  - Serialization: actual serialized transmitted payload bytes (Ampere, SecAgg, CKKS)

Outputs `outputs/paper_smc2027/edge_client_benchmark.json` and `.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.aggregation.class_proto import ClassProtoAggregator  # noqa: E402
from ppav.config import CryptoConfig, ModelConfig  # noqa: E402
from ppav.crypto.registry import build_crypto_backend  # noqa: E402
from ppav.models.split_backbone import build_split_model  # noqa: E402
from ppav.shamir.custodian import DecryptionGate  # noqa: E402

MIB = float(1024 * 1024)


def _peak_rss_mib() -> float | None:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(usage / MIB)
        return float(usage / 1024.0)
    except ImportError:
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            h_proc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(counters), counters.cb):
                return float(counters.PeakWorkingSetSize / MIB)
        except Exception:
            pass
        return None


def estimate_module_flops(module: nn.Module, input_shape: tuple[int, ...] = (1, 3, 32, 32)) -> int:
    """Compute exact Conv2d + Linear FLOPs (2 * MACs) for a single forward pass."""
    flops_acc = [0]
    hooks = []

    def _conv_hook(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        bsz, out_c, out_h, out_w = out.shape
        k_h, k_w = mod.kernel_size
        in_c_per_grp = mod.in_channels // mod.groups
        macs = bsz * out_c * out_h * out_w * in_c_per_grp * k_h * k_w
        flops_acc[0] += int(2 * macs + (bsz * out_c * out_h * out_w if mod.bias is not None else 0))

    def _linear_hook(mod: nn.Linear, _inp: Any, out: torch.Tensor) -> None:
        bsz = int(out.shape[0])
        macs = bsz * mod.in_features * mod.out_features
        flops_acc[0] += int(2 * macs + (bsz * mod.out_features if mod.bias is not None else 0))

    for sub in module.modules():
        if isinstance(sub, nn.Conv2d):
            hooks.append(sub.register_forward_hook(_conv_hook))
        elif isinstance(sub, nn.Linear):
            hooks.append(sub.register_forward_hook(_linear_hook))

    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            module(torch.zeros(*input_shape))
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            module.train()
    return int(flops_acc[0])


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
    client_flops = estimate_module_flops(client_net, input_shape=(1, 3, 32, 32))

    images = torch.randn(num_samples, 3, 32, 32)
    labels = np.arange(num_samples, dtype=np.int64) % num_classes

    # 1. Feature extraction latency & throughput
    t_ext = time.perf_counter()
    acts_parts = []
    with torch.no_grad():
        for start in range(0, num_samples, batch_size):
            acts_parts.append(client_net(images[start : start + batch_size]).numpy().astype(np.float32))
    acts = np.concatenate(acts_parts, axis=0)
    extract_sec = time.perf_counter() - t_ext
    ext_ms_per_img = (extract_sec / max(num_samples, 1)) * 1000.0
    throughput_ips = float(num_samples / max(extract_sec, 1e-9))

    # 2. Ampere raw activation serialization cost (per client = num_samples FP32 tensors)
    t_amp_ser = time.perf_counter()
    ampere_raw_bytes = len(acts.tobytes())
    ampere_ser_sec = time.perf_counter() - t_amp_ser

    # 3. Separated Moment Estimation (diagonal mean + sq_sum) and Covariance Estimation
    t_mom = time.perf_counter()
    for cls in range(num_classes):
        sub = acts[labels == cls]
        _ = np.sum(sub, axis=0, dtype=np.float64).astype(np.float32)
        _ = np.sum(sub.astype(np.float64) ** 2, axis=0).astype(np.float32)
    moment_est_sec = time.perf_counter() - t_mom

    t_cov = time.perf_counter()
    for cls in range(num_classes):
        sub = acts[labels == cls]
        _ = ClassProtoAggregator._compute_cross_channel_upper(sub)
    cov_est_sec = time.perf_counter() - t_cov

    auth_keys = DecryptionGate.generate_client_auth_keys(["uav_0", "uav_1", "uav_2", "uav_3", "uav_4"])

    # 4. Packed CKKS cryptographic encryption (Diagonal vs. Shared Channel Covariance)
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
            total_prep_sec = time.perf_counter() - t_enc
            target_dict.update(
                {
                    "available": True,
                    "total_prepare_sec": float(total_prep_sec),
                    "crypto_only_est_sec": float(
                        max(total_prep_sec - moment_est_sec - (cov_est_sec if mode_name == "channel_shared" else 0.0), 0.0)
                    ),
                    "upload_bytes": int(up.total_bytes),
                    "upload_mib": float(up.total_bytes / MIB),
                    "cov_upload_mib": float(up.payload.get("cov_upload_bytes", 0) / MIB),
                }
            )
    except ImportError as exc:
        ckks_diag["reason"] = str(exc)
        ckks_cov["reason"] = str(exc)

    # 5. SecAgg masking (Diagonal)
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
    sa_total_sec = time.perf_counter() - t_sa

    return {
        "backbone": backbone,
        "cpu_threads": int(num_threads),
        "client_params": int(client_params),
        "client_mflops_per_image": float(client_flops / 1e6),
        "activation_shape": list(split.activation_shape),
        "activation_dim": int(split.activation_dim),
        "num_samples": int(num_samples),
        "extract_sec": float(extract_sec),
        "extract_ms_per_image": float(ext_ms_per_img),
        "extract_throughput_ips": throughput_ips,
        "extrapolated_10k_extract_sec": float(ext_ms_per_img * 10.0),
        "moment_est_sec_per_1k": float(moment_est_sec * (1000.0 / max(num_samples, 1))),
        "cov_est_sec_per_1k": float(cov_est_sec * (1000.0 / max(num_samples, 1))),
        "ampere_client": {
            "serialize_sec": float(ampere_ser_sec),
            "upload_bytes": int(ampere_raw_bytes),
            "upload_mib": float(ampere_raw_bytes / MIB),
            "extrapolated_10k_upload_mib": float((ampere_raw_bytes * (10000.0 / max(num_samples, 1))) / MIB),
        },
        "ckks_packed_diagonal": ckks_diag,
        "ckks_packed_channel_cov": ckks_cov,
        "secagg_masking": {
            "total_prepare_sec": float(sa_total_sec),
            "mask_only_est_sec": float(max(sa_total_sec - moment_est_sec, 0.0)),
            "upload_bytes": int(sa_up.total_bytes),
            "upload_mib": float(sa_up.total_bytes / MIB),
        },
        "peak_rss_mib": _peak_rss_mib(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="WP5-A: CPU-only single-client edge microbenchmark (Ampere, SecAgg, CKKS)."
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

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "edge_client_benchmark.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump({"benchmarks": rows}, fh, indent=2)

    csv_rows = [
        {
            "backbone": r["backbone"],
            "cpu_threads": r["cpu_threads"],
            "client_params": r["client_params"],
            "client_mflops": f"{r['client_mflops_per_image']:.2f}",
            "extract_ms_img": f"{r['extract_ms_per_image']:.3f}",
            "throughput_ips": f"{r['extract_throughput_ips']:.1f}",
            "moment_1k_sec": f"{r['moment_est_sec_per_1k']:.4f}",
            "cov_1k_sec": f"{r['cov_est_sec_per_1k']:.4f}",
            "ampere_10k_mib": f"{r['ampere_client']['extrapolated_10k_upload_mib']:.2f}",
            "secagg_sec": f"{r['secagg_masking']['total_prepare_sec']:.4f}",
            "secagg_mib": f"{r['secagg_masking']['upload_mib']:.3f}",
            "ckks_diag_sec": (
                f"{r['ckks_packed_diagonal']['total_prepare_sec']:.4f}"
                if r["ckks_packed_diagonal"].get("available")
                else "N/A"
            ),
            "ckks_diag_mib": (
                f"{r['ckks_packed_diagonal']['upload_mib']:.3f}"
                if r["ckks_packed_diagonal"].get("available")
                else "N/A"
            ),
            "ckks_cov_sec": (
                f"{r['ckks_packed_channel_cov']['total_prepare_sec']:.4f}"
                if r["ckks_packed_channel_cov"].get("available")
                else "N/A"
            ),
            "ckks_cov_mib": (
                f"{r['ckks_packed_channel_cov']['upload_mib']:.3f}"
                if r["ckks_packed_channel_cov"].get("available")
                else "N/A"
            ),
            "peak_rss_mib": f"{r['peak_rss_mib']:.1f}" if r["peak_rss_mib"] is not None else "N/A",
        }
        for r in rows
    ]
    with (out_dir / "edge_client_benchmark.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("=" * 88)
    print("WP5-A: CPU EDGE CLIENT MICROBENCHMARK (AMPERE vs. SECAGG vs. CKKS)")
    print("=" * 88)
    for r in rows:
        ck_d = r["ckks_packed_diagonal"]
        ck_c = r["ckks_packed_channel_cov"]
        ck_str = (
            f"ckks_d={ck_d['total_prepare_sec']:.3f}s ({ck_d['upload_mib']:.2f}MiB) | "
            f"ckks_c={ck_c['total_prepare_sec']:.3f}s ({ck_c['upload_mib']:.2f}MiB)"
            if ck_d.get("available")
            else "CKKS N/A"
        )
        print(
            f"  {r['backbone']:12s} th={r['cpu_threads']} | {r['client_mflops_per_image']:6.1f} MFLOPs | "
            f"ext={r['extract_ms_per_image']:.2f}ms/img ({r['extract_throughput_ips']:.0f} img/s) | "
            f"mom={r['moment_est_sec_per_1k']*1000:.1f}ms cov={r['cov_est_sec_per_1k']*1000:.1f}ms | "
            f"{ck_str} | sa={r['secagg_masking']['total_prepare_sec']:.3f}s | "
            f"rss={r['peak_rss_mib'] or 0:.0f}MiB"
        )
    print(f"Saved edge client benchmark to {out_path}")


if __name__ == "__main__":
    main()
