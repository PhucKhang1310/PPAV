#!/usr/bin/env python3
"""Sections 7.2 & 8.1 Systems Analysis: Bandwidth-Latency Model, Operating Region & Emulation.

Produces:
  1. `systems_latency_model.json` & `.csv`: Analytical post-client-training latency
     T_post(B, RTT) = T_extract + T_crypto + 8*C/B + r*RTT + T_server across shared
     uplink bandwidths B in {1, 5, 10, 20, 50, 100} Mbps and RTT in {0, 20, 50, 100, 200} ms.
  2. `comm_operating_region.csv` & `.json`: Exact communication advantage boundary
     2*K*ceil(M / C_pack)*B_ct < 4*N*D over (K, M, N) for Unpacked CKKS, 4-class Packed
     CKKS, and Packed CKKS + Channel Covariance (34 classes/CT for 120 off-diagonals).
  3. Optional `--run-emulation`: Pure-Python local loopback TCP emulation with token-bucket
     bandwidth throttling and simulated RTT validating the analytical network transfer model
     without requiring root privileges or Linux `tc`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any

import numpy as np

MIB = float(1024 * 1024)


def _load_recorded_method_profiles(results_dir: Path) -> dict[str, dict[str, float]]:
    """Extract average post-client timings & payloads from recorded metrics.json, or fallback."""
    # Reference fallback profiles matching recorded CIFAR-10 N=5 Cut-3 BN-16 runs
    profiles: dict[str, dict[str, float]] = {
        "ampere_full": {
            "extract_sec": 3.85,
            "crypto_sec": 0.00,
            "server_sec": 86.05,
            "payload_bytes": int(50000 * 1024 * 4),  # 195.31 MiB
            "rounds": 1.0,
        },
        "ampere_balanced_510": {
            "extract_sec": 3.85,
            "crypto_sec": 0.00,
            "server_sec": 0.90,
            "payload_bytes": int(510 * 1024 * 4),  # 1.99 MiB
            "rounds": 1.0,
        },
        "ppav_ckks_unpacked": {
            "extract_sec": 3.85,
            "crypto_sec": 1.05,
            "server_sec": 0.90,
            "payload_bytes": int(30.760 * MIB),
            "rounds": 1.0,
        },
        "ppav_ckks_packed": {
            "extract_sec": 3.85,
            "crypto_sec": 0.323,
            "server_sec": 0.90,
            "payload_bytes": int(9.481 * MIB),
            "rounds": 1.0,
        },
        "ppav_ckks_packed_cov": {
            "extract_sec": 3.85,
            "crypto_sec": 0.42,
            "server_sec": 0.90,
            "payload_bytes": int((9.481 + 1.58) * MIB),
            "rounds": 1.0,
        },
        "ppav_secagg_4round": {
            "extract_sec": 3.85,
            "crypto_sec": 0.140,
            "server_sec": 0.90,
            "payload_bytes": int(0.82 * MIB),
            "rounds": 4.0,
        },
    }

    tag_map = {
        "B03_ampere_plain_concat": "ampere_full",
        "T01_ampere_balanced_510": "ampere_balanced_510",
        "B05_ppav_ckks_proto": "ppav_ckks_unpacked",
        "R1_cifar10_ppav_ckks_packed": "ppav_ckks_packed",
        "T08_cifar10_channel_cov": "ppav_ckks_packed_cov",
        "R4_cifar10_secagg_class_proto": "ppav_secagg_4round",
    }
    grouped: dict[str, list[dict[str, Any]]] = {}
    if results_dir.exists():
        for mf in results_dir.glob("*/metrics.json"):
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                tag = str(data.get("experiment_tag", ""))
                if tag in tag_map:
                    grouped.setdefault(tag_map[tag], []).append(data)
            except (OSError, ValueError):
                continue

    for key, runs in grouped.items():
        if not runs:
            continue
        profiles[key]["extract_sec"] = float(np.mean([r.get("phase2_extract_sec", 0.0) for r in runs]))
        profiles[key]["crypto_sec"] = float(np.mean([r.get("crypto_total_sec", 0.0) for r in runs]))
        profiles[key]["server_sec"] = float(np.mean([r.get("phase3_server_train_sec", 0.0) for r in runs]))
        profiles[key]["payload_bytes"] = float(
            np.mean([r.get("total_upload_ciphertext_bytes", 0.0) for r in runs])
        )
    return profiles


def compute_latency_grid(
    profiles: dict[str, dict[str, float]],
    bandwidths_mbps: tuple[float, ...] = (1.0, 5.0, 10.0, 20.0, 50.0, 100.0),
    rtts_ms: tuple[float, ...] = (0.0, 20.0, 50.0, 100.0, 200.0),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for bw_mbps in bandwidths_mbps:
        bw_bps = float(bw_mbps) * 1e6
        for rtt_ms in rtts_ms:
            rtt_sec = float(rtt_ms) / 1000.0
            for name, p in profiles.items():
                tx_sec = (8.0 * float(p["payload_bytes"])) / bw_bps
                prop_sec = float(p["rounds"]) * rtt_sec
                compute_sec = float(p["extract_sec"] + p["crypto_sec"] + p["server_sec"])
                total_sec = compute_sec + tx_sec + prop_sec
                rows.append(
                    {
                        "method": name,
                        "bandwidth_mbps": float(bw_mbps),
                        "rtt_ms": float(rtt_ms),
                        "payload_mib": float(p["payload_bytes"] / MIB),
                        "interactive_rounds": int(p["rounds"]),
                        "compute_sec": compute_sec,
                        "tx_sec": tx_sec,
                        "rtt_overhead_sec": prop_sec,
                        "total_post_client_sec": total_sec,
                    }
                )
    return rows


def compute_operating_region(
    act_dim: int = 1024,
    ct_bytes: int = int(0.316 * MIB),
    slot_count: int = 4096,
    cov_dim: int = 120,
    class_counts: tuple[int, ...] = (10, 20, 50, 100, 200),
    sample_counts: tuple[int, ...] = (10000, 50000, 120000, 500000),
) -> list[dict[str, Any]]:
    """Section 8.1: Compute max client count K where PPAV upload < Ampere FP32 upload."""
    c_pack = max(slot_count // act_dim, 1)
    cov_pack = max(slot_count // cov_dim, 1)
    rows: list[dict[str, Any]] = []
    for m_cls in class_counts:
        unpacked_per_client = 2 * m_cls * ct_bytes
        packed_per_client = 2 * int(np.ceil(m_cls / c_pack)) * ct_bytes
        packed_cov_per_client = (
            2 * int(np.ceil(m_cls / c_pack)) + int(np.ceil(m_cls / cov_pack))
        ) * ct_bytes
        for n_samples in sample_counts:
            ampere_bytes = 4 * n_samples * act_dim
            rows.append(
                {
                    "num_classes_M": int(m_cls),
                    "total_samples_N": int(n_samples),
                    "ampere_fp32_mib": float(ampere_bytes / MIB),
                    "unpacked_per_client_mib": float(unpacked_per_client / MIB),
                    "packed_per_client_mib": float(packed_per_client / MIB),
                    "packed_cov_per_client_mib": float(packed_cov_per_client / MIB),
                    "k_breakeven_unpacked": int(ampere_bytes // unpacked_per_client),
                    "k_breakeven_packed": int(ampere_bytes // packed_per_client),
                    "k_breakeven_packed_cov": int(ampere_bytes // packed_cov_per_client),
                }
            )
    return rows


def run_loopback_throttled_transfer(
    total_bytes: int,
    bandwidth_mbps: float,
    rtt_ms: float,
    num_rounds: int,
    chunk_bytes: int = 16384,
) -> dict[str, float]:
    """Empirically transfer `total_bytes` over localhost TCP with token-bucket rate limit & RTT."""
    rate_bytes_per_sec = (float(bandwidth_mbps) * 1e6) / 8.0
    rtt_sec = float(rtt_ms) / 1000.0
    payload_per_round = max(total_bytes // max(num_rounds, 1), 1)
    remainder = total_bytes - payload_per_round * num_rounds

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind(("127.0.0.1", 0))
    port = server_sock.getsockname()[1]
    server_sock.listen(1)

    received_total = [0]

    def _server_worker() -> None:
        conn, _ = server_sock.accept()
        try:
            for r_idx in range(num_rounds):
                expect = payload_per_round + (remainder if r_idx == num_rounds - 1 else 0)
                got = 0
                while got < expect:
                    data = conn.recv(min(65536, expect - got))
                    if not data:
                        break
                    got += len(data)
                received_total[0] += got
                if rtt_sec > 0:
                    time.sleep(rtt_sec * 0.5)
                conn.sendall(b"ACK")
        finally:
            conn.close()
            server_sock.close()

    srv = threading.Thread(target=_server_worker, daemon=True)
    srv.start()

    client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_sock.connect(("127.0.0.1", port))
    dummy_chunk = b"\x5a" * chunk_bytes

    t_start = time.perf_counter()
    sent_cumulative = 0
    tx_t0 = time.perf_counter()
    try:
        for r_idx in range(num_rounds):
            to_send = payload_per_round + (remainder if r_idx == num_rounds - 1 else 0)
            sent_round = 0
            while sent_round < to_send:
                n = min(chunk_bytes, to_send - sent_round)
                client_sock.sendall(dummy_chunk[:n])
                sent_round += n
                sent_cumulative += n
                expected_elapsed = sent_cumulative / rate_bytes_per_sec
                actual_elapsed = time.perf_counter() - tx_t0
                if expected_elapsed > actual_elapsed:
                    time.sleep(expected_elapsed - actual_elapsed)
            if rtt_sec > 0:
                time.sleep(rtt_sec * 0.5)
            _ = client_sock.recv(3)
            # Advance tx_t0 by RTT wait so rate-limiter paces pure transmission accurately
            tx_t0 += rtt_sec
    finally:
        client_sock.close()
    srv.join(timeout=10.0)
    measured_sec = time.perf_counter() - t_start
    analytical_sec = (8.0 * total_bytes) / (bandwidth_mbps * 1e6) + num_rounds * rtt_sec
    return {
        "total_bytes": float(total_bytes),
        "received_bytes": float(received_total[0]),
        "bandwidth_mbps": float(bandwidth_mbps),
        "rtt_ms": float(rtt_ms),
        "num_rounds": float(num_rounds),
        "analytical_network_sec": float(analytical_sec),
        "emulated_network_sec": float(measured_sec),
        "relative_error_pct": float(
            100.0 * abs(measured_sec - analytical_sec) / max(analytical_sec, 1e-9)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute bandwidth-constrained latency model, operating region, and optional emulation."
    )
    parser.add_argument("--results-dir", default="outputs/paper_smc2027")
    parser.add_argument("--run-emulation", action="store_true")
    parser.add_argument("--emulation-scale", type=float, default=0.1, help="Scale factor on payload bytes for fast emulation validation (default 0.1).")
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profiles = _load_recorded_method_profiles(out_dir)
    latency_rows = compute_latency_grid(profiles)
    region_rows = compute_operating_region()

    emulation_rows: list[dict[str, Any]] = []
    if args.run_emulation:
        for name in ("ampere_full", "ppav_ckks_packed", "ppav_secagg_4round"):
            p = profiles[name]
            scaled_bytes = max(int(p["payload_bytes"] * args.emulation_scale), 4096)
            for bw in (20.0, 50.0):
                res = run_loopback_throttled_transfer(
                    total_bytes=scaled_bytes,
                    bandwidth_mbps=bw,
                    rtt_ms=50.0,
                    num_rounds=int(p["rounds"]),
                )
                res["method"] = name
                res["scale_factor"] = float(args.emulation_scale)
                emulation_rows.append(res)

    with (out_dir / "systems_latency_model.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "profiles": profiles,
                "latency_grid": latency_rows,
                "operating_region": region_rows,
                "loopback_emulation": emulation_rows,
            },
            fh,
            indent=2,
        )

    for fname, rows in (
        ("systems_latency_model.csv", latency_rows),
        ("comm_operating_region.csv", region_rows),
    ):
        if rows:
            with (out_dir / fname).open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    print("=" * 78)
    print("SYSTEMS LATENCY MODEL (B=50 Mbps, RTT=50 ms) & OPERATING REGION")
    print("=" * 78)
    for row in latency_rows:
        if row["bandwidth_mbps"] == 50.0 and row["rtt_ms"] == 50.0:
            print(
                f"  {row['method']:22s} | payload={row['payload_mib']:6.2f} MiB | "
                f"comp={row['compute_sec']:6.2f}s | tx={row['tx_sec']:5.2f}s | "
                f"rtt={row['rtt_overhead_sec']:.2f}s | total={row['total_post_client_sec']:6.2f}s"
            )
    if emulation_rows:
        print("-" * 78)
        for em in emulation_rows:
            print(
                f"  [Emulation] {em['method']:18s} B={em['bandwidth_mbps']:4.0f}Mbps | "
                f"analytical={em['analytical_network_sec']:.3f}s | "
                f"measured={em['emulated_network_sec']:.3f}s | rel_err={em['relative_error_pct']:.2f}%"
            )
    print(f"Saved systems analysis to {out_dir / 'systems_latency_model.json'}")


if __name__ == "__main__":
    main()
