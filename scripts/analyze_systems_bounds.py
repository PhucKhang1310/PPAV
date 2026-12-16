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
import sys
import threading
import time
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.aggregation.class_proto import ClassProtoAggregator  # noqa: E402
from ppav.config import CryptoConfig, ShamirConfig  # noqa: E402
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate  # noqa: E402
from ppav.crypto.secagg_backend import BonawitzSecAggProtocol, InsufficientSurvivorsError  # noqa: E402
from ppav.shamir.custodian import DecryptionGate, PolicyViolationError  # noqa: E402

MIB = float(1024 * 1024)

WP5_NETWORK_SCENARIOS: list[dict[str, Any]] = [
    {"name": "Stable", "bandwidth_mbps": 100.0, "rtt_ms": 10.0, "dropout_rate": 0.0},
    {"name": "Moderate", "bandwidth_mbps": 20.0, "rtt_ms": 50.0, "dropout_rate": 0.0},
    {"name": "Constrained", "bandwidth_mbps": 5.0, "rtt_ms": 100.0, "dropout_rate": 0.0},
    {"name": "Intermittent", "bandwidth_mbps": 5.0, "rtt_ms": 100.0, "dropout_rate": 0.2},
    {"name": "Severe", "bandwidth_mbps": 1.0, "rtt_ms": 200.0, "dropout_rate": 0.4},
]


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


def run_wp5_five_scenario_emulation(
    num_clients: int = 5,
    num_classes: int = 10,
    act_shape: tuple[int, ...] = (16, 8, 8),
    emulation_scale: float = 0.05,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """WP5-B: Emulate all 5 controlled network scenarios with real SecAgg recovery & Packed CKKS.

    Executes the actual cryptographic protocols (Bonawitz 4-round SecAgg with Shamir recovery,
    Packed CKKS 1-round + custodian verification, and Ampere FP32 transfer) and measures real
    throttled localhost TCP transfer time, total bidirectional traffic, completion, and L2 error.
    """
    rng = np.random.default_rng(seed)
    client_ids = [f"uav_{i}" for i in range(num_clients)]
    threshold = max(3, int(np.ceil(0.6 * num_clients)))
    auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

    per_client: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    dense_stats: dict[str, np.ndarray] = {}
    for idx, cid in enumerate(client_ids):
        lbls = np.repeat(np.arange(num_classes, dtype=np.int64), 3)
        acts = rng.normal(loc=0.5 + 0.1 * idx, scale=0.25, size=(len(lbls), *act_shape)).astype(
            np.float32
        )
        per_client[cid] = (acts, lbls)
        dense = np.zeros((2, num_classes, *act_shape), dtype=np.float32)
        for cls in range(num_classes):
            sub = acts[lbls == cls].astype(np.float64)
            dense[0, cls] = np.sum(sub, axis=0).astype(np.float32)
            dense[1, cls] = np.sum(sub * sub, axis=0).astype(np.float32)
        dense_stats[cid] = dense

    bonawitz = BonawitzSecAggProtocol(precision_bits=24)
    try:
        ckks = build_crypto_backend(
            CryptoConfig(
                scheme="ckks",
                ckks_poly_modulus_degree=8192,
                ckks_coeff_mod_bit_sizes=[60, 40, 40, 60],
                ckks_global_scale_bits=40,
            )
        )
        ckks_avail = True
    except ImportError:
        ckks = None
        ckks_avail = False

    results: list[dict[str, Any]] = []
    for sc in WP5_NETWORK_SCENARIOS:
        sc_name = str(sc["name"])
        bw = float(sc["bandwidth_mbps"])
        rtt = float(sc["rtt_ms"])
        drop_rate = float(sc["dropout_rate"])
        n_drop = int(round(num_clients * drop_rate))
        dropped = client_ids[num_clients - n_drop :] if n_drop > 0 else []
        surviving = [c for c in client_ids if c not in set(dropped)]

        true_surv_dense = sum(dense_stats[c] for c in surviving)
        surv_x = np.concatenate([per_client[c][0] for c in surviving], axis=0)
        surv_y = np.concatenate([per_client[c][1] for c in surviving], axis=0)
        true_means = {c: np.mean(surv_x[surv_y == c], axis=0) for c in range(num_classes)}

        # 1. Bonawitz SecAgg WITH Round-3 Shamir recovery
        sa_ok = False
        sa_err = None
        sa_comp_sec = 0.0
        sa_bidir_bytes = 0
        sa_net_em = None
        try:
            sa_res = bonawitz.run_protocol(
                client_vectors=dense_stats,
                threshold=threshold,
                dropped_round2_ids=dropped,
                tag=f"wp5_{sc_name}",
            )
            sa_ok = True
            sa_err = float(np.linalg.norm(sa_res["recovered_aggregate"] - true_surv_dense))
            sa_comp_sec = float(sa_res["total_compute_sec"])
            sa_bidir_bytes = int(sa_res["total_protocol_traffic_bytes"])
            sa_net_em = run_loopback_throttled_transfer(
                total_bytes=max(int(sa_bidir_bytes * emulation_scale), 4096),
                bandwidth_mbps=bw,
                rtt_ms=rtt,
                num_rounds=4,
            )
        except InsufficientSurvivorsError:
            pass

        # 2. Packed CKKS (1 asynchronous round + custodian verification)
        ck_ok = False
        ck_err = None
        ck_comp_sec = 0.0
        ck_bidir_bytes = 0
        ck_net_em = None
        if ckks_avail and ckks is not None:
            t_ck = time.perf_counter()
            ck_pub, ck_sec = ckks.keygen()
            ck_pub.metadata["client_ids"] = list(client_ids)
            ck_pub.metadata["session_id"] = f"wp5_ck_{sc_name}"
            ck_pub.metadata["release_scope"] = f"wp5_ck_scope_{sc_name}"
            ck_gate = build_decryption_gate(
                ck_sec,
                ck_pub,
                ShamirConfig(enabled=True, num_custodians=5, threshold=3, min_contributors=threshold),
                auth_keys,
            )
            ck_agg = ClassProtoAggregator(
                num_classes=num_classes,
                estimate_variance=True,
                synthetic_samples_per_prototype=0,
                pack_classes=True,
            )
            try:
                ck_ups = [
                    ck_agg.client_prepare(c, *per_client[c], ckks, ck_pub, auth_keys[c], rng)
                    for c in surviving
                ]
                ck_enc = ck_agg.server_aggregate(ck_ups, ckks, ck_pub, rng)
                ck_dec = ckks.decrypt_batch_with_gate(
                    ck_enc.encrypted_vectors,
                    pub_ctx=ck_pub,
                    gate=ck_gate,
                    manifest=ck_enc.manifest,
                    verify_aggregate_fn=ck_enc.verify_aggregate_fn,
                )
                ck_ds = ck_agg.post_decrypt(ck_dec, ck_enc, rng)
                ck_comp_sec = time.perf_counter() - t_ck
                ck_ok = True
                ck_err = max(
                    float(np.linalg.norm(ck_ds.activations[i] - true_means[int(ck_ds.hard_labels[i])]))
                    for i in range(len(ck_ds.activations))
                )
                ck_bidir_bytes = int(sum(u.total_bytes for u in ck_ups))
                ck_net_em = run_loopback_throttled_transfer(
                    total_bytes=max(int(ck_bidir_bytes * emulation_scale), 4096),
                    bandwidth_mbps=bw,
                    rtt_ms=rtt,
                    num_rounds=1,
                )
            except PolicyViolationError:
                pass

        # 3. Ampere FP32 reference (50,000 samples * (surviving/num_clients) * 1024 * 4 bytes)
        amp_bytes = int(50000 * (len(surviving) / float(num_clients)) * int(np.prod(act_shape)) * 4)
        amp_net_em = run_loopback_throttled_transfer(
            total_bytes=max(int(amp_bytes * emulation_scale * 0.2), 4096),
            bandwidth_mbps=bw,
            rtt_ms=rtt,
            num_rounds=1,
        )

        results.append(
            {
                "scenario": sc_name,
                "bandwidth_mbps": bw,
                "rtt_ms": rtt,
                "dropout_rate": drop_rate,
                "surviving_clients": len(surviving),
                "emulation_scale": float(emulation_scale),
                "secagg_with_recovery": {
                    "completed": sa_ok,
                    "interactive_rounds": 4,
                    "max_l2_error": sa_err,
                    "compute_sec": sa_comp_sec,
                    "total_bidirectional_mib": float(sa_bidir_bytes / MIB),
                    "analytical_full_net_sec": float((8.0 * sa_bidir_bytes) / (bw * 1e6) + 4.0 * (rtt / 1000.0)),
                    "emulated_scaled_net": sa_net_em,
                },
                "packed_ckks": {
                    "available": ckks_avail,
                    "completed": ck_ok,
                    "interactive_rounds": 1,
                    "max_mean_l2_error": ck_err,
                    "compute_sec": ck_comp_sec,
                    "total_upload_mib": float(ck_bidir_bytes / MIB),
                    "analytical_full_net_sec": float((8.0 * ck_bidir_bytes) / (bw * 1e6) + 1.0 * (rtt / 1000.0)),
                    "emulated_scaled_net": ck_net_em,
                },
                "ampere_fp32": {
                    "interactive_rounds": 1,
                    "total_upload_mib": float(amp_bytes / MIB),
                    "analytical_full_net_sec": float((8.0 * amp_bytes) / (bw * 1e6) + 1.0 * (rtt / 1000.0)),
                    "emulated_scaled_net": amp_net_em,
                },
            }
        )
    return results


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
    wp5_scenarios: list[dict[str, Any]] = []
    if args.run_emulation:
        wp5_scenarios = run_wp5_five_scenario_emulation(
            emulation_scale=args.emulation_scale,
        )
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
                "wp5_five_scenario_emulation": wp5_scenarios,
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
    if wp5_scenarios:
        wp5_csv = [
            {
                "scenario": s["scenario"],
                "bandwidth_mbps": s["bandwidth_mbps"],
                "rtt_ms": s["rtt_ms"],
                "dropout_rate": s["dropout_rate"],
                "surviving": s["surviving_clients"],
                "secagg_completed": int(s["secagg_with_recovery"]["completed"]),
                "secagg_l2_err": f"{s['secagg_with_recovery']['max_l2_error']:.2e}"
                if s["secagg_with_recovery"]["max_l2_error"] is not None
                else "FAIL",
                "secagg_bidir_mib": f"{s['secagg_with_recovery']['total_bidirectional_mib']:.3f}",
                "secagg_comp_sec": f"{s['secagg_with_recovery']['compute_sec']:.3f}",
                "secagg_net_sec": f"{s['secagg_with_recovery']['analytical_full_net_sec']:.3f}",
                "ckks_completed": int(s["packed_ckks"]["completed"]),
                "ckks_l2_err": f"{s['packed_ckks']['max_mean_l2_error']:.2e}"
                if s["packed_ckks"]["max_mean_l2_error"] is not None
                else "N/A",
                "ckks_upload_mib": f"{s['packed_ckks']['total_upload_mib']:.3f}",
                "ckks_comp_sec": f"{s['packed_ckks']['compute_sec']:.3f}",
                "ckks_net_sec": f"{s['packed_ckks']['analytical_full_net_sec']:.3f}",
                "ampere_upload_mib": f"{s['ampere_fp32']['total_upload_mib']:.2f}",
                "ampere_net_sec": f"{s['ampere_fp32']['analytical_full_net_sec']:.2f}",
            }
            for s in wp5_scenarios
        ]
        with (out_dir / "wp5_network_emulation.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(wp5_csv[0].keys()))
            w.writeheader()
            w.writerows(wp5_csv)
        print("-" * 78)
        print("WP5-B: 5-SCENARIO NETWORK EMULATION (SECAGG+RECOVERY vs. PACKED CKKS vs. AMPERE)")
        for s in wp5_scenarios:
            sa = s["secagg_with_recovery"]
            ck = s["packed_ckks"]
            amp = s["ampere_fp32"]
            print(
                f"  {s['scenario']:12s} ({s['bandwidth_mbps']:5.1f}Mbps, {s['rtt_ms']:3.0f}ms, drop={int(s['dropout_rate']*100):2d}%) | "
                f"SecAgg+Rec: ok={sa['completed']} bidir={sa['total_bidirectional_mib']:.3f}MiB net={sa['analytical_full_net_sec']:.2f}s | "
                f"CKKS: ok={ck['completed']} up={ck['total_upload_mib']:.2f}MiB net={ck['analytical_full_net_sec']:.2f}s | "
                f"Ampere: net={amp['analytical_full_net_sec']:.1f}s"
            )
    print(f"Saved systems analysis to {out_dir / 'systems_latency_model.json'}")


if __name__ == "__main__":
    main()
