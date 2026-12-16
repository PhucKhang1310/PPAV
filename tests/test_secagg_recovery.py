"""Unit tests for WP5: Full Bonawitz SecAgg with Shamir recovery & systems latency bounds."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from analyze_systems_bounds import (  # noqa: E402
    compute_operating_region,
    run_loopback_throttled_transfer,
    run_wp5_five_scenario_emulation,
)
from audit_secagg_protocol import run_controlled_dropout_sweep  # noqa: E402
from benchmark_edge_client import estimate_module_flops  # noqa: E402
from ppav.config import ModelConfig  # noqa: E402
from ppav.crypto.secagg_backend import (  # noqa: E402
    BonawitzSecAggProtocol,
    InsufficientSurvivorsError,
)
from ppav.models.split_backbone import build_split_model  # noqa: E402


@pytest.mark.parametrize(
    "n_clients,threshold,drop_r2,drop_r3",
    [
        (5, 3, [], []),
        (5, 3, ["uav_4"], []),
        (5, 3, ["uav_0", "uav_3"], []),
        (5, 3, ["uav_2"], ["uav_4"]),  # Secondary Round-3 dropout, still >= threshold=3
        (10, 6, ["uav_1", "uav_5", "uav_7", "uav_9"], []),  # 40% dropout on N=10
    ],
)
def test_bonawitz_secagg_exact_recovery_under_dropouts(
    n_clients: int,
    threshold: int,
    drop_r2: list[str],
    drop_r3: list[str],
) -> None:
    rng = np.random.default_rng(42)
    proto = BonawitzSecAggProtocol(precision_bits=24)
    client_vecs = {
        f"uav_{i}": rng.normal(loc=float(i) * 0.5, scale=1.0, size=(4, 8)).astype(np.float32)
        for i in range(n_clients)
    }
    surviving = [cid for cid in sorted(client_vecs.keys()) if cid not in set(drop_r2)]
    expected = sum(client_vecs[cid].astype(np.float64) for cid in surviving)

    res = proto.run_protocol(
        client_vectors=client_vecs,
        threshold=threshold,
        dropped_round2_ids=drop_r2,
        dropped_round3_ids=drop_r3,
        tag="unit_test",
    )
    assert res["interactive_rounds"] == 4
    assert res["surviving_round2_ids"] == surviving
    assert res["total_protocol_traffic_bytes"] > res["payload_upload_bytes"]
    np.testing.assert_allclose(res["recovered_aggregate"], expected, atol=1e-4)


def test_bonawitz_secagg_aborts_below_threshold() -> None:
    rng = np.random.default_rng(7)
    proto = BonawitzSecAggProtocol(precision_bits=24)
    client_vecs = {
        f"uav_{i}": rng.normal(size=(4, 4)).astype(np.float32) for i in range(5)
    }
    with pytest.raises(InsufficientSurvivorsError):
        proto.run_protocol(
            client_vectors=client_vecs,
            threshold=3,
            dropped_round2_ids=["uav_0", "uav_1", "uav_2"],  # Only 2 survivors < 3
        )


def test_controlled_dropout_sweep_runs_cleanly() -> None:
    rows = run_controlled_dropout_sweep(
        cohort_sizes=[5],
        dropout_rates=[0.0, 0.2, 0.4],
        num_classes=4,
        act_shape=(4, 4, 4),
        num_trials=1,
        seed=42,
    )
    assert len(rows) == 3
    for row in rows:
        assert row["secagg_with_recovery"]["completion_rate"] == 1.0
        assert row["secagg_with_recovery"]["max_l2_error"] < 1e-3


def test_operating_region_and_loopback_emulation() -> None:
    region = compute_operating_region()
    assert len(region) > 0
    for r in region:
        assert r["k_breakeven_packed"] >= r["k_breakeven_unpacked"]
        assert r["k_breakeven_packed"] >= r["k_breakeven_packed_cov"]

    em = run_loopback_throttled_transfer(
        total_bytes=65536, bandwidth_mbps=50.0, rtt_ms=10.0, num_rounds=2
    )
    assert em["received_bytes"] == 65536
    assert em["emulated_network_sec"] > 0.0


def test_wp5_five_scenario_emulation_and_client_flops() -> None:
    scenarios = run_wp5_five_scenario_emulation(
        num_clients=5,
        num_classes=4,
        act_shape=(4, 4, 4),
        emulation_scale=0.01,
        seed=42,
    )
    assert len(scenarios) == 5
    assert [s["scenario"] for s in scenarios] == [
        "Stable",
        "Moderate",
        "Constrained",
        "Intermittent",
        "Severe",
    ]
    for s in scenarios:
        assert s["secagg_with_recovery"]["completed"] is True
        assert s["secagg_with_recovery"]["max_l2_error"] < 1e-3

    for bb in ("resnet18", "mobilenet_v2"):
        split = build_split_model(ModelConfig(backbone=bb, cut_layer=3, bottleneck_channels=16))
        flops = estimate_module_flops(split.client_net)
        assert flops > 0
