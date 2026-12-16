"""Read-only run indexing, scientific fingerprinting, conflict resolution, and atomic v2 writes.

Separates:
  - Logical comparison key: (dataset, partition, alpha, seed, backbone, cut, bottleneck, arm)
  - Scientific execution fingerprint: resolved scientific config + split/checkpoint provenance
    (explicitly excluding output paths, timestamps, hardware device, and DataLoader num_workers).
  - Isolated per-attempt v2 persistence under `<out_dir>/attempts/` with atomic writes
    and terminal states (`completed`, `blocked_by_policy`, `invalid`, `failed`).
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator, Mapping
import uuid

import yaml


TERMINAL_STATES = frozenset({"completed", "blocked_by_policy", "invalid", "failed"})


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def make_logical_key(
    *,
    dataset: str,
    partition: str,
    alpha: float | str | None,
    seed: int,
    backbone: str,
    cut_layer: int,
    bottleneck_channels: int | None,
    arm: str,
) -> str:
    """Build canonical string key for one logical matrix cell."""
    part = str(partition).lower()
    if part == "iid" or alpha is None or str(alpha).lower() in {"", "na", "none", "iid"}:
        alpha_tok = "iid"
    else:
        alpha_tok = f"{float(alpha):.4g}"
    bn_tok = "none" if bottleneck_channels in (None, "", "none", "na") else str(int(bottleneck_channels))
    return (
        f"{str(dataset).lower()}|{part}:{alpha_tok}|s{int(seed)}|"
        f"{str(backbone).lower()}|cut{int(cut_layer)}|bn{bn_tok}|{str(arm).strip()}"
    )


def extract_scientific_config(cfg_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Extract only scientifically meaningful parameters (no paths, timestamps, or hardware)."""
    ds = dict(cfg_dict.get("dataset") or {})
    md = dict(cfg_dict.get("model") or {})
    amp = dict(cfg_dict.get("ampere") or {})
    cry = dict(cfg_dict.get("crypto") or {})
    shm = dict(cfg_dict.get("shamir") or {})
    agg = dict(cfg_dict.get("aggregation") or {})

    # Strip non-scientific fields
    ds.pop("data_dir", None)
    ds.pop("num_workers", None)
    cry.pop("paillier_num_workers", None)

    return {
        "seed": cfg_dict.get("seed", "unknown"),
        "training_mode": cfg_dict.get("training_mode", "ampere"),
        "dataset": ds,
        "model": md,
        "ampere": amp,
        "crypto": cry,
        "shamir": shm,
        "aggregation": agg,
    }


def compute_scientific_fingerprint(
    cfg_dict: Mapping[str, Any],
    *,
    checkpoint_sha256: str | None = None,
    split_digest: str | None = None,
    eval_protocol: str = "standard",
    code_revision: str | None = None,
) -> str:
    """Compute deterministic SHA-256 fingerprint for scientific execution equivalence."""
    payload = {
        "scientific_config": extract_scientific_config(cfg_dict),
        "checkpoint_sha256": checkpoint_sha256 or "unknown",
        "split_digest": split_digest or "unknown",
        "eval_protocol": str(eval_protocol),
        "code_revision": code_revision or "unknown",
    }
    return sha256_bytes(_canonical_json(payload).encode("utf-8"))


def _safe_load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return None, "json_not_object"
        return data, None
    except Exception as exc:  # noqa: BLE001
        return None, f"json_error:{type(exc).__name__}:{exc}"


def _safe_load_yaml(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, "missing_config_yaml"
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            return None, "yaml_not_mapping"
        return data, None
    except Exception as exc:  # noqa: BLE001
        return None, f"yaml_error:{type(exc).__name__}:{exc}"


def _infer_policy_label(
    min_k: Any, min_n: Any, max_share: Any
) -> str:
    if min_k == "unknown" or min_n == "unknown" or max_share == "unknown":
        return "unknown"
    try:
        k = int(min_k)
        n = int(min_n)
        s = float(max_share)
    except (TypeError, ValueError):
        return "unknown"
    if k == 1 and n == 1 and abs(s - 1.0) <= 1e-6:
        return "permissive"
    if k == 3 and n == 10 and abs(s - 0.8) <= 1e-6:
        return "strict"
    return f"custom_k{k}_n{n}_s{s:.2f}"


def _normalize_legacy_record(run_dir: Path) -> dict[str, Any]:
    """Read one legacy archive run directory without mutating anything."""
    run_name = run_dir.name
    metrics_path = run_dir / "metrics.json"
    config_path = run_dir / "config.yaml"

    cfg_data, cfg_err = _safe_load_yaml(config_path)
    if not metrics_path.exists():
        return {
            "attempt_id": f"legacy::{run_name}",
            "run_name": run_name,
            "source_version": "legacy_archive",
            "terminal_state": "invalid",
            "invalid_reason": "interrupted_missing_metrics_json",
            "metrics_path": None,
            "config_path": str(config_path) if config_path.exists() else None,
            "tag": (cfg_data or {}).get("experiment_tag", "unknown"),
            "seed": (cfg_data or {}).get("seed", "unknown"),
            "scientific_fingerprint": None,
        }

    m_data, m_err = _safe_load_json(metrics_path)
    if m_data is None:
        return {
            "attempt_id": f"legacy::{run_name}",
            "run_name": run_name,
            "source_version": "legacy_archive",
            "terminal_state": "invalid",
            "invalid_reason": m_err or "corrupt_metrics_json",
            "metrics_path": str(metrics_path),
            "config_path": str(config_path) if config_path.exists() else None,
            "tag": (cfg_data or {}).get("experiment_tag", "unknown"),
            "seed": (cfg_data or {}).get("seed", "unknown"),
            "scientific_fingerprint": None,
        }

    # Explicit "unknown" for missing legacy fields rather than guessing
    agg_cfg = (cfg_data or {}).get("aggregation") or {}
    amp_cfg = (cfg_data or {}).get("ampere") or {}
    shm_cfg = (cfg_data or {}).get("shamir") or {}
    cry_cfg = (cfg_data or {}).get("crypto") or {}
    ds_cfg = (cfg_data or {}).get("dataset") or {}
    md_cfg = (cfg_data or {}).get("model") or {}

    def _pick(m_key: str, c_dict: Mapping[str, Any], c_key: str) -> Any:
        if m_key in m_data and m_data[m_key] is not None:
            return m_data[m_key]
        if c_key in c_dict and c_dict[c_key] is not None:
            return c_dict[c_key]
        return "unknown"

    min_k = _pick("min_class_contributors", agg_cfg, "min_class_contributors")
    min_n = _pick("min_class_samples", agg_cfg, "min_class_samples")
    max_s = _pick("max_client_class_share", agg_cfg, "max_client_class_share")

    # Resolve concat budget from either metrics or config
    concat_budget = m_data.get("concat_total_budget", agg_cfg.get("concat_total_budget", None))
    agg_stats = m_data.get("aggregation_stats") or {}
    num_server_samples = agg_stats.get("num_training_samples", "unknown")

    fp = (
        compute_scientific_fingerprint(cfg_data, eval_protocol="legacy_archive")
        if cfg_data is not None
        else None
    )

    suppressed_list = m_data.get("suppressed_classes")
    num_suppressed = len(suppressed_list) if isinstance(suppressed_list, list) else "unknown"

    return {
        "attempt_id": f"legacy::{run_name}",
        "run_name": run_name,
        "source_version": "legacy_archive",
        "terminal_state": "completed" if cfg_err is None else "invalid",
        "invalid_reason": cfg_err,
        "metrics_path": str(metrics_path),
        "config_path": str(config_path) if config_path.exists() else None,
        "tag": m_data.get("experiment_tag") or (cfg_data or {}).get("experiment_tag") or "unknown",
        "seed": m_data.get("seed", (cfg_data or {}).get("seed", "unknown")),
        "dataset": str(_pick("dataset_name", ds_cfg, "name")).lower(),
        "num_classes": _pick("num_classes", ds_cfg, "num_classes"),
        "partition": _pick("partition", ds_cfg, "partition"),
        "dirichlet_alpha": _pick("dirichlet_alpha", ds_cfg, "dirichlet_alpha"),
        "backbone": _pick("backbone", md_cfg, "backbone"),
        "cut_layer": _pick("cut_layer", md_cfg, "cut_layer"),
        "bottleneck_channels": m_data.get("bottleneck_channels", md_cfg.get("bottleneck_channels", "unknown")),
        "backend": _pick("crypto_scheme", cry_cfg, "scheme"),
        "aggregation": _pick("aggregation_method", agg_cfg, "method"),
        "server_head": _pick("server_classifier_mode", amp_cfg, "server_classifier_mode"),
        "prediction_fusion_mode": _pick("prediction_fusion_mode", amp_cfg, "prediction_fusion_mode"),
        "aux_kd_alpha": _pick("aux_kd_alpha", amp_cfg, "aux_kd_alpha"),
        "suppressed_class_fallback": _pick("suppressed_class_fallback", amp_cfg, "suppressed_class_fallback"),
        "pack_classes": _pick("pack_classes", agg_cfg, "pack_classes"),
        "verify_aggregate": _pick("verify_aggregate_enabled", shm_cfg, "verify_aggregate"),
        "covariance_mode": _pick("covariance_mode", agg_cfg, "covariance_mode"),
        "covariance_shrinkage": _pick("covariance_shrinkage", agg_cfg, "covariance_shrinkage"),
        "synthetic_draws_per_class": _pick("synthetic_samples_per_prototype", agg_cfg, "synthetic_samples_per_prototype"),
        "concat_sampling": _pick("concat_sampling", agg_cfg, "concat_sampling"),
        "concat_total_budget": concat_budget,
        "num_server_samples": num_server_samples,
        "min_class_contributors": min_k,
        "min_class_samples": min_n,
        "max_client_class_share": max_s,
        "policy_label": _infer_policy_label(min_k, min_n, max_s),
        "num_suppressed_classes": num_suppressed,
        "aux_acc": m_data.get("phase1_aux_test_acc", "unknown"),
        "final_acc": m_data.get("final_test_acc", "unknown"),
        "final_macro_f1": m_data.get("final_macro_f1", "unknown"),
        "worst_class_acc": m_data.get("worst_class_acc", "unknown"),
        "upload_mib": m_data.get("total_upload_ciphertext_mib", "unknown"),
        "total_protocol_comm_mib": m_data.get("total_protocol_comm_mib", "unknown"),
        "phase1_reused_checkpoint": m_data.get("phase1_reused_checkpoint", "unknown"),
        "scientific_fingerprint": fp,
        "metrics": m_data,
    }


def index_archive(archive_dir: str | Path) -> dict[str, Any]:
    """Build a read-only index of every run directory under `archive_dir`."""
    root = Path(archive_dir)
    attempts: list[dict[str, Any]] = []
    by_run_name: dict[str, dict[str, Any]] = {}
    by_tag_seed: dict[tuple[str, Any], list[dict[str, Any]]] = {}

    if root.exists():
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name in {"checkpoints", "paper_assets", "attempts"}:
                continue
            # Only index directories that look like run folders (have metrics.json or config.yaml)
            if not (entry / "metrics.json").exists() and not (entry / "config.yaml").exists():
                continue
            rec = _normalize_legacy_record(entry)
            attempts.append(rec)
            by_run_name[rec["run_name"]] = rec
            by_tag_seed.setdefault((str(rec["tag"]), rec["seed"]), []).append(rec)

    # Detect duplicate & conflicting (tag, seed) entries + mixed workloads across seeds of a tag
    tag_seed_conflicts: list[dict[str, Any]] = []
    for (tag, seed), recs in sorted(by_tag_seed.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if len(recs) > 1:
            aux_vals = sorted({round(float(r["aux_acc"]), 6) for r in recs if isinstance(r.get("aux_acc"), (int, float))})
            fps = sorted({r["scientific_fingerprint"] for r in recs if r.get("scientific_fingerprint")})
            tag_seed_conflicts.append(
                {
                    "tag": tag,
                    "seed": seed,
                    "num_attempts": len(recs),
                    "run_names": [r["run_name"] for r in recs],
                    "aux_accs": aux_vals,
                    "distinct_fingerprints": len(fps),
                    "conflict_type": (
                        "conflicting_phase1_or_config"
                        if (len(aux_vals) > 1 or len(fps) > 1)
                        else "duplicate_attempt"
                    ),
                }
            )

    by_tag_draws: dict[str, dict[Any, list[Any]]] = {}
    for rec in attempts:
        if rec["terminal_state"] != "completed":
            continue
        tag = str(rec["tag"])
        draws = rec.get("synthetic_draws_per_class")
        if rec.get("aggregation") == "class_proto":
            by_tag_draws.setdefault(tag, {}).setdefault(draws, []).append(rec["seed"])

    mixed_workload_tags: list[dict[str, Any]] = []
    for tag, draw_map in sorted(by_tag_draws.items()):
        if len(draw_map) > 1:
            mixed_workload_tags.append(
                {
                    "tag": tag,
                    "draws_to_seeds": {str(k): sorted(v) for k, v in draw_map.items()},
                }
            )

    # Catalog available checkpoints without modifying them
    ckpt_dir = root / "checkpoints"
    checkpoints: dict[str, dict[str, Any]] = {}
    if ckpt_dir.is_dir():
        for ck in sorted(ckpt_dir.glob("*.pt")):
            checkpoints[ck.name] = {
                "path": str(ck),
                "size_bytes": ck.stat().st_size,
            }

    return {
        "schema_version": "smc2027_v2_index_1.0",
        "indexed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "archive_dir": str(root),
        "total_attempts": len(attempts),
        "completed_attempts": sum(1 for a in attempts if a["terminal_state"] == "completed"),
        "invalid_attempts": sum(1 for a in attempts if a["terminal_state"] != "completed"),
        "distinct_tag_seed_pairs": len(by_tag_seed),
        "tag_seed_conflicts": tag_seed_conflicts,
        "mixed_workload_tags": mixed_workload_tags,
        "checkpoints": checkpoints,
        "attempts": attempts,
    }


def _parse_bool_cell(val: str) -> bool | None:
    v = str(val).strip().lower()
    if v in {"yes", "true", "1"}:
        return True
    if v in {"no", "false", "0"}:
        return False
    return None


def _parse_int_cell(val: str) -> int | None:
    v = str(val).strip().lower()
    if v in {"", "na", "none", "all"}:
        return None
    return int(v)


def _validate_candidate_against_row(
    row: Mapping[str, str],
    rec: Mapping[str, Any],
) -> tuple[bool, list[str], list[str]]:
    """Validate whether a candidate archive/v2 attempt strictly satisfies a matrix row.

    Returns `(ok, failure_reasons, advisory_notes)`.
    """
    failures: list[str] = []
    notes: list[str] = []

    if rec.get("terminal_state") != "completed":
        failures.append(f"terminal_state={rec.get('terminal_state')}:{rec.get('invalid_reason')}")
        return False, failures, notes

    # Core dataset/partition/seed checks
    if str(rec.get("dataset", "")).lower() != str(row["dataset"]).strip().lower():
        failures.append(f"dataset_mismatch:{rec.get('dataset')}!={row['dataset']}")
    if rec.get("num_classes") != int(row["num_classes"]):
        failures.append(f"num_classes_mismatch:{rec.get('num_classes')}!={row['num_classes']}")
    if rec.get("seed") != int(row["seed"]):
        failures.append(f"seed_mismatch:{rec.get('seed')}!={row['seed']}")

    exp_alpha = float(row["alpha"])
    got_alpha = rec.get("dirichlet_alpha")
    if not isinstance(got_alpha, (int, float)) or abs(float(got_alpha) - exp_alpha) > 1e-6:
        failures.append(f"alpha_mismatch:{got_alpha}!={exp_alpha}")

    # Architecture freeze checks
    if str(rec.get("backbone", "")).lower() != "resnet18":
        failures.append(f"backbone_mismatch:{rec.get('backbone')}")
    if rec.get("cut_layer") != 3:
        failures.append(f"cut_layer_mismatch:{rec.get('cut_layer')}")
    if rec.get("bottleneck_channels") != 16:
        failures.append(f"bottleneck_mismatch:{rec.get('bottleneck_channels')}")

    # No fusion or distillation allowed in frozen matrix
    fusion_mode = str(rec.get("prediction_fusion_mode", "none")).lower()
    if fusion_mode not in {"none", "unknown"}:
        failures.append(f"fusion_enabled:{fusion_mode}")
    kd_alpha = rec.get("aux_kd_alpha", 0.0)
    if isinstance(kd_alpha, (int, float)) and float(kd_alpha) > 0.0:
        failures.append(f"distillation_enabled:{kd_alpha}")

    # Method / backend / head checks
    if str(rec.get("backend", "")).lower() != str(row["backend"]).strip().lower():
        failures.append(f"backend_mismatch:{rec.get('backend')}!={row['backend']}")
    if str(rec.get("aggregation", "")).lower() != str(row["aggregation"]).strip().lower():
        failures.append(f"aggregation_mismatch:{rec.get('aggregation')}!={row['aggregation']}")

    exp_head = str(row["server_head"]).strip().lower()
    if exp_head != "na":
        if str(rec.get("server_head", "")).lower() != exp_head:
            failures.append(f"server_head_mismatch:{rec.get('server_head')}!={exp_head}")

    # Policy check
    exp_policy = str(row["policy"]).strip().lower()
    if exp_policy in {"permissive", "strict"}:
        got_policy = str(rec.get("policy_label", "unknown")).lower()
        if got_policy != exp_policy:
            failures.append(f"policy_mismatch:{got_policy}!={exp_policy}")

    # Fallback check (Section 2.4: allow fallback setting difference ONLY when 0 classes suppressed)
    exp_fb = str(row["eval_fallback"]).strip().lower()
    if exp_fb not in {"", "na"}:
        got_fb = str(rec.get("suppressed_class_fallback", "none")).lower()
        if exp_fb == "none+aux_probs":
            dual = (rec.get("metrics") or {}).get("dual_fallback_eval")
            if not isinstance(dual, dict) or "none" not in dual or "aux_probs" not in dual:
                failures.append("missing_same_model_dual_fallback_eval")
        elif got_fb != exp_fb:
            num_sup = rec.get("num_suppressed_classes")
            if num_sup == 0 and got_fb in {"none", "aux_probs", "aux_logits"}:
                notes.append(
                    f"fallback_setting_diff_effective_noop:got={got_fb},expected={exp_fb},suppressed=0"
                )
            else:
                failures.append(f"fallback_mismatch:{got_fb}!={exp_fb}(suppressed={num_sup})")

    # CKKS packing & verification checks
    exp_packed = _parse_bool_cell(row["ckks_packed"])
    if exp_packed is not None:
        got_packed = rec.get("pack_classes")
        if got_packed is not exp_packed and bool(got_packed) != exp_packed:
            failures.append(f"ckks_packed_mismatch:{got_packed}!={exp_packed}")
    exp_verify = _parse_bool_cell(row["ckks_verify"])
    if exp_verify is not None:
        got_verify = rec.get("verify_aggregate")
        if got_verify is not exp_verify and bool(got_verify) != exp_verify:
            failures.append(f"ckks_verify_mismatch:{got_verify}!={exp_verify}")

    # Covariance check
    exp_cov = str(row["covariance"]).strip().lower()
    if exp_cov not in {"", "na", "global_full", "class_full"}:
        if str(rec.get("covariance_mode", "")).lower() != exp_cov:
            failures.append(f"covariance_mismatch:{rec.get('covariance_mode')}!={exp_cov}")
        if exp_cov == "channel_shared":
            got_sh = rec.get("covariance_shrinkage")
            if isinstance(got_sh, (int, float)) and abs(float(got_sh) - 0.05) > 1e-6:
                failures.append(f"covariance_shrinkage_mismatch:{got_sh}!=0.05")

    # Synthetic draws check (catches CIFAR-100 synth 50 vs 20 bug!)
    exp_draws = _parse_int_cell(row["synthetic_draws_per_class"])
    if exp_draws is not None:
        got_draws = rec.get("synthetic_draws_per_class")
        if got_draws != exp_draws:
            failures.append(f"synthetic_draws_mismatch:{got_draws}!={exp_draws}")

    # Concat budget check
    concat_cell = str(row["concat_rows"]).strip().lower()
    if concat_cell == "all":
        if rec.get("concat_total_budget") is not None:
            failures.append(f"concat_budget_should_be_all:got={rec.get('concat_total_budget')}")
    elif concat_cell not in {"", "na"}:
        exp_budget = int(concat_cell)
        if rec.get("concat_total_budget") != exp_budget:
            failures.append(f"concat_budget_mismatch:{rec.get('concat_total_budget')}!={exp_budget}")
        if str(rec.get("concat_sampling", "")).lower() != "class_balanced":
            failures.append(f"concat_sampling_mismatch:{rec.get('concat_sampling')}!=class_balanced")

    return len(failures) == 0, failures, notes


def load_matrix_csv(matrix_path: str | Path) -> list[dict[str, str]]:
    """Load the 300-row experiment execution matrix CSV."""
    with Path(matrix_path).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def load_v2_attempts(out_dir: str | Path) -> list[dict[str, Any]]:
    """Load all atomically written per-attempt JSON records from `<out_dir>/attempts/`."""
    attempts_dir = Path(out_dir) / "attempts"
    if not attempts_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(attempts_dir.glob("*.json")):
        if path.name.endswith(".tmp"):
            continue
        data, err = _safe_load_json(path)
        if data is None:
            records.append(
                {
                    "attempt_id": path.stem,
                    "source_version": "smc2027_v2",
                    "terminal_state": "invalid",
                    "invalid_reason": err or "corrupt_attempt_json",
                    "attempt_path": str(path),
                }
            )
            continue
        # Verify atomic completion marker if record claims completed
        marker = path.with_suffix(".complete")
        if data.get("terminal_state") == "completed" and not marker.exists():
            data = dict(data)
            data["terminal_state"] = "invalid"
            data["invalid_reason"] = "missing_atomic_complete_marker"
        data["attempt_path"] = str(path)
        records.append(data)
    return records


def write_attempt_record(
    out_dir: str | Path,
    *,
    job_id: str,
    logical_key: str,
    terminal_state: str,
    row: Mapping[str, Any],
    scientific_fingerprint: str,
    metrics: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    error_message: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write an isolated per-attempt JSON record + `.complete` marker."""
    if terminal_state not in TERMINAL_STATES:
        raise ValueError(f"Unsupported terminal_state: {terminal_state}")

    attempts_dir = Path(out_dir) / "attempts"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    attempt_id = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    safe_job = "".join(ch if (ch.isalnum() or ch in {"_", "-", "."}) else "_" for ch in job_id)
    target = attempts_dir / f"{safe_job}__{attempt_id}.json"
    tmp_path = target.with_suffix(".json.tmp")

    payload: dict[str, Any] = {
        "schema_version": "smc2027_v2_attempt_1.0",
        "source_version": "smc2027_v2",
        "job_id": job_id,
        "attempt_id": attempt_id,
        "logical_key": logical_key,
        "terminal_state": terminal_state,
        "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scientific_fingerprint": scientific_fingerprint,
        "matrix_row": dict(row),
        "tag": str(row.get("tag", "")),
        "seed": int(row["seed"]) if "seed" in row else None,
        "dataset": str(row.get("dataset", "")).lower(),
        "num_classes": int(row["num_classes"]) if "num_classes" in row else None,
        "dirichlet_alpha": float(row["alpha"]) if "alpha" in row else None,
        "backbone": "resnet18",
        "cut_layer": 3,
        "bottleneck_channels": 16,
        "backend": str(row.get("backend", "")).lower(),
        "aggregation": str(row.get("aggregation", "")).lower(),
        "server_head": str(row.get("server_head", "")).lower(),
        "policy_label": str(row.get("policy", "")).lower(),
        "eval_fallback": str(row.get("eval_fallback", "")).lower(),
        "suppressed_class_fallback": (
            (metrics or {}).get("suppressed_class_fallback")
            or str(row.get("eval_fallback", "none")).lower()
        ),
        "pack_classes": _parse_bool_cell(str(row.get("ckks_packed", "na"))),
        "verify_aggregate": _parse_bool_cell(str(row.get("ckks_verify", "na"))),
        "covariance_mode": str(row.get("covariance", "")).lower(),
        "covariance_shrinkage": 0.05 if str(row.get("covariance", "")).lower() == "channel_shared" else None,
        "synthetic_draws_per_class": _parse_int_cell(str(row.get("synthetic_draws_per_class", ""))),
        "concat_sampling": (
            "class_balanced"
            if str(row.get("concat_rows", "")).strip().lower() not in {"", "na", "all"}
            else "per_client_random"
        ),
        "concat_total_budget": _parse_int_cell(str(row.get("concat_rows", ""))),
        "prediction_fusion_mode": "none",
        "aux_kd_alpha": 0.0,
        "error_message": error_message,
        "metrics": dict(metrics) if metrics is not None else None,
        "config": dict(config) if config is not None else None,
    }
    if extra:
        payload.update(dict(extra))

    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)

    if terminal_state == "completed":
        marker = target.with_suffix(".complete")
        marker_tmp = target.with_suffix(".complete.tmp")
        marker_tmp.write_text(f"{attempt_id}\n{scientific_fingerprint}\n", encoding="utf-8")
        os.replace(marker_tmp, marker)

    return target


@contextmanager
def checkpoint_lock(ckpt_path: str | Path, timeout_sec: float = 300.0) -> Iterator[None]:
    """Exclusive lockfile around checkpoint creation so concurrent workers never race or overwrite."""
    lock_path = Path(str(ckpt_path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_sec
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} time={time.time()}\n".encode("utf-8"))
            os.close(fd)
            fd = None
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for checkpoint lock {lock_path}")
            time.sleep(0.1)
    try:
        yield
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def reconcile_matrix(
    *,
    matrix_rows: list[dict[str, str]],
    archive_index: Mapping[str, Any],
    v2_attempts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reconcile every row in `remaining_experiments.csv` against archive & v2 attempts.

    Guarantees:
      - Exactly one disposition per matrix row.
      - At most one approved result per logical cell (never averages duplicate attempts).
      - Explicit inclusion/exclusion reasons logged for every attempt.
    """
    v2_list = list(v2_attempts or [])
    archive_by_name: dict[str, dict[str, Any]] = {
        a["run_name"]: a for a in archive_index.get("attempts", [])
    }
    archive_checkpoints: Mapping[str, Any] = archive_index.get("checkpoints", {})

    # Group valid v2 attempts by logical_key (newest completed wins; earlier logged as superseded)
    v2_by_key: dict[str, list[dict[str, Any]]] = {}
    for att in v2_list:
        lk = att.get("logical_key")
        if lk:
            v2_by_key.setdefault(str(lk), []).append(att)

    entries: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    seen_logical_keys: set[str] = set()

    for idx, row in enumerate(matrix_rows):
        logical_key = make_logical_key(
            dataset=row["dataset"],
            partition="dirichlet",
            alpha=float(row["alpha"]),
            seed=int(row["seed"]),
            backbone="resnet18",
            cut_layer=3,
            bottleneck_channels=16,
            arm=row["arm"],
        )
        if logical_key in seen_logical_keys:
            raise ValueError(f"Duplicate logical key in matrix at row {idx + 1}: {logical_key}")
        seen_logical_keys.add(logical_key)

        ckpt_name = str(row.get("checkpoint", "")).strip()
        ckpt_exists = ckpt_name in archive_checkpoints if ckpt_name else False
        action = str(row.get("action", "")).strip()
        archive_run = str(row.get("archive_run", "")).strip()

        # Check v2 completed attempts first (takes precedence over legacy reuse if re-run)
        v2_cands = v2_by_key.get(logical_key, [])
        v2_completed = [
            a for a in v2_cands if a.get("terminal_state") in {"completed", "blocked_by_policy"}
        ]
        v2_invalid = [
            a for a in v2_cands if a.get("terminal_state") not in {"completed", "blocked_by_policy"}
        ]
        for bad in v2_invalid:
            exclusions.append(
                {
                    "logical_key": logical_key,
                    "attempt_id": bad.get("attempt_id"),
                    "source_version": "smc2027_v2",
                    "reason": f"non_completed_state:{bad.get('terminal_state')}:{bad.get('invalid_reason') or bad.get('error_message')}",
                }
            )

        if v2_completed:
            chosen = sorted(v2_completed, key=lambda a: str(a.get("recorded_at", "")))[-1]
            for older in v2_completed:
                if older is not chosen:
                    exclusions.append(
                        {
                            "logical_key": logical_key,
                            "attempt_id": older.get("attempt_id"),
                            "source_version": "smc2027_v2",
                            "reason": "superseded_by_newer_v2_attempt",
                        }
                    )
            entries.append(
                {
                    "row_index": idx,
                    "logical_key": logical_key,
                    "matrix_row": dict(row),
                    "disposition": "approved_v2",
                    "source_version": "smc2027_v2",
                    "attempt_id": chosen.get("attempt_id"),
                    "attempt_path": chosen.get("attempt_path"),
                    "terminal_state": chosen.get("terminal_state"),
                    "checkpoint_present": ckpt_exists,
                    "reason": "completed_v2_attempt",
                    "advisory_notes": [],
                }
            )
            continue

        if action == "validate_reuse":
            cand = archive_by_name.get(archive_run) if archive_run else None
            if cand is None:
                exclusions.append(
                    {
                        "logical_key": logical_key,
                        "attempt_id": f"legacy::{archive_run}" if archive_run else "missing",
                        "source_version": "legacy_archive",
                        "reason": "archive_run_not_found",
                    }
                )
                entries.append(
                    {
                        "row_index": idx,
                        "logical_key": logical_key,
                        "matrix_row": dict(row),
                        "disposition": "replacement_required",
                        "source_version": None,
                        "attempt_id": None,
                        "attempt_path": None,
                        "terminal_state": "pending",
                        "checkpoint_present": ckpt_exists,
                        "reason": f"archive_run_missing:{archive_run}",
                        "advisory_notes": [],
                    }
                )
                continue

            ok, fail_reasons, notes = _validate_candidate_against_row(row, cand)
            if ok:
                entries.append(
                    {
                        "row_index": idx,
                        "logical_key": logical_key,
                        "matrix_row": dict(row),
                        "disposition": "approved_reuse",
                        "source_version": "legacy_archive",
                        "attempt_id": cand["attempt_id"],
                        "attempt_path": cand["metrics_path"],
                        "terminal_state": "completed",
                        "checkpoint_present": ckpt_exists,
                        "reason": "validated_legacy_reuse",
                        "advisory_notes": notes,
                    }
                )
            else:
                reason_str = ";".join(fail_reasons)
                exclusions.append(
                    {
                        "logical_key": logical_key,
                        "attempt_id": cand["attempt_id"],
                        "source_version": "legacy_archive",
                        "reason": f"legacy_validation_failed:{reason_str}",
                    }
                )
                entries.append(
                    {
                        "row_index": idx,
                        "logical_key": logical_key,
                        "matrix_row": dict(row),
                        "disposition": "replacement_required",
                        "source_version": None,
                        "attempt_id": None,
                        "attempt_path": None,
                        "terminal_state": "pending",
                        "checkpoint_present": ckpt_exists,
                        "reason": f"legacy_incompatible:{reason_str}",
                        "advisory_notes": notes,
                    }
                )
        else:
            # action in {"new_run", "new_audit"}
            entries.append(
                {
                    "row_index": idx,
                    "logical_key": logical_key,
                    "matrix_row": dict(row),
                    "disposition": "needs_run",
                    "source_version": None,
                    "attempt_id": None,
                    "attempt_path": None,
                    "terminal_state": "pending",
                    "checkpoint_present": ckpt_exists,
                    "reason": f"matrix_action:{action}",
                    "advisory_notes": [],
                }
            )

    # Also log archive conflicts / invalid attempts in exclusions for full traceability
    for conf in archive_index.get("tag_seed_conflicts", []):
        exclusions.append(
            {
                "logical_key": f"conflict::{conf['tag']}::s{conf['seed']}",
                "attempt_id": ",".join(conf["run_names"]),
                "source_version": "legacy_archive",
                "reason": f"{conf['conflict_type']}:aux_accs={conf['aux_accs']}",
            }
        )
    for mw in archive_index.get("mixed_workload_tags", []):
        exclusions.append(
            {
                "logical_key": f"mixed_workload::{mw['tag']}",
                "attempt_id": str(mw["draws_to_seeds"]),
                "source_version": "legacy_archive",
                "reason": "mixed_synthetic_draws_under_single_tag",
            }
        )

    counts: dict[str, int] = {}
    for e in entries:
        counts[e["disposition"]] = counts.get(e["disposition"], 0) + 1

    return {
        "schema_version": "smc2027_v2_manifest_1.0",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "archive_dir": archive_index.get("archive_dir"),
        "total_matrix_rows": len(entries),
        "disposition_counts": counts,
        "entries": entries,
        "exclusions": exclusions,
    }


def write_manifest_outputs(
    out_dir: str | Path,
    archive_index: Mapping[str, Any],
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Atomically persist `run_index.json`, `approved_manifest.json`, and `exclusions.csv`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # Strip bulky nested `metrics` dict from run_index.json to keep index compact & fast
    slim_index = dict(archive_index)
    slim_index["attempts"] = [
        {k: v for k, v in a.items() if k != "metrics"}
        for a in archive_index.get("attempts", [])
    ]

    idx_path = out / "run_index.json"
    idx_tmp = out / "run_index.json.tmp"
    idx_tmp.write_text(json.dumps(slim_index, indent=2, default=str), encoding="utf-8")
    os.replace(idx_tmp, idx_path)
    written["run_index"] = idx_path

    if manifest is not None:
        man_path = out / "approved_manifest.json"
        man_tmp = out / "approved_manifest.json.tmp"
        man_tmp.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        os.replace(man_tmp, man_path)
        written["approved_manifest"] = man_path

        exc_path = out / "exclusions.csv"
        exc_tmp = out / "exclusions.csv.tmp"
        with exc_tmp.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["logical_key", "attempt_id", "source_version", "reason"]
            )
            writer.writeheader()
            for row in manifest.get("exclusions", []):
                writer.writerow(row)
        os.replace(exc_tmp, exc_path)
        written["exclusions"] = exc_path

    return written
