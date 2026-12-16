#!/usr/bin/env python3
"""P08: Export reproducibility manifest (environment versions, git provenance & config checks)."""

from __future__ import annotations

import argparse
import datetime
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ppav.config import load_config  # noqa: E402


def _git_info() -> dict[str, Any]:
    def _run(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=_REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return "unknown"

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_run(["git", "status", "--porcelain"])),
    }


def _pkg_versions(names: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in names:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not-installed"
    return out


def _hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version,
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        info["cuda_devices"] = (
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available()
            else []
        )
    except ImportError:
        info["cuda_available"] = False
    return info


def validate_preset_configs() -> dict[str, bool]:
    status: dict[str, bool] = {}
    base = _REPO_ROOT / "configs" / "base.yaml"
    smc = _REPO_ROOT / "configs" / "paper_smc2027.yaml"
    for subdir in ("experiments", "deployments"):
        presets_dir = _REPO_ROOT / "configs" / subdir
        if not presets_dir.exists():
            continue
        for yaml_file in sorted(presets_dir.glob("*.yaml")):
            load_config([base, smc, yaml_file])
            status[f"{subdir}/{yaml_file.name}"] = True
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PPAV reproducibility & environment manifest.")
    parser.add_argument("--results-dir", default="outputs/paper_smc2027")
    args = parser.parse_args()

    manifest = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git": _git_info(),
        "hardware": _hardware_info(),
        "packages": _pkg_versions(
            ["torch", "torchvision", "numpy", "tenseal", "phe", "PyYAML", "cryptography", "matplotlib", "pytest"]
        ),
        "validated_presets": validate_preset_configs(),
    }

    out_path = Path(args.results_dir) / "environment.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Saved reproducibility manifest to {out_path}")
    print(json.dumps(manifest["packages"], indent=2))


if __name__ == "__main__":
    main()
