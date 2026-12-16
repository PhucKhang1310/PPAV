#!/usr/bin/env bash
# ==============================================================================
# PPAV IEEE SMC 2027 — Master Resumable Experiment Runner (4 Datasets x 5 Seeds)
# ==============================================================================
# Covers:
#   Stage 0: Unit/CKKS tests (pytest) + environment provenance export
#   Stage 1: 10-case security authorization audit + SecAgg recovery dropout sweep
#   Stage 2: Main 4-Dataset x 5-Seed Benchmark (CIFAR-10, CIFAR-100, GTSRB, EuroSAT)
#            + statistical classifiers on GTSRB & EuroSAT (reuses existing seeds 42-44!)
#   Stage 3: WP1 Prediction Fusion, WP2 Classifiers, WP3 Deployments & Heterogeneity (5 seeds)
#   Stage 4: WP6 Critical 10-Seed Matched-Budget Comparison (seeds 42..51)
#   Stage 5: 5-Seed Privacy Audits (CIFAR-10 + EuroSAT), Packed Cov Suppression & SWD/MMD
#   Stage 6: MobileNetV2 Backbone Generalization (CIFAR-10 & CIFAR-100, 3 seeds)
#   Stage 7: CPU Edge Benchmark, 5-Scenario Network Emulation & Paired Statistical Assets
#
# Usage:
#   bash scripts/run_all_smc2027_experiments.sh              # Run all stages 0..7
#   bash scripts/run_all_smc2027_experiments.sh 0 1 2        # Run only stages 0, 1, 2
#   RESULTS_DIR=outputs/paper_smc2027 bash scripts/run_all_smc2027_experiments.sh
#
# Safe to interrupt and re-run at any time: completed (experiment_tag, seed) runs
# and saved Phase 1 checkpoints are automatically detected and skipped.
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
RESULTS_DIR="${RESULTS_DIR:-outputs/paper_smc2027}"
BASE_CONFIGS="${BASE_CONFIGS:-configs/base.yaml configs/paper_smc2027.yaml}"
SEEDS_3="${SEEDS_3:-42 43 44}"
SEEDS_5="${SEEDS_5:-42 43 44 45 46}"
SEEDS_10="${SEEDS_10:-42 43 44 45 46 47 48 49 50 51}"
COV_SHRINKAGE="${COV_SHRINKAGE:-0.05}"
FORCE_PRIVACY_RERUN="${FORCE_PRIVACY_RERUN:-0}"

mkdir -p "$RESULTS_DIR"
LOG_FILE="$RESULTS_DIR/master_run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

if [[ $# -eq 0 ]]; then
  STAGES=(0 1 2 3 4 5 6 7)
else
  STAGES=("$@")
fi

should_run() {
  local target="$1"
  for s in "${STAGES[@]}"; do
    if [[ "$s" == "$target" ]]; then
      return 0
    fi
  done
  return 1
}

banner() {
  echo ""
  echo "=============================================================================="
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
  echo "=============================================================================="
}

echo "PPAV Master Runner | Repo: $REPO_ROOT | Results: $RESULTS_DIR | Stages: ${STAGES[*]}"
echo "Log file: $LOG_FILE"

# ------------------------------------------------------------------------------
# Stage 0: Offline Tests & Environment Provenance
# ------------------------------------------------------------------------------
if should_run 0; then
  banner "STAGE 0: Pytest Verification & Reproducibility Manifest"
  "$PYTHON_BIN" -m pytest -v
  "$PYTHON_BIN" scripts/export_repro_manifest.py --results-dir "$RESULTS_DIR"
fi

# ------------------------------------------------------------------------------
# Stage 1: Security Protocol Audits (WP4 10-Case + WP5 SecAgg Dropout Recovery)
# ------------------------------------------------------------------------------
if should_run 1; then
  banner "STAGE 1: 10-Case Authorization Audit & SecAgg Dropout Recovery Benchmark"
  "$PYTHON_BIN" scripts/audit_authorization_policy.py --results-dir "$RESULTS_DIR"
  "$PYTHON_BIN" scripts/audit_secagg_protocol.py \
    --results-dir "$RESULTS_DIR" \
    --cohort-sizes 5 10 20 \
    --dropout-rates 0.0 0.2 0.4 \
    --trials 3
fi

# ------------------------------------------------------------------------------
# Stage 2: Main 4-Dataset x 5-Seed Benchmark (CIFAR-10, CIFAR-100, GTSRB, EuroSAT)
# ------------------------------------------------------------------------------
if should_run 2; then
  banner "STAGE 2: Main 4-Dataset x 5-Seed Benchmark (CIFAR-10, CIFAR-100, GTSRB, EuroSAT)"
  # Note: Already completed CIFAR-10 & CIFAR-100 seeds 42-44 are skipped automatically!
  # shellcheck disable=SC2086
  "$PYTHON_BIN" scripts/run_paper_suite.py \
    --base-configs $BASE_CONFIGS \
    --output-dir "$RESULTS_DIR" \
    --suites main_4ds_5seed main_4ds_stat_clf \
    --seeds $SEEDS_5 \
    --cov-shrinkage "$COV_SHRINKAGE"
fi

# ------------------------------------------------------------------------------
# Stage 3: WP1 Fusion, WP2 Classifiers, WP3 Deployments & 5-Seed Heterogeneity
# ------------------------------------------------------------------------------
if should_run 3; then
  banner "STAGE 3: WP1 Prediction Fusion, WP2 Classifiers, WP3 Deployments & Heterogeneity (5 Seeds)"
  # shellcheck disable=SC2086
  "$PYTHON_BIN" scripts/run_paper_suite.py \
    --base-configs $BASE_CONFIGS \
    --output-dir "$RESULTS_DIR" \
    --suites wp3_deployments wp1_fusion wp2_classifiers p2 \
    --seeds $SEEDS_5 \
    --cov-shrinkage "$COV_SHRINKAGE"
fi

# ------------------------------------------------------------------------------
# Stage 4: WP6 Critical 10-Seed Matched-Budget Comparison (Seeds 42..51)
# ------------------------------------------------------------------------------
if should_run 4; then
  banner "STAGE 4: WP6 Critical 10-Seed Matched-Budget Comparison (Seeds 42..51)"
  # Automatically skips seeds 42..46 already finished in Stages 2-3!
  # shellcheck disable=SC2086
  "$PYTHON_BIN" scripts/run_paper_suite.py \
    --base-configs $BASE_CONFIGS \
    --output-dir "$RESULTS_DIR" \
    --suites wp6_multiseed \
    --seeds $SEEDS_10 \
    --cov-shrinkage "$COV_SHRINKAGE"
fi

# ------------------------------------------------------------------------------
# Stage 5: 5-Seed Privacy Audits (CIFAR-10 + EuroSAT), Suppression & SWD/MMD
# ------------------------------------------------------------------------------
if should_run 5; then
  banner "STAGE 5: Complete-Stats Privacy Audits (CIFAR-10 & EuroSAT), Suppression & Fidelity"
  PRIV_EXTRA_ARGS=""
  if [[ "$FORCE_PRIVACY_RERUN" == "1" ]]; then
    PRIV_EXTRA_ARGS="--no-resume"
  fi
  # Complete diagonal + multi-release privacy audit across 5 seeds on CIFAR-10 & EuroSAT
  # shellcheck disable=SC2086
  "$PYTHON_BIN" scripts/run_paper_suite.py \
    --base-configs $BASE_CONFIGS \
    --output-dir "$RESULTS_DIR" \
    --suites t1_privacy_complete privacy_eurosat \
    --seeds $SEEDS_5 \
    --cov-shrinkage "$COV_SHRINKAGE" $PRIV_EXTRA_ARGS

  # Covariance privacy comparison across 3 seeds on CIFAR-10
  # shellcheck disable=SC2086
  "$PYTHON_BIN" scripts/run_paper_suite.py \
    --base-configs $BASE_CONFIGS \
    --output-dir "$RESULTS_DIR" \
    --suites t2_privacy_cov \
    --seeds $SEEDS_3 \
    --cov-shrinkage "$COV_SHRINKAGE" $PRIV_EXTRA_ARGS

  # Real-CKKS packed covariance suppression & SWD/MMD distribution fidelity
  # shellcheck disable=SC2086
  "$PYTHON_BIN" scripts/verify_packed_suppression.py \
    --base-configs $BASE_CONFIGS \
    --results-dir "$RESULTS_DIR" \
    --seeds $SEEDS_3 \
    --covariance-mode channel_shared

  # shellcheck disable=SC2086
  "$PYTHON_BIN" scripts/eval_distribution_fidelity.py \
    --base-configs $BASE_CONFIGS \
    --results-dir "$RESULTS_DIR" \
    --datasets cifar10 cifar100 \
    --seeds $SEEDS_3 \
    --shrinkage "$COV_SHRINKAGE"
fi

# ------------------------------------------------------------------------------
# Stage 6: MobileNetV2 Backbone Generalization (CIFAR-10 & CIFAR-100, 3 Seeds)
# ------------------------------------------------------------------------------
if should_run 6; then
  banner "STAGE 6: MobileNetV2 Generalization (CIFAR-10 & CIFAR-100, 3 Seeds)"
  # shellcheck disable=SC2086
  "$PYTHON_BIN" scripts/run_paper_suite.py \
    --base-configs $BASE_CONFIGS \
    --output-dir "$RESULTS_DIR" \
    --suites t3_mobilenet \
    --seeds $SEEDS_3 \
    --cov-shrinkage "$COV_SHRINKAGE"
fi

# ------------------------------------------------------------------------------
# Stage 7: Systems Benchmarks (CPU Edge + 5-Scenario Emulation) & Final Stats
# ------------------------------------------------------------------------------
if should_run 7; then
  banner "STAGE 7: CPU Edge Benchmark, 5-Scenario Network Emulation & Paired Statistical Assets"
  "$PYTHON_BIN" scripts/benchmark_edge_client.py \
    --results-dir "$RESULTS_DIR" \
    --backbones resnet18 mobilenet_v2 \
    --threads 1 2 4 \
    --num-samples 1000

  "$PYTHON_BIN" scripts/analyze_systems_bounds.py \
    --results-dir "$RESULTS_DIR" \
    --run-emulation \
    --emulation-scale 0.05

  "$PYTHON_BIN" scripts/generate_paper_assets.py \
    --results-dir "$RESULTS_DIR"
fi

banner "ALL REQUESTED STAGES COMPLETE! Results & logs saved under $RESULTS_DIR"
