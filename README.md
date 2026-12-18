# PPAV: Privacy-Preserving Ampere Split Federated Learning

A modular PyTorch research framework implementing **Ampere-style Decoupled Split Federated Learning (SFL)** on **CIFAR-10** (single-machine multi-role simulation) with:

- **Ampere Decoupled Baseline**: Unidirectional inter-block training using a lightweight client-side auxiliary head and FedAvg synchronization (Phase 1), followed by one-shot activation transfer (Phase 2) and plaintext GPU training of the server tail (Phase 3).
- **Switchable Activation-Layer Encryption**:
  - `none`: Plaintext FP32 Ampere baseline
  - `ckks`: SIMD-packed approximate real-number HE via **TenSEAL** (packs up to 4,096 floats per ciphertext)
  - `paillier`: Partially Homomorphic Encryption via **python-paillier (`phe`)**
- **Switchable Activation Aggregation Methods**:
  - `concat` (Method 1): Encrypted activation concatenation
  - `class_proto` (Method 2): Class-wise homomorphic prototype aggregation (+ optional encrypted variance estimation)
  - `multi_proto` (Method 3): Multiple aligned prototypes per class (`shared_anchors` or iterative encrypted `fed_kmeans`)
  - `mixup` (Method 4): Homomorphic cross-UAV activation mixing with soft-label cross-entropy and per-sample reuse limits
- **Shamir's Secret Sharing (SSS) Threshold Key Management**:
  - Unified GF($2^{521}-1$) $(t, n)$ key splitting across independent `KeyCustodian` nodes (works for both CKKS and Paillier)
  - True **Threshold Paillier** partial decryption (`shamir.mode: threshold_partial`) where custodians compute partial decryptions locally without ever reconstructing the Paillier private key
  - Custodian policy enforcement: every custodian independently validates HMAC client attestations and blocks decryption when unique contributors $< K_{\min}$

---

## Linux Setup

Requires **Python 3.11+** (recommended on Ubuntu/Linux with CUDA GPU for PyTorch):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install PyTorch (match your CUDA version if using GPU, e.g. cu121/cu124)
pip install -e ".[dev]"

# Optional: C-accelerated GMP math for faster Paillier big-int operations on Linux
# sudo apt-get install -y libgmp-dev libmpfr-dev libmpc-dev
# pip install -e ".[accel]"
```

Run the test suite (offline, no dataset download needed):

```bash
pytest -v
```

---

## PPAV-Verified for IEEE SMC 2027

Run the proposed method with its standalone preset.

~~~bash
python scripts/run_experiment.py -c configs/deployments/ppav_verified.yaml
~~~

The default uses CIFAR-10, five clients, Dirichlet alpha 0.5 and seed 42.
Append the following options for each other dataset. The loader infers the class count.

| Dataset | Options |
| --- | --- |
| CIFAR-100 | `-o dataset.name=cifar100 -o aggregation.synthetic_samples_per_prototype=20` |
| GTSRB | `-o dataset.name=gtsrb -o aggregation.synthetic_samples_per_prototype=30` |
| EuroSAT | `-o dataset.name=eurosat` |

1. Train the ResNet-18 encoder through layer 3 and the auxiliary head for 10
   FedAvg rounds with two local epochs each. Freeze the shared encoder.
2. Compute class sums and sums of squares of the 16 x 8 x 8 features locally.
   Pack four classes per CKKS ciphertext for each moment. Counts remain visible
   and authenticated. Release a class only when at least three clients contribute
   at least ten examples in total and no client contributes more than 80%.
   Omit fully suppressed groups and mask suppressed slots before decryption.
3. Each of the three approving custodians checks the upload attestations and
   recomputes the aggregate. The gate reconstructs the key from three of five shares.
   Train a fresh server tail for 20 epochs on the released means and diagonal
   Gaussian samples. Preserve the auxiliary probability mass on suppressed classes.
   If every class is suppressed, skip decryption and use the auxiliary head alone.

This single-process simulation trusts the reconstruction gate. Replay checks
last for the lifetime of the custodians. CKKS protects the uploaded moments.
The Phase 1 model updates are outside that protection.

Run `pytest tests/test_verified_policy.py tests/test_ppav_verified.py` to check
the release rules, CKKS masking and auxiliary fallback without downloading images.

---

## Running Experiments

Configurations compose cleanly by merging YAML layers (`configs/base.yaml` + crypto config + aggregation config) plus optional `-o section.key=value` overrides.

### 1. Ampere Plaintext Baseline (`none` + `concat`)

```bash
python scripts/run_experiment.py -c configs/base.yaml
```

### 2. CKKS + Multi-Prototype Aggregation (3-of-5 Shamir Key Splitting)

```bash
python scripts/run_experiment.py \
  -c configs/base.yaml configs/crypto/ckks.yaml configs/aggregation/multi_proto.yaml
```

With iterative encrypted Federated k-Means alignment:

```bash
python scripts/run_experiment.py \
  -c configs/base.yaml configs/crypto/ckks.yaml configs/aggregation/multi_proto.yaml \
  -o aggregation.alignment=fed_kmeans -o aggregation.fed_kmeans_rounds=2
```

### 3. Paillier (True Threshold Partial Decryption) + Class Prototypes

> **Tip**: Because element-wise 2048-bit Paillier expands each scalar by ~128x and operates element-by-element on CPU, using a cut-layer bottleneck (`model.bottleneck_channels=16` at `cut_layer=3`, i.e., 1,024-D activations) makes Paillier prototype benchmarks practical while preserving full architectural fidelity.

```bash
python scripts/run_experiment.py \
  -c configs/base.yaml configs/crypto/paillier.yaml configs/aggregation/class_proto.yaml \
  -o model.cut_layer=3 -o model.bottleneck_channels=16
```

### 4. CKKS + Homomorphic Activation Mixing (Mixup)

```bash
python scripts/run_experiment.py \
  -c configs/base.yaml configs/crypto/ckks.yaml configs/aggregation/mixup.yaml \
  -o aggregation.max_activations_per_client=200 -o aggregation.mixup_num_samples=500
```

### 5. Sweep Matrix (Crypto × Aggregation)

```bash
python scripts/run_benchmark_matrix.py \
  --cryptos none ckks \
  --aggregations concat class_proto multi_proto mixup \
  -o model.cut_layer=3 -o model.bottleneck_channels=32
```

All runs save full configuration (`config.yaml`) and metrics (`metrics.json` — accuracy, per-class variance, exact serialized ciphertext MiB, communication expansion ratio, and per-phase timing) under `outputs/<run_name>/` and append a summary row to `outputs/summary.csv`.

---

## Project Layout

```text
configs/
  base.yaml                    # Default Ampere SFL, CIFAR-10, ResNet-18, Shamir config
  crypto/{none,paillier,ckks}.yaml
  aggregation/{concat,class_proto,multi_proto,mixup}.yaml
src/ppav/
  config.py                    # Typed dataclasses, YAML deep-merge, CLI overrides
  shamir/
    sss.py                     # GF(2^521 - 1) Shamir (t, n) split & Lagrange reconstruct
    threshold_paillier.py      # True threshold Paillier partial decryption (no sk assembly)
    custodian.py               # KeyCustodian, HMAC attestation, K_min policy DecryptionGate
  crypto/
    base.py                    # ActivationCryptoBackend ABC & EncryptedVector
    plaintext.py               # Plaintext baseline backend
    paillier_backend.py        # Paillier PHE backend (key_split & threshold_partial)
    ckks_backend.py            # TenSEAL CKKS SIMD-packed backend
    registry.py                # Crypto & DecryptionGate factories
  aggregation/
    base.py                    # ActivationAggregator ABC
    concat.py                  # Method 1: Encrypted concatenation
    class_proto.py             # Method 2: Class-wise homomorphic prototypes
    multi_proto.py             # Method 3: Aligned multi-prototypes (anchors / fed_kmeans)
    mixup.py                   # Method 4: Homomorphic activation mixing
    registry.py                # Aggregator factory
  data/
    partition.py               # IID & Dirichlet non-IID UAV splits
    datasets.py                # CIFAR-10 train / clean extract / test loaders
  models/
    aux_network.py             # Ampere lightweight auxiliary classifier head
    split_backbone.py          # ResNet-18 & MobileNetV2 split at cut_layer k + bottleneck
  sfl/
    client.py                  # UAVClient (Phase 1 local training + Phase 2 encryption)
    aggregator_server.py       # Untrusted ciphertext-only AggregationServer + FedAvg
    training_server.py         # Plaintext GPU TrainingServer (hard & soft labels)
    orchestrator.py            # End-to-end 3-phase Ampere SFL orchestrator
  metrics/
    telemetry.py               # Timing, serialized wire MiB, accuracy & CSV/JSON logging
scripts/
  run_experiment.py            # Single run CLI
  run_benchmark_matrix.py      # Crypto x Aggregation sweep runner
tests/
  test_shamir.py
  test_crypto_backends.py
  test_aggregators.py
  test_e2e_smoke.py
```
