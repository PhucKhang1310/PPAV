"""End-to-end Ampere Split Federated Learning & FedAvg Baseline Orchestrator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import datetime
import hashlib
from pathlib import Path
import queue
import random
import secrets
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from ppav.aggregation.class_proto import sample_structured_gaussian
from ppav.aggregation.concat import ConcatAggregator, compute_balanced_client_quotas
from ppav.aggregation.multi_proto import MultiProtoAggregator, initialize_shared_anchors
from ppav.aggregation.registry import build_aggregator
from ppav.config import ExperimentConfig
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
from ppav.data.datasets import DatasetBundle, load_dataset_splits
from ppav.metrics.run_index import checkpoint_lock, sha256_file
from ppav.metrics.telemetry import ExperimentTelemetry, save_run_artifacts
from ppav.models.split_backbone import build_full_model, build_split_model
from ppav.shamir.custodian import DecryptionGate, PolicyViolationError

from .aggregator_server import AggregationServer, fedavg_state_dicts
from .client import UAVClient
from .fusion import calibrate_fusion_parameters, evaluate_with_prediction_fusion
from .stat_classifier import build_statistical_classifier
from .training_server import TrainingServer


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def state_dict_nbytes(state_dict: dict[str, torch.Tensor]) -> int:
    """Return exact serialized float/parameter byte size of a PyTorch state_dict."""
    return sum(int(t.numel() * t.element_size()) for t in state_dict.values())


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 digest of a model state_dict (keys + shapes + raw bytes)."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        t = state_dict[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def resolve_devices(device_str: str, use_multi_gpu: bool = True) -> list[torch.device]:
    """Resolve one or more target devices (automatically uses all GPUs on T4 x2)."""
    if "," in device_str:
        return [torch.device(d.strip()) for d in device_str.split(",") if d.strip()]
    if device_str == "auto":
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            if use_multi_gpu and count > 1:
                return [torch.device(f"cuda:{i}") for i in range(count)]
            return [torch.device("cuda:0")]
        return [torch.device("cpu")]
    return [torch.device(device_str)]


def resolve_device(device_str: str) -> torch.device:
    return resolve_devices(device_str, use_multi_gpu=False)[0]


def _phase1_signature(cfg: ExperimentConfig, num_classes: int) -> dict[str, Any]:
    """Signature uniquely identifying a Phase 1 client training trajectory."""
    sig: dict[str, Any] = {
        "seed": int(cfg.seed),
        "dataset": cfg.dataset.name.lower(),
        "num_classes": int(num_classes),
        "partition": cfg.dataset.partition,
        "dirichlet_alpha": float(cfg.dataset.dirichlet_alpha) if cfg.dataset.partition == "dirichlet" else None,
        "num_clients": int(cfg.dataset.num_clients),
        "max_samples_per_client": cfg.dataset.max_samples_per_client,
        "backbone": cfg.model.backbone,
        "cut_layer": int(cfg.model.cut_layer),
        "bottleneck_channels": cfg.model.bottleneck_channels,
        "aux_hidden_dim": int(cfg.model.aux_hidden_dim),
        "aux_pool_size": int(cfg.model.aux_pool_size),
        "client_rounds": int(cfg.ampere.client_rounds),
        "client_local_epochs": int(cfg.ampere.client_local_epochs),
        "client_lr": float(cfg.ampere.client_lr),
        "client_momentum": float(cfg.ampere.client_momentum),
        "client_weight_decay": float(cfg.ampere.client_weight_decay),
    }
    if cfg.dataset.val_fraction > 0.0:
        sig["val_fraction"] = float(cfg.dataset.val_fraction)
    return sig


def _train_fedavg_client_local(
    model_template: nn.Module,
    global_state: dict[str, torch.Tensor],
    train_loader: Any,
    cfg_ampere: Any,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int, float]:
    """Run standard FedAvg local epochs on a full backbone."""
    local_model = copy.deepcopy(model_template)
    local_model.load_state_dict(global_state)
    local_model.to(device).train()

    optimizer = torch.optim.SGD(
        local_model.parameters(),
        lr=cfg_ampere.client_lr,
        momentum=cfg_ampere.client_momentum,
        weight_decay=cfg_ampere.client_weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    for _epoch in range(cfg_ampere.client_local_epochs):
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = local_model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            bs = int(targets.size(0))
            total_loss += float(loss.item()) * bs
            total_samples += bs

    state = {k: v.detach().cpu().clone() for k, v in local_model.state_dict().items()}
    return state, len(train_loader.dataset), total_loss / max(total_samples, 1)


class AmpereSFLOrchestrator:
    """Runs the 3-phase decoupled Ampere SFL pipeline (or standard FedAvg baseline)."""

    def __init__(self, cfg: ExperimentConfig, data_bundle: DatasetBundle | None = None) -> None:
        cfg.validate()
        self.cfg = cfg
        self.devices = resolve_devices(cfg.device, use_multi_gpu=cfg.use_multi_gpu)
        self.device = self.devices[0]
        self.gpu_ids = [
            d.index if d.index is not None else 0 for d in self.devices if d.type == "cuda"
        ]
        self._data_bundle = data_bundle

    def _run_across_devices(self, items: list[Any], fn: Any) -> list[Any]:
        """Run `fn(item, device)` sequentially on 1 device or in parallel across multiple GPUs."""
        if len(self.devices) <= 1 or len(items) <= 1:
            return [fn(item, self.device) for item in items]

        dev_queue: queue.Queue[torch.device] = queue.Queue()
        for dev in self.devices:
            dev_queue.put(dev)

        def _worker(item: Any) -> Any:
            dev = dev_queue.get()
            try:
                if dev.type == "cuda":
                    with torch.cuda.device(dev):
                        return fn(item, dev)
                return fn(item, dev)
            finally:
                dev_queue.put(dev)

        with ThreadPoolExecutor(max_workers=len(self.devices)) as pool:
            return list(pool.map(_worker, items))

    def _init_telemetry(
        self,
        run_name: str,
        bundle: DatasetBundle,
        activation_shape: list[int],
        activation_dim: int,
    ) -> ExperimentTelemetry:
        contrib_map = {str(k): int(v) for k, v in bundle.contributors_per_class.items()}
        min_obs = min(bundle.contributors_per_class.values()) if bundle.contributors_per_class else 0
        return ExperimentTelemetry(
            run_name=run_name,
            crypto_scheme=self.cfg.crypto.scheme if self.cfg.training_mode == "ampere" else "none",
            aggregation_method=(
                self.cfg.aggregation.method if self.cfg.training_mode == "ampere" else "fedavg"
            ),
            shamir_enabled=(
                self.cfg.shamir.enabled if self.cfg.training_mode == "ampere" else False
            ),
            shamir_mode=self.cfg.shamir.mode,
            shamir_threshold=self.cfg.shamir.threshold,
            shamir_num_custodians=self.cfg.shamir.num_custodians,
            backbone=self.cfg.model.backbone,
            cut_layer=self.cfg.model.cut_layer if self.cfg.training_mode == "ampere" else 0,
            activation_shape=activation_shape,
            activation_dim=activation_dim,
            num_clients=len(bundle.client_train_loaders),
            partition=self.cfg.dataset.partition,
            dirichlet_alpha=self.cfg.dataset.dirichlet_alpha,
            training_mode=self.cfg.training_mode,
            experiment_tag=self.cfg.experiment_tag,
            seed=self.cfg.seed,
            dataset_name=bundle.dataset_name,
            num_classes=bundle.num_classes,
            bottleneck_channels=(
                self.cfg.model.bottleneck_channels if self.cfg.training_mode == "ampere" else None
            ),
            client_rounds=self.cfg.ampere.client_rounds,
            client_local_epochs=self.cfg.ampere.client_local_epochs,
            server_epochs=(
                self.cfg.ampere.server_epochs if self.cfg.training_mode == "ampere" else 0
            ),
            max_activations_per_client=self.cfg.aggregation.max_activations_per_client,
            synthetic_samples_per_prototype=self.cfg.aggregation.synthetic_samples_per_prototype,
            min_contributors=self.cfg.shamir.min_contributors,
            min_class_contributors=self.cfg.aggregation.min_class_contributors,
            min_class_samples=self.cfg.aggregation.min_class_samples,
            max_client_class_share=self.cfg.aggregation.max_client_class_share,
            verify_aggregate_enabled=(
                self.cfg.shamir.verify_aggregate if self.cfg.training_mode == "ampere" else False
            ),
            covariance_mode=(
                self.cfg.aggregation.covariance_mode
                if self.cfg.training_mode == "ampere"
                else "diagonal"
            ),
            covariance_shrinkage=self.cfg.aggregation.covariance_shrinkage,
            concat_sampling=self.cfg.aggregation.concat_sampling,
            concat_total_budget=self.cfg.aggregation.concat_total_budget,
            server_classifier_mode=(
                self.cfg.ampere.server_classifier_mode
                if self.cfg.training_mode == "ampere"
                else "deep_tail"
            ),
            aux_kd_alpha=(
                self.cfg.ampere.aux_kd_alpha if self.cfg.training_mode == "ampere" else 0.0
            ),
            prediction_fusion_mode=(
                self.cfg.ampere.prediction_fusion_mode
                if self.cfg.training_mode == "ampere"
                else "none"
            ),
            pack_classes=(
                self.cfg.aggregation.pack_classes if self.cfg.training_mode == "ampere" else False
            ),
            suppressed_class_fallback=(
                self.cfg.ampere.suppressed_class_fallback
                if self.cfg.training_mode == "ampere"
                else "none"
            ),
            contributors_per_class=contrib_map,
            min_observed_class_contributors=min_obs,
        )

    def _run_fedavg(
        self,
        bundle: DatasetBundle,
        save_outputs: bool,
        skip_summary_csv: bool = False,
    ) -> ExperimentTelemetry:
        """Run standard FedAvg baseline using the exact unsplit backbone & client partitions."""
        t_start = time.perf_counter()
        full_model = build_full_model(self.cfg.model, num_classes=bundle.num_classes)
        global_state = {k: v.detach().cpu().clone() for k, v in full_model.state_dict().items()}
        model_bytes = state_dict_nbytes(global_state)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        tag_prefix = f"{self.cfg.experiment_tag}_" if self.cfg.experiment_tag else ""
        run_name = f"{timestamp}_{tag_prefix}fedavg_{bundle.dataset_name}_s{self.cfg.seed}"

        telemetry = self._init_telemetry(
            run_name=run_name,
            bundle=bundle,
            activation_shape=[],
            activation_dim=0,
        )

        client_loaders = list(bundle.client_train_loaders.values())
        devices_desc = ", ".join(str(d) for d in self.devices)
        print(
            f"[PPAV-FedAvg] Starting Standard FedAvg: "
            f"{self.cfg.ampere.client_rounds} rounds x {self.cfg.ampere.client_local_epochs} epochs "
            f"across {len(client_loaders)} clients on [{devices_desc}]"
        )

        t_train = time.perf_counter()
        for rnd in range(1, self.cfg.ampere.client_rounds + 1):
            round_results = self._run_across_devices(
                client_loaders,
                lambda loader, dev: _train_fedavg_client_local(
                    full_model, global_state, loader, self.cfg.ampere, dev
                ),
            )
            states = [r[0] for r in round_results]
            counts = [r[1] for r in round_results]
            losses = [r[2] for r in round_results]
            global_state = fedavg_state_dicts(states, counts)
            print(
                f"  FedAvg Round {rnd}/{self.cfg.ampere.client_rounds} | "
                f"avg client loss={np.mean(losses):.4f}"
            )

        full_model.load_state_dict(global_state)
        telemetry.phase1_client_train_sec = time.perf_counter() - t_train
        # Bidirectional FedAvg communication: download + upload per client per round
        telemetry.phase1_model_comm_bytes = (
            2 * len(client_loaders) * model_bytes * self.cfg.ampere.client_rounds
        )
        telemetry.finalize_comm_metrics()

        eval_res = TrainingServer.evaluate_full_model(
            full_model, bundle.test_loader, self.device, num_classes=bundle.num_classes
        )
        telemetry.final_test_acc = float(eval_res["accuracy"])
        telemetry.final_test_loss = float(eval_res["loss"])
        telemetry.final_macro_f1 = float(eval_res["macro_f1"])
        telemetry.per_class_acc = dict(eval_res["per_class_acc"])  # type: ignore[arg-type]
        telemetry.per_class_acc_std = float(eval_res["per_class_acc_std"])
        telemetry.worst_class_acc = float(eval_res["worst_class_acc"])
        telemetry.finalize_timing_metrics()
        telemetry.total_runtime_sec = time.perf_counter() - t_start

        print(
            f"[PPAV-FedAvg] Complete in {telemetry.total_runtime_sec:.2f}s | "
            f"Final Acc={telemetry.final_test_acc:.4f} | Macro-F1={telemetry.final_macro_f1:.4f} | "
            f"Comm={telemetry.phase1_model_comm_mib:.2f} MiB"
        )

        if save_outputs:
            out_path = save_run_artifacts(
                self.cfg.output_dir, self.cfg, telemetry, skip_summary_csv=skip_summary_csv
            )
            print(f"[PPAV-FedAvg] Saved metrics and config to {out_path}")

        return telemetry

    def run(
        self,
        save_outputs: bool = True,
        skip_summary_csv: bool = False,
    ) -> ExperimentTelemetry:
        set_global_seed(self.cfg.seed)
        rng = np.random.default_rng(self.cfg.seed)

        bundle = self._data_bundle or load_dataset_splits(self.cfg.dataset, seed=self.cfg.seed)
        # Start timer after dataset download/loading so network I/O never skews runtime
        t_start = time.perf_counter()

        if self.cfg.training_mode == "fedavg":
            return self._run_fedavg(
                bundle, save_outputs=save_outputs, skip_summary_csv=skip_summary_csv
            )

        split_model = build_split_model(self.cfg.model, num_classes=bundle.num_classes)

        client_ids = list(bundle.client_train_loaders.keys())
        t_keygen = time.perf_counter()
        client_auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

        # Cryptographic setup: distribute private key via Shamir's Secret Sharing
        crypto = build_crypto_backend(self.cfg.crypto)
        pub_ctx, secret_material = crypto.keygen()
        base_session_id = f"ppav_{self.cfg.seed}_{secrets.token_hex(6)}"
        pub_ctx.metadata["client_ids"] = list(client_ids)
        pub_ctx.metadata["session_id"] = f"{base_session_id}_final"
        pub_ctx.metadata["release_scope"] = f"{base_session_id}_scope_final"
        decryption_gate = build_decryption_gate(
            secret=secret_material,
            pub_ctx=pub_ctx,
            shamir_cfg=self.cfg.shamir,
            client_auth_keys=client_auth_keys,
            agg_cfg=self.cfg.aggregation,
        )
        phase2_keygen_sec = time.perf_counter() - t_keygen
        # Drop direct secret reference when Shamir threshold gate is active
        direct_secret = None if decryption_gate is not None else secret_material

        aggregator = build_aggregator(
            self.cfg.aggregation,
            num_classes=bundle.num_classes,
            seed=self.cfg.seed,
        )

        # Instantiate strictly separated roles
        uav_clients = [
            UAVClient(
                client_id=cid,
                train_loader=bundle.client_train_loaders[cid],
                extract_loader=bundle.client_extract_loaders[cid],
                client_net_template=split_model.client_net,
                aux_head_template=split_model.aux_head,
                auth_key=client_auth_keys[cid],
            )
            for cid in client_ids
        ]
        agg_server = AggregationServer(crypto=crypto, pub_ctx=pub_ctx, aggregator=aggregator)
        train_server = TrainingServer(
            server_net=split_model.server_net,
            num_classes=bundle.num_classes,
        )

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        tag_prefix = f"{self.cfg.experiment_tag}_" if self.cfg.experiment_tag else ""
        run_name = (
            f"{timestamp}_{tag_prefix}{self.cfg.crypto.scheme}_{self.cfg.aggregation.method}"
        )
        telemetry = self._init_telemetry(
            run_name=run_name,
            bundle=bundle,
            activation_shape=list(split_model.activation_shape),
            activation_dim=split_model.activation_dim,
        )
        telemetry.phase2_keygen_sec = phase2_keygen_sec
        telemetry.phase1_split_digest = str(bundle.split_digest)

        # ------------------------------------------------------------------
        # PHASE 1: Ampere Decoupled Client Local Training + FedAvg Sync
        #          (with optional checkpoint save / reuse across baselines)
        # ------------------------------------------------------------------
        expected_sig = _phase1_signature(self.cfg, num_classes=bundle.num_classes)
        ckpt_load_path = (
            Path(self.cfg.phase1_checkpoint_load)
            if self.cfg.phase1_checkpoint_load
            else None
        )

        if ckpt_load_path is not None and ckpt_load_path.exists():
            print(f"[PPAV] Loading Phase 1 checkpoint from {ckpt_load_path}", flush=True)
            telemetry.phase1_checkpoint_sha256 = sha256_file(ckpt_load_path)
            ckpt = torch.load(ckpt_load_path, map_location="cpu", weights_only=False)
            saved_sig = dict(ckpt.get("signature", {}))
            # Backward compatibility with Phase 1 checkpoints saved before aux_pool_size existed
            saved_sig.setdefault("aux_pool_size", 1)
            # Optional split_digest check when present on both checkpoint and bundle
            if "split_digest" in saved_sig and bundle.split_digest and saved_sig["split_digest"] != bundle.split_digest:
                raise ValueError(
                    f"Phase 1 checkpoint split_digest mismatch at {ckpt_load_path}: "
                    f"{saved_sig['split_digest']} != {bundle.split_digest}"
                )
            mismatches = {
                k: (saved_sig.get(k), expected_sig[k])
                for k in expected_sig
                if saved_sig.get(k) != expected_sig[k]
            }
            if mismatches:
                raise ValueError(
                    f"Phase 1 checkpoint signature mismatch at {ckpt_load_path}: {mismatches}"
                )
            global_client_state = ckpt["client_state"]
            global_aux_state = ckpt["aux_state"]
            split_model.client_net.load_state_dict(global_client_state)
            split_model.aux_head.load_state_dict(global_aux_state)
            telemetry.phase1_reused_checkpoint = True
            telemetry.phase1_client_train_sec = float(ckpt.get("phase1_client_train_sec", 0.0))
            telemetry.phase1_model_comm_bytes = int(ckpt.get("phase1_model_comm_bytes", 0))
            aux_eval = ckpt.get("aux_eval")
            if aux_eval is None:
                aux_eval = TrainingServer.evaluate_client_aux_detailed(
                    split_model.client_net,
                    split_model.aux_head,
                    bundle.test_loader,
                    self.device,
                    num_classes=bundle.num_classes,
                )
        else:
            t_p1 = time.perf_counter()
            global_client_state = {
                k: v.detach().cpu().clone()
                for k, v in split_model.client_net.state_dict().items()
            }
            global_aux_state = {
                k: v.detach().cpu().clone()
                for k, v in split_model.aux_head.state_dict().items()
            }
            p1_single_transfer_bytes = state_dict_nbytes(global_client_state) + state_dict_nbytes(
                global_aux_state
            )

            devices_desc = ", ".join(str(d) for d in self.devices)
            print(
                f"[PPAV] Starting Phase 1 (Ampere Client Training): "
                f"{self.cfg.ampere.client_rounds} rounds x {self.cfg.ampere.client_local_epochs} epochs "
                f"across {len(uav_clients)} UAVs on [{devices_desc}]"
            )
            for rnd in range(1, self.cfg.ampere.client_rounds + 1):
                round_results = self._run_across_devices(
                    uav_clients,
                    lambda client, dev: client.train_local(
                        global_client_state, global_aux_state, self.cfg.ampere, dev
                    ),
                )
                c_states = [r[0] for r in round_results]
                a_states = [r[1] for r in round_results]
                counts = [r[2] for r in round_results]
                losses = [r[3] for r in round_results]

                global_client_state = fedavg_state_dicts(c_states, counts)
                global_aux_state = fedavg_state_dicts(a_states, counts)
                print(
                    f"  Round {rnd}/{self.cfg.ampere.client_rounds} | "
                    f"avg client aux loss={np.mean(losses):.4f}"
                )

            split_model.client_net.load_state_dict(global_client_state)
            split_model.aux_head.load_state_dict(global_aux_state)
            telemetry.phase1_client_train_sec = time.perf_counter() - t_p1
            telemetry.phase1_model_comm_bytes = (
                2 * len(uav_clients) * p1_single_transfer_bytes * self.cfg.ampere.client_rounds
            )
            aux_eval = TrainingServer.evaluate_client_aux_detailed(
                split_model.client_net,
                split_model.aux_head,
                bundle.test_loader,
                self.device,
                num_classes=bundle.num_classes,
            )

            if self.cfg.phase1_checkpoint_save:
                save_path = Path(self.cfg.phase1_checkpoint_save)
                save_path.parent.mkdir(parents=True, exist_ok=True)
                with checkpoint_lock(save_path):
                    if not save_path.exists():
                        sig_to_save = dict(expected_sig)
                        if bundle.split_digest:
                            sig_to_save["split_digest"] = bundle.split_digest
                        torch.save(
                            {
                                "signature": sig_to_save,
                                "client_state": global_client_state,
                                "aux_state": global_aux_state,
                                "phase1_client_train_sec": telemetry.phase1_client_train_sec,
                                "phase1_model_comm_bytes": telemetry.phase1_model_comm_bytes,
                                "aux_eval": aux_eval,
                                "contributors_per_class": bundle.contributors_per_class,
                                "partition_summary": bundle.partition_summary,
                            },
                            save_path,
                        )
                        print(f"[PPAV] Saved Phase 1 checkpoint to {save_path}", flush=True)
                telemetry.phase1_checkpoint_sha256 = sha256_file(save_path)

        telemetry.phase1_aux_test_acc = float(aux_eval["accuracy"])
        telemetry.phase1_aux_macro_f1 = float(aux_eval["macro_f1"])
        telemetry.phase1_aux_class_acc_std = float(aux_eval["per_class_acc_std"])
        telemetry.phase1_aux_worst_class_acc = float(aux_eval["worst_class_acc"])
        telemetry.phase1_aux_per_class_acc = dict(aux_eval["per_class_acc"])  # type: ignore[arg-type]

        print(
            f"[PPAV] Phase 1 ready ({'reused' if telemetry.phase1_reused_checkpoint else f'{telemetry.phase1_client_train_sec:.2f}s'}) | "
            f"Client+Aux Test Acc={telemetry.phase1_aux_test_acc:.4f} | "
            f"Macro-F1={telemetry.phase1_aux_macro_f1:.4f} | "
            f"Worst-Class={telemetry.phase1_aux_worst_class_acc:.4f}"
        )

        # ------------------------------------------------------------------
        # PHASE 2: One-Shot Activation Extraction, Encryption & Aggregation
        # ------------------------------------------------------------------
        print(
            f"[PPAV] Starting Phase 2: crypto={self.cfg.crypto.scheme}, "
            f"aggregation={self.cfg.aggregation.method}, "
            f"shamir={'on (' + self.cfg.shamir.mode + ')' if self.cfg.shamir.enabled else 'off'}"
        )
        t_extract = time.perf_counter()
        extracted_pairs = self._run_across_devices(
            uav_clients,
            lambda client, dev: (
                client.client_id,
                client.extract_activations(global_client_state, dev),
            ),
        )
        client_raw_activations: dict[str, tuple[np.ndarray, np.ndarray]] = {
            cid: pair for cid, pair in extracted_pairs
        }
        telemetry.phase2_extract_sec = time.perf_counter() - t_extract

        # Separate deterministic RNG stream for Phase 2 sampling/aggregation so checkpoint
        # loading and fresh Phase 1 training yield identical downstream draws & selections.
        phase2_rng = np.random.default_rng(self.cfg.seed * 1009 + 7)
        rng = phase2_rng

        # Optional shared alignment state for Method 3 (multi_proto) or balanced concat quotas
        shared_state: dict[str, Any] | None = None
        if isinstance(aggregator, ConcatAggregator):
            shared_state = {
                "session_id": f"{base_session_id}_final",
                "client_sample_ids": dict(bundle.client_extract_sample_ids),
            }
            if (
                self.cfg.aggregation.concat_sampling == "class_balanced"
                and self.cfg.aggregation.concat_total_budget is not None
            ):
                quotas = compute_balanced_client_quotas(
                    client_labels={cid: pair[1] for cid, pair in client_raw_activations.items()},
                    num_classes=bundle.num_classes,
                    total_budget=self.cfg.aggregation.concat_total_budget,
                )
                shared_state["concat_class_quotas"] = quotas
        elif isinstance(aggregator, MultiProtoAggregator):
            anchors = initialize_shared_anchors(
                num_classes=bundle.num_classes,
                prototypes_per_class=self.cfg.aggregation.prototypes_per_class,
                act_shape=split_model.activation_shape,
                seed=self.cfg.seed,
            )
            shared_state = {"anchors": anchors, "session_id": f"{base_session_id}_final"}

            if self.cfg.aggregation.alignment == "fed_kmeans":
                current_refs = anchors
                for km_rnd in range(1, self.cfg.aggregation.fed_kmeans_rounds + 1):
                    km_sess = f"{base_session_id}_km{km_rnd}"
                    pub_ctx.metadata["session_id"] = km_sess
                    pub_ctx.metadata["release_scope"] = f"{base_session_id}_scope_km{km_rnd}"
                    km_state = {
                        "anchors": anchors,
                        "centroids_only": True,
                        "session_id": km_sess,
                    }
                    if km_rnd > 1:
                        km_state["centroids"] = current_refs

                    t_e = time.perf_counter()
                    km_uploads = [
                        client.prepare_encrypted_upload(
                            *client_raw_activations[client.client_id],
                            aggregator=aggregator,
                            crypto=crypto,
                            pub_ctx=pub_ctx,
                            rng=rng,
                            shared_state=km_state,
                        )
                        for client in uav_clients
                    ]
                    telemetry.phase2_encrypt_sec += time.perf_counter() - t_e
                    telemetry.total_upload_ciphertext_bytes += sum(u.total_bytes for u in km_uploads)

                    t_a = time.perf_counter()
                    km_agg = agg_server.aggregate_encrypted_uploads(km_uploads, rng=rng)
                    telemetry.phase2_aggregate_sec += time.perf_counter() - t_a
                    telemetry.aggregate_ciphertext_bytes += km_agg.total_bytes

                    t_d = time.perf_counter()
                    km_dec = crypto.decrypt_batch_with_gate(
                        km_agg.encrypted_vectors,
                        pub_ctx=pub_ctx,
                        gate=decryption_gate,
                        manifest=km_agg.manifest,
                        direct_secret=direct_secret,
                        verify_aggregate_fn=km_agg.verify_aggregate_fn,
                    )
                    telemetry.phase2_decrypt_sec += time.perf_counter() - t_d
                    current_refs = aggregator.extract_centroids_dict(km_dec, km_agg, current_refs)
                    print(
                        f"  FedKMeans alignment round {km_rnd}/{self.cfg.aggregation.fed_kmeans_rounds} complete"
                    )

                pub_ctx.metadata["session_id"] = f"{base_session_id}_final"
                pub_ctx.metadata["release_scope"] = f"{base_session_id}_scope_final"
                shared_state = {
                    "anchors": anchors,
                    "centroids": current_refs,
                    "session_id": f"{base_session_id}_final",
                }

        # Final encrypted upload -> homomorphic aggregation -> Shamir threshold decryption
        print(
            f"[PPAV] Phase 2a: encrypting uploads for {len(uav_clients)} clients...",
            flush=True,
        )
        t_enc = time.perf_counter()
        uploads = [
            client.prepare_encrypted_upload(
                *client_raw_activations[client.client_id],
                aggregator=aggregator,
                crypto=crypto,
                pub_ctx=pub_ctx,
                rng=rng,
                shared_state=shared_state,
            )
            for client in uav_clients
        ]
        telemetry.phase2_encrypt_sec += time.perf_counter() - t_enc
        telemetry.total_plaintext_bytes = sum(u.plaintext_bytes for u in uploads)
        telemetry.total_upload_ciphertext_bytes += sum(u.total_bytes for u in uploads)

        print(
            f"[PPAV] Phase 2b: aggregating ciphertexts (enc took {telemetry.phase2_encrypt_sec:.2f}s)...",
            flush=True,
        )
        t_agg = time.perf_counter()
        try:
            encrypted_aggregate = agg_server.aggregate_encrypted_uploads(uploads, rng=rng)
            telemetry.phase2_aggregate_sec += time.perf_counter() - t_agg
            telemetry.aggregate_ciphertext_bytes += encrypted_aggregate.total_bytes

            print(
                f"[PPAV] Phase 2c: decrypting aggregate (agg took {telemetry.phase2_aggregate_sec:.2f}s)...",
                flush=True,
            )
            t_dec = time.perf_counter()
            decrypted_vectors = crypto.decrypt_batch_with_gate(
                encrypted_aggregate.encrypted_vectors,
                pub_ctx=pub_ctx,
                gate=decryption_gate,
                manifest=encrypted_aggregate.manifest,
                direct_secret=direct_secret,
                verify_aggregate_fn=encrypted_aggregate.verify_aggregate_fn,
            )
            server_dataset = aggregator.post_decrypt(decrypted_vectors, encrypted_aggregate, rng=rng)
            telemetry.phase2_decrypt_sec += time.perf_counter() - t_dec
        except PolicyViolationError as exc:
            if self.cfg.ampere.suppressed_class_fallback != "none+aux_probs":
                raise
            # Every class blocked under strict policy: record refusal + aux-only eval without
            # fabricating a server accuracy.
            telemetry.phase2_aggregate_sec += time.perf_counter() - t_agg
            telemetry.policy_blocked_all_classes = True
            telemetry.suppressed_classes = list(range(bundle.num_classes))
            telemetry.aggregation_stats = {
                "policy_refusal": True,
                "policy_refusal_reason": str(exc),
                "suppressed_classes": list(range(bundle.num_classes)),
            }
            telemetry.finalize_comm_metrics()
            telemetry.dual_fallback_eval = {
                "policy_blocked_all_classes": True,
                "policy_refusal_reason": str(exc),
                "phase3_model_digest": "",
                "none": None,
                "aux_probs": None,
                "aux_only_on_refusal": aux_eval,
                "policy_breakdown": {
                    "num_classes": int(bundle.num_classes),
                    "num_eligible_classes": 0,
                    "num_suppressed_classes": int(bundle.num_classes),
                    "class_coverage_ratio": 0.0,
                    "suppressed_classes": list(range(bundle.num_classes)),
                    "suppressed_sample_fraction": 1.0,
                    "mean_recall_eligible": None,
                    "mean_recall_suppressed": float(np.mean(list(aux_eval["per_class_acc"].values())))
                    if isinstance(aux_eval.get("per_class_acc"), dict) and aux_eval["per_class_acc"]
                    else None,
                },
            }
            telemetry.final_test_acc = 0.0
            telemetry.server_gain_acc = 0.0
            telemetry.finalize_timing_metrics()
            telemetry.total_runtime_sec = time.perf_counter() - t_start
            if save_outputs:
                save_run_artifacts(
                    self.cfg.output_dir, self.cfg, telemetry, skip_summary_csv=skip_summary_csv
                )
            return telemetry
        if decryption_gate is not None:
            telemetry.phase2_custodian_verify_sec = float(decryption_gate.total_verify_sec)
            telemetry.phase2_key_reconstruct_sec = float(decryption_gate.total_reconstruct_sec)
        telemetry.aggregation_stats = dict(server_dataset.stats)
        telemetry.phase2_cov_estimate_sec = float(
            server_dataset.stats.get("cov_total_est_sec", 0.0)
        )
        telemetry.phase2_cov_upload_bytes = int(server_dataset.stats.get("cov_upload_bytes", 0))
        if "classes_per_ciphertext" in server_dataset.stats:
            telemetry.classes_per_ciphertext = int(server_dataset.stats["classes_per_ciphertext"])
        if "cov_classes_per_ciphertext" in server_dataset.stats:
            telemetry.cov_classes_per_ciphertext = int(
                server_dataset.stats["cov_classes_per_ciphertext"]
            )
        if "packed_classes" in server_dataset.stats:
            telemetry.pack_classes = bool(server_dataset.stats["packed_classes"])
        if "suppressed_classes" in server_dataset.stats:
            telemetry.suppressed_classes = [int(c) for c in server_dataset.stats["suppressed_classes"]]
        if "contributors_per_class" in server_dataset.stats:
            telemetry.contributors_per_class = {
                str(k): int(v) for k, v in server_dataset.stats["contributors_per_class"].items()
            }
            if telemetry.contributors_per_class:
                telemetry.min_observed_class_contributors = min(
                    telemetry.contributors_per_class.values()
                )
        telemetry.finalize_comm_metrics()

        print(
            f"[PPAV] Phase 2 complete | upload={telemetry.total_upload_ciphertext_mib:.3f} MiB "
            f"(plain={telemetry.total_plaintext_mib:.3f} MiB, ratio={telemetry.comm_ratio_vs_plaintext:.2f}x) | "
            f"enc={telemetry.phase2_encrypt_sec:.2f}s agg={telemetry.phase2_aggregate_sec:.2f}s "
            f"dec={telemetry.phase2_decrypt_sec:.2f}s | server samples={len(server_dataset.activations)}"
        )

        # ------------------------------------------------------------------
        # PHASE 3: Plaintext Server-Side Training (or Statistical Classifier) & Eval
        # ------------------------------------------------------------------
        clf_mode = self.cfg.ampere.server_classifier_mode
        effective_kd_alpha = self.cfg.ampere.aux_kd_alpha
        if clf_mode in {"aux_kd_deep", "aux_kd_linear"} and effective_kd_alpha <= 0.0:
            effective_kd_alpha = 0.5
        telemetry.aux_kd_alpha = float(effective_kd_alpha)

        # Separate deterministic PyTorch RNG stream for Phase 3 head init & minibatch order
        torch.manual_seed(self.cfg.seed * 1009 + 13)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.cfg.seed * 1009 + 13)

        t_p3 = time.perf_counter()
        if clf_mode in {"deep_tail", "aux_kd_deep"}:
            # Re-instantiate fresh server head under the deterministic Phase 3 RNG stream
            fresh_split = build_split_model(self.cfg.model, num_classes=bundle.num_classes)
            train_server = TrainingServer(
                server_net=fresh_split.server_net,
                num_classes=bundle.num_classes,
            )
            dp_ids = self.gpu_ids if (self.cfg.use_data_parallel and len(self.gpu_ids) > 1) else None
            train_server.train_on_activations(
                server_dataset,
                self.cfg.ampere,
                self.device,
                gpu_ids=dp_ids,
                teacher_head=split_model.aux_head if effective_kd_alpha > 0.0 else None,
                kd_alpha=effective_kd_alpha,
                kd_temperature=self.cfg.ampere.aux_kd_temperature,
                suppressed_classes=telemetry.suppressed_classes,
            )
            active_server = train_server
        elif clf_mode in {"gaussian_nb", "lda", "qda", "fedcgs_global"}:
            stat_clf = build_statistical_classifier(
                mode=clf_mode,
                dataset=server_dataset,
                cfg=self.cfg.ampere,
                num_classes=bundle.num_classes,
                act_dim=split_model.activation_dim,
            ).to(self.device)
            active_server = TrainingServer(server_net=stat_clf, num_classes=bundle.num_classes)
        elif clf_mode in {"linear_calib", "aux_kd_linear", "mlp_calib"}:
            light_clf = build_statistical_classifier(
                mode=clf_mode,
                dataset=server_dataset,
                cfg=self.cfg.ampere,
                num_classes=bundle.num_classes,
                act_dim=split_model.activation_dim,
            )
            active_server = TrainingServer(server_net=light_clf, num_classes=bundle.num_classes)
            active_server.train_on_activations(
                server_dataset,
                self.cfg.ampere,
                self.device,
                gpu_ids=None,
                teacher_head=split_model.aux_head if effective_kd_alpha > 0.0 else None,
                kd_alpha=effective_kd_alpha,
                kd_temperature=self.cfg.ampere.aux_kd_temperature,
                suppressed_classes=telemetry.suppressed_classes,
            )
        else:
            raise ValueError(f"Unsupported server_classifier_mode: {clf_mode}")
        telemetry.phase3_server_train_sec = time.perf_counter() - t_p3
        telemetry.phase3_model_digest = state_dict_sha256(active_server.server_net.state_dict())
        wl = getattr(active_server, "last_train_workload", None)
        if isinstance(wl, dict):
            telemetry.server_training_examples = int(wl.get("server_training_examples", 0))
            telemetry.server_batches_per_epoch = int(wl.get("server_batches_per_epoch", 0))
            telemetry.server_optimizer_steps = int(wl.get("server_optimizer_steps", 0))
        else:
            telemetry.server_training_examples = int(len(server_dataset.activations))

        fusion_mode = self.cfg.ampere.prediction_fusion_mode
        if fusion_mode != "none":
            cal_src = self.cfg.ampere.fusion_calibration_source
            if cal_src == "auto":
                cal_src = "val_loader" if bundle.val_loader is not None else "synthetic_val"

            split_model.client_net.to(self.device).eval()
            split_model.aux_head.to(self.device).eval()
            active_server.server_net.to(self.device).eval()

            val_aux_list: list[torch.Tensor] = []
            val_srv_list: list[torch.Tensor] = []
            val_tgt_list: list[torch.Tensor] = []
            with torch.no_grad():
                if cal_src == "val_loader" and bundle.val_loader is not None:
                    for v_imgs, v_lbls in bundle.val_loader:
                        v_feats = split_model.client_net(v_imgs.to(self.device))
                        val_aux_list.append(split_model.aux_head(v_feats).detach().cpu())
                        val_srv_list.append(active_server.server_net(v_feats).detach().cpu())
                        val_tgt_list.append(v_lbls.detach().cpu())
                elif cal_src == "synthetic_val" and server_dataset.class_statistics is not None:
                    # Sample fresh disjoint synthetic validation activations from decrypted stats
                    val_rng = np.random.default_rng(self.cfg.seed * 101 + 17)
                    cs = server_dataset.class_statistics
                    s_acts, s_lbls = [], []
                    per_cls_val = 40 if bundle.num_classes <= 20 else 10
                    for cls_id in cs["classes"]:
                        if cs.get("has_variance", False) and cls_id in cs["stds"]:
                            chol = cs["channel_chols"].get(cls_id) if cs.get("has_channel_cov") else None
                            draws = sample_structured_gaussian(
                                mean=cs["means"][cls_id],
                                std=cs["stds"][cls_id],
                                chol=chol,
                                num_samples=per_cls_val,
                                rng=val_rng,
                            )
                        else:
                            draws = np.repeat(cs["means"][cls_id][None, ...], per_cls_val, axis=0)
                        s_acts.append(draws)
                        s_lbls.append(np.full((len(draws),), int(cls_id), dtype=np.int64))
                    if s_acts:
                        v_feats_all = torch.from_numpy(np.concatenate(s_acts, axis=0))
                        v_lbls_all = torch.from_numpy(np.concatenate(s_lbls, axis=0))
                        for start in range(0, len(v_feats_all), 128):
                            fb = v_feats_all[start : start + 128].to(self.device)
                            val_aux_list.append(split_model.aux_head(fb).detach().cpu())
                            val_srv_list.append(active_server.server_net(fb).detach().cpu())
                        val_tgt_list.append(v_lbls_all)

            if val_aux_list:
                val_aux_logits = torch.cat(val_aux_list, dim=0)
                val_srv_logits = torch.cat(val_srv_list, dim=0)
                val_targets = torch.cat(val_tgt_list, dim=0)
            else:
                val_aux_logits = torch.empty((0, bundle.num_classes))
                val_srv_logits = torch.empty((0, bundle.num_classes))
                val_targets = torch.empty((0,), dtype=torch.long)

            fusion_params = calibrate_fusion_parameters(
                mode=fusion_mode,
                aux_logits=val_aux_logits,
                srv_logits=val_srv_logits,
                targets=val_targets,
                num_classes=bundle.num_classes,
                suppressed_classes=telemetry.suppressed_classes,
                default_weight=self.cfg.ampere.fusion_weight,
                default_gamma=self.cfg.ampere.fusion_confidence_gamma,
                calibration_source=cal_src if val_aux_list else "none",
            )
            telemetry.fusion_stats = fusion_params.to_dict()
            eval_res = evaluate_with_prediction_fusion(
                client_net=split_model.client_net,
                aux_head=split_model.aux_head,
                server_net=active_server.server_net,
                test_loader=bundle.test_loader,
                device=self.device,
                params=fusion_params,
            )
        elif self.cfg.ampere.suppressed_class_fallback == "none+aux_probs":
            # Same-model paired evaluation: evaluate both none and aux_probs on the exact same
            # trained Phase 3 head without releasing a second aggregate.
            eval_none = active_server.evaluate_end_to_end(
                split_model.client_net,
                bundle.test_loader,
                self.device,
                aux_head=split_model.aux_head,
                suppressed_classes=telemetry.suppressed_classes,
                fallback_mode="none",
            )
            eval_aux = active_server.evaluate_end_to_end(
                split_model.client_net,
                bundle.test_loader,
                self.device,
                aux_head=split_model.aux_head,
                suppressed_classes=telemetry.suppressed_classes,
                fallback_mode="aux_probs",
            )
            if not telemetry.suppressed_classes:
                assert abs(float(eval_none["accuracy"]) - float(eval_aux["accuracy"])) <= 1e-12, (
                    "Expected identical accuracy for none vs aux_probs when suppressed set is empty."
                )
            # Compute test class counts for suppressed_sample_fraction
            test_cls_counts: dict[int, int] = {c: 0 for c in range(bundle.num_classes)}
            for _, t_lbls in bundle.test_loader:
                for c_val in t_lbls.tolist():
                    test_cls_counts[int(c_val)] = test_cls_counts.get(int(c_val), 0) + 1
            bd_none = TrainingServer.compute_policy_eval_breakdown(
                eval_none, telemetry.suppressed_classes, bundle.num_classes, test_cls_counts
            )
            bd_aux = TrainingServer.compute_policy_eval_breakdown(
                eval_aux, telemetry.suppressed_classes, bundle.num_classes, test_cls_counts
            )
            telemetry.dual_fallback_eval = {
                "policy_blocked_all_classes": False,
                "phase3_model_digest": telemetry.phase3_model_digest,
                "suppression_reasons": dict(
                    telemetry.aggregation_stats.get("suppression_reasons", {})
                ),
                "none": {**eval_none, "breakdown": bd_none},
                "aux_probs": {**eval_aux, "breakdown": bd_aux},
                "fallback_gain_acc": float(eval_aux["accuracy"]) - float(eval_none["accuracy"]),
                "fallback_gain_macro_f1": float(eval_aux["macro_f1"]) - float(eval_none["macro_f1"]),
            }
            eval_res = eval_aux
        else:
            eval_res = active_server.evaluate_end_to_end(
                split_model.client_net,
                bundle.test_loader,
                self.device,
                aux_head=split_model.aux_head,
                suppressed_classes=telemetry.suppressed_classes,
                fallback_mode=self.cfg.ampere.suppressed_class_fallback,
            )
        telemetry.final_test_acc = float(eval_res["accuracy"])
        telemetry.final_test_loss = float(eval_res["loss"])
        telemetry.final_macro_f1 = float(eval_res["macro_f1"])
        telemetry.per_class_acc = dict(eval_res["per_class_acc"])  # type: ignore[arg-type]
        telemetry.per_class_acc_std = float(eval_res["per_class_acc_std"])
        telemetry.worst_class_acc = float(eval_res["worst_class_acc"])
        telemetry.server_gain_acc = telemetry.final_test_acc - telemetry.phase1_aux_test_acc
        telemetry.finalize_timing_metrics()
        telemetry.total_runtime_sec = time.perf_counter() - t_start

        print(
            f"[PPAV] Phase 3 complete in {telemetry.phase3_server_train_sec:.2f}s | "
            f"Final Acc={telemetry.final_test_acc:.4f} (gain={telemetry.server_gain_acc:+.4f}, "
            f"Macro-F1={telemetry.final_macro_f1:.4f}, class std={telemetry.per_class_acc_std:.4f}, "
            f"worst={telemetry.worst_class_acc:.4f})"
        )

        if save_outputs:
            out_path = save_run_artifacts(
                self.cfg.output_dir, self.cfg, telemetry, skip_summary_csv=skip_summary_csv
            )
            print(f"[PPAV] Saved metrics and config to {out_path}")

        return telemetry
