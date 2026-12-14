"""End-to-end Ampere Split Federated Learning Orchestrator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import datetime
import queue
import random
import time
from typing import Any

import numpy as np
import torch

from ppav.aggregation.multi_proto import MultiProtoAggregator, initialize_shared_anchors
from ppav.aggregation.registry import build_aggregator
from ppav.config import ExperimentConfig
from ppav.crypto.registry import build_crypto_backend, build_decryption_gate
from ppav.data.datasets import CIFAR10Bundle, load_cifar10_splits
from ppav.metrics.telemetry import ExperimentTelemetry, save_run_artifacts
from ppav.models.split_backbone import build_split_model
from ppav.shamir.custodian import DecryptionGate

from .aggregator_server import AggregationServer, fedavg_state_dicts
from .client import UAVClient
from .training_server import TrainingServer


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


class AmpereSFLOrchestrator:
    """Runs the 3-phase decoupled Ampere SFL pipeline across isolated simulated roles."""

    def __init__(self, cfg: ExperimentConfig, data_bundle: CIFAR10Bundle | None = None) -> None:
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

    def run(self, save_outputs: bool = True) -> ExperimentTelemetry:
        t_start = time.perf_counter()
        set_global_seed(self.cfg.seed)
        rng = np.random.default_rng(self.cfg.seed)

        bundle = self._data_bundle or load_cifar10_splits(self.cfg.dataset, seed=self.cfg.seed)
        split_model = build_split_model(self.cfg.model, num_classes=bundle.num_classes)

        client_ids = list(bundle.client_train_loaders.keys())
        client_auth_keys = DecryptionGate.generate_client_auth_keys(client_ids)

        # Cryptographic setup: distribute private key via Shamir's Secret Sharing
        crypto = build_crypto_backend(self.cfg.crypto)
        pub_ctx, secret_material = crypto.keygen()
        decryption_gate = build_decryption_gate(
            secret=secret_material,
            pub_ctx=pub_ctx,
            shamir_cfg=self.cfg.shamir,
            client_auth_keys=client_auth_keys,
        )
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
        run_name = f"{timestamp}_{self.cfg.crypto.scheme}_{self.cfg.aggregation.method}"
        telemetry = ExperimentTelemetry(
            run_name=run_name,
            crypto_scheme=self.cfg.crypto.scheme,
            aggregation_method=self.cfg.aggregation.method,
            shamir_enabled=self.cfg.shamir.enabled,
            shamir_mode=self.cfg.shamir.mode,
            shamir_threshold=self.cfg.shamir.threshold,
            shamir_num_custodians=self.cfg.shamir.num_custodians,
            backbone=self.cfg.model.backbone,
            cut_layer=self.cfg.model.cut_layer,
            activation_shape=list(split_model.activation_shape),
            activation_dim=split_model.activation_dim,
            num_clients=len(uav_clients),
            partition=self.cfg.dataset.partition,
            dirichlet_alpha=self.cfg.dataset.dirichlet_alpha,
        )

        # ------------------------------------------------------------------
        # PHASE 1: Ampere Decoupled Client Local Training + FedAvg Sync
        # ------------------------------------------------------------------
        t_p1 = time.perf_counter()
        global_client_state = {
            k: v.detach().cpu().clone() for k, v in split_model.client_net.state_dict().items()
        }
        global_aux_state = {
            k: v.detach().cpu().clone() for k, v in split_model.aux_head.state_dict().items()
        }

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
            print(f"  Round {rnd}/{self.cfg.ampere.client_rounds} | avg client aux loss={np.mean(losses):.4f}")

        split_model.client_net.load_state_dict(global_client_state)
        split_model.aux_head.load_state_dict(global_aux_state)
        telemetry.phase1_client_train_sec = time.perf_counter() - t_p1
        telemetry.phase1_aux_test_acc = TrainingServer.evaluate_client_aux(
            split_model.client_net, split_model.aux_head, bundle.test_loader, self.device
        )
        print(
            f"[PPAV] Phase 1 complete in {telemetry.phase1_client_train_sec:.2f}s | "
            f"Client+Aux Test Acc={telemetry.phase1_aux_test_acc:.4f}"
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

        # Optional shared alignment state for Method 3 (multi_proto)
        shared_state: dict[str, Any] | None = None
        if isinstance(aggregator, MultiProtoAggregator):
            anchors = initialize_shared_anchors(
                num_classes=bundle.num_classes,
                prototypes_per_class=self.cfg.aggregation.prototypes_per_class,
                act_shape=split_model.activation_shape,
                seed=self.cfg.seed,
            )
            shared_state = {"anchors": anchors}

            if self.cfg.aggregation.alignment == "fed_kmeans":
                current_refs = anchors
                for km_rnd in range(1, self.cfg.aggregation.fed_kmeans_rounds + 1):
                    km_state = {
                        "anchors": anchors,
                        "centroids_only": True,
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
                    )
                    telemetry.phase2_decrypt_sec += time.perf_counter() - t_d
                    current_refs = aggregator.extract_centroids_dict(km_dec, km_agg, current_refs)
                    print(f"  FedKMeans alignment round {km_rnd}/{self.cfg.aggregation.fed_kmeans_rounds} complete")

                shared_state = {"anchors": anchors, "centroids": current_refs}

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
        )
        server_dataset = aggregator.post_decrypt(decrypted_vectors, encrypted_aggregate, rng=rng)
        telemetry.phase2_decrypt_sec += time.perf_counter() - t_dec
        telemetry.aggregation_stats = dict(server_dataset.stats)
        telemetry.finalize_comm_metrics()

        print(
            f"[PPAV] Phase 2 complete | upload={telemetry.total_upload_ciphertext_mib:.3f} MiB "
            f"(plain={telemetry.total_plaintext_mib:.3f} MiB, ratio={telemetry.comm_ratio_vs_plaintext:.2f}x) | "
            f"enc={telemetry.phase2_encrypt_sec:.2f}s agg={telemetry.phase2_aggregate_sec:.2f}s "
            f"dec={telemetry.phase2_decrypt_sec:.2f}s | server samples={len(server_dataset.activations)}"
        )

        # ------------------------------------------------------------------
        # PHASE 3: Plaintext Server-Side Training on GPU & End-to-End Eval
        # ------------------------------------------------------------------
        t_p3 = time.perf_counter()
        dp_ids = self.gpu_ids if (self.cfg.use_data_parallel and len(self.gpu_ids) > 1) else None
        train_server.train_on_activations(
            server_dataset, self.cfg.ampere, self.device, gpu_ids=dp_ids
        )
        telemetry.phase3_server_train_sec = time.perf_counter() - t_p3

        eval_res = train_server.evaluate_end_to_end(
            split_model.client_net, bundle.test_loader, self.device
        )
        telemetry.final_test_acc = float(eval_res["accuracy"])
        telemetry.final_test_loss = float(eval_res["loss"])
        telemetry.per_class_acc = dict(eval_res["per_class_acc"])  # type: ignore[arg-type]
        telemetry.per_class_acc_std = float(eval_res["per_class_acc_std"])
        telemetry.total_runtime_sec = time.perf_counter() - t_start

        print(
            f"[PPAV] Phase 3 complete in {telemetry.phase3_server_train_sec:.2f}s | "
            f"Final End-to-End Test Acc={telemetry.final_test_acc:.4f} "
            f"(class std={telemetry.per_class_acc_std:.4f})"
        )

        if save_outputs:
            out_path = save_run_artifacts(self.cfg.output_dir, self.cfg, telemetry)
            print(f"[PPAV] Saved metrics and config to {out_path}")

        return telemetry
