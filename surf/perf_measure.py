import argparse
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.optim as optim
from omegaconf import DictConfig, OmegaConf

from .data import MultiDomainTPPDataLoader
from .model import SurFModel
from .trainer import SurFTrainer

try:
    from torch.utils.flop_counter import FlopCounterMode
except Exception:  # pragma: no cover
    FlopCounterMode = None


SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass
class TrainBatch:
    event_times: torch.Tensor
    inter_event_times: torch.Tensor
    event_types: torch.Tensor
    lengths: torch.Tensor
    T_obs: torch.Tensor
    src_key_padding_mask: torch.Tensor
    eos_mask_positions: torch.Tensor
    valid_type_ids: Optional[List[int]]


def parse_args():
    parser = argparse.ArgumentParser("SurF one-batch / inference performance measurement")
    parser.add_argument("--config_path", type=str, default=str(SCRIPT_DIR.parent / "config" / "config.yaml"))
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="OmegaConf dotlist override (repeatable), e.g. intensity_variant=glq",
    )
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--domains", type=str, nargs="+", default=None)
    parser.add_argument("--results_dir", type=str, default=None)
    parser.add_argument("--train_phase", type=str, default="pretrain", choices=["pretrain", "finetune"])
    parser.add_argument("--train_domain", type=str, default=None)
    parser.add_argument("--train_batch_size", type=int, default=None)
    parser.add_argument("--inference_domain", type=str, default=None)
    parser.add_argument("--inference_split", type=str, default="test", choices=["train", "dev", "test"])
    parser.add_argument("--inference_num_sequences", type=int, default=10)
    parser.add_argument("--warmup_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--log_file", type=str, default=None)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device=cuda was requested, but CUDA is not available")
        return torch.device("cuda:0")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def count_model_parameters(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def count_optimized_parameters(optimizer: torch.optim.Optimizer) -> int:
    seen = set()
    total = 0
    for group in optimizer.param_groups:
        for p in group.get("params", []):
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            total += int(p.numel())
    return int(total)


def _time_preprocessing_from_cfg(cfg: DictConfig):
    tp = cfg.get("time_preprocessing")
    if tp is None:
        return None
    if isinstance(tp, dict):
        return tp
    if OmegaConf.is_config(tp):
        return OmegaConf.to_container(tp, resolve=True)
    return None


def _as_float(value) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    if torch.is_tensor(value):
        return float(value.detach().item())
    return float(value)


def _domain_valid_type_ids(loader: MultiDomainTPPDataLoader, domain_name: str) -> List[int]:
    start_idx = int(loader.starting_type_index_per_domain[domain_name])
    n_domain = int(loader.num_event_types_per_domain[domain_name])
    return list(range(start_idx, start_idx + n_domain))


def _resolve_per_domain_weight(cfg: DictConfig, key: str, domain_name: str, fallback: float) -> float:
    per = cfg.get(key)
    if per is None:
        return float(fallback)
    is_mapping = isinstance(per, dict) or OmegaConf.is_dict(per)
    if not is_mapping:
        return float(per)
    if domain_name not in per:
        raise KeyError(f"Domain '{domain_name}' missing in '{key}'")
    return float(per[domain_name])


def configure_trainer_phase(
    trainer: SurFTrainer,
    cfg: DictConfig,
    train_phase: str,
    train_domain: Optional[str],
):
    if train_phase == "pretrain":
        trainer.time_loss_weight = float(cfg.get("pretrain_time_loss_weight", 1.0))
        trainer.forecast_loss_weight = float(cfg.get("pretrain_forecast_loss_weight", 0.0))
        trainer.type_loss_weight = float(cfg.get("pretrain_type_loss_weight", 1.0))
        trainer.variance_loss_weight = float(cfg.get("variance_loss_weight", 0.0))
        trainer.scheduled_sampling_prob = 0.0
        return

    if train_domain is None:
        raise ValueError("train_domain is required when train_phase=finetune")

    trainer.time_loss_weight = float(cfg.get("finetune_time_loss_weight", 1.0))
    trainer.forecast_loss_weight = _resolve_per_domain_weight(
        cfg,
        "finetune_forecast_loss_weight_per_domain",
        train_domain,
        cfg.get("pretrain_forecast_loss_weight", 0.0),
    )
    trainer.type_loss_weight = _resolve_per_domain_weight(
        cfg,
        "finetune_type_loss_weight_per_domain",
        train_domain,
        cfg.get("pretrain_type_loss_weight", 1.0),
    )
    trainer.variance_loss_weight = float(cfg.get("variance_loss_weight", 0.0))

    trainer.scheduled_sampling_prob = 0.0


def _sample_indices(n_total: int, batch_size: int) -> List[int]:
    if n_total <= 0:
        raise ValueError("Cannot sample from an empty dataset")
    replace = n_total < batch_size
    sampled = np.random.choice(n_total, size=batch_size, replace=replace)
    return [int(i) for i in sampled]


def _build_train_batch(
    loader: MultiDomainTPPDataLoader,
    cfg: DictConfig,
    device: torch.device,
    train_phase: str,
    batch_size: int,
    train_domain: Optional[str],
) -> TrainBatch:
    max_attempts = 10
    for _ in range(max_attempts):
        if train_phase == "pretrain":
            if bool(cfg.get("pretrain_domain_balanced", True)):
                train_data = loader.get_balanced_combined_data("train")
            else:
                train_data = loader.get_combined_data("train")

            indices = _sample_indices(len(train_data), batch_size)
            batch_data = loader.create_masked_batch(
                train_data,
                indices,
                device,
                float(cfg.get("mask_prob", 0.15)),
            )
            if batch_data is None:
                continue

            (
                event_times,
                inter_event_times,
                event_types,
                lengths,
                T_obs,
                _domain_ids,
                mask_positions,
                eos_mask_positions,
            ) = batch_data

            if mask_positions is None and eos_mask_positions is None:
                src_key_padding_mask = None
            elif mask_positions is not None and eos_mask_positions is None:
                src_key_padding_mask = mask_positions
            elif mask_positions is None and eos_mask_positions is not None:
                src_key_padding_mask = eos_mask_positions
            else:
                src_key_padding_mask = torch.logical_or(mask_positions, eos_mask_positions)

            return TrainBatch(
                event_times=event_times,
                inter_event_times=inter_event_times,
                event_types=event_types,
                lengths=lengths,
                T_obs=T_obs,
                src_key_padding_mask=src_key_padding_mask,
                eos_mask_positions=eos_mask_positions,
                valid_type_ids=None,
            )

        if train_domain is None:
            raise ValueError("train_domain is required when train_phase=finetune")

        train_data = loader.get_domain_data(train_domain, "train")
        indices = _sample_indices(len(train_data), batch_size)
        batch_data = loader.get_batch(train_data, indices, device)
        if batch_data is None:
            continue

        (
            event_times,
            inter_event_times,
            event_types,
            lengths,
            T_obs,
            _domain_ids,
            eos_mask_positions,
        ) = batch_data

        return TrainBatch(
            event_times=event_times,
            inter_event_times=inter_event_times,
            event_types=event_types,
            lengths=lengths,
            T_obs=T_obs,
            src_key_padding_mask=eos_mask_positions,
            eos_mask_positions=eos_mask_positions,
            valid_type_ids=_domain_valid_type_ids(loader, train_domain),
        )

    raise RuntimeError("Failed to create a valid training batch after multiple attempts")


def _batch_causal_mask(event_times: torch.Tensor, device: torch.device) -> torch.Tensor:
    seq_len = int(event_times.shape[1])
    return torch.triu(torch.ones((seq_len, seq_len), device=device), diagonal=1).bool()


def _one_train_step(
    trainer: SurFTrainer,
    optimizer: torch.optim.Optimizer,
    train_batch: TrainBatch,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    trainer.model.train()
    optimizer.zero_grad(set_to_none=True)

    causal_mask = _batch_causal_mask(train_batch.event_times, device)
    result = trainer._forward_and_loss(
        train_batch.event_times,
        train_batch.inter_event_times,
        train_batch.event_types,
        train_batch.lengths,
        train_batch.T_obs,
        causal_mask,
        train_batch.src_key_padding_mask,
        train_batch.eos_mask_positions,
        return_num_points=True,
        valid_type_ids=train_batch.valid_type_ids,
    )

    combined_loss = result["combined_loss"]
    if torch.isnan(combined_loss) or torch.isinf(combined_loss):
        raise RuntimeError("Encountered NaN/Inf combined loss during measured train step")

    combined_loss.backward()
    torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), grad_clip)
    optimizer.step()

    return {
        "combined_loss": _as_float(result["combined_loss"]),
        "time_loss": _as_float(result["time_loss"]),
        "type_loss": _as_float(result["type_loss"]),
        "forecast_rmse": _as_float(result["forecast_loss"]),
        "variance_loss": _as_float(result["variance_loss"]),
        "type_accuracy": _as_float(result["type_accuracy"]),
        "num_time": int(result.get("num_time", 0)),
        "num_type": int(result.get("num_type", 0)),
        "num_forecast": int(result.get("num_forecast", 0)),
    }


def _estimate_train_flops(
    trainer: SurFTrainer,
    train_batch: TrainBatch,
    device: torch.device,
) -> Optional[float]:
    if FlopCounterMode is None:
        return None

    trainer.model.train()
    trainer.model.zero_grad(set_to_none=True)
    causal_mask = _batch_causal_mask(train_batch.event_times, device)
    flop_counter = FlopCounterMode(trainer.model, display=False)
    with flop_counter:
        result = trainer._forward_and_loss(
            train_batch.event_times,
            train_batch.inter_event_times,
            train_batch.event_types,
            train_batch.lengths,
            train_batch.T_obs,
            causal_mask,
            train_batch.src_key_padding_mask,
            train_batch.eos_mask_positions,
            return_num_points=False,
            valid_type_ids=train_batch.valid_type_ids,
        )
        result["combined_loss"].backward()
    trainer.model.zero_grad(set_to_none=True)
    return float(flop_counter.get_total_flops())


def time_train_step_and_peak_memory(
    trainer: SurFTrainer,
    optimizer: torch.optim.Optimizer,
    loader: MultiDomainTPPDataLoader,
    cfg: DictConfig,
    device: torch.device,
    warmup_steps: int,
    train_phase: str,
    batch_size: int,
    train_domain: Optional[str],
) -> Tuple[float, Optional[int], Dict[str, float], Optional[float]]:
    for _ in range(max(0, warmup_steps)):
        warm_batch = _build_train_batch(loader, cfg, device, train_phase, batch_size, train_domain)
        _one_train_step(trainer, optimizer, warm_batch, device)

    measured_batch = _build_train_batch(loader, cfg, device, train_phase, batch_size, train_domain)

    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    train_metrics = _one_train_step(trainer, optimizer, measured_batch, device)
    synchronize(device)
    elapsed_sec = time.perf_counter() - start

    peak_bytes = None
    if device.type == "cuda":
        peak_bytes = int(torch.cuda.max_memory_allocated(device))

    train_flops = _estimate_train_flops(trainer, measured_batch, device)
    return elapsed_sec, peak_bytes, train_metrics, train_flops


def _build_single_infer_batch(
    loader: MultiDomainTPPDataLoader,
    domain_name: str,
    split: str,
    seq_idx: int,
    device: torch.device,
):
    seqs = loader.get_domain_data(domain_name, split)
    if seq_idx < 0 or seq_idx >= len(seqs):
        raise IndexError(f"Sequence index {seq_idx} is out of range for split '{split}'")
    return loader.get_batch(seqs, [seq_idx], device)


def _infer_one_sequence(
    trainer: SurFTrainer,
    loader: MultiDomainTPPDataLoader,
    inference_domain: str,
    inference_split: str,
    seq_idx: int,
    device: torch.device,
) -> Dict[str, float]:
    batch_data = _build_single_infer_batch(loader, inference_domain, inference_split, seq_idx, device)
    if batch_data is None:
        raise RuntimeError(f"Unable to build inference batch for sequence index {seq_idx}")

    (
        event_times,
        inter_event_times,
        event_types,
        lengths,
        T_obs,
        _domain_ids,
        eos_mask_positions,
    ) = batch_data

    causal_mask = _batch_causal_mask(event_times, device)
    valid_type_ids = _domain_valid_type_ids(loader, inference_domain)

    result = trainer._forward_and_loss(
        event_times,
        inter_event_times,
        event_types,
        lengths,
        T_obs,
        causal_mask,
        eos_mask_positions,
        eos_mask_positions,
        return_num_points=True,
        valid_type_ids=valid_type_ids,
    )

    return {
        "combined_loss": _as_float(result["combined_loss"]),
        "time_loss": _as_float(result["time_loss"]),
        "type_loss": _as_float(result["type_loss"]),
        "forecast_rmse": _as_float(result["forecast_loss"]),
        "variance_loss": _as_float(result["variance_loss"]),
        "type_accuracy": _as_float(result["type_accuracy"]),
        "num_time": int(result.get("num_time", 0)),
        "num_type": int(result.get("num_type", 0)),
        "num_forecast": int(result.get("num_forecast", 0)),
    }


def _estimate_inference_flops_for_sequence(
    trainer: SurFTrainer,
    loader: MultiDomainTPPDataLoader,
    inference_domain: str,
    inference_split: str,
    seq_idx: int,
    device: torch.device,
) -> Optional[float]:
    if FlopCounterMode is None:
        return None

    batch_data = _build_single_infer_batch(loader, inference_domain, inference_split, seq_idx, device)
    if batch_data is None:
        return None

    (
        event_times,
        inter_event_times,
        event_types,
        lengths,
        T_obs,
        _domain_ids,
        eos_mask_positions,
    ) = batch_data

    causal_mask = _batch_causal_mask(event_times, device)
    valid_type_ids = _domain_valid_type_ids(loader, inference_domain)

    trainer.model.eval()
    flop_counter = FlopCounterMode(trainer.model, display=False)
    with torch.no_grad():
        with flop_counter:
            trainer._forward_and_loss(
                event_times,
                inter_event_times,
                event_types,
                lengths,
                T_obs,
                causal_mask,
                eos_mask_positions,
                eos_mask_positions,
                return_num_points=False,
                valid_type_ids=valid_type_ids,
            )
    return float(flop_counter.get_total_flops())


def time_average_sequence_inference(
    trainer: SurFTrainer,
    loader: MultiDomainTPPDataLoader,
    inference_domain: str,
    inference_split: str,
    num_sequences_to_time: int,
    warmup_steps: int,
    device: torch.device,
):
    sequences = loader.get_domain_data(inference_domain, inference_split)
    n_sequences = len(sequences)
    if num_sequences_to_time <= 0:
        raise ValueError("inference_num_sequences must be >= 1")
    if num_sequences_to_time > n_sequences:
        raise ValueError(
            f"Requested inference_num_sequences={num_sequences_to_time}, "
            f"but split has only {n_sequences} sequences"
        )

    selected_indices = np.random.choice(n_sequences, size=num_sequences_to_time, replace=False)
    selected_indices = [int(i) for i in selected_indices]

    trainer.model.eval()
    elapsed_times = []
    combined_losses = []
    time_losses = []
    type_losses = []
    forecast_sq = []
    variance_losses = []
    type_acc_weighted = []

    total_time_points = 0
    total_type_points = 0
    total_forecast_points = 0
    total_predicted_steps = 0

    with torch.no_grad():
        warm_idx = selected_indices[0]
        for _ in range(max(0, warmup_steps)):
            _infer_one_sequence(
                trainer,
                loader,
                inference_domain,
                inference_split,
                warm_idx,
                device,
            )

        for idx in selected_indices:
            synchronize(device)
            start = time.perf_counter()
            seq_metrics = _infer_one_sequence(
                trainer,
                loader,
                inference_domain,
                inference_split,
                idx,
                device,
            )
            synchronize(device)
            elapsed_times.append(time.perf_counter() - start)

            combined_losses.append(seq_metrics["combined_loss"])

            n_time = int(seq_metrics["num_time"])
            n_type = int(seq_metrics["num_type"])
            n_fc = int(seq_metrics["num_forecast"])

            if n_time > 0:
                time_losses.append(seq_metrics["time_loss"] * n_time)
                total_time_points += n_time
            if n_type > 0:
                type_losses.append(seq_metrics["type_loss"] * n_type)
                type_acc_weighted.append(seq_metrics["type_accuracy"] * n_type)
                total_type_points += n_type
            if n_fc > 0:
                forecast_sq.append((seq_metrics["forecast_rmse"] ** 2) * n_fc)
                variance_losses.append(seq_metrics["variance_loss"] * n_fc)
                total_forecast_points += n_fc
                total_predicted_steps += n_fc

    avg_elapsed_sec = float(np.mean(elapsed_times))
    avg_combined_loss = float(np.mean(combined_losses)) if combined_losses else float("nan")

    micro_time_loss = float(np.sum(time_losses) / max(total_time_points, 1))
    micro_type_loss = float(np.sum(type_losses) / max(total_type_points, 1))
    micro_type_acc = float(np.sum(type_acc_weighted) / max(total_type_points, 1))
    micro_rmse = float(np.sqrt(np.sum(forecast_sq) / max(total_forecast_points, 1)))
    micro_variance = float(np.sum(variance_losses) / max(total_forecast_points, 1))

    flops = []
    for idx in selected_indices:
        f = _estimate_inference_flops_for_sequence(
            trainer,
            loader,
            inference_domain,
            inference_split,
            idx,
            device,
        )
        if f is not None:
            flops.append(f)

    avg_infer_flops = float(np.mean(flops)) if flops else None

    return {
        "avg_elapsed_sec": avg_elapsed_sec,
        "avg_combined_loss": avg_combined_loss,
        "micro_time_loss": micro_time_loss,
        "micro_type_loss": micro_type_loss,
        "micro_type_acc": micro_type_acc,
        "micro_rmse": micro_rmse,
        "micro_variance": micro_variance,
        "total_predicted_steps": int(total_predicted_steps),
        "selected_indices": selected_indices,
        "avg_infer_flops": avg_infer_flops,
    }


def emit_output(lines: List[str], log_file: Optional[Path]):
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(text)


def build_config(args, device: torch.device) -> DictConfig:
    cfg = OmegaConf.load(args.config_path)
    if args.override:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))

    if args.data_root is not None:
        cfg["data_dir"] = args.data_root
    if args.domains is not None and len(args.domains) > 0:
        cfg["domains"] = args.domains

    if args.results_dir is not None:
        cfg["results_dir"] = args.results_dir
    elif cfg.get("results_dir") is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        cfg["results_dir"] = str(SCRIPT_DIR / "perf_measure_outputs" / ts)

    cfg["device"] = str(device)
    cfg["random_seed"] = int(args.seed)

    variant = str(cfg.get("intensity_variant", "moe")).lower()
    if variant in {"moe", "csb", "glq"} and str(cfg.get("lambda_func_form", "moe")).lower() != "moe":
        cfg["lambda_func_form"] = "moe"

    return cfg


def main():
    args = parse_args()
    device = resolve_device(args.device)
    set_seed(args.seed)

    cfg = build_config(args, device)

    loader = MultiDomainTPPDataLoader(
        cfg["data_dir"],
        str(device),
        cfg.get("random_seed", 42),
        cfg.get("dataset_fraction", 1.0),
        time_preprocessing=_time_preprocessing_from_cfg(cfg),
        train_only_validation=bool(cfg.get("train_only_validation", False)),
    )

    loaded_domains = []
    for domain_name in cfg["domains"]:
        if loader.load_domain(domain_name):
            loaded_domains.append(domain_name)

    if not loaded_domains:
        raise RuntimeError("No domains were successfully loaded")

    train_domain = args.train_domain
    if args.train_phase == "finetune" and train_domain is None:
        train_domain = loaded_domains[0]
    if train_domain is not None and train_domain not in loaded_domains:
        raise ValueError(f"train_domain '{train_domain}' was not loaded")

    inference_domain = args.inference_domain or train_domain or loaded_domains[0]
    if inference_domain not in loaded_domains:
        raise ValueError(f"inference_domain '{inference_domain}' was not loaded")

    if args.train_batch_size is not None:
        train_batch_size = int(args.train_batch_size)
    elif args.train_phase == "finetune":
        train_batch_size = int(cfg.get("finetune_batch_size", cfg.get("batch_size", 64)))
    else:
        train_batch_size = int(cfg.get("pretrain_batch_size", cfg.get("batch_size", 64)))

    model = SurFModel(
        num_types=loader.max_event_types + 1,
        time_embedding_dim=cfg["time_embedding_dim"],
        type_embedding_dim=cfg["type_embedding_dim"],
        pred_net_hidden_dim=cfg["pred_net_hidden_dim"],
        transformer_ff_dim=cfg["transformer_ff_dim"],
        transformer_layers=cfg["transformer_layers"],
        transformer_heads=cfg["transformer_heads"],
        dropout=cfg["dropout"],
        epsilon=cfg.get("epsilon", 1e-4),
        num_mix_components=cfg.get("num_mix_components", 6),
        encoder_type=cfg.get("encoder_type", "transformer"),
        time_encoding=cfg.get("time_encoding", "multiscale"),
        conv_kernel_size=cfg.get("conv_kernel_size", 31),
        use_conformer_pre_encoder=cfg.get("use_conformer_pre_encoder", False),
        conformer_pre_encoder_layers=cfg.get("conformer_pre_encoder_layers", 1),
        conformer_pre_encoder_scale=cfg.get("conformer_pre_encoder_scale", 1.0),
        type_refinement_layers=cfg.get("type_refinement_layers", 0),
        type_refinement_heads=cfg.get("type_refinement_heads", 4),
        intensity_variant=cfg.get("intensity_variant", "moe"),
        num_csb_basis=cfg.get("num_csb_basis", 12),
        num_glq_points=cfg.get("num_glq_points", 8),
        num_glq_log_intensity_refs=cfg.get("num_glq_log_intensity_refs", 3),
    ).to(device)

    trainer = SurFTrainer(model, loader, device, cfg, setup_logging=True)
    configure_trainer_phase(trainer, cfg, args.train_phase, train_domain)

    if args.train_phase == "finetune":
        learning_rate = float(cfg.get("finetune_lr", cfg.get("pretrain_lr", 1e-4)))
    else:
        learning_rate = float(cfg.get("pretrain_lr", 1e-4))

    optimizer = optim.AdamW(
        trainer.model.parameters(),
        lr=learning_rate,
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )

    model_param_count = count_model_parameters(trainer.model)
    optimized_param_count = count_optimized_parameters(optimizer)

    train_time_sec, peak_bytes, train_metrics, train_flops = time_train_step_and_peak_memory(
        trainer=trainer,
        optimizer=optimizer,
        loader=loader,
        cfg=cfg,
        device=device,
        warmup_steps=args.warmup_steps,
        train_phase=args.train_phase,
        batch_size=train_batch_size,
        train_domain=train_domain,
    )

    infer_stats = time_average_sequence_inference(
        trainer=trainer,
        loader=loader,
        inference_domain=inference_domain,
        inference_split=args.inference_split,
        num_sequences_to_time=args.inference_num_sequences,
        warmup_steps=args.warmup_steps,
        device=device,
    )

    if args.log_file:
        log_file = Path(args.log_file)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = SCRIPT_DIR / f"perf_measure_surf_{inference_domain}_{ts}.log"

    lines = [
        "===== SurF One-Batch / Inference Performance =====",
        f"Config path: {Path(args.config_path).resolve()}",
        f"Device: {device}",
        f"Data root: {cfg['data_dir']}",
        f"Loaded domains: {loaded_domains}",
        f"Train phase: {args.train_phase}",
        f"Train domain: {train_domain if train_domain is not None else 'all-loaded-domains'}",
        f"Train batch size: {train_batch_size}",
        f"Inference domain: {inference_domain}",
        f"Inference split: {args.inference_split}",
        f"Inference num sequences: {args.inference_num_sequences}",
        f"Inference sampled indices: {infer_stats['selected_indices']}",
        f"Warmup steps: {args.warmup_steps}",
        f"lambda_func_form: {cfg.get('lambda_func_form', 'moe')}",
        f"intensity_variant: {cfg.get('intensity_variant', 'moe')}",
        f"Model parameters (SurF): {model_param_count}",
        f"Total optimized parameters (SurF): {optimized_param_count}",
        f"Train combined loss (one measured batch): {train_metrics['combined_loss']:.6f}",
        f"Train time loss (one measured batch): {train_metrics['time_loss']:.6f}",
        f"Train type loss (one measured batch): {train_metrics['type_loss']:.6f}",
        f"Train forecast RMSE (one measured batch): {train_metrics['forecast_rmse']:.6f}",
        f"Train type accuracy (one measured batch): {train_metrics['type_accuracy']:.6f}",
        f"Train time (one measured batch): {train_time_sec * 1000:.3f} ms",
    ]

    if peak_bytes is None:
        lines.append("Peak train memory: unavailable (CUDA required for torch.cuda peak memory stats)")
    else:
        lines.append(f"Peak train memory (one measured batch): {peak_bytes / (1024 ** 3):.6f} GB")

    if train_flops is None:
        lines.append("Train FLOPs: unavailable (torch.utils.flop_counter is not available)")
    else:
        lines.append(f"Train FLOPs (one measured batch): {train_flops / 1e9:.6f} GFLOPs")

    lines.extend(
        [
            f"Inference time (average per measured sequence): {infer_stats['avg_elapsed_sec'] * 1000:.3f} ms",
            f"Inference total predicted steps: {infer_stats['total_predicted_steps']}",
            (
                "Inference metrics (micro over measured steps): "
                f"combined_loss={infer_stats['avg_combined_loss']:.6f}, "
                f"time_loss={infer_stats['micro_time_loss']:.6f}, "
                f"type_loss={infer_stats['micro_type_loss']:.6f}, "
                f"rmse={infer_stats['micro_rmse']:.6f}, "
                f"type_acc={infer_stats['micro_type_acc']:.6f}, "
                f"variance_loss={infer_stats['micro_variance']:.6f}"
            ),
        ]
    )

    if infer_stats["avg_infer_flops"] is None:
        lines.append("Inference FLOPs: unavailable (torch.utils.flop_counter is not available)")
    else:
        lines.append(
            f"Inference FLOPs (average per measured sequence): {infer_stats['avg_infer_flops'] / 1e9:.6f} GFLOPs"
        )

    emit_output(lines, log_file)


if __name__ == "__main__":
    main()
