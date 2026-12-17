import argparse
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

try:
    from sklearn.metrics import f1_score
except Exception:  # pragma: no cover
    f1_score = None

from easy_tpp.config_factory import Config
from easy_tpp.runner import Runner
from easy_tpp.utils import RunnerPhase


def parse_args():
    parser = argparse.ArgumentParser("EasyTPP one-batch / one-step performance measurement")
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--experiment_id", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--inference_num_sequences", type=int, default=10)
    parser.add_argument("--inference_split", type=str, default="test", choices=["train", "dev", "test"])
    parser.add_argument("--warmup_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--fallback_lr", type=float, default=1e-3)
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
        for param in group.get("params", []):
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            total += int(param.numel())
    return int(total)


def get_loader_by_split(runner, split: str):
    if split == "train":
        return runner._data_loader.train_loader()
    if split == "dev":
        return runner._data_loader.valid_loader()
    return runner._data_loader.test_loader()


def next_batch(loader, loader_iter):
    try:
        batch = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)
        batch = next(loader_iter)
    return batch, loader_iter


def one_train_step(model_wrapper, batch):
    loss_value, num_events, _, _, _ = model_wrapper.run_batch(batch, phase=RunnerPhase.TRAIN)
    return float(loss_value), int(num_events)


def time_train_step_and_peak_memory(model_wrapper, train_loader, device, warmup_steps):
    loader_iter = iter(train_loader)

    for _ in range(max(0, warmup_steps)):
        warm_batch, loader_iter = next_batch(train_loader, loader_iter)
        one_train_step(model_wrapper, warm_batch)

    measured_batch, loader_iter = next_batch(train_loader, loader_iter)

    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    train_loss, train_events = one_train_step(model_wrapper, measured_batch)
    synchronize(device)
    elapsed_sec = time.perf_counter() - start

    peak_bytes = None
    if device.type == "cuda":
        peak_bytes = int(torch.cuda.max_memory_allocated(device))

    return elapsed_sec, peak_bytes, train_loss, train_events


def build_single_sequence_batch(data_loader, seq_idx: int):
    seq_item = data_loader.dataset[seq_idx]
    return data_loader.collate_fn([seq_item])


def evaluate_one_sequence(model_wrapper, seq_batch):
    loss_value, num_events, pred, label, mask_tuple = model_wrapper.run_batch(
        seq_batch, phase=RunnerPhase.VALIDATE
    )

    seq_loss = float(loss_value)
    seq_events = int(num_events)

    pred_dtime, pred_type = pred
    label_dtime, label_type = label
    mask = mask_tuple[0] if isinstance(mask_tuple, (tuple, list)) and len(mask_tuple) > 0 else None

    if pred_dtime is None or pred_type is None or label_dtime is None or label_type is None:
        return seq_loss, seq_events, float("nan"), float("nan"), float("nan"), 0

    if mask is None:
        valid = np.ones_like(label_dtime, dtype=bool)
    else:
        valid = np.asarray(mask).astype(bool)

    if valid.sum() <= 0:
        return seq_loss, seq_events, float("nan"), float("nan"), float("nan"), 0

    pred_dtime_f = np.asarray(pred_dtime)[valid]
    label_dtime_f = np.asarray(label_dtime)[valid]
    pred_type_f = np.asarray(pred_type)[valid]
    label_type_f = np.asarray(label_type)[valid]

    rmse = float(np.sqrt(np.mean(np.square(pred_dtime_f - label_dtime_f))))
    acc = float(np.mean(pred_type_f == label_type_f))

    if f1_score is None:
        f1 = float("nan")
    else:
        f1 = float(f1_score(label_type_f, pred_type_f, average="weighted", zero_division=0))

    return seq_loss, seq_events, rmse, acc, f1, int(valid.sum())


def time_average_sequence_inference(
    model_wrapper,
    infer_loader,
    num_sequences_to_time,
    warmup_steps,
    device,
):
    num_sequences = len(infer_loader.dataset)
    if num_sequences_to_time <= 0:
        raise ValueError("inference_num_sequences must be >= 1")
    if num_sequences_to_time > num_sequences:
        raise ValueError(
            f"Requested inference_num_sequences={num_sequences_to_time}, but split has only {num_sequences} sequences"
        )

    selected_indices = np.random.choice(num_sequences, size=num_sequences_to_time, replace=False)
    selected_indices = [int(i) for i in selected_indices]

    elapsed_times = []
    losses = []
    rmses = []
    accs = []
    f1s = []
    total_predicted_steps = 0

    warmup_idx = selected_indices[0]
    warmup_batch = build_single_sequence_batch(infer_loader, warmup_idx)
    for _ in range(max(0, warmup_steps)):
        evaluate_one_sequence(model_wrapper, warmup_batch)

    for idx in selected_indices:
        seq_batch = build_single_sequence_batch(infer_loader, idx)

        synchronize(device)
        start = time.perf_counter()
        seq_loss, _, seq_rmse, seq_acc, seq_f1, seq_steps = evaluate_one_sequence(model_wrapper, seq_batch)
        synchronize(device)

        elapsed_times.append(time.perf_counter() - start)
        losses.append(seq_loss)
        rmses.append(seq_rmse)
        accs.append(seq_acc)
        f1s.append(seq_f1)
        total_predicted_steps += int(seq_steps)

    avg_elapsed_sec = float(np.mean(elapsed_times))
    avg_loss = float(np.mean(losses))
    avg_rmse = float(np.nanmean(rmses))
    avg_acc = float(np.nanmean(accs))
    avg_f1 = float(np.nanmean(f1s))

    return avg_elapsed_sec, avg_loss, avg_rmse, avg_acc, avg_f1, selected_indices, total_predicted_steps


def emit_output(lines, log_file):
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(text)


def main():
    args = parse_args()
    set_seed(args.seed)

    print(f"Loading config for {args.experiment_id}...")
    try:
        config = Config.build_from_yaml_file(args.config_path, experiment_id=args.experiment_id)
        runner = Runner.build_from_config(config)
    except Exception as e:
        print(f"CRITICAL: Failed to build runner/model for {args.experiment_id}. Error: {e}")
        return

    requested_device = resolve_device(args.device)
    model_wrapper = runner.model_wrapper
    core_model = runner.model

    requested_gpu = requested_device.index if requested_device.type == "cuda" else -1
    if requested_gpu is None:
        requested_gpu = 0

    # Keep runner/wrapper config and model runtime device metadata consistent.
    runner.runner_config.trainer_config.gpu = requested_gpu
    model_wrapper.trainer_config.gpu = requested_gpu
    model_wrapper.device = requested_device
    if hasattr(core_model, "device"):
        core_model.device = requested_device
    if hasattr(model_wrapper.model, "device"):
        model_wrapper.model.device = requested_device
    core_model.to(requested_device)

    if args.batch_size is not None:
        runner._data_loader.kwargs["batch_size"] = int(args.batch_size)

    if not hasattr(model_wrapper, "opt"):
        model_wrapper.opt = torch.optim.Adam(core_model.parameters(), lr=args.fallback_lr)

    train_loader = get_loader_by_split(runner, "train")
    infer_loader = get_loader_by_split(runner, args.inference_split)

    model_param_count = count_model_parameters(core_model)
    optimized_param_count = count_optimized_parameters(model_wrapper.opt)

    train_time_sec, peak_bytes, train_loss, train_events = time_train_step_and_peak_memory(
        model_wrapper=model_wrapper,
        train_loader=train_loader,
        device=requested_device,
        warmup_steps=args.warmup_steps,
    )

    (
        infer_time_sec,
        pred_loss,
        pred_rmse,
        pred_acc,
        pred_f1,
        selected_indices,
        total_predicted_steps,
    ) = time_average_sequence_inference(
        model_wrapper=model_wrapper,
        infer_loader=infer_loader,
        num_sequences_to_time=args.inference_num_sequences,
        warmup_steps=args.warmup_steps,
        device=requested_device,
    )

    data_root = runner.runner_config.data_config.get_data_dir(args.inference_split)
    dataset_id = runner.runner_config.base_config.dataset_id
    train_batch_size = train_loader.batch_size if hasattr(train_loader, "batch_size") else "unknown"

    lines = [
        "===== EasyTPP One-Batch / Inference Performance =====",
        f"Experiment ID: {args.experiment_id}",
        f"Model: {core_model.__class__.__name__}",
        f"Dataset: {dataset_id}",
        f"Device: {requested_device}",
        f"Data root: {data_root}",
        f"Train batch size: {train_batch_size}",
        f"Inference split: {args.inference_split}",
        f"Inference num sequences: {args.inference_num_sequences}",
        f"Inference sampled indices: {selected_indices}",
        f"Warmup steps: {args.warmup_steps}",
        f"Model parameters (EasyTPP): {model_param_count}",
        f"Total optimized parameters (EasyTPP): {optimized_param_count}",
        f"Train loss (one measured batch): {train_loss:.6f}",
        f"Train events in measured batch: {train_events}",
        f"Train time (one measured batch): {train_time_sec * 1000:.3f} ms",
    ]

    if peak_bytes is None:
        lines.append("Peak train memory: unavailable (CUDA required for torch.cuda peak memory stats)")
    else:
        lines.append(f"Peak train memory (one measured batch): {peak_bytes / (1024 ** 3):.6f} GB")

    lines.append(f"Inference time (average per measured sequence): {infer_time_sec * 1000:.3f} ms")
    lines.append(f"Inference total predicted steps: {total_predicted_steps}")
    lines.append(
        "Inference metrics (average over measured sequences): "
        f"loss={pred_loss:.6f}, RMSE={pred_rmse:.6f}, acc={pred_acc:.6f}, f1={pred_f1:.6f}"
    )

    if f1_score is None:
        lines.append("Note: sklearn is unavailable; f1 is reported as NaN.")

    if args.log_file is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_name = f"perf_measure_easytpp_{args.experiment_id}_{ts}.log"
        log_file = str(Path(__file__).resolve().parent / log_name)
    else:
        log_file = args.log_file

    emit_output(lines, log_file)


if __name__ == "__main__":
    main()