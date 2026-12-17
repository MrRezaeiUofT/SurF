"""
Inference-only multi-horizon forecasting for normally-trained EasyTPP models.

Loads the latest saved model from baseline_multi_horizon/{model_id}/{dataset}/
and performs SurF-style multi-horizon autoregressive rollout on the test set.
Marks are kept as-is (no UNK masking — in-domain evaluation).

Metrics reported match SurF's evaluate_forecasting / evaluate_forecasting_separately:
  - Per-horizon MAE/RMSE for absolute and inter-arrival times
  - Per-horizon type accuracy
  - Overall type accuracy
  - Type confusion matrix with per-class recall

Results are saved to:
    baseline_multi_horizon/{model_id}/{dataset}/multistep_metrics.json

Usage:
    python baselines_multi_horizon_inference.py \\
        --model_id RMTPP \\
        --dataset  taxi \\
        --data_dir /project/.../data \\
        --results_dir /project/.../baseline_multi_horizon \\
        --config_yaml baselines_config_taxi.yaml \\
        --gpu 0
"""

import argparse
import json
import os
import pickle
import sys
from glob import glob
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../EasyTemporalPointProcess")
))

from easy_tpp.config_factory.runner_config import RunnerConfig
from easy_tpp.config_factory.data_config import DataSpecConfig
from easy_tpp.preprocess.dataset import TPPDataset, get_data_loader
from easy_tpp.preprocess.event_tokenizer import EventTokenizer
from easy_tpp.runner.base_runner import Runner

# Per-dataset rollout settings — mirror run_dtpp_leave_one_out.sh / baselines_multi_horizon.py
CONTEXT_SIZE = {
    "amazon": 30, "stackoverflow": 30, "taxi": 25,
    "earthquake": 10, "retweet": 20, "taobao": 20,
}
FORECAST_HORIZON = {
    "amazon": 10, "stackoverflow": 10, "taxi": 10,
    "earthquake":  5, "retweet": 10, "taobao": 10,
}
MIN_SEQ_LEN = {
    "amazon": 40, "stackoverflow": 50, "taxi": 35,
    "earthquake": 15, "retweet": 30, "taobao": 30,
}


# ---------------------------------------------------------------------------
# Locate latest saved model
# ---------------------------------------------------------------------------

def _find_latest_model(model_out_dir: str) -> str:
    candidates = glob(os.path.join(model_out_dir, "*/models/saved_model"))
    if not candidates:
        raise RuntimeError(
            f"No saved_model found under {model_out_dir}.\n"
            "Run run_baselines_multi_horizon.sh for this model/dataset first."
        )
    # Sort by YYMMDD-HHMMSS timestamp (last '_'-separated field of the run dir name)
    return max(
        candidates,
        key=lambda p: os.path.basename(
            os.path.dirname(os.path.dirname(p))
        ).rsplit("_", 1)[-1],
    )


# ---------------------------------------------------------------------------
# Config construction (reads data paths and num_event_types from YAML)
# ---------------------------------------------------------------------------

def _build_runner_config(
    full_yaml: dict,
    model_id: str,
    dataset: str,
    output_base_dir: str,
) -> RunnerConfig:
    exp_key = f"{model_id}_train"
    full_yaml[exp_key]["base_config"]["dataset_id"] = dataset
    full_yaml[exp_key]["base_config"]["base_dir"]   = output_base_dir
    return RunnerConfig.parse_from_yaml_config(full_yaml, experiment_id=exp_key)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_pkl(path: str) -> dict:
    with open(path, "rb") as f:
        try:
            return pickle.load(f, encoding="latin-1")
        except Exception:
            f.seek(0)
            return pickle.load(f)


def _load_sequences(
    data_dir: str,
    dataset: str,
    context_size: int,
    forecast_horizon: int,
    min_seq_len: int,
) -> Tuple[List[List[Dict]], int, int]:
    payload = _load_pkl(os.path.join(data_dir, dataset, "test.pkl"))
    raw = payload.get("test", [])
    n_total = len(raw)

    target_len = context_size + forecast_horizon
    required = max(target_len, min_seq_len)
    eligible = [s for s in raw if len(s) >= required]
    n_eligible = len(eligible)

    trimmed = []
    for seq in eligible:
        trimmed.append([{
            "time_since_start":      e["time_since_start"],
            "time_since_last_event": e["time_since_last_event"],
            "type_event":            e["type_event"],
        } for e in seq[:target_len]])

    return trimmed, n_total, n_eligible


def _build_loader(seqs: List[List[Dict]], num_event_types: int, batch_size: int):
    data = {
        "time_seqs":       [[e["time_since_start"]      for e in s] for s in seqs],
        "type_seqs":       [[e["type_event"]            for e in s] for s in seqs],
        "time_delta_seqs": [[e["time_since_last_event"] for e in s] for s in seqs],
    }
    specs = DataSpecConfig(
        num_event_types=num_event_types,
        pad_token_id=num_event_types,
        padding_side="right",
    )
    tokenizer = EventTokenizer(specs)
    return get_data_loader(
        TPPDataset(data), "torch", tokenizer,
        batch_size=batch_size, shuffle=False,
    )


# ---------------------------------------------------------------------------
# Multi-step rollout
# ---------------------------------------------------------------------------

def _rollout(model, loader, forecast_horizon: int, device) -> List[Dict]:
    model.gen_config.num_step_gen = forecast_horizon
    model.eval()
    records = []

    with torch.no_grad():
        for batch in loader:
            batch_vals = batch.to(device).values()
            time_seq, _, _, _, _ = batch_vals

            pred_dt, pred_type, gt_dt, gt_type = \
                model.predict_multi_step_since_last_event(batch=batch_vals)

            pred_dt   = pred_dt[:, -forecast_horizon:].cpu()
            pred_type = pred_type[:, -forecast_horizon:].cpu()
            gt_dt     = gt_dt[:, -forecast_horizon:].cpu()
            gt_type   = gt_type[:, -forecast_horizon:].cpu()

            ctx_last_t = time_seq[:, -(forecast_horizon + 1)].cpu()

            for i in range(pred_dt.size(0)):
                h = forecast_horizon
                if pred_dt[i].size(0) < h or gt_dt[i].size(0) < h:
                    continue

                p_inter = pred_dt[i, :h].float().numpy()
                g_inter = gt_dt[i, :h].float().numpy()
                p_abs = float(ctx_last_t[i]) + np.cumsum(p_inter)
                g_abs = float(ctx_last_t[i]) + np.cumsum(g_inter)

                records.append({
                    "gt_abs":     g_abs,
                    "pred_abs":   p_abs,
                    "gt_inter":   g_inter,
                    "pred_inter": p_inter,
                    "gt_type":    gt_type[i, :h].numpy().astype(np.int64),
                    "pred_type":  pred_type[i, :h].numpy().astype(np.int64),
                })

    return records


# ---------------------------------------------------------------------------
# Metric computation — mirrors SurF's evaluate_forecasting_separately
# ---------------------------------------------------------------------------

def _compute_metrics(
    records: List[Dict],
    forecast_horizon: int,
    num_event_types: int,
    n_total: int,
    n_eligible: int,
    context_size: int,
    dataset: str,
    model_id: str,
) -> Dict[str, Any]:
    h = forecast_horizon
    K = num_event_types

    mae_cum   = np.zeros(h)
    mse_cum   = np.zeros(h)
    mae_inter = np.zeros(h)
    mse_inter = np.zeros(h)
    type_correct = np.zeros(h)
    counts    = np.zeros(h, dtype=np.int64)

    total_sq_t, total_abs_t = 0.0, 0.0
    total_sq_i, total_abs_i = 0.0, 0.0
    total_pts = 0
    total_type_correct = 0
    n_eval = 0

    # Confusion matrix: rows = true type, cols = predicted type (local 0..K-1)
    confusion = np.zeros((K, K), dtype=np.int64)

    for rec in records:
        cur_h = min(h, len(rec["gt_abs"]), len(rec["pred_abs"]))
        if cur_h <= 0:
            continue
        n_eval += 1

        d_abs   = rec["pred_abs"][:cur_h]   - rec["gt_abs"][:cur_h]
        d_inter = rec["pred_inter"][:cur_h] - rec["gt_inter"][:cur_h]
        abs_abs   = np.abs(d_abs)
        abs_inter = np.abs(d_inter)
        cum_abs = np.cumsum(abs_abs)
        cum_sq  = np.cumsum(d_abs ** 2)

        gt_t   = rec["gt_type"][:cur_h]
        pred_t = rec["pred_type"][:cur_h]
        correct = (gt_t == pred_t).astype(np.float64)

        for hi in range(cur_h):
            mae_cum[hi]      += float(cum_abs[hi])
            mse_cum[hi]      += float(cum_sq[hi])
            mae_inter[hi]    += float(abs_inter[hi])
            mse_inter[hi]    += float(d_inter[hi] ** 2)
            type_correct[hi] += float(correct[hi])
            counts[hi]       += 1

            g = int(gt_t[hi])
            p = int(pred_t[hi])
            if 0 <= g < K and 0 <= p < K:
                confusion[g, p] += 1

        total_abs_t += float(abs_abs.sum())
        total_sq_t  += float((d_abs ** 2).sum())
        total_abs_i += float(abs_inter.sum())
        total_sq_i  += float((d_inter ** 2).sum())
        total_type_correct += int(correct.sum())
        total_pts   += int(cur_h)

    if n_eval == 0:
        return {
            "model_id": model_id, "dataset": dataset,
            "context_size": context_size, "forecast_horizon": h,
            "n_sequences_total_test": n_total,
            "n_sequences_eligible":   n_eligible,
            "n_sequences_evaluated":  0,
            "error": "No sequences evaluated — check context_size/forecast_horizon.",
        }

    # Per-class confusion stats
    per_class_support = confusion.sum(axis=1).tolist()
    per_class_correct = np.diag(confusion).tolist()
    per_class_recall  = [
        float(per_class_correct[i] / per_class_support[i])
        if per_class_support[i] > 0 else 0.0
        for i in range(K)
    ]

    return {
        "model_id":   model_id,
        "dataset":    dataset,
        "context_size":     context_size,
        "forecast_horizon": h,
        "n_sequences_total_test": n_total,
        "n_sequences_eligible":   n_eligible,
        "n_sequences_evaluated":  n_eval,
        # ── Time metrics ─────────────────────────────────────────────────
        "mae_time_per_horizon": [
            float(mae_cum[hi] / (n_eval * (hi + 1))) for hi in range(h)],
        "rmse_time_per_horizon": [
            float(np.sqrt(mse_cum[hi] / (n_eval * (hi + 1)))) for hi in range(h)],
        "mae_inter_time_per_horizon": [
            float(mae_inter[hi] / max(int(counts[hi]), 1)) for hi in range(h)],
        "rmse_inter_time_per_horizon": [
            float(np.sqrt(mse_inter[hi] / max(int(counts[hi]), 1))) for hi in range(h)],
        "counts_per_horizon": counts.astype(int).tolist(),
        "mae_abs_time":    float(total_abs_t / max(total_pts, 1)),
        "rmse_abs_time":   float(np.sqrt(total_sq_t / max(total_pts, 1))),
        "mae_inter_time":  float(total_abs_i / max(total_pts, 1)),
        "rmse_inter_time": float(np.sqrt(total_sq_i / max(total_pts, 1))),
        # ── Type accuracy metrics (SurF-style) ────────────────────────────
        "type_acc_per_horizon": [
            float(type_correct[hi] / max(int(counts[hi]), 1)) for hi in range(h)],
        "type_acc": float(total_type_correct / max(total_pts, 1)),
        # ── Confusion matrix (rows=true, cols=predicted, local 0..K-1) ───
        "type_confusion_matrix": confusion.tolist(),
        "type_confusion_axis_labels": list(range(K)),
        "type_per_class_support": per_class_support,
        "type_per_class_correct": [int(x) for x in per_class_correct],
        "type_per_class_recall":  per_class_recall,
        "type_confusion_note": (
            "Aggregated over all forecast horizons; rows=true type, cols=predicted type, "
            "local indices 0..num_event_types-1."
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_inference(
    model_id: str,
    dataset: str,
    data_dir: str,
    results_dir: str,
    config_yaml_path: str,
    gpu: int,
    context_size: Optional[int],
    forecast_horizon: Optional[int],
    min_seq_len: Optional[int],
    batch_size: int,
):
    # ── 1. Load YAML ──────────────────────────────────────────────────────
    with open(config_yaml_path) as f:
        full_yaml = yaml.safe_load(f)

    if dataset not in full_yaml.get("data", {}):
        raise ValueError(f"Dataset '{dataset}' not found in config's data: section. "
                         f"Available: {sorted(full_yaml.get('data', {}).keys())}")

    train_exp_key = f"{model_id}_train"
    if train_exp_key not in full_yaml:
        available = [k for k in full_yaml
                     if not k.startswith("data") and not k.startswith("pipeline")]
        raise KeyError(
            f"'{train_exp_key}' not found in {config_yaml_path}. "
            f"Available: {available}"
        )

    num_event_types = full_yaml["data"][dataset]["data_specs"]["num_event_types"]
    ctx = context_size     if context_size     is not None else CONTEXT_SIZE[dataset]
    hor = forecast_horizon if forecast_horizon is not None else FORECAST_HORIZON[dataset]
    msl = min_seq_len      if min_seq_len      is not None else MIN_SEQ_LEN[dataset]

    out_dir       = os.path.join(results_dir, model_id, dataset)
    model_out_dir = os.path.join(out_dir, "models")

    if not os.path.isdir(out_dir):
        raise RuntimeError(
            f"Output directory not found: {out_dir}\n"
            "Run run_baselines_multi_horizon.sh for this model/dataset first."
        )

    print(f"\n{'='*60}")
    print(f" Multi-Horizon Inference (in-domain)")
    print(f" Model  : {model_id}   Dataset: {dataset}  num_event_types={num_event_types}")
    print(f" context={ctx}, horizon={hor}, min_seq_len={msl}")
    print(f"{'='*60}")

    # ── 2. Locate and load saved model ───────────────────────────────────
    model_path = _find_latest_model(model_out_dir)
    print(f"\nModel: {model_path}")

    train_exp_cfg = full_yaml[train_exp_key]
    train_exp_cfg["trainer_config"]["gpu"] = gpu

    # FullyNN fix
    model_specs = train_exp_cfg.get("model_config", {}).get("model_specs")
    if model_specs is not None and "proper_marked_intensities" not in model_specs:
        model_specs["proper_marked_intensities"] = None

    runner_config = _build_runner_config(
        full_yaml, model_id, dataset,
        os.path.join(out_dir, "models_inference"),
    )
    runner = Runner.build_from_config(runner_config, unique_model_dir=True)
    runner._load_model(model_path)
    model = runner.model
    model.eval()

    if model.gen_config is None:
        raise RuntimeError(
            f"{model_id} has no thinning/gen config — multi-step rollout not supported."
        )

    device = model.device

    # ── 3. Load test sequences ────────────────────────────────────────────
    seqs, n_total, n_eligible = _load_sequences(data_dir, dataset, ctx, hor, msl)
    print(f"Test: total={n_total}, eligible={n_eligible}, using={len(seqs)}")

    if not seqs:
        result = {
            "model_id": model_id, "dataset": dataset,
            "context_size": ctx, "forecast_horizon": hor,
            "n_sequences_total_test": n_total, "n_sequences_eligible": 0,
            "n_sequences_evaluated": 0,
            "error": "No eligible sequences after filtering.",
        }
        out_path = os.path.join(out_dir, "multistep_metrics.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))
        return result

    loader = _build_loader(seqs, num_event_types, batch_size)

    # ── 4. Rollout ────────────────────────────────────────────────────────
    print(f"\nRunning {hor}-step rollout...")
    records = _rollout(model, loader, hor, device)
    print(f"Collected {len(records)} sequence records.")

    # ── 5. Metrics ────────────────────────────────────────────────────────
    metrics = _compute_metrics(
        records, hor, num_event_types,
        n_total, n_eligible, ctx, dataset, model_id,
    )

    out_path = os.path.join(out_dir, "multistep_metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved: {out_path}")
    print(json.dumps({
        k: metrics[k] for k in (
            "n_sequences_evaluated",
            "rmse_inter_time", "rmse_abs_time",
            "mae_inter_time",  "mae_abs_time",
            "type_acc",
        ) if k in metrics
    }, indent=2))
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _get_args():
    p = argparse.ArgumentParser(
        description="Multi-horizon inference for normally-trained EasyTPP baselines "
                    "(with SurF-style type accuracy metrics)."
    )
    p.add_argument("--model_id", required=True,
                   help="e.g. RMTPP, NHP, THP, AttNHP, SAHP, IntensityFree, FullyNN, ODETPP")
    p.add_argument("--dataset", required=True,
                   help="Dataset name, e.g. taxi, amazon, stackoverflow, retweet, earthquake, taobao.")
    p.add_argument("--data_dir", required=True,
                   help="Root data directory containing per-dataset subdirs.")
    p.add_argument("--results_dir", required=True,
                   help="Root of baseline_multi_horizon/; model is loaded from results_dir/model_id/dataset/")
    p.add_argument("--config_yaml", required=True,
                   help="Path to baselines_config_taxi.yaml (for model architecture and data specs).")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--context_size", type=int, default=None)
    p.add_argument("--forecast_horizon", type=int, default=None)
    p.add_argument("--min_seq_len", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = _get_args()
    run_inference(
        model_id=args.model_id,
        dataset=args.dataset,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        config_yaml_path=args.config_yaml,
        gpu=args.gpu,
        context_size=args.context_size,
        forecast_horizon=args.forecast_horizon,
        min_seq_len=args.min_seq_len,
        batch_size=args.batch_size,
    )
