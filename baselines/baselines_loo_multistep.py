"""
Multi-horizon (SurF-style) forecasting for EasyTPP baseline models in LOO mode.

Loads the best saved model from baseline_leave_one_out/{model_id}/fold_{held_out}/
and performs autoregressive multi-step rollout on the masked held-out test set
(all held-out marks → 0, SurF-style UNK masking).

The rollout uses each model's own predict_multi_step_since_last_event() — the
same thinning-based sampler used during one-step validation — looped for
forecast_horizon steps.  This mirrors the SurF-style evaluation faithfully:

  - Context: first `context_size` events from each test sequence (marks all 0)
  - Rollout: `forecast_horizon` autoregressive steps
  - Metrics: per-horizon MAE/RMSE of inter-arrival times and absolute times

Results are saved to:
    baseline_leave_one_out/{model_id}/fold_{held_out}/multistep_metrics.json

Usage:
    python baselines_loo_multistep.py \\
        --model_id SAHP \\
        --held_out taxi \\
        --data_dir /project/.../data \\
        --results_dir /project/.../baseline_leave_one_out \\
        --config_yaml baselines_config_taxi.yaml \\
        --context_size 25 --forecast_horizon 10 --min_seq_len 35 \\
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
from easy_tpp.model.torch_model.torch_basemodel import TorchBaseModel
from easy_tpp.preprocess.dataset import TPPDataset, get_data_loader
from easy_tpp.preprocess.event_tokenizer import EventTokenizer
from easy_tpp.config_factory.data_config import DataSpecConfig

import baselines_loo_prep as prep

ALL_DATASETS = prep.ALL_DATASETS

# Per-dataset rollout settings — mirror run_dtpp_leave_one_out.sh
CONTEXT_SIZE = {
    "amazon": 30, "stackoverflow": 30, "taxi": 25,
    "earthquake": 10, "retweet": 20, "taobao": 20,
}
FORECAST_HORIZON = {
    "amazon": 10, "stackoverflow": 10, "taxi": 10,
    "earthquake": 5,  "retweet": 10, "taobao": 10,
}
MIN_SEQ_LEN = {
    "amazon": 40, "stackoverflow": 50, "taxi": 35,
    "earthquake": 15, "retweet": 30, "taobao": 30,
}


# ---------------------------------------------------------------------------
# Locate the latest saved model in a fold directory
# ---------------------------------------------------------------------------

def _find_latest_model(fold_dir: str) -> str:
    """
    Return the path to the saved_model file in the most-recently-created
    run subdirectory under {fold_dir}/models/.

    Run dirs are named {pid}_{mem_addr}_{YYMMDD-HHMMSS}.  We sort by the
    timestamp suffix (last '_'-separated field) which is lexicographically
    ordered, rather than sorting the full path which would mis-sort on
    variable-length PIDs.
    """
    models_root = os.path.join(fold_dir, "models")
    candidates = glob(os.path.join(models_root, "*/models/saved_model"))
    if not candidates:
        raise RuntimeError(
            f"No saved_model found under {models_root}. "
            "Run baselines_loo_run.py for this fold first."
        )
    return max(candidates, key=lambda p: os.path.basename(os.path.dirname(os.path.dirname(p))).rsplit("_", 1)[-1])


# ---------------------------------------------------------------------------
# Data loading with UNK masking
# ---------------------------------------------------------------------------

def _load_pkl(path: str) -> dict:
    with open(path, "rb") as f:
        try:
            return pickle.load(f, encoding="latin-1")
        except Exception:
            f.seek(0)
            return pickle.load(f)


def _load_masked_sequences(
    data_dir: str,
    dataset: str,
    context_size: int,
    forecast_horizon: int,
    min_seq_len: Optional[int],
) -> Tuple[List[List[Dict]], int, int]:
    """
    Load test sequences, trim to context_size + forecast_horizon, mask all
    marks to 0 (SurF-style UNK for unseen domain).
    """
    payload = _load_pkl(os.path.join(data_dir, dataset, "test.pkl"))
    raw = payload.get("test", [])
    n_total = len(raw)

    target_len = context_size + forecast_horizon
    required = max(target_len, min_seq_len or 0)
    eligible = [s for s in raw if len(s) >= required]
    n_eligible = len(eligible)

    masked = []
    for seq in eligible:
        trimmed = seq[:target_len]
        masked.append([{
            "time_since_start":      e["time_since_start"],
            "time_since_last_event": e["time_since_last_event"],
            "type_event":            0,   # UNK masking
        } for e in trimmed])

    return masked, n_total, n_eligible


def _build_loader(seqs: List[List[Dict]], M_total: int, batch_size: int):
    data = {
        "time_seqs":       [[e["time_since_start"]      for e in s] for s in seqs],
        "type_seqs":       [[e["type_event"]            for e in s] for s in seqs],
        "time_delta_seqs": [[e["time_since_last_event"] for e in s] for s in seqs],
    }
    specs = DataSpecConfig(
        num_event_types=M_total,
        pad_token_id=M_total,
        padding_side="right",
    )
    tokenizer = EventTokenizer(specs)
    dataset = TPPDataset(data)
    return get_data_loader(dataset, "torch", tokenizer,
                           batch_size=batch_size, shuffle=False)


# ---------------------------------------------------------------------------
# Multi-step rollout — wraps model.predict_multi_step_since_last_event
# ---------------------------------------------------------------------------

def _rollout(model, loader, forecast_horizon: int, device) -> List[Dict]:
    """
    Run autoregressive rollout for each batch and collect per-sequence records.

    model.predict_multi_step_since_last_event rolls out num_step_gen steps at a
    time.  We set num_step_gen = forecast_horizon so a single call covers the
    full horizon.

    Returns a list of dicts with gt/pred inter-arrival and absolute times for
    the forecast window.
    """
    model.gen_config.num_step_gen = forecast_horizon
    model.eval()
    records = []

    with torch.no_grad():
        for batch in loader:
            batch_vals = batch.to(device).values()
            time_seq, time_delta_seq, event_seq, batch_non_pad_mask, _ = batch_vals

            # predict_multi_step_since_last_event returns
            # (pred_dt, pred_type, gt_dt, gt_type) — last num_step+1 positions
            pred_dt, pred_type, gt_dt, gt_type = \
                model.predict_multi_step_since_last_event(batch=batch_vals)

            # Slice off exactly the forecast horizon (skip the boundary event at [-h-1])
            pred_dt   = pred_dt[:, -forecast_horizon:].cpu()
            pred_type = pred_type[:, -forecast_horizon:].cpu()
            gt_dt     = gt_dt[:, -forecast_horizon:].cpu()
            gt_type   = gt_type[:, -forecast_horizon:].cpu()

            # Recover absolute times from prefix end + cumulative delta
            # time_seq[:, -(forecast_horizon+1)] is the last context event
            ctx_last_t = time_seq[:, -(forecast_horizon + 1)].cpu()

            batch_size = pred_dt.size(0)
            for i in range(batch_size):
                h = forecast_horizon
                if pred_dt[i].size(0) < h or gt_dt[i].size(0) < h:
                    continue

                p_inter = pred_dt[i, :h].float().numpy()
                g_inter = gt_dt[i, :h].float().numpy()

                # Convert inter-arrival → absolute times
                p_abs = float(ctx_last_t[i]) + np.cumsum(p_inter)
                g_abs = float(ctx_last_t[i]) + np.cumsum(g_inter)

                records.append({
                    "gt_abs":    g_abs,
                    "pred_abs":  p_abs,
                    "gt_inter":  g_inter,
                    "pred_inter": p_inter,
                    "gt_type":   gt_type[i, :h].numpy(),
                    "pred_type": pred_type[i, :h].numpy(),
                })

    return records


# ---------------------------------------------------------------------------
# Metric computation (mirrors multi_step_eval_leave_one_out.py)
# ---------------------------------------------------------------------------

def _compute_metrics(
    records: List[Dict],
    forecast_horizon: int,
    n_total: int,
    n_eligible: int,
    context_size: int,
    dataset: str,
    model_id: str,
) -> Dict[str, Any]:
    h = forecast_horizon
    mae_cum   = np.zeros(h)
    mse_cum   = np.zeros(h)
    mae_inter = np.zeros(h)
    mse_inter = np.zeros(h)
    counts    = np.zeros(h, dtype=np.int64)

    total_sq_t, total_abs_t = 0.0, 0.0
    total_sq_i, total_abs_i = 0.0, 0.0
    total_pts = 0
    n_eval = 0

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

        for hi in range(cur_h):
            mae_cum[hi]   += float(cum_abs[hi])
            mse_cum[hi]   += float(cum_sq[hi])
            mae_inter[hi] += float(abs_inter[hi])
            mse_inter[hi] += float(d_inter[hi] ** 2)
            counts[hi]    += 1

        total_abs_t += float(abs_abs.sum())
        total_sq_t  += float((d_abs ** 2).sum())
        total_abs_i += float(abs_inter.sum())
        total_sq_i  += float((d_inter ** 2).sum())
        total_pts   += int(cur_h)

    if n_eval == 0:
        return {
            "model_id": model_id, "dataset": dataset,
            "context_size": context_size, "forecast_horizon": h,
            "n_sequences_total_test": n_total,
            "n_sequences_eligible": n_eligible,
            "n_sequences_evaluated": 0,
            "error": "No sequences evaluated — check context_size/forecast_horizon.",
        }

    return {
        "model_id":   model_id,
        "dataset":    dataset,
        "context_size":    context_size,
        "forecast_horizon": h,
        "n_sequences_total_test": n_total,
        "n_sequences_eligible":   n_eligible,
        "n_sequences_evaluated":  n_eval,
        "unk_masking": "all held-out marks → 0 (SurF-style)",
        "mae_time_per_horizon": [
            float(mae_cum[hi] / (n_eval * (hi + 1))) for hi in range(h)],
        "rmse_time_per_horizon": [
            float(np.sqrt(mse_cum[hi] / (n_eval * (hi + 1)))) for hi in range(h)],
        "mae_inter_time_per_horizon": [
            float(mae_inter[hi] / max(int(counts[hi]), 1)) for hi in range(h)],
        "rmse_inter_time_per_horizon": [
            float(np.sqrt(mse_inter[hi] / max(int(counts[hi]), 1))) for hi in range(h)],
        "counts_per_horizon": counts.astype(int).tolist(),
        "mae_abs_time":   float(total_abs_t / max(total_pts, 1)),
        "rmse_abs_time":  float(np.sqrt(total_sq_t / max(total_pts, 1))),
        "mae_inter_time": float(total_abs_i / max(total_pts, 1)),
        "rmse_inter_time": float(np.sqrt(total_sq_i / max(total_pts, 1))),
        "note": (
            "SurF-style multi-horizon LOO for EasyTPP baselines. "
            "All held-out marks masked to 0 (UNK). "
            "Type accuracy not reported — only time metrics are meaningful."
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_multistep(
    model_id: str,
    held_out: str,
    data_dir: str,
    results_dir: str,
    config_yaml_path: str,
    gpu: int,
    context_size: Optional[int],
    forecast_horizon: Optional[int],
    min_seq_len: Optional[int],
    batch_size: int,
):
    fold_dir = os.path.join(results_dir, model_id, f"fold_{held_out}")
    data_fold_dir = os.path.join(fold_dir, "data")

    if not os.path.isdir(fold_dir):
        raise RuntimeError(
            f"Fold directory not found: {fold_dir}\n"
            "Run baselines_loo_run.py for this fold first."
        )

    # Rollout settings: CLI overrides, otherwise per-dataset defaults
    ctx  = context_size     if context_size     is not None else CONTEXT_SIZE[held_out]
    hor  = forecast_horizon if forecast_horizon is not None else FORECAST_HORIZON[held_out]
    msl  = min_seq_len      if min_seq_len      is not None else MIN_SEQ_LEN[held_out]

    print(f"\n{'='*60}")
    print(f" Multi-step LOO: model={model_id}, held_out={held_out}")
    print(f" context={ctx}, horizon={hor}, min_seq_len={msl}")
    print(f"{'='*60}")

    # ── 1. Find M_total from metadata ─────────────────────────────────────
    meta_path = os.path.join(data_fold_dir, "metadata.json")
    if not os.path.isfile(meta_path):
        raise RuntimeError(
            f"metadata.json not found at {meta_path}. "
            "Run baselines_loo_run.py for this fold first."
        )
    with open(meta_path) as f:
        meta = json.load(f)
    M_total = int(meta["M_total"])
    print(f"M_total={M_total}")

    # ── 2. Locate saved model ─────────────────────────────────────────────
    model_path = _find_latest_model(fold_dir)
    print(f"Model: {model_path}")

    # ── 3. Load model config from YAML and rebuild model ──────────────────
    with open(config_yaml_path) as f:
        full_yaml = yaml.safe_load(f)

    train_exp_key = f"{model_id}_train"
    if train_exp_key not in full_yaml:
        raise KeyError(f"'{train_exp_key}' not in {config_yaml_path}")
    train_exp_cfg = full_yaml[train_exp_key]
    train_exp_cfg["trainer_config"]["gpu"] = gpu

    # Apply the same LOO patches as baselines_loo_run.py
    LOO_NUM_EXP = 50
    if "thinning" in train_exp_cfg.get("model_config", {}):
        train_exp_cfg["model_config"]["thinning"]["num_exp"] = LOO_NUM_EXP
    model_specs = train_exp_cfg.get("model_config", {}).get("model_specs")
    if model_specs is not None and "proper_marked_intensities" not in model_specs:
        model_specs["proper_marked_intensities"] = None

    # Build a minimal RunnerConfig pointing at the combined pkl so that
    # RunnerConfig.__init__ and dt_stats work without error
    train_pkl = os.path.join(data_fold_dir, "combined_train.pkl")
    dev_pkl   = os.path.join(data_fold_dir, "combined_dev.pkl")
    test_pkl  = os.path.join(data_fold_dir, "masked_test.pkl")

    from baselines_loo_run import _build_runner_config
    runner_config = _build_runner_config(
        model_id, train_exp_cfg, M_total,
        train_pkl, dev_pkl, test_pkl,
        os.path.join(fold_dir, "models_multistep"),
    )

    # Instantiate model with training-vocab dimensions and load weights
    from easy_tpp.runner.base_runner import Runner
    runner = Runner.build_from_config(runner_config, unique_model_dir=True)
    runner._load_model(model_path)
    model = runner.model
    model.eval()

    # Ensure gen_config has num_step_gen (may be absent in _train block)
    if model.gen_config is None:
        raise RuntimeError(
            f"{model_id} has no thinning config — multi-step rollout not supported."
        )

    device = model.device

    # ── 4. Load masked test sequences ────────────────────────────────────
    masked_seqs, n_total, n_eligible = _load_masked_sequences(
        data_dir, held_out, ctx, hor, msl
    )
    print(f"Test: total={n_total}, eligible={n_eligible}, using={len(masked_seqs)}")

    if not masked_seqs:
        result = {
            "model_id": model_id, "dataset": held_out,
            "context_size": ctx, "forecast_horizon": hor,
            "n_sequences_total_test": n_total, "n_sequences_eligible": 0,
            "n_sequences_evaluated": 0,
            "error": "No eligible sequences after filtering.",
        }
        out_path = os.path.join(fold_dir, "multistep_metrics.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result, indent=2))
        return result

    loader = _build_loader(masked_seqs, M_total, batch_size)

    # ── 5. Rollout ────────────────────────────────────────────────────────
    print(f"\nRunning {hor}-step rollout...")
    records = _rollout(model, loader, hor, device)
    print(f"Collected {len(records)} sequence records.")

    # ── 6. Metrics ────────────────────────────────────────────────────────
    metrics = _compute_metrics(
        records, hor, n_total, n_eligible, ctx, held_out, model_id
    )

    out_path = os.path.join(fold_dir, "multistep_metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved: {out_path}")
    print(json.dumps({
        k: metrics[k] for k in (
            "n_sequences_evaluated", "rmse_inter_time", "rmse_abs_time",
            "mae_inter_time", "mae_abs_time",
        ) if k in metrics
    }, indent=2))
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _get_args():
    p = argparse.ArgumentParser(
        description="SurF-style multi-horizon LOO eval for EasyTPP baselines."
    )
    p.add_argument("--model_id", required=True,
                   help="e.g. RMTPP, NHP, THP, AttNHP, SAHP, IntensityFree, FullyNN, ODETPP")
    p.add_argument("--held_out", required=True,
                   help="Held-out dataset name.")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--results_dir", required=True,
                   help="Root of baseline_leave_one_out/; fold dir inferred from model_id/held_out.")
    p.add_argument("--config_yaml", required=True,
                   help="Path to baselines_config_*.yaml (for model hyperparams).")
    p.add_argument("--gpu", type=int, default=0)
    # Rollout settings — defaults come from per-dataset tables above
    p.add_argument("--context_size", type=int, default=None)
    p.add_argument("--forecast_horizon", type=int, default=None)
    p.add_argument("--min_seq_len", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=32)
    return p.parse_args()


if __name__ == "__main__":
    args = _get_args()
    run_multistep(
        model_id=args.model_id,
        held_out=args.held_out,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        config_yaml_path=args.config_yaml,
        gpu=args.gpu,
        context_size=args.context_size,
        forecast_horizon=args.forecast_horizon,
        min_seq_len=args.min_seq_len,
        batch_size=args.batch_size,
    )
