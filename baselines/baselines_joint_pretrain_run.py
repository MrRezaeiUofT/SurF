"""
EasyTPP baseline joint pretraining: train on all 6 datasets simultaneously,
then evaluate per-dataset with both one-step and SurF-style multi-horizon metrics.

Analogous to SurF's pretraining regime: all available domains are combined into
a single training set with globally re-indexed marks (M_total = sum of all
per-dataset num_event_types), and the model learns shared temporal patterns
across domains.

After training, per-dataset evaluation is run on each dataset's test set.
For test evaluation, the test sequences use the original marks shifted by the
per-dataset global offset (so mark k in dataset d → k + offsets[d]).

SurF-style multi-horizon rollout is performed via each model's own
predict_multi_step_since_last_event(), exactly mirroring baselines_multi_horizon.py.

Results are written to:
    {results_dir}/{model_id}/
        training/eval_metrics.json    — combined-data one-step metrics
        {dataset}/eval_metrics.json   — per-dataset one-step metrics
        {dataset}/multistep_metrics.json — per-dataset multi-horizon metrics

Usage:
    python baselines_joint_pretrain_run.py \\
        --model_id RMTPP \\
        --data_dir /project/.../data \\
        --results_dir /project/.../baseline_pretrain_results \\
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

import baselines_loo_prep as prep

ALL_DATASETS = prep.ALL_DATASETS

# Per-dataset rollout settings — mirrors run_dtpp.sh and baselines_multi_horizon.py
CONTEXT_SIZE = {
    "amazon": 30, "stackoverflow": 30, "taxi": 25,
    "earthquake": 10, "retweet": 20, "taobao": 20,
}
FORECAST_HORIZON = {
    "amazon": 10, "stackoverflow": 10, "taxi": 10,
    "earthquake": 5, "retweet": 10, "taobao": 10,
}
MIN_SEQ_LEN = {
    "amazon": 40, "stackoverflow": 50, "taxi": 35,
    "earthquake": 15, "retweet": 30, "taobao": 30,
}


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _load_pkl(path: str) -> dict:
    with open(path, "rb") as f:
        try:
            return pickle.load(f, encoding="latin-1")
        except Exception:
            f.seek(0)
            return pickle.load(f)


def _save_pkl(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def build_joint_data(data_dir: str, output_dir: str) -> Tuple[int, dict, dict]:
    """
    Combine all 6 datasets into a single train/dev pkl with globally re-indexed marks.
    Returns (M_total, offsets, num_types_per_ds).
    Each dataset d's local mark k becomes k + offsets[d].
    """
    offsets = {}
    num_types_per_ds = {}
    offset = 0
    for ds in ALL_DATASETS:
        raw = _load_pkl(os.path.join(data_dir, ds, "train.pkl"))
        num_types = int(raw["dim_process"])
        offsets[ds] = offset
        num_types_per_ds[ds] = num_types
        offset += num_types
    M_total = offset

    for split in ("train", "dev", "test"):
        combined = []
        for ds in ALL_DATASETS:
            raw = _load_pkl(os.path.join(data_dir, ds, f"{split}.pkl"))
            seqs = raw.get(split, [])
            off = offsets[ds]
            for seq in seqs:
                combined.append([
                    {
                        "time_since_start": e["time_since_start"],
                        "time_since_last_event": e["time_since_last_event"],
                        "type_event": e["type_event"] + off,
                    }
                    for e in seq
                ])
        out = {split: combined, "dim_process": M_total}
        out_path = os.path.join(output_dir, f"combined_{split}.pkl")
        _save_pkl(out, out_path)
        print(f"  Saved {out_path}  ({len(combined)} seqs, dim_process={M_total})")

    # Save metadata
    meta = {
        "datasets": ALL_DATASETS,
        "offsets": offsets,
        "num_types_per_ds": num_types_per_ds,
        "M_total": M_total,
    }
    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Saved {meta_path}")

    return M_total, offsets, num_types_per_ds


def _build_test_pkl_for_dataset(
    dataset: str, data_dir: str, offset: int, M_total: int, output_dir: str
) -> str:
    """
    Load a dataset's test split, re-index marks by global offset, and save as a pkl
    with dim_process = M_total so EasyTPP's dim_process assertion passes.
    """
    raw = _load_pkl(os.path.join(data_dir, dataset, "test.pkl"))
    seqs = raw.get("test", [])
    reindexed = []
    for seq in seqs:
        reindexed.append([
            {
                "time_since_start": e["time_since_start"],
                "time_since_last_event": e["time_since_last_event"],
                "type_event": e["type_event"] + offset,
            }
            for e in seq
        ])
    out = {"test": reindexed, "dim_process": M_total}
    out_path = os.path.join(output_dir, f"test_{dataset}.pkl")
    _save_pkl(out, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Config + runner helpers
# ---------------------------------------------------------------------------

def _build_runner_config(
    model_id: str, train_exp_cfg: dict, M_total: int,
    train_pkl: str, dev_pkl: str, test_pkl: str, output_base_dir: str
) -> RunnerConfig:
    base_cfg_dict = dict(train_exp_cfg["base_config"])
    base_cfg_dict["model_id"]  = model_id
    base_cfg_dict["stage"]     = "train"
    base_cfg_dict["base_dir"]  = output_base_dir
    base_cfg_dict["dataset_id"] = "joint_all"

    trainer_cfg_dict = dict(train_exp_cfg["trainer_config"])
    model_cfg_dict   = dict(train_exp_cfg["model_config"])

    data_specs = {
        "num_event_types": M_total,
        "pad_token_id":    M_total,
        "padding_side":    "right",
    }

    direct_cfg = {
        "base_config":    base_cfg_dict,
        "trainer_config": trainer_cfg_dict,
        "model_config":   model_cfg_dict,
        "data_config": {
            "train_dir":   train_pkl,
            "valid_dir":   dev_pkl,
            "test_dir":    test_pkl,
            "data_format": "pkl",
            "data_specs":  data_specs,
        },
    }
    return RunnerConfig.parse_from_yaml_config(direct_cfg, direct_parse=True)


def _build_loader(data_dict: dict, M_total: int, batch_size: int, shuffle: bool):
    specs = DataSpecConfig(
        num_event_types=M_total,
        pad_token_id=M_total,
        padding_side="right",
    )
    tokenizer = EventTokenizer(specs)
    dataset_obj = TPPDataset(data_dict)
    return get_data_loader(dataset_obj, "torch", tokenizer,
                           batch_size=batch_size, shuffle=shuffle)


def _load_pkl_to_dict(pkl_path: str, split_key: str, M_total: int) -> dict:
    raw = _load_pkl(pkl_path)
    assert int(raw["dim_process"]) == M_total, (
        f"dim_process mismatch in {pkl_path}: got {raw['dim_process']}, expected {M_total}"
    )
    seqs = raw[split_key]
    return {
        "time_seqs":       [[e["time_since_start"]      for e in s] for s in seqs],
        "type_seqs":       [[e["type_event"]            for e in s] for s in seqs],
        "time_delta_seqs": [[e["time_since_last_event"] for e in s] for s in seqs],
    }


def _find_latest_model(model_out_dir: str) -> str:
    candidates = glob(os.path.join(model_out_dir, "*/models/saved_model"))
    if not candidates:
        raise RuntimeError(f"No saved_model found under {model_out_dir}.")
    return max(candidates, key=lambda p: os.path.basename(
        os.path.dirname(os.path.dirname(p))).rsplit("_", 1)[-1])


# ---------------------------------------------------------------------------
# Multi-horizon rollout + metrics  (mirrors baselines_multi_horizon.py)
# ---------------------------------------------------------------------------

def _load_test_sequences(
    data_dir: str, dataset: str, context_size: int, forecast_horizon: int,
    min_seq_len: int,
) -> Tuple[List[List[Dict]], int, int]:
    raw = _load_pkl(os.path.join(data_dir, dataset, "test.pkl"))
    seqs = raw.get("test", [])
    n_total = len(seqs)
    target_len = context_size + forecast_horizon
    required = max(target_len, min_seq_len)
    eligible = [s for s in seqs if len(s) >= required]
    trimmed = [
        [{"time_since_start": e["time_since_start"],
          "time_since_last_event": e["time_since_last_event"],
          "type_event": e["type_event"]}
         for e in s[:target_len]]
        for s in eligible
    ]
    return trimmed, n_total, len(eligible)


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
                    "gt_abs": g_abs, "pred_abs": p_abs,
                    "gt_inter": g_inter, "pred_inter": p_inter,
                    "gt_type": gt_type[i, :h].numpy(),
                    "pred_type": pred_type[i, :h].numpy(),
                })
    return records


def _compute_multistep_metrics(
    records: List[Dict], forecast_horizon: int,
    n_total: int, n_eligible: int, context_size: int,
    dataset: str, model_id: str,
) -> Dict[str, Any]:
    h = forecast_horizon
    mae_cum   = np.zeros(h)
    mse_cum   = np.zeros(h)
    mae_inter = np.zeros(h)
    mse_inter = np.zeros(h)
    type_correct = np.zeros(h)
    counts    = np.zeros(h, dtype=np.int64)
    total_sq_t, total_abs_t = 0.0, 0.0
    total_sq_i, total_abs_i = 0.0, 0.0
    total_type_correct = 0.0
    total_pts = 0
    n_eval = 0

    for rec in records:
        cur_h = min(h, len(rec["gt_abs"]), len(rec["pred_abs"]))
        if cur_h <= 0:
            continue
        n_eval += 1
        d_abs   = rec["pred_abs"][:cur_h] - rec["gt_abs"][:cur_h]
        d_inter = rec["pred_inter"][:cur_h] - rec["gt_inter"][:cur_h]
        abs_abs   = np.abs(d_abs)
        abs_inter = np.abs(d_inter)
        correct = (rec["pred_type"][:cur_h] == rec["gt_type"][:cur_h]).astype(np.float64)
        cum_abs = np.cumsum(abs_abs)
        cum_sq  = np.cumsum(d_abs ** 2)
        for hi in range(cur_h):
            mae_cum[hi]   += float(cum_abs[hi])
            mse_cum[hi]   += float(cum_sq[hi])
            mae_inter[hi] += float(abs_inter[hi])
            mse_inter[hi] += float(d_inter[hi] ** 2)
            type_correct[hi] += float(correct[hi])
            counts[hi]    += 1
        total_abs_t += float(abs_abs.sum())
        total_sq_t  += float((d_abs ** 2).sum())
        total_abs_i += float(abs_inter.sum())
        total_sq_i  += float((d_inter ** 2).sum())
        total_type_correct += float(correct.sum())
        total_pts   += int(cur_h)

    if n_eval == 0:
        return {
            "model_id": model_id, "dataset": dataset,
            "context_size": context_size, "forecast_horizon": h,
            "n_sequences_total_test": n_total, "n_sequences_eligible": n_eligible,
            "n_sequences_evaluated": 0,
            "error": "No sequences evaluated — check context_size/forecast_horizon.",
        }

    return {
        "model_id":   model_id, "dataset": dataset,
        "context_size": context_size, "forecast_horizon": h,
        "n_sequences_total_test": n_total, "n_sequences_eligible": n_eligible,
        "n_sequences_evaluated": n_eval,
        "mae_time_per_horizon": [
            float(mae_cum[hi] / (n_eval * (hi + 1))) for hi in range(h)],
        "rmse_time_per_horizon": [
            float(np.sqrt(mse_cum[hi] / (n_eval * (hi + 1)))) for hi in range(h)],
        "mae_inter_time_per_horizon": [
            float(mae_inter[hi] / max(int(counts[hi]), 1)) for hi in range(h)],
        "rmse_inter_time_per_horizon": [
            float(np.sqrt(mse_inter[hi] / max(int(counts[hi]), 1))) for hi in range(h)],
        "type_acc_per_horizon": [
            float(type_correct[hi] / max(int(counts[hi]), 1)) for hi in range(h)],
        "counts_per_horizon": counts.astype(int).tolist(),
        "mae_abs_time":    float(total_abs_t / max(total_pts, 1)),
        "rmse_abs_time":   float(np.sqrt(total_sq_t / max(total_pts, 1))),
        "mae_inter_time":  float(total_abs_i / max(total_pts, 1)),
        "rmse_inter_time": float(np.sqrt(total_sq_i / max(total_pts, 1))),
        "type_acc":        float(total_type_correct / max(total_pts, 1)),
    }


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run(
    model_id: str,
    data_dir: str,
    results_dir: str,
    config_yaml_path: str,
    gpu: int,
    batch_size_override: Optional[int] = None,
    max_epoch_override: Optional[int] = None,
    eval_batch_size: int = 32,
):
    model_dir    = os.path.join(results_dir, model_id)
    data_dir_out = os.path.join(model_dir, "data")
    model_out    = os.path.join(model_dir, "models")
    os.makedirs(model_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f" EasyTPP Joint Pretrain: {model_id}")
    print(f" All datasets: {ALL_DATASETS}")
    print(f" Results: {model_dir}")
    print(f"{'='*60}")

    # ── 1. Build combined joint data ─────────────────────────────────────────
    print("\n[1/4] Building joint training data...")
    M_total, offsets, num_types_per_ds = build_joint_data(data_dir, data_dir_out)
    print(f"  M_total={M_total}, offsets={offsets}")

    train_pkl = os.path.join(data_dir_out, "combined_train.pkl")
    dev_pkl   = os.path.join(data_dir_out, "combined_dev.pkl")
    test_pkl  = os.path.join(data_dir_out, "combined_test.pkl")

    # ── 2. Load model hyperparams from config YAML ───────────────────────────
    with open(config_yaml_path) as f:
        full_yaml = yaml.safe_load(f)

    train_exp_key = f"{model_id}_train"
    if train_exp_key not in full_yaml:
        available = [k for k in full_yaml if not k.startswith("data") and not k.startswith("pipeline")]
        raise KeyError(
            f"Experiment '{train_exp_key}' not found in {config_yaml_path}. "
            f"Available: {available}"
        )
    train_exp_cfg = full_yaml[train_exp_key]

    if batch_size_override is not None:
        train_exp_cfg["trainer_config"]["batch_size"] = batch_size_override
    if max_epoch_override is not None:
        train_exp_cfg["trainer_config"]["max_epoch"] = max_epoch_override
    train_exp_cfg["trainer_config"]["gpu"] = gpu

    # Cap batch_size and num_exp to fit larger M_total in GPU memory
    JOINT_BATCH_SIZE = batch_size_override if batch_size_override is not None else 256
    JOINT_NUM_EXP    = 50
    train_exp_cfg["trainer_config"]["batch_size"] = JOINT_BATCH_SIZE
    if "thinning" in train_exp_cfg.get("model_config", {}):
        train_exp_cfg["model_config"]["thinning"]["num_exp"] = JOINT_NUM_EXP

    # FullyNN fix
    model_specs = train_exp_cfg.get("model_config", {}).get("model_specs")
    if model_specs is not None and "proper_marked_intensities" not in model_specs:
        model_specs["proper_marked_intensities"] = None

    batch_size = train_exp_cfg["trainer_config"].get("batch_size", JOINT_BATCH_SIZE)

    # ── 3. Train on joint data ───────────────────────────────────────────────
    print(f"\n[2/4] Training {model_id} on all {len(ALL_DATASETS)} datasets (M_total={M_total})...")

    runner_config = _build_runner_config(
        model_id, train_exp_cfg, M_total,
        train_pkl, dev_pkl, test_pkl, model_out
    )
    runner = Runner.build_from_config(runner_config, unique_model_dir=True)

    train_dict = _load_pkl_to_dict(train_pkl, "train", M_total)
    dev_dict   = _load_pkl_to_dict(dev_pkl,   "dev",   M_total)

    raw_train_loader = _build_loader(train_dict, M_total, batch_size, shuffle=False)
    raw_valid_loader = _build_loader(dev_dict,   M_total, batch_size, shuffle=False)

    runner.train(
        train_loader=raw_train_loader,
        valid_loader=raw_valid_loader,
        test_loader=None,
    )

    best_model_dir = runner.runner_config.base_config.specs["saved_model_dir"]
    print(f"\n  Reloading best model from: {best_model_dir}")
    runner._load_model(best_model_dir)

    model_path = _find_latest_model(model_out)
    print(f"  Checkpoint: {model_path}")

    # ── 4. Per-dataset evaluation ────────────────────────────────────────────
    print(f"\n[3/4] Per-dataset one-step evaluation...")

    for dataset in ALL_DATASETS:
        ds_out_dir = os.path.join(results_dir, model_id, dataset)
        os.makedirs(ds_out_dir, exist_ok=True)

        offset = offsets[dataset]
        num_types = num_types_per_ds[dataset]

        # Re-index test sequences into global mark space
        test_pkl_ds = _build_test_pkl_for_dataset(dataset, data_dir, offset, M_total, data_dir_out)
        test_dict_ds = _load_pkl_to_dict(test_pkl_ds, "test", M_total)
        test_loader_ds = _build_loader(test_dict_ds, M_total, batch_size, shuffle=False)

        try:
            one_step = runner._evaluate_model(test_loader_ds)
            one_step_result = {
                "model_id": model_id, "dataset": dataset,
                "M_total": M_total, "dataset_offset": offset,
                "dataset_num_types": num_types,
                "metrics": {
                    k: (float(v) if hasattr(v, "item") else v)
                    for k, v in one_step.items()
                    if isinstance(v, (int, float)) or hasattr(v, "item")
                },
            }
        except Exception as e:
            print(f"  [warn] one-step eval failed for {dataset}: {e}")
            one_step_result = {"model_id": model_id, "dataset": dataset, "error": str(e)}

        one_step_path = os.path.join(ds_out_dir, "eval_metrics.json")
        with open(one_step_path, "w") as f:
            json.dump(one_step_result, f, indent=2)
        print(f"  [{dataset}] One-step metrics → {one_step_path}")

    # ── 5. Per-dataset multi-horizon evaluation ──────────────────────────────
    print(f"\n[4/4] Per-dataset multi-horizon evaluation...")

    # Rebuild runner2 with the full model architecture for weight loading
    runner_config2 = _build_runner_config(
        model_id, train_exp_cfg, M_total,
        train_pkl, dev_pkl, test_pkl,
        os.path.join(model_out + "_multistep"),
    )
    runner2 = Runner.build_from_config(runner_config2, unique_model_dir=True)
    runner2._load_model(model_path)
    model = runner2.model
    model.eval()

    if model.gen_config is None:
        print(f"[WARN] {model_id} has no thinning/gen config — skipping multi-horizon eval.")
        return

    device = model.device

    for dataset in ALL_DATASETS:
        ds_out_dir = os.path.join(results_dir, model_id, dataset)
        os.makedirs(ds_out_dir, exist_ok=True)

        ctx = CONTEXT_SIZE[dataset]
        hor = FORECAST_HORIZON[dataset]
        msl = MIN_SEQ_LEN[dataset]

        offset      = offsets[dataset]
        num_types   = num_types_per_ds[dataset]

        seqs, n_total, n_eligible = _load_test_sequences(data_dir, dataset, ctx, hor, msl)
        print(f"  [{dataset}] total={n_total}, eligible={n_eligible}, using={len(seqs)}")

        if not seqs:
            result = {
                "model_id": model_id, "dataset": dataset,
                "context_size": ctx, "forecast_horizon": hor,
                "n_sequences_total_test": n_total, "n_sequences_eligible": 0,
                "n_sequences_evaluated": 0,
                "error": "No eligible sequences after filtering.",
            }
            with open(os.path.join(ds_out_dir, "multistep_metrics.json"), "w") as f:
                json.dump(result, f, indent=2)
            continue

        # Re-index test marks to global space for the joint model
        reindexed_seqs = [
            [{"time_since_start": e["time_since_start"],
              "time_since_last_event": e["time_since_last_event"],
              "type_event": e["type_event"] + offset}
             for e in seq]
            for seq in seqs
        ]

        loader_ds = _build_loader(
            {
                "time_seqs":       [[e["time_since_start"]      for e in s] for s in reindexed_seqs],
                "type_seqs":       [[e["type_event"]            for e in s] for s in reindexed_seqs],
                "time_delta_seqs": [[e["time_since_last_event"] for e in s] for s in reindexed_seqs],
            },
            M_total, eval_batch_size, shuffle=False,
        )

        records = _rollout(model, loader_ds, hor, device)
        print(f"  [{dataset}] Collected {len(records)} records.")

        metrics = _compute_multistep_metrics(records, hor, n_total, n_eligible, ctx, dataset, model_id)

        out_path = os.path.join(ds_out_dir, "multistep_metrics.json")
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  [{dataset}] Multi-horizon metrics → {out_path}")

    print(f"\n{'='*60}")
    print(f" Joint Pretrain complete: {model_id}")
    print(f" Results: {model_dir}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _get_args():
    p = argparse.ArgumentParser(
        description="EasyTPP joint pretrain: train on all datasets, eval per-dataset."
    )
    p.add_argument("--model_id", required=True,
                   help="e.g. RMTPP, NHP, THP, AttNHP, SAHP, IntensityFree, FullyNN, ODETPP")
    p.add_argument("--data_dir", required=True,
                   help="Root data directory containing per-dataset subdirs.")
    p.add_argument("--results_dir", required=True,
                   help="Root results dir; outputs to results_dir/model_id/")
    p.add_argument("--config_yaml", required=True,
                   help="Path to baselines_config_taxi.yaml (canonical hyperparams).")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=None,
                   help="Override batch_size from config.")
    p.add_argument("--eval_batch_size", type=int, default=32,
                   help="Batch size for multi-horizon rollout (default: 32).")
    p.add_argument("--max_epoch", type=int, default=None,
                   help="Override max_epoch from config.")
    return p.parse_args()


if __name__ == "__main__":
    args = _get_args()
    run(
        model_id=args.model_id,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        config_yaml_path=args.config_yaml,
        gpu=args.gpu,
        batch_size_override=args.batch_size,
        max_epoch_override=args.max_epoch,
        eval_batch_size=args.eval_batch_size,
    )
