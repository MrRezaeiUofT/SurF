"""
Fine-tune a jointly-pretrained EasyTPP baseline on one target dataset.

The joint pretraining runner trains with globally re-indexed marks:
local mark k in dataset d becomes k + offsets[d], and dim_process is the
sum of all per-dataset event-type counts.  Fine-tuning keeps that same global
mark space so the pretrained checkpoint can be loaded directly, then trains on
one dataset's re-indexed train/dev splits and evaluates on its re-indexed test
split.

Outputs:
    {results_dir}/{model_id}/{dataset}/
        eval_metrics.json        -- standard EasyTPP one-step metrics
        multistep_metrics.json   -- SurF-style multi-horizon rollout metrics
        finetune_metadata.json   -- checkpoint/data provenance
        models/                  -- fine-tuned EasyTPP checkpoint directory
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

from easy_tpp.config_factory.data_config import DataSpecConfig
from easy_tpp.config_factory.runner_config import RunnerConfig
from easy_tpp.preprocess.dataset import TPPDataset, get_data_loader
from easy_tpp.preprocess.event_tokenizer import EventTokenizer
from easy_tpp.runner.base_runner import Runner

import baselines_loo_prep as prep

ALL_DATASETS = prep.ALL_DATASETS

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


def _find_latest_model(model_out_dir: str) -> str:
    candidates = glob(os.path.join(model_out_dir, "*/models/saved_model"))
    if not candidates:
        raise RuntimeError(f"No saved_model found under {model_out_dir}.")
    return max(
        candidates,
        key=lambda p: os.path.basename(os.path.dirname(os.path.dirname(p))).rsplit("_", 1)[-1],
    )


def _load_pretrain_metadata(pretrain_results_dir: str, model_id: str) -> dict:
    metadata_path = os.path.join(pretrain_results_dir, model_id, "data", "metadata.json")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(
            f"Joint-pretrain metadata not found: {metadata_path}\n"
            "Run run_baselines_joint_pretrain.sh for this MODEL_ID first."
        )
    with open(metadata_path) as f:
        meta = json.load(f)
    required = {"offsets", "num_types_per_ds", "M_total"}
    missing = required - set(meta)
    if missing:
        raise KeyError(f"Missing keys in {metadata_path}: {sorted(missing)}")
    return meta


def _reindex_dataset_split(
    dataset: str,
    split: str,
    data_dir: str,
    offset: int,
    M_total: int,
    output_dir: str,
) -> str:
    raw = _load_pkl(os.path.join(data_dir, dataset, f"{split}.pkl"))
    # EasyTPP one-step training/eval predicts event i from event i-1, so
    # sequences shorter than 2 have no valid target and can break AttNHP.
    seqs = [seq for seq in raw.get(split, []) if len(seq) > 1]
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
    out = {split: reindexed, "dim_process": M_total}
    out_path = os.path.join(output_dir, f"{dataset}_{split}_global.pkl")
    _save_pkl(out, out_path)
    return out_path


def _load_pkl_to_dict(pkl_path: str, split_key: str, M_total: int) -> dict:
    raw = _load_pkl(pkl_path)
    assert int(raw["dim_process"]) == M_total, (
        f"dim_process mismatch in {pkl_path}: got {raw['dim_process']}, expected {M_total}"
    )
    seqs = raw[split_key]
    return {
        "time_seqs": [[e["time_since_start"] for e in s] for s in seqs],
        "type_seqs": [[e["type_event"] for e in s] for s in seqs],
        "time_delta_seqs": [[e["time_since_last_event"] for e in s] for s in seqs],
    }


def _build_loader(data_dict: dict, M_total: int, batch_size: int, shuffle: bool):
    specs = DataSpecConfig(
        num_event_types=M_total,
        pad_token_id=M_total,
        padding_side="right",
    )
    tokenizer = EventTokenizer(specs)
    return get_data_loader(
        TPPDataset(data_dict), "torch", tokenizer,
        batch_size=batch_size, shuffle=shuffle,
    )


def _build_runner_config(
    model_id: str,
    train_exp_cfg: dict,
    M_total: int,
    train_pkl: str,
    dev_pkl: str,
    test_pkl: str,
    output_base_dir: str,
    dataset: str,
) -> RunnerConfig:
    base_cfg_dict = dict(train_exp_cfg["base_config"])
    base_cfg_dict["model_id"] = model_id
    base_cfg_dict["stage"] = "train"
    base_cfg_dict["base_dir"] = output_base_dir
    base_cfg_dict["dataset_id"] = f"finetune_{dataset}"

    trainer_cfg_dict = dict(train_exp_cfg["trainer_config"])
    model_cfg_dict = dict(train_exp_cfg["model_config"])
    model_cfg_dict["pretrained_model_dir"] = None

    data_specs = {
        "num_event_types": M_total,
        "pad_token_id": M_total,
        "padding_side": "right",
    }

    direct_cfg = {
        "base_config": base_cfg_dict,
        "trainer_config": trainer_cfg_dict,
        "model_config": model_cfg_dict,
        "data_config": {
            "train_dir": train_pkl,
            "valid_dir": dev_pkl,
            "test_dir": test_pkl,
            "data_format": "pkl",
            "data_specs": data_specs,
        },
    }
    return RunnerConfig.parse_from_yaml_config(direct_cfg, direct_parse=True)


def _load_sequences(
    data_dir: str,
    dataset: str,
    offset: int,
    context_size: int,
    forecast_horizon: int,
    min_seq_len: int,
) -> Tuple[List[List[Dict]], int, int]:
    raw = _load_pkl(os.path.join(data_dir, dataset, "test.pkl"))
    seqs = raw.get("test", [])
    n_total = len(seqs)
    target_len = context_size + forecast_horizon
    required = max(target_len, min_seq_len)
    eligible = [s for s in seqs if len(s) >= required]
    trimmed = [
        [
            {
                "time_since_start": e["time_since_start"],
                "time_since_last_event": e["time_since_last_event"],
                "type_event": e["type_event"] + offset,
            }
            for e in s[:target_len]
        ]
        for s in eligible
    ]
    return trimmed, n_total, len(eligible)


def _build_seq_loader(seqs: List[List[Dict]], M_total: int, batch_size: int):
    return _build_loader(
        {
            "time_seqs": [[e["time_since_start"] for e in s] for s in seqs],
            "type_seqs": [[e["type_event"] for e in s] for s in seqs],
            "time_delta_seqs": [[e["time_since_last_event"] for e in s] for s in seqs],
        },
        M_total,
        batch_size,
        shuffle=False,
    )


def _rollout(model, loader, forecast_horizon: int, device) -> List[Dict]:
    model.gen_config.num_step_gen = forecast_horizon
    model.eval()
    records = []
    with torch.no_grad():
        for batch in loader:
            batch_vals = batch.to(device).values()
            time_seq, _, _, _, _ = batch_vals
            pred_dt, pred_type, gt_dt, gt_type = model.predict_multi_step_since_last_event(
                batch=batch_vals
            )
            pred_dt = pred_dt[:, -forecast_horizon:].cpu()
            pred_type = pred_type[:, -forecast_horizon:].cpu()
            gt_dt = gt_dt[:, -forecast_horizon:].cpu()
            gt_type = gt_type[:, -forecast_horizon:].cpu()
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
                    "gt_abs": g_abs,
                    "pred_abs": p_abs,
                    "gt_inter": g_inter,
                    "pred_inter": p_inter,
                    "gt_type": gt_type[i, :h].numpy().astype(np.int64),
                    "pred_type": pred_type[i, :h].numpy().astype(np.int64),
                })
    return records


def _compute_multistep_metrics(
    records: List[Dict],
    forecast_horizon: int,
    dataset_num_types: int,
    dataset_offset: int,
    n_total: int,
    n_eligible: int,
    context_size: int,
    dataset: str,
    model_id: str,
) -> Dict[str, Any]:
    h = forecast_horizon
    K = dataset_num_types
    mae_cum = np.zeros(h)
    mse_cum = np.zeros(h)
    mae_inter = np.zeros(h)
    mse_inter = np.zeros(h)
    type_correct = np.zeros(h)
    counts = np.zeros(h, dtype=np.int64)
    confusion = np.zeros((K, K), dtype=np.int64)

    total_sq_t, total_abs_t = 0.0, 0.0
    total_sq_i, total_abs_i = 0.0, 0.0
    total_type_correct = 0
    total_pts = 0
    n_eval = 0
    out_of_dataset_pred = 0

    for rec in records:
        cur_h = min(h, len(rec["gt_abs"]), len(rec["pred_abs"]))
        if cur_h <= 0:
            continue
        n_eval += 1
        d_abs = rec["pred_abs"][:cur_h] - rec["gt_abs"][:cur_h]
        d_inter = rec["pred_inter"][:cur_h] - rec["gt_inter"][:cur_h]
        abs_abs = np.abs(d_abs)
        abs_inter = np.abs(d_inter)
        gt_t = rec["gt_type"][:cur_h]
        pred_t = rec["pred_type"][:cur_h]
        correct = (gt_t == pred_t).astype(np.float64)
        cum_abs = np.cumsum(abs_abs)
        cum_sq = np.cumsum(d_abs ** 2)

        for hi in range(cur_h):
            mae_cum[hi] += float(cum_abs[hi])
            mse_cum[hi] += float(cum_sq[hi])
            mae_inter[hi] += float(abs_inter[hi])
            mse_inter[hi] += float(d_inter[hi] ** 2)
            type_correct[hi] += float(correct[hi])
            counts[hi] += 1

            g_local = int(gt_t[hi]) - dataset_offset
            p_local = int(pred_t[hi]) - dataset_offset
            if 0 <= g_local < K and 0 <= p_local < K:
                confusion[g_local, p_local] += 1
            elif 0 <= g_local < K:
                out_of_dataset_pred += 1

        total_abs_t += float(abs_abs.sum())
        total_sq_t += float((d_abs ** 2).sum())
        total_abs_i += float(abs_inter.sum())
        total_sq_i += float((d_inter ** 2).sum())
        total_type_correct += int(correct.sum())
        total_pts += int(cur_h)

    if n_eval == 0:
        return {
            "model_id": model_id,
            "dataset": dataset,
            "context_size": context_size,
            "forecast_horizon": h,
            "n_sequences_total_test": n_total,
            "n_sequences_eligible": n_eligible,
            "n_sequences_evaluated": 0,
            "error": "No sequences evaluated. Check context_size/forecast_horizon.",
        }

    per_class_support = confusion.sum(axis=1).tolist()
    per_class_correct = np.diag(confusion).tolist()
    per_class_recall = [
        float(per_class_correct[i] / per_class_support[i])
        if per_class_support[i] > 0 else 0.0
        for i in range(K)
    ]

    return {
        "model_id": model_id,
        "dataset": dataset,
        "dataset_offset": dataset_offset,
        "dataset_num_types": K,
        "context_size": context_size,
        "forecast_horizon": h,
        "n_sequences_total_test": n_total,
        "n_sequences_eligible": n_eligible,
        "n_sequences_evaluated": n_eval,
        "mae_time_per_horizon": [
            float(mae_cum[hi] / (n_eval * (hi + 1))) for hi in range(h)
        ],
        "rmse_time_per_horizon": [
            float(np.sqrt(mse_cum[hi] / (n_eval * (hi + 1)))) for hi in range(h)
        ],
        "mae_inter_time_per_horizon": [
            float(mae_inter[hi] / max(int(counts[hi]), 1)) for hi in range(h)
        ],
        "rmse_inter_time_per_horizon": [
            float(np.sqrt(mse_inter[hi] / max(int(counts[hi]), 1))) for hi in range(h)
        ],
        "type_acc_per_horizon": [
            float(type_correct[hi] / max(int(counts[hi]), 1)) for hi in range(h)
        ],
        "counts_per_horizon": counts.astype(int).tolist(),
        "mae_abs_time": float(total_abs_t / max(total_pts, 1)),
        "rmse_abs_time": float(np.sqrt(total_sq_t / max(total_pts, 1))),
        "mae_inter_time": float(total_abs_i / max(total_pts, 1)),
        "rmse_inter_time": float(np.sqrt(total_sq_i / max(total_pts, 1))),
        "type_acc": float(total_type_correct / max(total_pts, 1)),
        "type_confusion_matrix": confusion.tolist(),
        "type_confusion_axis_labels": list(range(K)),
        "type_per_class_support": per_class_support,
        "type_per_class_correct": [int(x) for x in per_class_correct],
        "type_per_class_recall": per_class_recall,
        "out_of_dataset_type_predictions": int(out_of_dataset_pred),
        "type_confusion_note": (
            "Rows=true local type, cols=predicted local type. Predictions outside "
            "the target dataset's global mark range are counted separately."
        ),
    }


def run(
    model_id: str,
    dataset: str,
    data_dir: str,
    pretrain_results_dir: str,
    results_dir: str,
    config_yaml_path: str,
    gpu: int,
    batch_size_override: Optional[int],
    eval_batch_size: int,
    max_epoch_override: Optional[int],
    context_size: Optional[int],
    forecast_horizon: Optional[int],
    min_seq_len: Optional[int],
):
    if dataset not in ALL_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Available: {ALL_DATASETS}")

    meta = _load_pretrain_metadata(pretrain_results_dir, model_id)
    offsets = meta["offsets"]
    num_types_per_ds = meta["num_types_per_ds"]
    M_total = int(meta["M_total"])
    if dataset not in offsets:
        raise KeyError(f"Dataset '{dataset}' missing from pretrain metadata offsets.")

    pretrained_model = _find_latest_model(os.path.join(pretrain_results_dir, model_id, "models"))
    dataset_offset = int(offsets[dataset])
    dataset_num_types = int(num_types_per_ds[dataset])

    out_dir = os.path.join(results_dir, model_id, dataset)
    data_out_dir = os.path.join(out_dir, "data")
    model_out_dir = os.path.join(out_dir, "models")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f" EasyTPP Finetune")
    print(f" Model      : {model_id}")
    print(f" Dataset    : {dataset}")
    print(f" Checkpoint : {pretrained_model}")
    print(f" M_total    : {M_total}, offset={dataset_offset}, local_types={dataset_num_types}")
    print(f" Results    : {out_dir}")
    print(f"{'='*60}")

    print("\n[1/5] Building re-indexed target data...")
    train_pkl = _reindex_dataset_split(dataset, "train", data_dir, dataset_offset, M_total, data_out_dir)
    dev_pkl = _reindex_dataset_split(dataset, "dev", data_dir, dataset_offset, M_total, data_out_dir)
    test_pkl = _reindex_dataset_split(dataset, "test", data_dir, dataset_offset, M_total, data_out_dir)

    with open(config_yaml_path) as f:
        full_yaml = yaml.safe_load(f)
    train_exp_key = f"{model_id}_train"
    if train_exp_key not in full_yaml:
        available = [k for k in full_yaml if not k.startswith("data") and not k.startswith("pipeline")]
        raise KeyError(f"'{train_exp_key}' not found in {config_yaml_path}. Available: {available}")
    train_exp_cfg = full_yaml[train_exp_key]

    train_exp_cfg["trainer_config"]["gpu"] = gpu
    if batch_size_override is not None:
        train_exp_cfg["trainer_config"]["batch_size"] = batch_size_override
    elif train_exp_cfg["trainer_config"].get("batch_size", 256) > 256:
        train_exp_cfg["trainer_config"]["batch_size"] = 256
    if max_epoch_override is not None:
        train_exp_cfg["trainer_config"]["max_epoch"] = max_epoch_override
    thinning_cfg = train_exp_cfg.get("model_config", {}).get("thinning")
    if isinstance(thinning_cfg, dict):
        thinning_cfg["num_exp"] = min(int(thinning_cfg.get("num_exp", 50)), 50)
    model_specs = train_exp_cfg.get("model_config", {}).get("model_specs")
    if model_specs is not None and "proper_marked_intensities" not in model_specs:
        model_specs["proper_marked_intensities"] = None

    train_batch_size = int(train_exp_cfg["trainer_config"].get("batch_size", 256))
    ctx = context_size if context_size is not None else CONTEXT_SIZE[dataset]
    hor = forecast_horizon if forecast_horizon is not None else FORECAST_HORIZON[dataset]
    msl = min_seq_len if min_seq_len is not None else MIN_SEQ_LEN[dataset]

    print("\n[2/5] Building runner and loading joint checkpoint...")
    runner_config = _build_runner_config(
        model_id, train_exp_cfg, M_total, train_pkl, dev_pkl, test_pkl, model_out_dir, dataset
    )
    runner = Runner.build_from_config(runner_config, unique_model_dir=True)
    runner._load_model(pretrained_model)

    train_loader = _build_loader(_load_pkl_to_dict(train_pkl, "train", M_total), M_total, train_batch_size, False)
    dev_loader = _build_loader(_load_pkl_to_dict(dev_pkl, "dev", M_total), M_total, train_batch_size, False)
    test_loader = _build_loader(_load_pkl_to_dict(test_pkl, "test", M_total), M_total, eval_batch_size, False)

    print(f"\n[3/5] Fine-tuning {model_id} on {dataset}...")
    runner.train(train_loader=train_loader, valid_loader=dev_loader, test_loader=None)

    best_model = runner.runner_config.base_config.specs["saved_model_dir"]
    if not os.path.exists(best_model):
        print(f"  [warn] No best checkpoint was saved at {best_model}; saving current model.")
        runner.save(best_model)
    print(f"\n  Reloading best fine-tuned model from: {best_model}")
    runner._load_model(best_model)

    print("\n[4/5] One-step evaluation...")
    try:
        one_step = runner._evaluate_model(test_loader)
        one_step_result = {
            "model_id": model_id,
            "dataset": dataset,
            "pretrained_model": pretrained_model,
            "finetuned_model": best_model,
            "M_total": M_total,
            "dataset_offset": dataset_offset,
            "dataset_num_types": dataset_num_types,
            "metrics": {
                k: (float(v) if hasattr(v, "item") else v)
                for k, v in one_step.items()
                if isinstance(v, (int, float)) or hasattr(v, "item")
            },
        }
    except Exception as e:
        print(f"  [warn] one-step eval failed for {dataset}: {e}")
        one_step_result = {"model_id": model_id, "dataset": dataset, "error": str(e)}

    eval_path = os.path.join(out_dir, "eval_metrics.json")
    with open(eval_path, "w") as f:
        json.dump(one_step_result, f, indent=2)
    print(f"  One-step metrics -> {eval_path}")

    print(f"\n[5/5] Multi-horizon rollout (context={ctx}, horizon={hor})...")
    if runner.model.gen_config is None:
        metrics = {
            "model_id": model_id,
            "dataset": dataset,
            "error": f"{model_id} has no thinning/gen config; multi-step rollout not supported.",
        }
    else:
        seqs, n_total, n_eligible = _load_sequences(data_dir, dataset, dataset_offset, ctx, hor, msl)
        print(f"  Test: total={n_total}, eligible={n_eligible}, using={len(seqs)}")
        if not seqs:
            metrics = {
                "model_id": model_id,
                "dataset": dataset,
                "context_size": ctx,
                "forecast_horizon": hor,
                "n_sequences_total_test": n_total,
                "n_sequences_eligible": 0,
                "n_sequences_evaluated": 0,
                "error": "No eligible sequences after filtering.",
            }
        else:
            rollout_loader = _build_seq_loader(seqs, M_total, eval_batch_size)
            records = _rollout(runner.model, rollout_loader, hor, runner.model.device)
            print(f"  Collected {len(records)} records.")
            metrics = _compute_multistep_metrics(
                records,
                hor,
                dataset_num_types,
                dataset_offset,
                n_total,
                n_eligible,
                ctx,
                dataset,
                model_id,
            )
            metrics["pretrained_model"] = pretrained_model
            metrics["finetuned_model"] = best_model
            metrics["M_total"] = M_total

    multistep_path = os.path.join(out_dir, "multistep_metrics.json")
    with open(multistep_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Multi-horizon metrics -> {multistep_path}")

    metadata = {
        "model_id": model_id,
        "dataset": dataset,
        "pretrain_results_dir": pretrain_results_dir,
        "pretrained_model": pretrained_model,
        "finetuned_model": best_model,
        "M_total": M_total,
        "dataset_offset": dataset_offset,
        "dataset_num_types": dataset_num_types,
        "train_batch_size": train_batch_size,
        "eval_batch_size": eval_batch_size,
        "max_epoch": int(train_exp_cfg["trainer_config"].get("max_epoch", -1)),
        "context_size": ctx,
        "forecast_horizon": hor,
        "min_seq_len": msl,
    }
    metadata_path = os.path.join(out_dir, "finetune_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata -> {metadata_path}")

    return {"one_step": one_step_result, "multistep": metrics, "metadata": metadata}


def _get_args():
    p = argparse.ArgumentParser(
        description="Fine-tune a jointly-pretrained EasyTPP baseline on one dataset."
    )
    p.add_argument("--model_id", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--pretrain_results_dir", required=True)
    p.add_argument("--results_dir", required=True)
    p.add_argument("--config_yaml", required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--max_epoch", type=int, default=None)
    p.add_argument("--context_size", type=int, default=None)
    p.add_argument("--forecast_horizon", type=int, default=None)
    p.add_argument("--min_seq_len", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = _get_args()
    run(
        model_id=args.model_id,
        dataset=args.dataset,
        data_dir=args.data_dir,
        pretrain_results_dir=args.pretrain_results_dir,
        results_dir=args.results_dir,
        config_yaml_path=args.config_yaml,
        gpu=args.gpu,
        batch_size_override=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        max_epoch_override=args.max_epoch,
        context_size=args.context_size,
        forecast_horizon=args.forecast_horizon,
        min_seq_len=args.min_seq_len,
    )
