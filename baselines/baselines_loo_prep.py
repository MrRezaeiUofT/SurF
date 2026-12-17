"""
Data preparation for EasyTPP baseline leave-one-out evaluation.

For a given held-out dataset and list of training datasets:
  1. Builds a combined training pkl (train + dev) with globally re-indexed marks.
     dim_process = M_total = sum of num_event_types across all training datasets.
  2. Builds a masked held-out test pkl where all type_event values are replaced
     with 0 (SurF-style UNK masking). dim_process is set to M_total so that
     EasyTPP's dim_process assertion passes.

Usage (called from baselines_loo_run.py or directly):
    python baselines_loo_prep.py --held_out taxi --data_dir /path/to/data \
        --output_dir /path/to/fold_taxi/data
"""

import argparse
import os
import pickle

ALL_DATASETS = ["amazon", "stackoverflow", "taxi", "earthquake", "retweet", "taobao"]


def _load_pkl(path):
    with open(path, "rb") as f:
        try:
            return pickle.load(f, encoding="latin-1")
        except Exception:
            f.seek(0)
            return pickle.load(f)


def _save_pkl(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def build_combined_training_pkl(training_datasets, data_dir, output_dir):
    """
    Pool train + dev sequences from all training datasets with global mark offsets.
    Saves combined_train.pkl and combined_dev.pkl with dim_process = M_total.

    Returns:
        M_total (int), offsets (dict: dataset -> int), num_types_per_ds (dict)
    """
    offsets = {}
    num_types_per_ds = {}
    offset = 0
    for ds in training_datasets:
        train_data = _load_pkl(os.path.join(data_dir, ds, "train.pkl"))
        num_types = int(train_data["dim_process"])
        offsets[ds] = offset
        num_types_per_ds[ds] = num_types
        offset += num_types
    M_total = offset

    for split in ("train", "dev"):
        combined_seqs = []
        for ds in training_datasets:
            raw = _load_pkl(os.path.join(data_dir, ds, f"{'train' if split == 'train' else 'dev'}.pkl"))
            ds_split = "train" if split == "train" else "dev"
            seqs = raw.get(ds_split, [])
            off = offsets[ds]
            for seq in seqs:
                combined_seqs.append([
                    {
                        "time_since_start": e["time_since_start"],
                        "time_since_last_event": e["time_since_last_event"],
                        "type_event": e["type_event"] + off,
                    }
                    for e in seq
                ])
        out = {split: combined_seqs, "dim_process": M_total}
        out_path = os.path.join(output_dir, f"combined_{split}.pkl")
        _save_pkl(out, out_path)
        print(f"  Saved {out_path}  ({len(combined_seqs)} seqs, dim_process={M_total})")

    return M_total, offsets, num_types_per_ds


def build_masked_test_pkl(held_out, data_dir, output_dir, M_total):
    """
    Load the held-out test set, replace all type_event with 0 (SurF UNK masking),
    and set dim_process = M_total. Saves masked_test.pkl.
    """
    raw = _load_pkl(os.path.join(data_dir, held_out, "test.pkl"))
    seqs = raw.get("test", [])
    masked_seqs = []
    for seq in seqs:
        masked_seqs.append([
            {
                "time_since_start": e["time_since_start"],
                "time_since_last_event": e["time_since_last_event"],
                "type_event": 0,
            }
            for e in seq
        ])
    out = {"test": masked_seqs, "dim_process": M_total}
    out_path = os.path.join(output_dir, "masked_test.pkl")
    _save_pkl(out, out_path)
    print(f"  Saved {out_path}  ({len(masked_seqs)} seqs, dim_process={M_total})")
    return out_path


def prepare_fold(held_out, data_dir, output_dir):
    """Prepare all data files for one LOO fold. Returns M_total."""
    training_datasets = [ds for ds in ALL_DATASETS if ds != held_out]
    print(f"\n[prep] held_out={held_out}  training={training_datasets}")

    os.makedirs(output_dir, exist_ok=True)
    M_total, offsets, num_types_per_ds = build_combined_training_pkl(
        training_datasets, data_dir, output_dir
    )
    build_masked_test_pkl(held_out, data_dir, output_dir, M_total)

    import json
    meta = {
        "held_out": held_out,
        "training_datasets": training_datasets,
        "offsets": offsets,
        "num_types_per_ds": num_types_per_ds,
        "M_total": M_total,
    }
    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Saved {meta_path}")
    return M_total


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--held_out", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", required=True,
                   help="Directory to write combined_train.pkl, combined_dev.pkl, masked_test.pkl")
    args = p.parse_args()
    prepare_fold(args.held_out, args.data_dir, args.output_dir)
