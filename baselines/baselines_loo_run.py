"""
EasyTPP baseline leave-one-out training and evaluation for one fold.

Trains the specified model on the 5 combined training datasets (globally
re-indexed marks, dim_process = M_total), then evaluates zero-shot on the
masked held-out test set (all marks → 0, SurF-style UNK masking).

SurF-style training masking: with probability MASK_PROB (default 0.5), all
type_event tokens in a sequence are replaced with 0 before the forward pass,
mirroring SurF's leave_one_out_train_type_mask_prob=0.5.

Usage:
    python baselines_loo_run.py \\
        --model_id RMTPP \\
        --held_out taxi \\
        --data_dir /project/.../data \\
        --results_dir /project/.../baseline_leave_one_out \\
        --config_yaml baselines_config_taxi.yaml \\
        --gpu 0

Results are written to:
    {results_dir}/{model_id}/fold_{held_out}/eval_metrics.json
"""

import argparse
import json
import os
import pickle
import sys

import torch
import yaml

# Make easy_tpp importable
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../EasyTemporalPointProcess")
))

from easy_tpp.config_factory.runner_config import RunnerConfig
from easy_tpp.config_factory.data_config import DataConfig, DataSpecConfig
from easy_tpp.preprocess.dataset import TPPDataset, get_data_loader
from easy_tpp.preprocess.event_tokenizer import EventTokenizer
from easy_tpp.runner.base_runner import Runner
from easy_tpp.utils import RunnerPhase

import baselines_loo_prep as prep

ALL_DATASETS = prep.ALL_DATASETS
MASK_PROB = 0.5  # SurF-style training-time type masking probability


# ---------------------------------------------------------------------------
# SurF-style training-time type masking wrapper
# ---------------------------------------------------------------------------

class TypeMaskedDataLoader:
    """
    Wraps an EasyTPP DataLoader and, with probability MASK_PROB per sequence,
    replaces all real type_event tokens with 0.  Mirrors SurF's
    leave_one_out_train_type_mask_prob=0.5.
    """

    def __init__(self, loader, mask_prob, pad_token_id):
        self._loader = loader
        self.mask_prob = mask_prob
        self.pad_token_id = pad_token_id

    def __iter__(self):
        for batch in self._loader:
            if self.mask_prob > 0:
                type_seqs = batch["type_seqs"].clone()
                is_real = type_seqs != self.pad_token_id
                seq_should_mask = torch.rand(type_seqs.size(0)) < self.mask_prob
                mask = seq_should_mask.unsqueeze(1) & is_real
                type_seqs[mask] = 0
                batch["type_seqs"] = type_seqs
            yield batch

    def __len__(self):
        return len(self._loader)

    @property
    def dataset(self):
        return self._loader.dataset


# ---------------------------------------------------------------------------
# Helper: build a loader from a prepared pkl file
# ---------------------------------------------------------------------------

def _load_pkl_to_dict(pkl_path, split_key, num_event_types):
    """
    Load a pkl produced by baselines_loo_prep and return a data dict compatible
    with TPPDataset.  Validates dim_process == num_event_types.
    """
    with open(pkl_path, "rb") as f:
        try:
            raw = pickle.load(f, encoding="latin-1")
        except Exception:
            f.seek(0)
            raw = pickle.load(f)

    assert raw["dim_process"] == num_event_types, (
        f"dim_process mismatch in {pkl_path}: "
        f"got {raw['dim_process']}, expected {num_event_types}"
    )
    seqs = raw[split_key]
    return {
        "time_seqs":       [[e["time_since_start"]      for e in seq] for seq in seqs],
        "type_seqs":       [[e["type_event"]            for e in seq] for seq in seqs],
        "time_delta_seqs": [[e["time_since_last_event"] for e in seq] for seq in seqs],
    }


def _build_loader(data_dict, num_event_types, batch_size, shuffle):
    specs = DataSpecConfig(
        num_event_types=num_event_types,
        pad_token_id=num_event_types,
        padding_side="right",
    )
    tokenizer = EventTokenizer(specs)
    dataset = TPPDataset(data_dict)
    return get_data_loader(dataset, "torch", tokenizer,
                           batch_size=batch_size, shuffle=shuffle)


# ---------------------------------------------------------------------------
# Config construction
# ---------------------------------------------------------------------------

def _build_runner_config(model_id, train_exp_cfg, M_total,
                          train_pkl, dev_pkl, test_pkl, output_base_dir):
    """
    Build a RunnerConfig for training from a parsed YAML experiment block.
    Points the data config at the combined pkl files so that base_runner can
    call get_dt_stats on the real data.
    """
    base_cfg_dict = dict(train_exp_cfg["base_config"])
    base_cfg_dict["model_id"] = model_id
    base_cfg_dict["stage"] = "train"
    base_cfg_dict["base_dir"] = output_base_dir
    base_cfg_dict["dataset_id"] = "joint_loo"

    trainer_cfg_dict = dict(train_exp_cfg["trainer_config"])
    model_cfg_dict   = dict(train_exp_cfg["model_config"])

    data_specs = {
        "num_event_types": M_total,
        "pad_token_id":    M_total,
        "padding_side":    "right",
    }

    direct_cfg = {
        "base_config":   base_cfg_dict,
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


# ---------------------------------------------------------------------------
# Main fold runner
# ---------------------------------------------------------------------------

def run_fold(model_id, held_out, data_dir, results_dir, config_yaml_path,
             gpu, batch_size_override=None, max_epoch_override=None):

    training_datasets = [ds for ds in ALL_DATASETS if ds != held_out]
    fold_dir      = os.path.join(results_dir, model_id, f"fold_{held_out}")
    data_fold_dir = os.path.join(fold_dir, "data")
    model_out_dir = os.path.join(fold_dir, "models")
    os.makedirs(fold_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f" LOO fold: held_out={held_out}, model={model_id}")
    print(f" training: {training_datasets}")
    print(f"{'='*60}")

    # ── 1. Prepare combined data pkls ─────────────────────────────────────
    print("\n[1/3] Preparing combined data...")
    M_total = prep.prepare_fold(held_out, data_dir, data_fold_dir)

    train_pkl = os.path.join(data_fold_dir, "combined_train.pkl")
    dev_pkl   = os.path.join(data_fold_dir, "combined_dev.pkl")
    test_pkl  = os.path.join(data_fold_dir, "masked_test.pkl")

    # ── 2. Read model hyperparams from config YAML ────────────────────────
    with open(config_yaml_path) as f:
        full_yaml = yaml.safe_load(f)

    train_exp_key = f"{model_id}_train"
    if train_exp_key not in full_yaml:
        available = [k for k in full_yaml if k != "data"]
        raise KeyError(
            f"Experiment '{train_exp_key}' not found in {config_yaml_path}. "
            f"Available: {available}"
        )
    train_exp_cfg = full_yaml[train_exp_key]

    # Apply command-line overrides
    if batch_size_override is not None:
        train_exp_cfg["trainer_config"]["batch_size"] = batch_size_override
    if max_epoch_override is not None:
        train_exp_cfg["trainer_config"]["max_epoch"] = max_epoch_override
    train_exp_cfg["trainer_config"]["gpu"] = gpu

    # The thinning sampler allocates [batch_size, seq_len, num_exp, M_total] on GPU.
    # M_total (~60-72) is much larger than any single-dataset event_num (3-22), so
    # the original num_exp=500 and batch_size=1024 from the per-dataset configs blow
    # out memory.  Cap both to values that keep peak memory under ~8 GB.
    LOO_BATCH_SIZE = 256
    LOO_NUM_EXP = 50
    if batch_size_override is None:
        train_exp_cfg["trainer_config"]["batch_size"] = LOO_BATCH_SIZE
    if "thinning" in train_exp_cfg.get("model_config", {}):
        train_exp_cfg["model_config"]["thinning"]["num_exp"] = LOO_NUM_EXP

    # FullyNN's CumulHazardFunctionNetwork does a hard dict access on
    # model_specs["proper_marked_intensities"], which is only present in the
    # _eval block of the config, not _train.  Inject it here so training works.
    model_specs = train_exp_cfg.get("model_config", {}).get("model_specs")
    if model_specs is not None and "proper_marked_intensities" not in model_specs:
        model_specs["proper_marked_intensities"] = None

    batch_size = train_exp_cfg["trainer_config"].get("batch_size", 256)

    # ── 3. Build runner (uses combined_train.pkl for dt_stats) ────────────
    print(f"\n[2/3] Building runner (M_total={M_total})...")
    runner_config = _build_runner_config(
        model_id, train_exp_cfg, M_total,
        train_pkl, dev_pkl, test_pkl, model_out_dir
    )
    # base_runner.__init__ calls get_dt_stats via its own TPPDataLoader;
    # that loader reads combined_train.pkl which has dim_process = M_total.
    runner = Runner.build_from_config(runner_config, unique_model_dir=True)

    # ── 4. Build custom data loaders ──────────────────────────────────────
    train_dict = _load_pkl_to_dict(train_pkl, "train", M_total)
    dev_dict   = _load_pkl_to_dict(dev_pkl,   "dev",   M_total)
    test_dict  = _load_pkl_to_dict(test_pkl,  "test",  M_total)

    raw_train_loader  = _build_loader(train_dict, M_total, batch_size, shuffle=False)
    raw_valid_loader  = _build_loader(dev_dict,   M_total, batch_size, shuffle=False)
    test_loader       = _build_loader(test_dict,  M_total, batch_size, shuffle=False)

    # Wrap training loader with SurF-style type masking
    masked_train_loader = TypeMaskedDataLoader(
        raw_train_loader, mask_prob=MASK_PROB, pad_token_id=M_total
    )

    # ── 5. Train ──────────────────────────────────────────────────────────
    print(f"\n[2/3] Training {model_id} on {len(training_datasets)} datasets "
          f"(M_total={M_total}, mask_prob={MASK_PROB})...")
    runner.train(
        train_loader=masked_train_loader,
        valid_loader=raw_valid_loader,
        test_loader=None,   # don't monitor held-out during training
    )

    # ── 6. Reload best checkpoint ─────────────────────────────────────────
    best_model_dir = runner.runner_config.base_config.specs["saved_model_dir"]
    print(f"\n  Reloading best model from: {best_model_dir}")
    runner._load_model(best_model_dir)

    # ── 7. Evaluate on masked held-out test set ───────────────────────────
    print(f"\n[3/3] Evaluating on masked held-out test ({held_out})...")
    eval_metrics = runner._evaluate_model(test_loader)

    # ── 8. Save results ───────────────────────────────────────────────────
    result = {
        "model_id":            model_id,
        "held_out_dataset":    held_out,
        "training_datasets":   training_datasets,
        "M_total":             M_total,
        "unk_masking":         "all held-out marks → 0 (SurF-style)",
        "train_type_mask_prob": MASK_PROB,
        "metrics": {
            k: (float(v) if hasattr(v, "item") else v)
            for k, v in eval_metrics.items()
            if isinstance(v, (int, float)) or hasattr(v, "item")
        },
    }
    out_path = os.path.join(fold_dir, "eval_metrics.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nResults saved to: {out_path}")
    print(json.dumps(result["metrics"], indent=2))
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _get_args():
    p = argparse.ArgumentParser(
        description="EasyTPP baseline LOO: train on 5 datasets, eval on 6th."
    )
    p.add_argument("--model_id", required=True,
                   help="EasyTPP model name, e.g. RMTPP, NHP, THP, AttNHP, SAHP, "
                        "IntensityFree, FullyNN, ODETPP")
    p.add_argument("--held_out", required=True,
                   help="Name of the held-out dataset.")
    p.add_argument("--data_dir", required=True,
                   help="Root data directory containing per-dataset subdirs.")
    p.add_argument("--results_dir", required=True,
                   help="Root results dir; outputs to results_dir/model_id/fold_held_out/")
    p.add_argument("--config_yaml", required=True,
                   help="Path to a baselines_config_*.yaml (used for model hyperparams).")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=None,
                   help="Override batch_size from config.")
    p.add_argument("--max_epoch", type=int, default=None,
                   help="Override max_epoch from config.")
    return p.parse_args()


if __name__ == "__main__":
    args = _get_args()
    run_fold(
        model_id=args.model_id,
        held_out=args.held_out,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        config_yaml_path=args.config_yaml,
        gpu=args.gpu,
        batch_size_override=args.batch_size,
        max_epoch_override=args.max_epoch,
    )
