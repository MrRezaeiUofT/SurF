import torch
from .data import EventSequence, MultiDomainTPPDataLoader
from .model import SurFModel, load_surf_state_dict_compatible
from typing import Dict, List, Tuple, Optional
import json
import matplotlib.pyplot as plt
import numpy as np
import os
import traceback
from copy import deepcopy

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf


def _time_preprocessing_from_train_cfg(train_cfg) -> Optional[dict]:
    if train_cfg is None or not hasattr(train_cfg, "get"):
        return None
    tp = train_cfg.get("time_preprocessing")
    if tp is None:
        return None
    if isinstance(tp, dict):
        return tp
    if OmegaConf.is_config(tp):
        return OmegaConf.to_container(tp, resolve=True)
    return None


def plot_type_confusion_matrix(
    cm: np.ndarray,
    axis_labels: List[int],
    save_path: str,
    title: str = "Type confusion matrix",
    normalize_rows: bool = True,
) -> None:
    """Save a heatmap of the type confusion matrix (rows=true, cols=predicted).

    axis_labels: global type indices in row/column order (same as JSON).
    If normalize_rows, each row is divided by its sum so entries show recall-like fractions.
    """
    K = int(cm.shape[0])
    if K == 0 or cm.size == 0:
        return
    _dir = os.path.dirname(os.path.abspath(save_path))
    if _dir:
        os.makedirs(_dir, exist_ok=True)

    row_sums = cm.sum(axis=1, keepdims=True)
    if normalize_rows and row_sums.sum() > 0:
        disp = cm.astype(np.float64) / np.maximum(row_sums, 1)
        fmt = ".2f"
        cbar_label = "Row-normalized (true→pred)"
    else:
        disp = cm.astype(np.float64)
        fmt = "d"
        cbar_label = "Count"

    if normalize_rows and row_sums.sum() > 0:
        vmax = 1.0
    else:
        vmax = float(disp.max()) if disp.size and disp.max() > 0 else 1.0
    fig_w = min(22, max(6.0, 0.45 * K + 4))
    fig_h = min(20, max(5.0, 0.45 * K + 3))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(disp, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=vmax if not normalize_rows else max(vmax, 1e-6))
    ax.set_title(title)
    tick_labels = [str(t) for t in axis_labels]
    ax.set_xticks(np.arange(K))
    ax.set_yticks(np.arange(K))
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=max(6, 10 - K // 5))
    ax.set_yticklabels(tick_labels, fontsize=max(6, 10 - K // 5))
    ax.set_ylabel("True type (global id)")
    ax.set_xlabel("Predicted type (global id)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)

    if normalize_rows and row_sums.sum() > 0:
        thresh = 0.35
        for i in range(K):
            for j in range(K):
                ax.text(
                    j, i, f"{disp[i, j]:{fmt}}",
                    ha="center", va="center",
                    color="white" if disp[i, j] > thresh else "black",
                    fontsize=max(5, 8 - K // 6),
                )
    else:
        mx = float(cm.max()) if cm.size else 1.0
        thresh = mx * 0.5
        for i in range(K):
            for j in range(K):
                v = int(cm[i, j])
                ax.text(
                    j, i, str(v),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=max(5, 8 - K // 6),
                )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Type confusion matrix plot saved to '{save_path}'")


def adaptive_max_forecast_dt_from_sequences(
    sequences: List[EventSequence], skip_bos: bool = True
) -> float:
    """Data-adaptive Newton clamp: max(5 * p99.9, 2 * max) over observed inter-arrivals.

    When sequences are BOS-prefixed (first inter is 0), use skip_bos=True to match the benchmark.
    """
    all_inter: List[float] = []
    for s in sequences:
        inter = s.inter_times
        if skip_bos and len(inter) > 1:
            all_inter.extend(inter[1:])
        else:
            all_inter.extend(inter)
    if not all_inter:
        return 1.0
    all_inter_sorted = sorted(all_inter)
    observed_max = all_inter_sorted[-1]
    p999 = (
        all_inter_sorted[int(len(all_inter_sorted) * 0.999)]
        if len(all_inter_sorted) > 100
        else observed_max
    )
    return float(max(p999 * 5.0, observed_max * 2.0))


def evaluate_forecasting_separately(context_seqs: List[EventSequence],
                        gt_seqs: List[EventSequence], 
                         forecasted_seqs: List[EventSequence],
                         max_horizon: int,
                         save_dir: str = 'results_forecasting',
                         filename: str = 'surf_forecasting_evaluation_separate.json',
                         class_indices: Optional[List[int]] = None,
                         plot_title_suffix: str = '',
                        ) -> Dict:

    total_mae_time_per_horizon = [0.0 for _ in range(max_horizon)]
    total_mse_time_per_horizon = [0.0 for _ in range(max_horizon)]
    total_mae_inter_per_horizon = [0.0 for _ in range(max_horizon)]
    total_mse_inter_per_horizon = [0.0 for _ in range(max_horizon)]
    total_type_accuracy_per_horizon = [0.0 for _ in range(max_horizon)]
    counts_per_horizon = [0 for _ in range(max_horizon)]
    num_sequences = 0

    K = len(class_indices) if class_indices is not None else 0
    type_to_local = {int(t): i for i, t in enumerate(class_indices)} if class_indices is not None else {}
    confusion = np.zeros((K, K), dtype=np.int64) if K > 0 else None

    for i, seq in enumerate(context_seqs):
        
        min_length = min(forecasted_seqs[i].length, gt_seqs[i].length, max_horizon)
        if min_length > 0:
            pred_times = torch.tensor(forecasted_seqs[i].times[:min_length])
            gt_times = torch.tensor(gt_seqs[i].times[:min_length])
            pred_inter = torch.tensor(forecasted_seqs[i].inter_times[:min_length])
            gt_inter = torch.tensor(gt_seqs[i].inter_times[:min_length])

            # Cumulative absolute-time metrics
            time_errors = torch.cumsum(torch.abs(pred_times - gt_times), dim=0)
            mse_errors = torch.cumsum((pred_times - gt_times)**2, dim=0)
            # Per-step inter-arrival metrics
            inter_errors = torch.abs(pred_inter - gt_inter)
            inter_mse = (pred_inter - gt_inter)**2
            correct_types = torch.tensor([forecasted_seqs[i].types[j] == gt_seqs[i].types[j]
                                for j in range(min_length)], dtype=torch.float32)
            
            for h in range(min_length):
                total_mae_time_per_horizon[h] += time_errors[h].item()
                total_mse_time_per_horizon[h] += mse_errors[h].item()
                total_mae_inter_per_horizon[h] += inter_errors[h].item()
                total_mse_inter_per_horizon[h] += inter_mse[h].item()
                total_type_accuracy_per_horizon[h] += correct_types[h].item()
                counts_per_horizon[h] += 1
                if confusion is not None:
                    g = int(gt_seqs[i].types[h])
                    p = int(forecasted_seqs[i].types[h])
                    if g in type_to_local and p in type_to_local:
                        confusion[type_to_local[g], type_to_local[p]] += 1
        
        num_sequences += 1
    
    if num_sequences == 0:
        return {}
    analysis_path = os.path.join(save_dir, filename)
    payload = {
            # For RMSE/MAE over time, keep the cumulative normalization over (h+1) steps,
            # but for counts-based quantities (inter-time and type accuracy), use
            # counts_per_horizon[h] so they reflect the actual number of predictions.
            'mae_time_per_horizon': [
                total_mae_time_per_horizon[h] / (num_sequences * (h + 1))
                for h in range(max_horizon)
            ],
            'rmse_time_per_horizon': [
                (total_mse_time_per_horizon[h] / (num_sequences * (h + 1))) ** 0.5
                for h in range(max_horizon)
            ],
            'mae_inter_time_per_horizon': [
                total_mae_inter_per_horizon[h] / max(counts_per_horizon[h], 1)
                for h in range(max_horizon)
            ],
            'rmse_inter_time_per_horizon': [
                (total_mse_inter_per_horizon[h] / max(counts_per_horizon[h], 1)) ** 0.5
                for h in range(max_horizon)
            ],
            'type_acc_per_horizon': [
                total_type_accuracy_per_horizon[h] / max(counts_per_horizon[h], 1)
                for h in range(max_horizon)
            ],
            'counts_per_horizon': counts_per_horizon,
            'n_seqs': num_sequences
    }
    if confusion is not None and K > 0:
        per_class_support = confusion.sum(axis=1).tolist()
        per_class_correct = np.diag(confusion).tolist()
        per_class_recall = [
            float(per_class_correct[ii] / per_class_support[ii]) if per_class_support[ii] > 0 else 0.0
            for ii in range(K)
        ]
        payload['type_confusion_matrix'] = confusion.tolist()
        payload['type_confusion_axis_labels_global'] = [int(x) for x in class_indices]
        payload['type_confusion_note'] = (
            'Aggregated over all forecast horizons in this eval (multi-step); rows=true, cols=predicted.'
        )
        payload['type_per_class_support'] = per_class_support
        payload['type_per_class_correct'] = [int(x) for x in per_class_correct]
        payload['type_per_class_recall'] = per_class_recall

    with open(analysis_path, 'w') as f:
        json.dump(payload, f, indent=4)
    print(f"\nForecasting evaluation (separate horizons) saved to '{analysis_path}'")

    if confusion is not None and K > 0 and confusion.sum() > 0:
        stem, ext = os.path.splitext(filename)
        if ext.lower() != ".json":
            stem = filename
        cm_path = os.path.join(save_dir, f"{stem}_type_confusion_matrix.png")
        title = f"Multi-horizon type confusion (pooled){(' — ' + plot_title_suffix) if plot_title_suffix else ''}"
        plot_type_confusion_matrix(
            confusion, [int(x) for x in class_indices], cm_path, title=title, normalize_rows=True
        )

    return payload


def evaluate_forecasting(context_seqs: List[EventSequence], 
                         gt_seqs: List[EventSequence],
                        forecasted_seqs: List[EventSequence],
                        save_dir: str = 'results_forecasting',
                        filename: str = 'surf_forecasting_evaluation.json',
                        class_indices: Optional[List[int]] = None,
                        plot_title_suffix: str = '',
                        ) -> Dict:
        
    total_mae_inter = 0.0
    total_mse_inter = 0.0
    total_mae_abs = 0.0
    total_mse_abs = 0.0
    total_lengths = 0
    total_correct_types = 0
    num_sequences = 0

    K = len(class_indices) if class_indices is not None else 0
    type_to_local = {int(t): i for i, t in enumerate(class_indices)} if class_indices is not None else {}
    confusion = np.zeros((K, K), dtype=np.int64) if K > 0 else None

    for i, seq in enumerate(context_seqs):

        min_length = min(forecasted_seqs[i].length, gt_seqs[i].length)
        if min_length > 0:
            inter_errors = [abs(forecasted_seqs[i].inter_times[j] - gt_seqs[i].inter_times[j])
                          for j in range(min_length)]
            abs_errors = [abs(forecasted_seqs[i].times[j] - gt_seqs[i].times[j])
                          for j in range(min_length)]
            total_mae_inter += sum(inter_errors)
            total_mse_inter += sum([e**2 for e in inter_errors])
            total_mae_abs += sum(abs_errors)
            total_mse_abs += sum([e**2 for e in abs_errors])
            total_correct_types += sum([forecasted_seqs[i].types[j] == gt_seqs[i].types[j]
                                for j in range(min_length)])
            total_lengths += min_length
            if confusion is not None:
                for j in range(min_length):
                    g = int(gt_seqs[i].types[j])
                    p = int(forecasted_seqs[i].types[j])
                    if g in type_to_local and p in type_to_local:
                        confusion[type_to_local[g], type_to_local[p]] += 1
        
        num_sequences += 1
    
    if num_sequences == 0:
        return {}

    analysis_path = os.path.join(save_dir, filename)

    results = {
        'mae_inter_time': total_mae_inter / total_lengths,
        'rmse_inter_time': (total_mse_inter / total_lengths) ** 0.5,
        'mae_abs_time': total_mae_abs / total_lengths,
        'rmse_abs_time': (total_mse_abs / total_lengths) ** 0.5,
        'type_acc': total_correct_types / total_lengths,
        'n_seqs': num_sequences,
        'note': (
            'End-of-sequence (or horizon-truncated) rollout vs ground-truth suffix; one-step uses '
            'deterministic Newton (z=1) for τ when forecast_one_step_deterministic is true. '
            'For EasyTPP-aligned type_acc at every position, see benchmark_*.json.'
        ),
    }

    if confusion is not None and K > 0:
        per_class_support = confusion.sum(axis=1).tolist()
        per_class_correct = np.diag(confusion).tolist()
        per_class_recall = [
            float(per_class_correct[ii] / per_class_support[ii]) if per_class_support[ii] > 0 else 0.0
            for ii in range(K)
        ]
        results['type_confusion_matrix'] = confusion.tolist()
        results['type_confusion_axis_labels_global'] = [int(x) for x in class_indices]
        results['type_per_class_support'] = per_class_support
        results['type_per_class_correct'] = [int(x) for x in per_class_correct]
        results['type_per_class_recall'] = per_class_recall

    with open(analysis_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nForecasting evaluation saved to '{analysis_path}'")

    if confusion is not None and K > 0 and confusion.sum() > 0:
        stem, ext = os.path.splitext(filename)
        if ext.lower() != ".json":
            stem = filename
        cm_path = os.path.join(save_dir, f"{stem}_type_confusion_matrix.png")
        title = f"Forecast type confusion{(' — ' + plot_title_suffix) if plot_title_suffix else ''}"
        plot_type_confusion_matrix(
            confusion, [int(x) for x in class_indices], cm_path, title=title, normalize_rows=True
        )

    return results

    

def plot_forecasting_visualization(context_seqs: List[EventSequence], 
                                   gt_seqs: List[EventSequence],
                                   forecasted_seqs: List[EventSequence],
                                   num_types: int = 3, 
                                   save_dir: str = 'results_forecasting',
                                   filename: str = 'surf_forecasting_analysis.png',
                                   types_starting_index: int = 1):
    """Visualization for forecasting task with all event types"""
    os.makedirs(save_dir, exist_ok=True)

    # print(f"TYPES: {max([context_seqs[i].types for i in range(len(context_seqs))])}, {max([gt_seqs[i].types for i in range(len(gt_seqs))])}, {max([forecasted_seqs[i].types for i in range(len(forecasted_seqs))])}")
    
    # generate unique colors for each type using hex
    spike_colors = [f'#{int(255 * i / num_types):02x}00{int(255 * (num_types - i) / num_types):02x}' for i in range(num_types)]
    
    fig = plt.figure(figsize=(28, 18))
    plt.style.use('seaborn-v0_8-whitegrid')
    gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.3)
    
    # Select representative sequences
    num_seqs = min(8, len(context_seqs))
    context_seqs = context_seqs[:num_seqs]
    for_seqs = forecasted_seqs[:num_seqs]
    gt_seqs = gt_seqs[:num_seqs]
    
    # Row 1: Context (Observed) Spike Trains
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_title('Context (Observed) Portion of Test Sequences', fontweight='bold', fontsize=16)

    for seq_idx, full_seq in enumerate(context_seqs):
        for t, spike_type in zip(full_seq.times, full_seq.types):
            ax1.scatter(t, seq_idx, c=spike_colors[spike_type-types_starting_index], s=120,
                       edgecolors='black', linewidth=1.0, zorder=3, alpha=0.85, marker='o')
        ax1.axvline(x=full_seq.T, color='red', linestyle='--', linewidth=2, alpha=0.7, ymax= (seq_idx + 1) / len(context_seqs), ymin=(seq_idx - 0.25) / len(context_seqs))

    ax1.set_xlabel('Time (s)', fontsize=13)
    ax1.set_ylabel('Sequence', fontsize=13)
    ax1.set_yticks(range(num_seqs))
    ax1.grid(True, alpha=0.3, axis='x')
    # ax1.set_xlim([0, generator.config.duration])
    # ax1.text(generator.config.duration * (1 - forecast_ratio) + 0.2, num_vis_seqs - 0.5, 
    #          'Forecast Start ►', fontsize=12, color='red', fontweight='bold')
    
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                  markerfacecolor=spike_colors[i], markersize=10, 
                                  label=f'Type {i+1}', markeredgecolor='black', markeredgewidth=1)
                      for i in range(num_types)]
    ax1.legend(handles=legend_elements, loc='upper left', ncol=num_types, 
              framealpha=0.95, fontsize=12, edgecolor='black')
    
    # Row 2: Ground Truth vs Forecasted Spike Trains
    ax2 = fig.add_subplot(gs[1, :])
    ax2.set_title('Ground Truth (circles) vs Forecasted (triangles) Spike Trains', fontweight='bold', fontsize=16)
    
    for seq_idx, full_seq in enumerate(context_seqs):
        
        # Plot context (observed) - lighter
        for t, spike_type in zip(full_seq.times, full_seq.types):
            ax2.scatter(t, seq_idx, c=spike_colors[spike_type-types_starting_index], s=100,
                       edgecolors='black', linewidth=0.8, zorder=2, alpha=0.3, marker='o')
        
        gt_seq = gt_seqs[seq_idx]
        # Plot ground truth forecast portion
        for t, spike_type in zip(gt_seq.times, gt_seq.types):
            # print(spike_type-types_starting_index, len(spike_colors), spike_type, types_starting_index)
            ax2.scatter(t, seq_idx, c=spike_colors[spike_type-types_starting_index], s=120,
                       edgecolors='black', linewidth=1.0, zorder=3, alpha=0.85, marker='o')
        
        # Plot forecasted events
        forecasted_seq = for_seqs[seq_idx]
        for t, spike_type in zip(forecasted_seq.times, forecasted_seq.types):
            ax2.scatter(t, seq_idx, s=140,
                       edgecolors='darkred', linewidth=2.0, zorder=4, alpha=0.85, marker='^')

        ax2.axvline(x=full_seq.T, color='red', linestyle='--', linewidth=2, alpha=0.7, ymax= (seq_idx + 1) / len(context_seqs), ymin=(seq_idx - 0.25) / len(context_seqs))
    
    ax2.set_xlabel('Time (s)', fontsize=13)
    ax2.set_ylabel('Sequence', fontsize=13)
    ax2.set_yticks(range(num_seqs))
    ax2.grid(True, alpha=0.3, axis='x')
    
    # Custom legend
    legend_elements_forecast = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=8,
                   label='Context (Observed)', markeredgecolor='black', markeredgewidth=0.8, alpha=0.3),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10,
                   label='Ground Truth', markeredgecolor='black', markeredgewidth=1),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='gray', markersize=11,
                   label='Model Forecast', markeredgecolor='darkred', markeredgewidth=2),
    ]
    ax2.legend(handles=legend_elements_forecast, loc='upper left', 
              framealpha=0.95, fontsize=12, edgecolor='black')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, filename), 
                dpi=300, bbox_inches='tight')
    print(f"\nForecasting visualizations saved to '{save_dir}/{filename}'")
    plt.close()


def plot_forecasting_simple(eval_cfg, context_seqs, forecast_seqs, pred_forecast_seqs, num_examples):
    # indices = np.random.randint(0, len(context_seqs) - 1, size=num_examples)
    indices = list(range(num_examples))
    # plot the first sequence's ground truth and forecasted inter arrival times
    for index in indices:
        orig_inter_arrival_times = [event['time_since_last_event'] for event in context_seqs[index].events]
        orig_times = [event['time_since_start'] for event in context_seqs[index].events]
        gt_inter_arrival_times = [event['time_since_last_event'] for event in forecast_seqs[index].events]
        gt_times = [event['time_since_start'] for event in forecast_seqs[index].events]
        gt_types = [event['type_event'] for event in forecast_seqs[index].events]
        forecast_inter_arrival_times = [event['time_since_last_event'] for event in pred_forecast_seqs[index].events]
        forecast_times = [event['time_since_start'] for event in pred_forecast_seqs[index].events]
        forecast_types = [event['type_event'] for event in pred_forecast_seqs[index].events]

        min_len = min(len(gt_times), len(forecast_times))
        gt_times = gt_times[:min_len]
        forecast_times = forecast_times[:min_len]

        plt.figure(figsize=(12, 6))
        plt.plot(range(len(gt_times) + len(orig_times)), orig_times + gt_times, label='Ground Truth', marker='o')
        plt.plot(range(len(orig_times), len(orig_times) + len(forecast_times)), forecast_times, label='Forecasted', marker='x')
        plt.xlabel('Event Index')
        plt.ylabel('Time Since Last Event')
        plt.title('Ground Truth vs Forecasted Event Times')
        plt.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(eval_cfg['eval_save_path'], f"ex_{index}_" + eval_cfg['forecast_times_plot_name']), dpi=300)


def evaluate_one_step_benchmark(
    model,
    sequences: List[EventSequence],
    valid_type_ids: List[int],
    device,
    save_dir: str,
    filename: str,
    batch_size: int = 64,
    epsilon: float = 1e-4,
    max_forecast_dt: float = None,
    force_mask_types: bool = False,
    enable_dropout_stochasticity: bool = False,
    sample_exp_z: bool = False,
    dataset_name: str = "",
) -> Dict:
    """EasyTPP-aligned one-step-ahead evaluation at every event position.

    For each sequence [BOS, e1, e2, ..., eN] of effective length L:
      - At position j (1 .. L-2), predict the inter-arrival time and event type
        of event j+1, given the causal history [BOS .. e_j].
      - Position 0 (BOS → e1) is excluded because EasyTPP never predicts
        the first real event; its first prediction is e1 → e2.
      - This matches EasyTPP's ``predict_one_step_at_every_event`` protocol.

    The predicted inter-arrival uses ``model._newton_solve`` (MoE, CSB, GLQ;
    deterministic z=1).  Type prediction is conditioned
    on the predicted inter-arrival (inference mode, no teacher forcing).

    If max_forecast_dt is None, a data-adaptive clamp of 10x the observed max
    inter-arrival time is used to prevent divergent Newton predictions from
    catastrophically inflating the RMSE.

    Metrics
    -------
    rmse_inter  : RMSE on raw inter-arrival times  → directly comparable to EasyTPP
    mae_inter   : MAE  on raw inter-arrival times
    type_acc    : fraction of correct type predictions (restricted to domain types)
    n_predictions : total number of position-level predictions evaluated
    """
    if hasattr(model, "_set_forecast_mode"):
        model._set_forecast_mode(enable_dropout_stochasticity=enable_dropout_stochasticity)
    else:
        model.eval()
        if enable_dropout_stochasticity:
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.train()
    num_model_types = int(model.type_classifier.out_features)
    requested_type_ids = [int(tid) for tid in valid_type_ids]
    valid_type_ids = [tid for tid in requested_type_ids if 0 <= tid < num_model_types]
    if len(valid_type_ids) != len(requested_type_ids):
        dropped = [tid for tid in requested_type_ids if tid < 0 or tid >= num_model_types]
        print(
            f"  [benchmark] dropping {len(dropped)} out-of-range valid_type_ids "
            f"(model num_types={num_model_types})"
        )

    K = len(valid_type_ids)
    type_to_local = {int(tid): i for i, tid in enumerate(valid_type_ids)}
    confusion = np.zeros((K, K), dtype=np.int64)

    if max_forecast_dt is None:
        max_forecast_dt = adaptive_max_forecast_dt_from_sequences(sequences, skip_bos=True)
        all_inter = []
        for s in sequences:
            all_inter.extend(s.inter_times[1:])  # skip BOS
        all_inter_sorted = sorted(all_inter) if all_inter else [1.0]
        observed_max = all_inter_sorted[-1]
        p999 = (
            all_inter_sorted[int(len(all_inter_sorted) * 0.999)]
            if len(all_inter_sorted) > 100
            else observed_max
        )
        print(f"  [benchmark] auto max_forecast_dt = {max_forecast_dt:.4f}  (p99.9={p999:.4f}, max={observed_max:.4f})")

    total_mse = 0.0
    total_mae = 0.0
    total_correct = 0
    total_domain_n = 0
    total_n = 0

    with torch.no_grad():
        for batch_start in range(0, len(sequences), batch_size):
            batch_seqs = sequences[batch_start : batch_start + batch_size]
            B = len(batch_seqs)
            lengths = torch.tensor(
                [len(s.times) for s in batch_seqs], device=device, dtype=torch.long
            )
            max_len = int(lengths.max().item())
            if max_len < 2:
                continue

            pad_abs   = torch.zeros((B, max_len, 1), device=device)
            pad_inter = torch.zeros((B, max_len, 1), device=device)
            pad_types = torch.zeros((B, max_len), dtype=torch.long, device=device)
            pad_mask  = torch.zeros((B, max_len), dtype=torch.bool, device=device)

            for i, seq in enumerate(batch_seqs):
                l = int(lengths[i].item())
                pad_abs[i, :l, 0]   = torch.tensor(seq.times,       dtype=torch.float32, device=device)
                pad_inter[i, :l, 0] = torch.tensor(seq.inter_times, dtype=torch.float32, device=device)
                pad_types[i, :l]    = torch.tensor(seq.types,       dtype=torch.long,    device=device)
                pad_mask[i, l:]     = True

            causal_mask = torch.triu(
                torch.ones((max_len, max_len), device=device), diagonal=1
            ).bool()

            # --- Encode (no target_tau → pure inference mode) ---
            type_input, int_out, rates = model.encode(
                pad_abs, pad_inter, pad_types, causal_mask, pad_mask,
                force_mask_types=force_mask_types
            )

            # --- Vectorised Newton solve (all intensity variants; same as model._newton_solve) ---
            N = max_len - 1
            variant = getattr(model, "intensity_variant", "moe")
            if variant == "moe":
                if rates is None:
                    raise TypeError("encode() returned rates=None for intensity_variant=moe")
                head_out = (int_out[:, :N, :], rates[:, :N, :])
            elif variant == "csb":
                alpha, beta, delta = int_out
                head_out = (alpha[:, :N, :], beta[:, :N, :], delta[:, :N, :])
            elif variant == "glq":
                head_out = int_out[:, :N, :]
            else:
                raise ValueError(f"evaluate_one_step_benchmark: unknown intensity_variant={variant!r}")

            if sample_exp_z:
                z = -torch.log(torch.rand(B, N, device=device).clamp(min=1e-8))
            else:
                z = torch.ones(B, N, device=device)
            dt = model._newton_solve(head_out, z, max_forecast_dt)

            # --- Type prediction conditioned on predicted dt (matches forecast_one_step) ---
            type_repr  = model.predict_types(type_input[:, :N, :], tau=dt.unsqueeze(-1))
            type_logits = model.type_classifier(type_repr)   # (B, N, num_types)

            # Mask to valid domain types
            if valid_type_ids:
                type_bias = torch.full((type_logits.shape[-1],), float('-inf'), device=device)
                valid_idx = torch.tensor(valid_type_ids, device=device, dtype=torch.long)
                type_bias[valid_idx] = 0.0
                pred_types = (type_logits + type_bias).argmax(dim=-1)   # (B, N)
            else:
                pred_types = type_logits.argmax(dim=-1)   # (B, N)

            # --- Ground truth ---
            gt_dt    = pad_inter[:, 1:, 0]   # (B, N)
            gt_types = pad_types[:, 1:]       # (B, N)

            # Valid mask: position j is valid iff j >= 1 (skip BOS) and j+1 < lengths[i].
            # Skipping j=0 aligns with EasyTPP which never predicts the first event.
            pos_idx = torch.arange(N, device=device).unsqueeze(0)    # (1, N)
            valid   = (pos_idx >= 1) & (pos_idx < (lengths - 1).unsqueeze(1))  # (B, N)

            # Time errors
            err    = (dt - gt_dt).abs()
            sq_err = (dt - gt_dt) ** 2
            total_mae += (err * valid.float()).sum().item()
            total_mse += (sq_err * valid.float()).sum().item()
            total_n   += int(valid.sum().item())

            # Type accuracy (only positions where gt is a valid domain type)
            in_domain = torch.zeros(B, N, dtype=torch.bool, device=device)
            for tid in valid_type_ids:
                in_domain |= (gt_types == tid)
            eval_mask = valid & in_domain
            total_correct  += int(((pred_types == gt_types) & eval_mask).sum().item())
            total_domain_n += int(eval_mask.sum().item())

            # Confusion matrix (global type ids → local 0..K-1 indices)
            if eval_mask.any():
                g_flat = gt_types[eval_mask].detach().cpu().numpy().ravel()
                p_flat = pred_types[eval_mask].detach().cpu().numpy().ravel()
                for g, p in zip(g_flat, p_flat):
                    g, p = int(g), int(p)
                    if g in type_to_local and p in type_to_local:
                        confusion[type_to_local[g], type_to_local[p]] += 1

    if total_n == 0:
        return {}

    per_class_support = confusion.sum(axis=1).tolist()
    per_class_correct = np.diag(confusion).tolist()
    per_class_recall = [
        float(per_class_correct[i] / per_class_support[i]) if per_class_support[i] > 0 else 0.0
        for i in range(K)
    ]

    results = {
        'rmse_inter': float((total_mse / total_n) ** 0.5),
        'mae_inter':  float(total_mae / total_n),
        'type_acc':   float(total_correct / max(total_domain_n, 1)),
        'n_predictions': total_n,
        'n_type_predictions_evaluated': int(total_domain_n),
        'type_confusion_matrix': confusion.tolist(),
        'type_confusion_axis_labels_global': [int(x) for x in valid_type_ids],
        'type_per_class_support': per_class_support,
        'type_per_class_correct': [int(x) for x in per_class_correct],
        'type_per_class_recall': per_class_recall,
        'note': (
            'EasyTPP-aligned one-step evaluation: predictions at every event position, '
            'raw inter-arrival time scale.  rmse_inter/mae_inter are directly comparable '
            'to published EasyTPP benchmark numbers.'
        ),
    }

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    with open(path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nBenchmark one-step evaluation (all positions) saved to '{path}'")

    stem, ext = os.path.splitext(filename)
    if ext.lower() != ".json":
        stem = filename
    cm_plot_name = f"{stem}_type_confusion_matrix.png"
    cm_path = os.path.join(save_dir, cm_plot_name)
    title = f"One-step type confusion ({dataset_name})" if dataset_name else "One-step type confusion"
    plot_type_confusion_matrix(
        confusion, [int(x) for x in valid_type_ids], cm_path, title=title, normalize_rows=True
    )

    return results


def evaluate_long_horizon_otd(
    gt_suffixes: List[EventSequence],
    pred_suffixes: List[EventSequence],
    pred_lens: List[int],
    num_types: int,
    type_offset: int,
    del_cost: Optional[List[float]] = None,
    trans_cost: float = 1.0,
) -> Dict:
    """Mean OTD-style distance (Mei et al. / ADiff4TPP ``test_otd``) over sequence suffixes.

    Each pair (gt, pred) should list the same number of forecast events (``time_since_start``
    on a common absolute timeline). Types must be local indices ``0 .. num_types-1`` after
    subtracting ``type_offset`` from global ids.

    Returns one mean distance per ``pred_len`` (first ``pred_len`` events of each suffix).
    """
    from .otd_utils import distance_between_event_seq

    if del_cost is None:
        del_cost = [1.0]
    results: Dict = {}
    for pl in pred_lens:
        total_d = 0.0
        n_used = 0
        for gt, pr in zip(gt_suffixes, pred_suffixes):
            L = min(gt.length, pr.length, pl)
            if L < 1:
                continue
            gt_t = [float(gt.times[j]) for j in range(L)]
            gt_y = [int(gt.types[j]) - type_offset for j in range(L)]
            pr_t = [float(pr.times[j]) for j in range(L)]
            pr_y = [int(pr.types[j]) - type_offset for j in range(L)]
            if any(y < 0 or y >= num_types for y in gt_y + pr_y):
                continue
            d, *_ = distance_between_event_seq(
                [gt_t, gt_y], [pr_t, pr_y], del_cost, trans_cost, num_types
            )
            total_d += float(d[0])
            n_used += 1
        results[f"otd_mean_pred_len_{pl}"] = total_d / max(n_used, 1)
        results[f"otd_n_seqs_pred_len_{pl}"] = n_used
    results["otd_note"] = (
        "Per-type time alignment cost (Mei NHPS / ADiff4TPP otd_utils); lower is better."
    )
    return results


def split_sequence_for_forecasting(sequences: List[EventSequence], context_size: Optional[int]=None) -> Tuple[EventSequence, EventSequence]:
    """Split sequence into context (observed) and forecast (to predict) portions"""
    context_seqs = []
    forecast_seqs = []
    
    for sequence in sequences:
        if context_size is None:
            split_idx = sequence.length - 1
        else:
            split_idx = context_size
        forecast_events = sequence.events[split_idx:]
        forecast_seq = EventSequence(forecast_events, observation_window=sequence.T)
        context_events = sequence.events[:split_idx]
        context_seq = EventSequence(context_events, observation_window=sequence.times[split_idx - 1])
        context_seqs.append(context_seq)
        forecast_seqs.append(forecast_seq)

    return context_seqs, forecast_seqs

def main(cfg):

    eval_cfg = cfg['eval_cfg']
    train_cfg = cfg['train_cfg']
    leave_one_out = bool(train_cfg.get('leave_one_out', False))
    
    # Check if CUDA is available and set the device accordingly
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_loader = MultiDomainTPPDataLoader(
        train_cfg['data_dir'],
        device,
        train_cfg['random_seed'],
        time_preprocessing=_time_preprocessing_from_train_cfg(train_cfg),
    )

    # Preserve training domain order so global type-id offsets match checkpoint training.
    domains_to_load = list(train_cfg['domains'])
    if eval_cfg['dataset_name'] not in domains_to_load:
        domains_to_load.append(eval_cfg['dataset_name'])
    for domain in domains_to_load:
        if not data_loader.load_domain(domain):
            print(f"Problem loading domain {domain}. Exiting")
            return
    

    sequences = data_loader.get_domain_data(eval_cfg['dataset_name'], 'test')

    sequences = [seq for seq in sequences if seq.length >= eval_cfg['min_seq_len']]
    context_seqs, forecast_seqs = split_sequence_for_forecasting(sequences, context_size = eval_cfg['context_size'])

    is_heldout_dataset = leave_one_out and (eval_cfg['dataset_name'] not in train_cfg['domains'])
    for i in range(len(context_seqs)):
        context_seqs[i].types = [context_seqs[i].types[j] + data_loader.starting_type_index_per_domain[eval_cfg['dataset_name']] for j in range(len(context_seqs[i].types))]
        context_seqs[i].types = [0] + context_seqs[i].types
        if is_heldout_dataset:
            # For held-out dataset forecasting in LOO mode, remove type information entirely.
            context_seqs[i].types = [0 for _ in context_seqs[i].types]
        context_seqs[i].times = [0.0] + context_seqs[i].times
        context_seqs[i].inter_times = [0.0] + context_seqs[i].inter_times
        context_seqs[i].length += 1

    model = SurFModel(
        num_types=train_cfg['num_types'],
        time_embedding_dim=train_cfg['time_embedding_dim'],
        type_embedding_dim=train_cfg['type_embedding_dim'],
        pred_net_hidden_dim=train_cfg['pred_net_hidden_dim'],
        transformer_ff_dim=train_cfg['transformer_ff_dim'],
        transformer_layers=train_cfg['transformer_layers'],
        transformer_heads=train_cfg['transformer_heads'],
        dropout=train_cfg['dropout'],
        epsilon=train_cfg.get('epsilon', 1e-4),
        num_mix_components=train_cfg.get('num_mix_components', 6),
        time_encoding=train_cfg.get('time_encoding', 'multiscale'),
        conv_kernel_size=train_cfg.get('conv_kernel_size', 31),
        use_conformer_pre_encoder=train_cfg.get('use_conformer_pre_encoder', False),
        conformer_pre_encoder_layers=train_cfg.get('conformer_pre_encoder_layers', 1),
        conformer_pre_encoder_scale=train_cfg.get('conformer_pre_encoder_scale', 1.0),
        type_refinement_layers=train_cfg.get('type_refinement_layers', 0),
        type_refinement_heads=train_cfg.get('type_refinement_heads', 4),
        intensity_variant=train_cfg.get('intensity_variant', 'moe'),
        num_csb_basis=train_cfg.get('num_csb_basis', 12),
        num_glq_points=train_cfg.get('num_glq_points', 8),
        num_glq_log_intensity_refs=train_cfg.get('num_glq_log_intensity_refs', 3),
    ).to(device)

    state_dict = torch.load(os.path.join(eval_cfg['train_path'], eval_cfg['model_name']), map_location=device)
    n_loaded, skipped, missing = load_surf_state_dict_compatible(model, state_dict)
    if skipped or missing:
        print(f"Loaded {n_loaded} params (compat mode: {len(skipped)} skipped, {len(missing)} missing)")

    print("Number of parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    
    model.eval()
    horizon = eval_cfg['forecast_horizon']
    dataset_name = eval_cfg['dataset_name']
    start_idx = data_loader.starting_type_index_per_domain[dataset_name]
    n_domain_types = data_loader.num_event_types_per_domain[dataset_name]
    requested_valid_type_ids = list(range(start_idx, start_idx + n_domain_types))
    model_num_types = int(model.type_classifier.out_features)
    valid_type_ids = [tid for tid in requested_valid_type_ids if 0 <= tid < model_num_types]
    if len(valid_type_ids) != len(requested_valid_type_ids):
        print(
            f"  [forecast] dropping {len(requested_valid_type_ids) - len(valid_type_ids)} "
            f"out-of-range type ids for dataset={dataset_name} "
            f"(requested [{start_idx}, {start_idx + n_domain_types - 1}], model num_types={model_num_types})"
        )
    max_forecast_dt_cfg = eval_cfg.get('max_forecast_dt', None)
    # Align clamp with benchmark when unset (context_seqs are BOS-prefixed).
    if (
        max_forecast_dt_cfg is None
        and eval_cfg.get('context_size') is None
        and int(eval_cfg.get('forecast_horizon', 1)) == 1
    ):
        max_forecast_dt = adaptive_max_forecast_dt_from_sequences(context_seqs, skip_bos=True)
        print(
            f"  [forecast_one_step] auto max_forecast_dt = {max_forecast_dt:.4f} "
            "(same rule as benchmark: max(5*p99.9, 2*max) on context inter-arrivals)"
        )
    else:
        max_forecast_dt = max_forecast_dt_cfg
    force_mask_types = leave_one_out and bool(train_cfg.get('leave_one_out_forecast_mask_all_types', True))
    enable_dropout_stochasticity = bool(eval_cfg.get('enable_dropout_stochasticity', False))
    sample_exp_z = bool(eval_cfg.get('sample_exp_z', False))
    if enable_dropout_stochasticity:
        print("  [forecast] MC-dropout enabled during inference")
    if sample_exp_z:
        print("  [forecast] sampling z ~ Exp(1) during inference")

    # ── Benchmark-aligned one-step evaluation (every position, raw-scale RMSE) ──────
    # Run this for the standard one_step forecast mode so results are directly
    # comparable to EasyTPP published numbers (predict_one_step_at_every_event).
    if eval_cfg['context_size'] is None and eval_cfg['forecast_horizon'] == 1:
        # Build BOS-prepended full sequences (all events, global type index)
        bos_sequences = []
        for seq in sequences:
            bos_events = [{'idx_event': 0, 'type_event': 0,
                           'time_since_start': 0.0, 'time_since_last_event': 0.0}]
            for j, ev in enumerate(seq.events):
                bos_events.append({
                    'idx_event': j + 1,
                    'type_event': ev['type_event'] + start_idx,
                    'time_since_start': ev['time_since_start'],
                    'time_since_last_event': ev['time_since_last_event'],
                })
            bos_sequences.append(EventSequence(bos_events))

        benchmark_filename = 'benchmark_' + eval_cfg['eval_json_name']
        evaluate_one_step_benchmark(
            model, bos_sequences, valid_type_ids,
            device=device,
            save_dir=eval_cfg['eval_save_path'],
            filename=benchmark_filename,
            batch_size=64,
            epsilon=train_cfg.get('epsilon', 1e-4),
            max_forecast_dt=max_forecast_dt,
            force_mask_types=force_mask_types,
            enable_dropout_stochasticity=enable_dropout_stochasticity,
            sample_exp_z=sample_exp_z,
            dataset_name=eval_cfg.get('dataset_name', ''),
        )

    if eval_cfg['context_size'] is None and eval_cfg['forecast_horizon'] == 1:
        # Deterministic z=1 Newton matches evaluate_one_step_benchmark; stochastic τ would
        # corrupt τ-conditioned type logits and deflate surf_forecasting type_acc vs benchmark_*.json.
        one_step_deterministic = eval_cfg.get('forecast_one_step_deterministic', True)
        if sample_exp_z:
            one_step_deterministic = False
        pred_forecast_seqs = model.forecast_one_step(
            context_seqs,
            max_forecast_dt,
            valid_type_ids=valid_type_ids if valid_type_ids else None,
            deterministic=one_step_deterministic,
            force_mask_types=force_mask_types,
            enable_dropout_stochasticity=enable_dropout_stochasticity,
        )
    else:
        pred_forecast_seqs = model.forecast_sequence(context_seqs, horizon,
                                                  valid_type_ids=valid_type_ids if valid_type_ids else None,
                                                  deterministic=(not sample_exp_z),
                                                  max_forecast_dt=max_forecast_dt,
                                                  force_mask_types=force_mask_types,
                                                  enable_dropout_stochasticity=enable_dropout_stochasticity)

    # for each sequence in pred_forecast_seqs and forecast_seqs, trim to the smaller length

    for i, seq in enumerate(pred_forecast_seqs):
        if seq.length > forecast_seqs[i].length:
            pred_forecast_seqs[i] = EventSequence(events = seq.events[:forecast_seqs[i].length])
        elif seq.length < forecast_seqs[i].length:
            forecast_seqs[i] = EventSequence(events = forecast_seqs[i].events[:seq.length])

    for i in range(len(forecast_seqs)):
        forecast_seqs[i].types = [forecast_seqs[i].types[j] + data_loader.starting_type_index_per_domain[eval_cfg['dataset_name']] for j in range(len(forecast_seqs[i].types))]
    
    # for each sequence, save the context, ground truth forecast, and predicted forecast to a json file
    overall_seq_dict = {}
    for i in range(len(context_seqs)):
        seq_dict = {
            'context': {
                'times': [float(t) for t in context_seqs[i].times],
                'types': [int(t) for t in context_seqs[i].types],
                'inter_times': [float(t) for t in context_seqs[i].inter_times],
            },
            'ground_truth_forecast': {
                'times': [float(t) for t in forecast_seqs[i].times],
                'types': [int(t) for t in forecast_seqs[i].types],
                'inter_times': [float(t) for t in forecast_seqs[i].inter_times],
            },
            'predicted_forecast': {
                'times': [float(t) for t in pred_forecast_seqs[i].times],
                'types': [int(t) for t in pred_forecast_seqs[i].types],
                'inter_times': [float(t) for t in pred_forecast_seqs[i].inter_times],
            }
        }
        overall_seq_dict[f'seq_{i}'] = seq_dict
    os.makedirs(eval_cfg['eval_save_path'], exist_ok=True)
    with open(os.path.join(eval_cfg['eval_save_path'], eval_cfg['predictions_name']), 'w') as f:
        json.dump(overall_seq_dict, f, indent=4)
    print(f"\nForecasting predictions saved to '{os.path.join(eval_cfg['eval_save_path'], eval_cfg['predictions_name'])}'")

    # plot_forecasting_visualization(context_seqs, forecast_seqs, pred_forecast_seqs, 
    #                                num_types=data_loader.num_event_types_per_domain[eval_cfg['dataset_name']], 
    #                                save_dir=eval_cfg['eval_save_path'],
    #                                filename=eval_cfg['forecast_analysis_plot_name'],
    #                                types_starting_index=data_loader.starting_type_index_per_domain[eval_cfg['dataset_name']])
    
    evaluate_forecasting(
        context_seqs, forecast_seqs, pred_forecast_seqs,
        save_dir=eval_cfg['eval_save_path'],
        filename=eval_cfg['eval_json_name'],
        class_indices=valid_type_ids,
        plot_title_suffix=eval_cfg.get('dataset_name', ''),
    )
    
    evaluate_forecasting_separately(
        context_seqs, forecast_seqs, pred_forecast_seqs,
        max_horizon=eval_cfg['forecast_horizon'],
        save_dir=eval_cfg['eval_save_path'],
        filename=eval_cfg['eval_separate_json_name'],
        class_indices=valid_type_ids,
        plot_title_suffix=eval_cfg.get('dataset_name', ''),
    )

    plot_forecasting_simple(eval_cfg, context_seqs, forecast_seqs, pred_forecast_seqs, num_examples=eval_cfg['forecast_times_num_examples'])

def _build_eval_cfg(
    dataset: str,
    dataset_cfg: dict,
    general_cfg: dict,
    train_path: str,
    results_subdir: str,
    model_name: str,
    output_subdir: str,
    suffix: str,
) -> dict:
    """Assemble the eval_cfg passed to main() for one (model variant, dataset) pair."""
    eval_cfg = deepcopy(dataset_cfg)
    eval_cfg.update(general_cfg)
    eval_cfg.update({
        'model_name': model_name,
        'forecast_analysis_plot_name': f'{suffix}.png',
        'eval_json_name': f'surf_forecasting_evaluation_{suffix}.json',
        'eval_separate_json_name': f'surf_forecasting_evaluation_separate_{suffix}.json',
        'forecast_times_plot_name': f'forecast_times_{suffix}.png',
        'predictions_name': f'surf_forecasting_predictions_{suffix}.json',
        'eval_save_path': os.path.join(
            train_path, 'forecasting_results', results_subdir, output_subdir, dataset
        ),
    })
    return eval_cfg


def _run_variant(
    variant_name: str,
    model_name_template: str,
    output_subdir: str,
    suffix_template: str,
    eval_domains: dict,
    general_cfg: dict,
    train_cfg: dict,
    train_path: str,
    results_subdir: str,
) -> None:
    """Evaluate one model variant across every configured dataset."""
    leave_one_out = bool(train_cfg.get('leave_one_out', False))

    for dataset, dataset_cfg in eval_domains.items():
        model_name = model_name_template.format(dataset=dataset)
        if not os.path.exists(os.path.join(train_path, model_name)):
            print(f"Skipping {variant_name} on {dataset}: {model_name} not found")
            continue
        if (dataset not in train_cfg['domains']) and (not leave_one_out):
            print(f"Skipping dataset {dataset} as it was not in training domains.")
            continue

        print("\n\n==============================")
        print(f"Evaluating for {variant_name} model on dataset: {dataset}")
        try:
            eval_cfg = _build_eval_cfg(
                dataset=dataset,
                dataset_cfg=dataset_cfg,
                general_cfg=general_cfg,
                train_path=train_path,
                results_subdir=results_subdir,
                model_name=model_name,
                output_subdir=output_subdir,
                suffix=suffix_template.format(dataset=dataset),
            )
            main({'eval_cfg': eval_cfg, 'train_cfg': deepcopy(train_cfg)})
        except Exception as e:
            print(f"Error evaluating on dataset {dataset} ({variant_name}): {e}")
            traceback.print_exc()


@hydra.main(version_base=None, config_path="../config", config_name="forecast_config")
def cli(cfg: DictConfig) -> None:
    forecast_cfg = OmegaConf.to_container(cfg, resolve=True)

    train_path_cfg = forecast_cfg.get('train_path')
    if not train_path_cfg:
        raise SystemExit(
            "Error: train_path must be provided (for example: train_path=/path/to/results)"
        )
    train_path = os.path.abspath(to_absolute_path(str(train_path_cfg)))
    if not os.path.isdir(train_path):
        raise SystemExit(f"Error: train_path is not a directory: {train_path}")

    train_config_path = os.path.join(train_path, "config.json")
    if not os.path.exists(train_config_path):
        raise SystemExit(f"Error: config.json not found in {train_path}")
    with open(train_config_path, "r") as f:
        train_cfg = json.load(f)

    # The evaluation protocol is a pure eval choice: it comes from this config only,
    # never from the training config.
    forecast_mode = str(forecast_cfg.get('forecast_mode', 'one_step'))
    eval_domains = forecast_cfg.get('eval_domains', {}).get(forecast_mode)
    if not eval_domains:
        raise SystemExit(
            f"Error: no eval_domains configured for forecast_mode='{forecast_mode}'"
        )
    results_subdir = str(forecast_cfg.get('results_subdir') or forecast_mode)
    print(f"Using forecast mode: {forecast_mode}")

    # Settings shared by every (variant, dataset) run.
    general_cfg = {
        'train_path': train_path,
        'num_sequences': int(forecast_cfg.get('num_sequences', 100)),
        'forecast_times_num_examples': int(forecast_cfg.get('forecast_times_num_examples', 10)),
        'enable_dropout_stochasticity': bool(forecast_cfg.get('enable_dropout_stochasticity', False)),
        'sample_exp_z': bool(forecast_cfg.get('sample_exp_z', False)),
        'forecast_one_step_deterministic': bool(
            forecast_cfg.get('forecast_one_step_deterministic', True)
        ),
        'max_forecast_dt': forecast_cfg.get('max_forecast_dt', None),
    }

    run_kwargs = dict(
        eval_domains=eval_domains,
        general_cfg=general_cfg,
        train_cfg=train_cfg,
        train_path=train_path,
        results_subdir=results_subdir,
    )

    # Pretrained (non-fine-tuned) foundation model.
    pretrained_cfg = forecast_cfg.get('pretrained', {})
    if bool(pretrained_cfg.get('enabled', False)):
        _run_variant(
            variant_name='pretrained',
            model_name_template=pretrained_cfg.get('model_name', 'pretrained_foundation.pth'),
            output_subdir=pretrained_cfg.get('output_subdir', 'pretrained'),
            suffix_template=pretrained_cfg.get('suffix_template', '{dataset}'),
            **run_kwargs,
        )

    # Fine-tuned variants.
    for variant in forecast_cfg.get('finetune_variants', []):
        if not bool(variant.get('enabled', True)):
            continue
        _run_variant(
            variant_name=variant['name'],
            model_name_template=variant['model_name_template'],
            output_subdir=variant['output_subdir'],
            suffix_template=variant['suffix_template'],
            **run_kwargs,
        )


if __name__ == "__main__":
    cli()