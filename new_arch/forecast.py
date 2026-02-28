import torch
from data import EventSequence, MultiDomainTPPDataLoader
from model import SurFModel
from typing import Dict, List, Tuple
import json
import matplotlib.pyplot as plt
import numpy as np
import os
import traceback
from copy import deepcopy


def evaluate_forecasting_separately(context_seqs: List[EventSequence],
                        gt_seqs: List[EventSequence], 
                         forecasted_seqs: List[EventSequence],
                         max_horizon: int,
                         save_dir: str = 'results_forecasting',
                         filename: str = 'surf_forecasting_evaluation_separate.json'
                        ) -> Dict:
    
    total_mae_time_per_horizon = [0.0 for _ in range(max_horizon)]
    total_mse_time_per_horizon = [0.0 for _ in range(max_horizon)]
    total_type_accuracy_per_horizon = [0.0 for _ in range(max_horizon)]
    total_inter_time_mae_per_horizon = [0.0 for _ in range(max_horizon)]
    total_inter_time_mse_per_horizon = [0.0 for _ in range(max_horizon)]
    
    counts_per_horizon = [0 for _ in range(max_horizon)]
    num_sequences = 0

    for i, seq in enumerate(context_seqs):
        min_length = min(forecasted_seqs[i].length, gt_seqs[i].length, max_horizon)
        if min_length > 0:
            num_sequences += 1
            
            time_errors = torch.abs(torch.tensor(forecasted_seqs[i].times[:min_length]) - torch.tensor(gt_seqs[i].times[:min_length]))
            mse_errors = (torch.tensor(forecasted_seqs[i].times[:min_length]) - torch.tensor(gt_seqs[i].times[:min_length]))**2
            inter_time_errors = torch.abs(torch.tensor(forecasted_seqs[i].inter_times[:min_length]) - torch.tensor(gt_seqs[i].inter_times[:min_length]))
            inter_time_mse_errors = (torch.tensor(forecasted_seqs[i].inter_times[:min_length]) - torch.tensor(gt_seqs[i].inter_times[:min_length]))**2
            correct_types = torch.tensor([forecasted_seqs[i].types[j] == gt_seqs[i].types[j]
                                for j in range(min_length)], dtype=torch.float32)
            
            # Cumulative sums
            # cumsum_mae = torch.cumsum(time_errors, dim=0)
            # cumsum_mse = torch.cumsum(mse_errors, dim=0)
            # cumsum_inter_mae = torch.cumsum(inter_time_errors, dim=0)
            # cumsum_inter_mse = torch.cumsum(inter_time_mse_errors, dim=0)
            # cumsum_correct = torch.cumsum(correct_types, dim=0)
            
            for h in range(min_length):
                total_mae_time_per_horizon[h] += time_errors[h].item()
                total_mse_time_per_horizon[h] += mse_errors[h].item()
                total_type_accuracy_per_horizon[h] += correct_types[h].item()
                total_inter_time_mae_per_horizon[h] += inter_time_errors[h].item()
                total_inter_time_mse_per_horizon[h] += inter_time_mse_errors[h].item()
                counts_per_horizon[h] += 1
    
    if num_sequences == 0:
        return {}
    
    analysis_path = os.path.join(save_dir, filename)
    with open(analysis_path, 'w') as f:
        json.dump({
            'mae_time_per_horizon': [total_mae_time_per_horizon[h] / (counts_per_horizon[h]) if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
            'rmse_time_per_horizon': [(total_mse_time_per_horizon[h] / (counts_per_horizon[h])) ** 0.5 if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
            'mae_inter_time_per_horizon': [total_inter_time_mae_per_horizon[h] / (counts_per_horizon[h]) if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
            'rmse_inter_time_per_horizon': [(total_inter_time_mse_per_horizon[h] / (counts_per_horizon[h])) ** 0.5 if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
            'type_acc_per_horizon': [total_type_accuracy_per_horizon[h] / (counts_per_horizon[h]) if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
            'counts_per_horizon': counts_per_horizon,
            'n_seqs': num_sequences
        }, f, indent=4)
    
    print(f"\nForecasting evaluation (separate horizons) saved to '{analysis_path}'")



def evaluate_forecasting(context_seqs: List[EventSequence], 
                         gt_seqs: List[EventSequence],
                        forecasted_seqs: List[EventSequence],
                        save_dir: str = 'results_forecasting',
                        filename: str = 'surf_forecasting_evaluation.json'
                        ) -> Dict:
        
    total_mae_time = 0.0
    total_mse_time = 0.0
    total_lengths = 0
    total_correct_types = 0
    num_sequences = 0

    for i, seq in enumerate(context_seqs):

        min_length = min(forecasted_seqs[i].length, gt_seqs[i].length)
        if min_length > 0:
            time_errors = [abs(forecasted_seqs[i].times[j] - gt_seqs[i].times[j]) # TODO: this should be inter arrival times
                          for j in range(min_length)]
            total_mae_time += sum(time_errors) 
            total_mse_time += sum([err**2 for err in time_errors])
            total_correct_types += sum([forecasted_seqs[i].types[j] == gt_seqs[i].types[j]
                                for j in range(min_length)])
            total_lengths += min_length
        
        num_sequences += 1
    
    if num_sequences == 0:
        return {}

    analysis_path = os.path.join(save_dir, filename)

    with open(analysis_path, 'w') as f:
        json.dump({
            'mae_time': total_mae_time / total_lengths,
            'rmse_time': (total_mse_time / total_lengths) ** 0.5,
            'type_acc': total_correct_types / total_lengths,
            'n_seqs': num_sequences
        }, f, indent=4)
    print(f"\nForecasting evaluation saved to '{analysis_path}'")

    return {
        'mae_time': total_mae_time / total_lengths,
        'rmse_time': (total_mse_time / total_lengths) ** 0.5,
        'type_acc': total_correct_types / total_lengths,
        'n_seqs': num_sequences
    }

    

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


def split_sequence_for_forecasting(sequences: List[EventSequence], context_size: int) -> Tuple[EventSequence, EventSequence]:
    """Split sequence into context (observed) and forecast (to predict) portions"""
    context_seqs = []
    forecast_seqs = []
    
    for sequence in sequences:
        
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
    
    # Check if CUDA is available and set the device accordingly
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_loader =  MultiDomainTPPDataLoader(
        train_cfg['data_dir'], device, train_cfg['random_seed']
    )

    num_sequences = eval_cfg['num_sequences']
    for domain in train_cfg['domains']:
        if not data_loader.load_domain(domain):
            print(f"Problem loading domain {domain}. Exiting")
            return

    sequences = data_loader.get_domain_data(eval_cfg['dataset_name'], 'test')

    sequences = [seq for seq in sequences if seq.length >= eval_cfg['min_seq_len']]
    context_seqs, forecast_seqs = split_sequence_for_forecasting(sequences, context_size = eval_cfg['context_size'])

    for i in range(len(context_seqs)):
        context_seqs[i].types = [context_seqs[i].types[j] + data_loader.starting_type_index_per_domain[eval_cfg['dataset_name']] for j in range(len(context_seqs[i].types))]
        context_seqs[i].types = [0] + context_seqs[i].types
        context_seqs[i].times = [0.0] + context_seqs[i].times
        context_seqs[i].inter_times = [0.0] + context_seqs[i].inter_times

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
        use_conformer=train_cfg.get('use_conformer', False),
        conformer_kernel_size=train_cfg.get('conformer_kernel_size', 31),
    ).to(device)

    state_dict = torch.load(os.path.join(eval_cfg['train_path'], eval_cfg['model_name']), map_location=device)
    # state_dict = torch.load("/home/tejasb/projects/aip-rahulgk/tejasb/foundation_modeling/enhanced_surf_results_good_old/amazon/pretrained_foundation.pth", map_location=device)
    model.load_state_dict(state_dict)

    print("Number of parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))
    
    model.eval()
    horizon = eval_cfg['forecast_horizon']
    pred_forecast_seqs = model.forecast_sequence(context_seqs, horizon)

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
    
    evaluate_forecasting(context_seqs, forecast_seqs, pred_forecast_seqs,
                         save_dir=eval_cfg['eval_save_path'],
                         filename=eval_cfg['eval_json_name'])
    
    evaluate_forecasting_separately(context_seqs, forecast_seqs, pred_forecast_seqs,
                         max_horizon=eval_cfg['forecast_horizon'],
                         save_dir=eval_cfg['eval_save_path'],
                         filename=eval_cfg['eval_separate_json_name'])

    plot_forecasting_simple(eval_cfg, context_seqs, forecast_seqs, pred_forecast_seqs, num_examples=eval_cfg['forecast_times_num_examples'])

if __name__ == "__main__":

    cfg = {
        "general":{    
            "train_path": "/home/tejasb/projects/aip-rahulgk/tejasb/foundation_modeling/moe_conformer_results",

            'num_sequences': 100,
            "forecast_times_num_examples": 10
            },
        "eval_domains": {
            'amazon':
            {   
                'dataset_name': 'amazon',
                'min_seq_len': 40,
                'context_size': 30,
                'forecast_horizon': 10,
            },
            'stackoverflow':
            {
                'dataset_name': 'stackoverflow',
                'min_seq_len': 50,
                'context_size': 30,
                'forecast_horizon': 10,
            },
            'taxi':
            {
                'dataset_name': 'taxi',
                'min_seq_len': 35,
                'context_size': 25,
                'forecast_horizon': 10,
            },
            'earthquake':
            {
                'dataset_name': 'earthquake',
                'min_seq_len': 15,
                'context_size': 10,
                'forecast_horizon': 5,
            },
            'retweet':
            {
                'dataset_name': 'retweet',
                'min_seq_len': 30,
                'context_size': 20,
                'forecast_horizon': 10,
            },
        }
    }

    # first, forecast using the pretrained model
    for dataset, dataset_cfg in cfg['eval_domains'].items():
        print("\n\n==============================")
        print(f"Evaluating for pretrained model on dataset: {dataset}")

        with open(os.path.join(cfg['general']['train_path'], "config.json"), "r") as f:
            train_cfg = json.load(f)

        if dataset not in train_cfg['domains']:
            print(f"Skipping dataset {dataset} as it was not in training domains.")
            continue
        
        try:
            overrides = {
                'model_name': f'pretrained_foundation.pth',
                'forecast_analysis_plot_name': f'surf_forecasting_analysis_{dataset}.png',
                'eval_json_name': f'surf_forecasting_evaluation_{dataset}.json',
                'eval_separate_json_name': f'surf_forecasting_evaluation_separate_{dataset}.json',
                'forecast_times_plot_name': f'forecast_times_{dataset}.png',
                "predictions_name": f'surf_forecasting_predictions_{dataset}.json',
                "eval_save_path": os.path.join(cfg['general']['train_path'], 'forecasting_results', 'pretrained', dataset)
            }

            eval_cfg = deepcopy(dataset_cfg)
            eval_cfg.update(overrides)
            eval_cfg.update(cfg['general'])
            eval_cfg = {'eval_cfg': eval_cfg}
            # load json config
            
            eval_cfg.update({'train_cfg': train_cfg})
            main(eval_cfg)
        except Exception as e:
            print(f"Error evaluating on dataset {dataset}: {e}")
            traceback.print_exc()

    # # next, forecast using the fine-tuned models

    for dataset, dataset_cfg in cfg['eval_domains'].items():
        print("\n\n==============================")
        print(f"Evaluating for fine-tuned model on dataset: {dataset}")

        with open(os.path.join(cfg['general']['train_path'], "config.json"), "r") as f:
            train_cfg = json.load(f)

        if dataset not in train_cfg['domains']:
            print(f"Skipping dataset {dataset} as it was not in training domains.")
            continue
        
        try:
            overrides = {
                'model_name': f'finetuned_{dataset}.pth',
                'forecast_analysis_plot_name': f'finetuned_{dataset}.png',
                'eval_json_name': f'surf_forecasting_evaluation_finetuned_{dataset}.json',
                'eval_separate_json_name': f'surf_forecasting_evaluation_separate_finetuned_{dataset}.json',
                'forecast_times_plot_name': f'forecast_times_finetuned_{dataset}.png',
                'predictions_name': f'surf_forecasting_predictions_finetuned_{dataset}.json',
                "eval_save_path": os.path.join(cfg['general']['train_path'], 'forecasting_results', 'finetuned', dataset)
            }

            eval_cfg = deepcopy(dataset_cfg)
            eval_cfg.update(overrides)
            eval_cfg.update(cfg['general'])
            eval_cfg = {'eval_cfg': eval_cfg}
            # load json config
            
            eval_cfg.update({'train_cfg': train_cfg})
            main(eval_cfg)
        except Exception as e:
            print(f"Error evaluating on dataset {dataset}: {e}")
            traceback.print_exc()