import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add new_arch to path
sys.path.insert(0, 'new_arch')

from data import MultiDomainTPPDataLoader
from model import SurFModel
from trainer import SurFTrainer

# Simple config wrapper to mimic DictConfig
class SimpleConfig:
    def __init__(self, d):
        for k, v in d.items():
            if isinstance(v, dict):
                setattr(self, k, SimpleConfig(v))
            else:
                setattr(self, k, v)

# Configuration
config = {
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'random_seed': 42,
    'results_dir': './results/synthetic_pretrain_finetune',
    
    # Model architecture
    'time_embedding_dim': 64,
    'type_embedding_dim': 64,
    'pred_net_hidden_dim': 128,
    'transformer_ff_dim': 256,
    'transformer_layers': 4,
    'transformer_heads': 4,
    'dropout': 0.1,
    'epsilon': 1e-4,
    
    # Training
    'pretrain_epochs': 30,
    'finetune_epochs': 20,
    'batch_size': 32,
    'pretrain_lr': 1e-3,
    'finetune_lr': 5e-4,
    'pretrain_patience': 10,
    'finetune_patience': 5,
    'pretrain_early_stopping_min_epochs': 10,
    'perform_early_stopping': False,
    'mask_prob': 0.15,
    
    # Loss configuration
    'loss_type': 'mle',
    'lambda_func_form': 'linear',
    'forecast_loss_weight': 1.0,
    'type_loss_weight': 1.0,
    'variance_loss_weight': 0.1,
    'weight_decay': 1e-4,
    
    # Long horizon (disabled for simplicity)
    'long_horizon': {
        'perform_long_horizon_loss': False,
        'split': 5,
        'restart_window': 10
    },
    
    # Domains
    'domains': [
        {
            'domain_name': 'periodic',
            'pattern_type': 'periodic',
            'num_sequences': 500,
            'num_event_types': 3,
            'duration': 10.0
        },
        {
            'domain_name': 'bursty',
            'pattern_type': 'bursty',
            'num_sequences': 500,
            'num_event_types': 3,
            'duration': 10.0
        },
        {
            'domain_name': 'decay',
            'pattern_type': 'decay',
            'num_sequences': 500,
            'num_event_types': 3,
            'duration': 10.0
        }
    ]
}

# Set seeds
torch.manual_seed(config['random_seed'])
np.random.seed(config['random_seed'])

# Create results directory
os.makedirs(config['results_dir'], exist_ok=True)

print("="*80)
print("PRETRAIN AND FINETUNE ON SYNTHETIC PATTERNS")
print("="*80)

# Load data
loader = MultiDomainTPPDataLoader(device=config['device'], random_seed=config['random_seed'])

loaded_domains = []
for domain_cfg in config['domains']:
    cfg_obj = SimpleConfig(domain_cfg)
    if loader.load_domain_synthetic(cfg_obj):
        loaded_domains.append(domain_cfg['domain_name'])

print(f"\nLoaded {len(loaded_domains)} domains: {', '.join(loaded_domains)}")

# Initialize model
model = SurFModel(
    num_types=loader.max_event_types + 1,
    time_embedding_dim=config['time_embedding_dim'],
    type_embedding_dim=config['type_embedding_dim'],
    pred_net_hidden_dim=config['pred_net_hidden_dim'],
    transformer_ff_dim=config['transformer_ff_dim'],
    transformer_layers=config['transformer_layers'],
    transformer_heads=config['transformer_heads'],
    dropout=config['dropout'],
    epsilon=config['epsilon']
)

print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

# Initialize trainer
trainer = SurFTrainer(model, loader, config['device'], config)

# Pretrain
print("\n" + "="*80)
print("PRETRAINING")
print("="*80)
trainer.pretrain(
    config['pretrain_epochs'],
    config['batch_size'],
    config['pretrain_lr'],
    config['pretrain_patience'],
    config['pretrain_early_stopping_min_epochs'],
    perform_early_stopping=config['perform_early_stopping']
)

# Evaluate pretrained model
pretrain_path = os.path.join(config['results_dir'], 'pretrained_foundation.pth')
model.load_state_dict(torch.load(pretrain_path, map_location=config['device']))

print("\n" + "="*80)
print("PRETRAINED MODEL EVALUATION")
print("="*80)

pretrain_results = {}
for domain_name in loaded_domains:
    metrics = trainer.evaluate([domain_name], 'test', config['batch_size'])
    pretrain_results[domain_name] = metrics
    print(f"{domain_name:>10}: RMSE={metrics['time_rmse']:.4f}, MAE={metrics['time_mae']:.4f}, Acc={metrics['type_accuracy']:.4f}")

# Finetune on each domain
print("\n" + "="*80)
print("FINETUNING")
print("="*80)

finetune_results = {}
for domain_name in loaded_domains:
    print(f"\n--- Finetuning on {domain_name} ---")
    
    # Create fresh model and load pretrained weights
    finetune_model = SurFModel(
        num_types=loader.max_event_types + 1,
        time_embedding_dim=config['time_embedding_dim'],
        type_embedding_dim=config['type_embedding_dim'],
        pred_net_hidden_dim=config['pred_net_hidden_dim'],
        transformer_ff_dim=config['transformer_ff_dim'],
        transformer_layers=config['transformer_layers'],
        transformer_heads=config['transformer_heads'],
        dropout=config['dropout'],
        epsilon=config['epsilon']
    )
    finetune_model.load_state_dict(torch.load(pretrain_path, map_location=config['device']))
    
    finetune_trainer = SurFTrainer(finetune_model, loader, config['device'], config)
    
    # Finetune
    finetune_trainer.finetune_on_domain(
        domain_name,
        config['finetune_epochs'],
        config['batch_size'],
        config['finetune_lr'],
        config['finetune_patience']
    )
    
    # Load best finetuned model
    finetuned_path = os.path.join(config['results_dir'], f'finetuned_{domain_name}.pth')
    finetune_model.load_state_dict(torch.load(finetuned_path, map_location=config['device']))
    
    # Evaluate
    metrics = finetune_trainer.evaluate([domain_name], 'test', config['batch_size'])
    finetune_results[domain_name] = metrics
    
    print(f"\nResults for {domain_name}:")
    print(f"  Pretrained - RMSE: {pretrain_results[domain_name]['time_rmse']:.4f}, MAE: {pretrain_results[domain_name]['time_mae']:.4f}")
    print(f"  Finetuned  - RMSE: {metrics['time_rmse']:.4f}, MAE: {metrics['time_mae']:.4f}")
    improvement = ((pretrain_results[domain_name]['time_rmse'] - metrics['time_rmse']) / pretrain_results[domain_name]['time_rmse']) * 100
    print(f"  Improvement: {improvement:.2f}%")

# Generate predictions and plots
print("\n" + "="*80)
print("GENERATING PREDICTION PLOTS")
print("="*80)

def predict_sequence(model, loader, sequence, device):
    """Generate predictions for a sequence"""
    model.eval()
    
    # Prepare data
    event_times = torch.zeros(1, loader.max_seq_length + 1, device=device)
    inter_event_times = torch.zeros(1, loader.max_seq_length + 1, device=device)
    event_types = torch.zeros(1, loader.max_seq_length + 1, dtype=torch.long, device=device)
    
    # Fill in actual events
    seq_len = min(len(sequence.times), loader.max_seq_length)
    event_times[0, :seq_len] = torch.tensor(sequence.times[:seq_len], device=device)
    event_types[0, :seq_len] = torch.tensor(sequence.types[:seq_len], device=device)
    
    # Compute inter-event times
    for i in range(1, seq_len):
        inter_event_times[0, i] = event_times[0, i] - event_times[0, i-1]
    
    # Create masks
    causal_mask = torch.triu(torch.ones((loader.max_seq_length + 1, loader.max_seq_length + 1), device=device), diagonal=1).bool()
    eos_mask = torch.zeros(1, loader.max_seq_length + 1, dtype=torch.bool, device=device)
    eos_mask[0, seq_len:] = True
    
    with torch.no_grad():
        type_logits, intensity = model(
            event_times.unsqueeze(-1),
            inter_event_times.unsqueeze(-1),
            event_types,
            causal_mask,
            eos_mask
        )
    
    # Extract predictions
    intensity = intensity.squeeze(-1).clamp(min=1e-4)
    predicted_types = type_logits.argmax(dim=-1)
    
    # Generate predicted times using intensity
    pred_times = []
    for i in range(seq_len - 1):
        rate = intensity[0, i+1].item()
        u = np.random.rand()
        z = -np.log(u)
        dt = z / max(rate, 1e-4)
        pred_time = event_times[0, i].item() + dt
        pred_times.append(pred_time)
    
    return {
        'true_times': sequence.times[:seq_len],
        'true_types': sequence.types[:seq_len],
        'pred_times': pred_times,
        'pred_types': predicted_types[0, 1:seq_len].cpu().numpy(),
        'intensity': intensity[0, :seq_len].cpu().numpy()
    }

# Plot predictions for each domain
for domain_name in loaded_domains:
    print(f"\nPlotting predictions for {domain_name}...")
    
    # Get test sequences
    test_data = loader.get_domain_data(domain_name, 'test')
    
    # Select 3 sequences to plot
    num_plots = min(3, len(test_data))
    
    fig, axes = plt.subplots(num_plots, 2, figsize=(16, 4*num_plots))
    if num_plots == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_plots):
        sequence = test_data[idx]
        
        # Pretrained predictions
        model.load_state_dict(torch.load(pretrain_path, map_location=config['device']))
        pretrain_pred = predict_sequence(model, loader, sequence, config['device'])
        
        # Finetuned predictions
        finetuned_path = os.path.join(config['results_dir'], f'finetuned_{domain_name}.pth')
        model.load_state_dict(torch.load(finetuned_path, map_location=config['device']))
        finetune_pred = predict_sequence(model, loader, sequence, config['device'])
        
        # Plot pretrained
        ax = axes[idx, 0]
        true_times = pretrain_pred['true_times']
        true_types = pretrain_pred['true_types']
        pred_times = pretrain_pred['pred_times']
        
        # Plot ground truth events
        for i, (t, typ) in enumerate(zip(true_times, true_types)):
            ax.scatter(t, typ, c='blue', s=100, alpha=0.7, marker='o', label='Ground Truth' if i == 0 else '')
        
        # Plot predicted events
        for i, (t, typ) in enumerate(zip(pred_times, pretrain_pred['pred_types'])):
            ax.scatter(t, typ, c='red', s=50, alpha=0.5, marker='x', label='Predicted' if i == 0 else '')
        
        # Connect predictions to ground truth
        for i in range(min(len(pred_times), len(true_times)-1)):
            ax.plot([true_times[i], pred_times[i]], [true_types[i], pretrain_pred['pred_types'][i]], 
                   'gray', alpha=0.3, linestyle='--', linewidth=0.5)
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Event Type')
        ax.set_title(f'{domain_name} - Pretrained (Seq {idx+1})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot finetuned
        ax = axes[idx, 1]
        true_times = finetune_pred['true_times']
        true_types = finetune_pred['true_types']
        pred_times = finetune_pred['pred_times']
        
        # Plot ground truth events
        for i, (t, typ) in enumerate(zip(true_times, true_types)):
            ax.scatter(t, typ, c='blue', s=100, alpha=0.7, marker='o', label='Ground Truth' if i == 0 else '')
        
        # Plot predicted events
        for i, (t, typ) in enumerate(zip(pred_times, finetune_pred['pred_types'])):
            ax.scatter(t, typ, c='green', s=50, alpha=0.5, marker='x', label='Predicted' if i == 0 else '')
        
        # Connect predictions to ground truth
        for i in range(min(len(pred_times), len(true_times)-1)):
            ax.plot([true_times[i], pred_times[i]], [true_types[i], finetune_pred['pred_types'][i]], 
                   'gray', alpha=0.3, linestyle='--', linewidth=0.5)
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Event Type')
        ax.set_title(f'{domain_name} - Finetuned (Seq {idx+1})')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(config['results_dir'], f'{domain_name}_predictions.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {plot_path}")
    plt.close()

# Create summary comparison plot
print("\nCreating summary comparison plot...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

metrics_to_plot = ['time_rmse', 'time_mae', 'type_accuracy']
titles = ['Time RMSE', 'Time MAE', 'Type Accuracy']

for idx, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
    ax = axes[idx]
    
    pretrain_vals = [pretrain_results[d][metric] for d in loaded_domains]
    finetune_vals = [finetune_results[d][metric] for d in loaded_domains]
    
    x = np.arange(len(loaded_domains))
    width = 0.35
    
    ax.bar(x - width/2, pretrain_vals, width, label='Pretrained', alpha=0.8, color='red')
    ax.bar(x + width/2, finetune_vals, width, label='Finetuned', alpha=0.8, color='green')
    
    ax.set_xlabel('Domain')
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(loaded_domains, rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
summary_path = os.path.join(config['results_dir'], 'summary_comparison.png')
plt.savefig(summary_path, dpi=150, bbox_inches='tight')
print(f"Saved: {summary_path}")
plt.close()

print("\n" + "="*80)
print("COMPLETE!")
print("="*80)
print(f"\nResults saved to: {config['results_dir']}")
print("\nFiles generated:")
print(f"  - pretrained_foundation.pth")
for domain in loaded_domains:
    print(f"  - finetuned_{domain}.pth")
    print(f"  - {domain}_predictions.png")
print(f"  - summary_comparison.png")
