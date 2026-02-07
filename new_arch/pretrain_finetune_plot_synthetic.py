import torch
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add new_arch to path
sys.path.insert(0, 'new_arch')

from data import MultiDomainTPPDataLoader, EventSequence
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
    'transformer_ff_dim': 128,
    'transformer_layers': 4,
    'transformer_heads': 4,
    'dropout': 0.1,
    'epsilon': 1e-4,
    
    # Training
    'pretrain_epochs': 50,
    'finetune_epochs': 100,
    'batch_size': 32,
    'pretrain_lr': 1e-3,
    'finetune_lr': 1e-4,
    'pretrain_patience': 10,
    'finetune_patience': 5,
    'pretrain_early_stopping_min_epochs': 10,
    'perform_early_stopping': False,
    'mask_prob': 0.5,
    
    # Loss configuration
    'loss_type': 'mle',
    'lambda_func_form': 'linear',
    'forecast_loss_weight': 1.0,
    'type_loss_weight': 1.0,
    'variance_loss_weight': 0.0,
    'weight_decay': 1e-4,
    
    # Long horizon (disabled for simplicity)
    'long_horizon': {
        'perform_long_horizon_loss': False,
        'split': 5,
        'restart_window': 10
    },
    
    # Domains: sparse/dense spikes + one type per period
    'domains': [
        {
            'domain_name': 'sparse_spike',
            'pattern_type': 'sparse_spike',
            'num_sequences': 200,
            'num_event_types': 3,
            'duration': 5.0
        },

        {
            'domain_name': 'type_per_period',
            'pattern_type': 'type_per_period',
            'num_sequences': 200,
            'num_event_types': 3,
            'duration': 5.0
        }
    ]
}

def load_checkpoint_safe(model, path, device):
    """Load state_dict; use strict=False if checkpoint has different architecture."""
    state = torch.load(path, map_location=device)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        if "Missing key(s)" in str(e) or "Unexpected key(s)" in str(e):
            print(f"  Warning: Checkpoint architecture differs, loading with strict=False")
            model.load_state_dict(state, strict=False)
        else:
            raise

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

# Save pretrain loss component plots
print("\nSaving pretrain loss component tracks...")
hist = trainer.training_history['pretrain']
if hist['epochs']:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    components = [
        ('time_loss', 'Time Loss (train)', 'dev_time_loss', 'Time Loss (dev)'),
        ('type_loss', 'Type Loss (train)', 'dev_type_loss', 'Type Loss (dev)'),
        ('forecast_loss', 'Forecast Loss (train)', 'dev_forecast_loss', 'Forecast Loss (dev)'),
        ('variance_loss', 'Variance Loss (train)', 'dev_variance_loss', 'Variance Loss (dev)'),
        ('total_loss', 'Total Loss (train)', 'dev_total_loss', 'Total Loss (dev)'),
    ]
    for idx, (train_key, train_label, dev_key, dev_label) in enumerate(components):
        ax = axes[idx]
        epochs = hist['epochs']
        ax.plot(epochs, hist[train_key], 'b-', label=train_label, alpha=0.8)
        ax.plot(epochs, hist[dev_key], 'r--', label=dev_label, alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title(train_label.split(' (')[0])
        ax.legend()
        ax.grid(True, alpha=0.3)
    axes[5].axis('off')
    plt.suptitle('Pretrain Loss Components', fontsize=14)
    plt.tight_layout()
    loss_plot_path = os.path.join(config['results_dir'], 'pretrain_loss_components.png')
    plt.savefig(loss_plot_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {loss_plot_path}")
    plt.close()

# Evaluate pretrained model
pretrain_path = os.path.join(config['results_dir'], 'pretrained_foundation.pth')
load_checkpoint_safe(model, pretrain_path, config['device'])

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
finetune_histories = {}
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
    load_checkpoint_safe(finetune_model, pretrain_path, config['device'])
    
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
    load_checkpoint_safe(finetune_model, finetuned_path, config['device'])
    
    # Evaluate
    metrics = finetune_trainer.evaluate([domain_name], 'test', config['batch_size'])
    finetune_results[domain_name] = metrics
    
    print(f"\nResults for {domain_name}:")
    print(f"  Pretrained - RMSE: {pretrain_results[domain_name]['time_rmse']:.4f}, MAE: {pretrain_results[domain_name]['time_mae']:.4f}")
    print(f"  Finetuned  - RMSE: {metrics['time_rmse']:.4f}, MAE: {metrics['time_mae']:.4f}")
    improvement = ((pretrain_results[domain_name]['time_rmse'] - metrics['time_rmse']) / pretrain_results[domain_name]['time_rmse']) * 100
    print(f"  Improvement: {improvement:.2f}%")

    finetune_histories[domain_name] = finetune_trainer.training_history['finetune'][domain_name]

# Save finetune loss component plots (per domain)
print("\nSaving finetune loss component tracks...")
num_domains = len(loaded_domains)
if num_domains > 0 and finetune_histories:
    fig, axes = plt.subplots(num_domains, 5, figsize=(18, 4 * num_domains))
    if num_domains == 1:
        axes = axes.reshape(1, -1)
    for row, domain_name in enumerate(loaded_domains):
        hist = finetune_histories.get(domain_name, {})
        if not hist.get('epochs'):
            continue
        epochs = hist['epochs']
        for col, key in enumerate(['time_loss', 'type_loss', 'forecast_loss', 'variance_loss', 'train_loss']):
            ax = axes[row, col]
            ax.plot(epochs, hist[key], 'b-', alpha=0.8)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title(f'{domain_name} - {key.replace("_", " ").title()}')
            ax.grid(True, alpha=0.3)
    plt.suptitle('Finetune Loss Components by Domain', fontsize=14)
    plt.tight_layout()
    finetune_loss_path = os.path.join(config['results_dir'], 'finetune_loss_components.png')
    plt.savefig(finetune_loss_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {finetune_loss_path}")
    plt.close()

# Generate predictions and plots
print("\n" + "="*80)
print("GENERATING PREDICTION PLOTS")
print("="*80)

def generate_second_half(model, loader, sequence, device, domain_name, verbose=False):
    """
    Use only the first half of the sequence (by time) as context; generate the rest autoregressively.
    Returns (context_times, context_types, gen_times, gen_types) all in domain-local types,
    and full GT (true_times, true_types) for the full sequence.
    """
    model.eval()
    start_idx = loader.starting_type_index_per_domain.get(domain_name, 1)
    num_domain_types = loader.num_event_types_per_domain.get(domain_name, 3)
    T_end = getattr(sequence, 'T', None) or (max(sequence.times) if sequence.times else 5.0)
    half = T_end / 2.0
    times = np.array(sequence.times)
    types = np.array(sequence.types)
    first_half_mask = times < half
    n_first = int(np.sum(first_half_mask))
    if n_first < 1:
        n_first = 1
        first_half_mask = np.zeros(len(times), dtype=bool)
        first_half_mask[0] = True
    context_times = times[first_half_mask][:n_first].tolist()
    context_types_local = types[first_half_mask][:n_first].tolist()
    # Build EventSequence with global types for the model
    context_events = []
    for i in range(len(context_times)):
        t = context_times[i]
        local_t = context_types_local[i]
        dt = context_times[0] if i == 0 else (context_times[i] - context_times[i - 1])
        context_events.append({
            'idx_event': i + 1,
            'time_since_start': t,
            'type_event': local_t + start_idx,
            'time_since_last_event': dt,
        })
    context_seq = EventSequence(context_events, observation_window=half, domain=domain_name)
    # How many events in second half (GT)? Generate at least that many, cap for speed
    n_second_gt = int(np.sum(~first_half_mask))
    forecast_horizon = min(max(n_second_gt, 1), 200)
    with torch.no_grad():
        forecasted = model.forecast_sequence([context_seq], forecast_horizon)
    out_seq = forecasted[0]
    gen_times = list(out_seq.times)
    gen_types_global = list(out_seq.types)
    gen_types = []
    for g in gen_types_global:
        if start_idx <= g < start_idx + num_domain_types:
            gen_types.append(g - start_idx)
        else:
            gen_types.append(int(g) % num_domain_types)
    true_times = sequence.times
    true_types = sequence.types
    return context_times, context_types_local, gen_times, gen_types, true_times, true_types


def predict_sequence(model, loader, sequence, device, domain_name=None):
    """One-step-ahead predictions for a sequence. Uses domain type remapping; type logits from bmm with type_embedding."""
    model.eval()
    domain_name = domain_name or getattr(sequence, 'domain', None)
    start_idx = loader.starting_type_index_per_domain.get(domain_name, 1) if domain_name else 1
    num_domain_types = loader.num_event_types_per_domain.get(domain_name, 3) if domain_name else 3

    # Prepare data
    event_times = torch.zeros(1, loader.max_seq_length + 1, device=device)
    inter_event_times = torch.zeros(1, loader.max_seq_length + 1, device=device)
    event_types = torch.zeros(1, loader.max_seq_length + 1, dtype=torch.long, device=device)

    # Fill in actual events; remap local types (0,1,2) to global (start_idx, start_idx+1, ...) so model sees same as training
    seq_len = min(len(sequence.times), loader.max_seq_length)
    event_times[0, :seq_len] = torch.tensor(sequence.times[:seq_len], device=device)
    local_types = np.array(sequence.types[:seq_len], dtype=np.int64)
    global_types = local_types + start_idx
    event_types[0, :seq_len] = torch.tensor(global_types, device=device)
    
    # Compute inter-event times
    for i in range(1, seq_len):
        inter_event_times[0, i] = event_times[0, i] - event_times[0, i-1]
    
    # Create masks
    causal_mask = torch.triu(torch.ones((loader.max_seq_length + 1, loader.max_seq_length + 1), device=device), diagonal=1).bool()
    eos_mask = torch.zeros(1, loader.max_seq_length + 1, dtype=torch.bool, device=device)
    eos_mask[0, seq_len:] = True
    
    with torch.no_grad():
        type_outputs, intensity, _slopes = model(
            event_times.unsqueeze(-1),
            inter_event_times.unsqueeze(-1),
            event_types,
            causal_mask,
            eos_mask
        )
    # Model returns type embeddings; compute logits via bmm with type_embedding (same as trainer)
    batch_size = 1
    all_type_emb = model.type_embedding.weight
    type_logits = torch.bmm(
        type_outputs,
        all_type_emb.transpose(0, 1).unsqueeze(0).expand(batch_size, -1, -1)
    )
    
    # Extract predictions: model outputs global type indices; remap to domain-local (0..K-1) for plotting
    intensity = intensity.squeeze(-1).clamp(min=1e-4)
    pred_global = type_logits.argmax(dim=-1)[0, 1:seq_len].cpu().numpy()
    pred_local = np.zeros_like(pred_global, dtype=pred_global.dtype)
    for i, g in enumerate(pred_global):
        if start_idx <= g < start_idx + num_domain_types:
            pred_local[i] = g - start_idx
        else:
            pred_local[i] = g % num_domain_types  # wrong domain: show in local range so y-axis stays 0..K-1
    predicted_types = pred_local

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
        'pred_types': predicted_types,
        'intensity': intensity[0, :seq_len].cpu().numpy()
    }

# Colors and markers for event types (type 0 = padding; 1..K = actual types)
max_types = loader.max_event_types + 1
type_colors = plt.cm.tab10(np.linspace(0, 1, max(10, max_types + 1)))
type_markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h', 'X', 'P']

def plot_sequence_predictions(ax, true_times, true_types, pred_times, pred_types, title, domain_num_types=3, forecast_start_time=None):
    """Simple: ground truth sequence (○) and generated sequence (×) per type. Same color = same type. Only domain types (0..K-1)."""
    true_types = np.atleast_1d(true_types)
    pred_types = np.atleast_1d(pred_types)
    # Vertical line where forecasting begins (context ends)
    if forecast_start_time is not None:
        ax.axvline(forecast_start_time, color='gray', linestyle='--', linewidth=1.5, alpha=0.9, label='forecast start', zorder=1)
        # Clarify: generated (×) right of line = from context (samples before line) only
        ax.text(0.98, 0.97, '× right of line: generated from\ncontext (left of line) only',
                transform=ax.transAxes, fontsize=7, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), zorder=4)
    # Restrict to this domain's types only (0..domain_num_types-1) — no 31 or other global indices
    valid = set(range(0, domain_num_types))
    gt_types = sorted(set(t for t in true_types if t in valid))
    if not gt_types:
        gt_types = list(valid)
    pred_in_domain = set(t for t in pred_types if t in valid)
    unique_types = sorted(set(gt_types) | pred_in_domain)
    if not unique_types:
        unique_types = list(valid)
    y_max = domain_num_types - 1  # only show 0, 1, 2 for 3 types
    y_ticks = list(range(0, domain_num_types))
    # Vertical offset so GT (○) and Generated (×) don't overlap: GT slightly below, Gen slightly above type line
    y_offset = 0.15
    for typ in unique_types:
        c = type_colors[typ % len(type_colors)]
        gt_mask = np.array(true_types) == typ
        gt_t = [t for t, m in zip(true_times, gt_mask) if m]
        gt_y = [typ - y_offset] * len(gt_t)
        if gt_t:
            ax.scatter(gt_t, gt_y, c=[c], s=100, alpha=0.9, marker='o', edgecolors='black', linewidths=0.8, zorder=3)
        pred_t = [pred_times[i] for i in range(len(pred_times)) if i < len(pred_types) and pred_types[i] == typ]
        pred_y = [typ + y_offset] * len(pred_t)
        if pred_t:
            ax.scatter(pred_t, pred_y, c=[c], s=70, alpha=0.9, marker='x', linewidths=1.8, zorder=2)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=type_colors[typ % len(type_colors)], edgecolor='black', label=f'Type {typ}: ○ GT, × Gen') for typ in unique_types]
    ax.legend(handles=handles, loc='best', fontsize=8)
    ax.set_xlabel('Time')
    ax.set_ylabel('Event Type')
    ax.set_title(title)
    ax.set_yticks(y_ticks)
    ax.grid(True, axis='y', alpha=0.3)  # horizontal lines only, no vertical
    ax.set_ylim(-0.5, y_max + 0.5)

# Plot predictions for each domain
for domain_name in loaded_domains:
    print(f"\nPlotting predictions for {domain_name}...")
    num_event_types = loader.num_event_types_per_domain.get(domain_name, 3)

    # Get test sequences
    test_data = loader.get_domain_data(domain_name, 'test')

    # Select 3 sequences to plot
    num_plots = min(3, len(test_data))

    fig, axes = plt.subplots(num_plots, 2, figsize=(16, 4*num_plots))
    if num_plots == 1:
        axes = axes.reshape(1, -1)

    for idx in range(num_plots):
        sequence = test_data[idx]
        T_end = getattr(sequence, 'T', None) or (max(sequence.times) if sequence.times else 5.0)
        forecast_start_time = T_end / 2.0

        # Pretrained: first half as context, generate second half
        load_checkpoint_safe(model, pretrain_path, config['device'])
        ctx_t, ctx_typ, gen_t, gen_typ, true_t, true_typ = generate_second_half(
            model, loader, sequence, config['device'], domain_name, verbose=False
        )
        pretrain_pred_times = ctx_t + gen_t
        pretrain_pred_types = ctx_typ + gen_typ

        # Finetuned: first half as context, generate second half
        finetuned_path = os.path.join(config['results_dir'], f'finetuned_{domain_name}.pth')
        load_checkpoint_safe(model, finetuned_path, config['device'])
        ctx_t, ctx_typ, gen_t, gen_typ, true_t, true_typ = generate_second_half(
            model, loader, sequence, config['device'], domain_name, verbose=False
        )
        finetune_pred_times = ctx_t + gen_t
        finetune_pred_types = ctx_typ + gen_typ

        # Plot: GT = full sequence (○), Generated = first half + model-generated second half (×), vertical line = forecast start
        plot_sequence_predictions(
            axes[idx, 0],
            list(true_t),
            list(true_typ),
            pretrain_pred_times,
            pretrain_pred_types,
            f'{domain_name} - Pretrained (Seq {idx+1}): first half → gen rest',
            domain_num_types=num_event_types,
            forecast_start_time=forecast_start_time,
        )
        plot_sequence_predictions(
            axes[idx, 1],
            list(true_t),
            list(true_typ),
            finetune_pred_times,
            finetune_pred_types,
            f'{domain_name} - Finetuned (Seq {idx+1}): first half → gen rest',
            domain_num_types=num_event_types,
            forecast_start_time=forecast_start_time,
        )
    
    plt.tight_layout()
    plot_path = os.path.join(config['results_dir'], f'{domain_name}_predictions.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {plot_path}")
    plt.close()

# Density/distribution plots: generated vs ground truth (event times and types) per domain
print("\nGenerating distribution/density plots (GT vs Generated)...")
finetuned_path_base = os.path.join(config['results_dir'], 'finetuned_{}.pth')

for domain_name in loaded_domains:
    num_event_types = loader.num_event_types_per_domain.get(domain_name, 3)
    test_data = loader.get_domain_data(domain_name, 'test')
    all_gt_times = []
    all_pred_times = []
    all_gt_types = []
    all_pred_types = []

    load_checkpoint_safe(model, finetuned_path_base.format(domain_name), config['device'])
    for sequence in test_data:
        ctx_t, ctx_typ, gen_t, gen_typ, true_t, true_typ = generate_second_half(
            model, loader, sequence, config['device'], domain_name, verbose=False
        )
        pred_times = ctx_t + gen_t
        pred_types = ctx_typ + gen_typ
        if not pred_times:
            continue
        all_gt_times.extend(true_t)
        all_pred_times.extend(pred_times)
        all_gt_types.extend(true_typ)
        all_pred_types.extend(pred_types)

    all_gt_times = np.array(all_gt_times)
    all_pred_times = np.array(all_pred_times)
    all_gt_types = np.array(all_gt_types)
    all_pred_types = np.array(all_pred_types)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # (1) Event time density: GT vs Generated
    ax = axes[0]
    ax.hist(all_gt_times, bins=min(30, max(len(all_gt_times) // 5, 5)), density=True, alpha=0.6, label='Ground truth', color='steelblue', edgecolor='black')
    ax.hist(all_pred_times, bins=min(30, max(len(all_pred_times) // 5, 5)), density=True, alpha=0.6, label='Generated', color='coral', edgecolor='black')
    try:
        from scipy.stats import gaussian_kde
        if len(all_gt_times) > 2 and len(all_pred_times) > 2:
            kde_gt = gaussian_kde(all_gt_times)
            kde_pred = gaussian_kde(all_pred_times)
            x_min = min(all_gt_times.min(), all_pred_times.min())
            x_max = max(all_gt_times.max(), all_pred_times.max())
            xs = np.linspace(x_min, x_max, 200)
            ax.plot(xs, kde_gt(xs), color='steelblue', lw=2, label='GT (KDE)')
            ax.plot(xs, kde_pred(xs), color='coral', lw=2, label='Generated (KDE)')
    except Exception:
        pass
    ax.set_xlabel('Event time')
    ax.set_ylabel('Density')
    ax.set_title(f'{domain_name}: Event time distribution')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # (2) Event type distribution: counts GT vs Generated per type
    ax = axes[1]
    types = list(range(num_event_types))
    gt_counts = [np.sum(all_gt_types == k) for k in types]
    pred_counts = [np.sum(all_pred_types == k) for k in types]
    x = np.arange(num_event_types)
    w = 0.35
    ax.bar(x - w/2, gt_counts, w, label='Ground truth', color='steelblue', alpha=0.8, edgecolor='black')
    ax.bar(x + w/2, pred_counts, w, label='Generated', color='coral', alpha=0.8, edgecolor='black')
    ax.set_xlabel('Event type')
    ax.set_ylabel('Count')
    ax.set_title(f'{domain_name}: Event type distribution')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Type {k}' for k in types])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    dist_path = os.path.join(config['results_dir'], f'{domain_name}_distribution_gt_vs_generated.png')
    plt.savefig(dist_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {dist_path}")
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
print(f"  - pretrain_loss_components.png")
print(f"  - finetune_loss_components.png")
for domain in loaded_domains:
    print(f"  - finetuned_{domain}.pth")
    print(f"  - {domain}_predictions.png")
    print(f"  - {domain}_distribution_gt_vs_generated.png")
print(f"  - summary_comparison.png")
