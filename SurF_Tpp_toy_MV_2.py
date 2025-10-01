import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Callable
from collections import Counter
from dataclasses import dataclass
import warnings
import os
warnings.filterwarnings('ignore')

class EventSequence:
    def __init__(self, events: List[Dict], observation_window: float = None):
        self.events = events
        self.times = [e['time_since_start'] for e in events]
        self.types = [e['type_event'] for e in events]
        self.inter_times = [e['time_since_last_event'] for e in events]
        self.length = len(events)
        self.max_time = max(self.times) if self.times else 0.0
        self.T = observation_window if observation_window else self.max_time

@dataclass
class SpikeDataConfig:
    num_spike_types: int = 10
    num_sequences: int = 200
    duration: float = 15.0
    base_rates: List[float] = None
    peak_rates: List[float] = None
    
    def __post_init__(self):
        if self.base_rates is None:
            self.base_rates = [0.5] * self.num_spike_types
        if self.peak_rates is None:
            # Create diverse peak rates for 10 types
            self.peak_rates = [10.0 + i * 1.5 for i in range(self.num_spike_types)]

class NonPeriodicRateFunction:
    """Sharp, non-overlapping firing rates with extended activation pattern for 10 types"""
    def __init__(self, type_idx: int, num_types: int, duration: float, peak_rate: float, base_rate: float):
        self.type_idx = type_idx
        self.num_types = num_types
        self.duration = duration
        self.peak_rate = peak_rate
        self.base_rate = base_rate
        
        # Extended non-periodic sequence for 10 types
        # Pattern ensures each type activates multiple times with varying intervals
        self.activation_sequence = [
            0, 3, 7, 1, 5, 9, 2, 6, 4, 8,  # First sweep
            1, 4, 8, 0, 6, 3, 9, 2, 7, 5,  # Second sweep (different order)
            5, 2, 9, 4, 0, 7, 1, 8, 3, 6,  # Third sweep
            7, 1, 5, 3, 9, 0, 4, 6, 2, 8   # Fourth sweep
        ]
        
        # Create time windows with gaps
        num_activations = len(self.activation_sequence)
        window_duration = duration / (num_activations * 1.4)
        gap_duration = window_duration * 0.4
        
        self.time_windows = []
        current_time = 0
        for seq_idx in self.activation_sequence:
            if seq_idx == self.type_idx:
                self.time_windows.append((current_time, current_time + window_duration))
            current_time += window_duration + gap_duration
    
    def __call__(self, t):
        if isinstance(t, torch.Tensor):
            t = t.cpu().numpy()
        if np.isscalar(t):
            t = np.array([t])
        
        rates = np.full_like(t, self.base_rate, dtype=float)
        
        for start, end in self.time_windows:
            center = (start + end) / 2
            width = (end - start) / 6
            
            mask = (t >= start) & (t <= end)
            gaussian = np.exp(-0.5 * ((t[mask] - center) / width) ** 2)
            rates[mask] = self.base_rate + (self.peak_rate - self.base_rate) * gaussian
        
        return rates

class OscillatorySpikeGenerator:
    def __init__(self, config: SpikeDataConfig):
        self.config = config
        self.rate_functions = [
            NonPeriodicRateFunction(
                type_idx=i,
                num_types=config.num_spike_types,
                duration=config.duration,
                peak_rate=config.peak_rates[i],
                base_rate=config.base_rates[i]
            )
            for i in range(config.num_spike_types)
        ]
        self.max_rate = max(config.peak_rates) * 1.2
    
    def generate_spike_train(self) -> EventSequence:
        spike_type = np.random.choice(self.config.num_spike_types) + 1
        rate_func = self.rate_functions[spike_type - 1]
        
        spikes = []
        t = 0.0
        event_idx = 1
        last_time = 0.0
        
        while t < self.config.duration:
            dt = np.random.exponential(1 / self.max_rate)
            t += dt
            
            if t >= self.config.duration:
                break
            
            current_rate = rate_func(t)
            if np.random.random() < current_rate / self.max_rate:
                inter_time = t - last_time
                spikes.append({
                    'idx_event': event_idx,
                    'type_event': spike_type,
                    'time_since_start': t,
                    'time_since_last_event': inter_time
                })
                event_idx += 1
                last_time = t
        
        return EventSequence(spikes, observation_window=self.config.duration)
    
    def generate_dataset(self) -> Tuple[List[EventSequence], List[EventSequence], List[EventSequence]]:
        all_seqs = []
        print(f"Generating {self.config.num_sequences} non-periodic spike trains...")
        
        for i in range(self.config.num_sequences):
            if i % 100 == 0:
                print(f"  ... {i}/{self.config.num_sequences}")
            seq = self.generate_spike_train()
            if seq.length >= 3:
                all_seqs.append(seq)
        
        print(f"\nGenerated {len(all_seqs)} valid sequences.")
        n = len(all_seqs)
        n_train, n_val = int(0.7 * n), int(0.15 * n)
        return all_seqs[:n_train], all_seqs[n_train:n_train+n_val], all_seqs[n_train+n_val:]

class DataLoader:
    def __init__(self, train_data, val_data, test_data):
        self.train_data = train_data
        self.val_data = val_data
        self.test_data = test_data
    
    def get_batch(self, sequences, indices, device):
        batch_seqs = [sequences[i] for i in indices if sequences[i].length > 1]
        if not batch_seqs: return None, None, None, None
        batch_size = len(batch_seqs)
        max_len = max(s.length for s in batch_seqs)
        times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        T_obs = torch.zeros(batch_size, device=device, dtype=torch.float32)
        for i, seq in enumerate(batch_seqs):
            lengths[i] = seq.length
            T_obs[i] = seq.T
            times[i, :seq.length] = torch.tensor(seq.times, dtype=torch.float32, device=device)
            types[i, :seq.length] = torch.tensor(seq.types, dtype=torch.long, device=device)
        return times, types, lengths, T_obs

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_time: float, max_len: int = 2000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
        self.max_time = max_time

    def forward(self, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        time_indices = (times / self.max_time * (self.pe.size(0) - 1)).long().clamp(max=self.pe.size(0)-1)
        return x + self.pe[time_indices]

class SurFModel(nn.Module):
    def __init__(self, num_event_types: int, hidden_dim: int = 128, 
                 num_heads: int = 8, num_layers: int = 4, 
                 dropout: float = 0.1, max_time: float = 50.0):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        self.max_time = max_time
        
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim, padding_idx=0)
        self.time_encoder = PositionalEncoding(hidden_dim, max_time=max_time)
        self.embedding_norm = nn.LayerNorm(hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4, 
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        d_time = hidden_dim // 2
        self.register_buffer('freq_bands', 
                            1.0 / (10000 ** (torch.arange(0, d_time, 2).float() / d_time)))
        
        self.intensity_net = nn.Sequential(
            nn.Linear(hidden_dim + d_time, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2), 
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.type_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), 
            nn.LayerNorm(hidden_dim * 2), 
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_event_types)
        )
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: 
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
    
    def encode_query_time(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.unsqueeze(0)
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        
        angles = t * self.freq_bands.unsqueeze(0)
        d_time = self.hidden_dim // 2
        encoding = torch.zeros(*t.shape[:-1], d_time, device=t.device)
        encoding[..., 0::2] = torch.sin(angles[..., :d_time//2])
        encoding[..., 1::2] = torch.cos(angles[..., :d_time//2])
        return encoding
    
    def encode_history(self, event_times: torch.Tensor, event_types: torch.Tensor, lengths: torch.Tensor):
        batch_size, seq_len = event_times.shape
        device = event_times.device
        type_emb = self.type_embedding(event_types)
        combined_emb = self.time_encoder(type_emb, event_times)
        input_features = self.embedding_dropout(self.embedding_norm(combined_emb))
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)
        padding_mask = torch.arange(seq_len, device=device)[None, :] >= lengths[:, None]
        encoded = self.transformer(input_features, mask=causal_mask, src_key_padding_mask=padding_mask)
        return encoded, padding_mask
    
    def compute_intensity(self, history_encoding: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = history_encoding.shape
        device = history_encoding.device
        
        d_time = self.hidden_dim // 2
        dummy_time_features = torch.zeros(batch_size, seq_len, d_time, device=device)
        
        combined = torch.cat([history_encoding, dummy_time_features], dim=-1)
        
        log_lambda = self.intensity_net(combined)
        return F.softplus(log_lambda) + 1e-8
    
    def compute_intensity_at_time(self, history_encoding: torch.Tensor, query_time: torch.Tensor) -> torch.Tensor:
        time_features = self.encode_query_time(query_time)
        
        if history_encoding.dim() == 2 and time_features.dim() == 2:
            combined = torch.cat([history_encoding, time_features], dim=-1)
        elif history_encoding.dim() == 2 and time_features.dim() == 3:
            history_encoding = history_encoding.unsqueeze(1).expand(-1, time_features.shape[1], -1)
            combined = torch.cat([history_encoding, time_features], dim=-1)
        else:
            combined = torch.cat([history_encoding, time_features], dim=-1)
        
        log_lambda = self.intensity_net(combined)
        return F.softplus(log_lambda) + 1e-8
    
    def forward(self, event_times: torch.Tensor, event_types: torch.Tensor, lengths: torch.Tensor):
        history_encoding, mask = self.encode_history(event_times, event_types, lengths)
        intensity = self.compute_intensity(history_encoding)
        type_logits = self.type_predictor(history_encoding)
        return intensity, type_logits, mask
    
    def compute_surf_loss(self, intensities: torch.Tensor, event_times: torch.Tensor,
                         lengths: torch.Tensor, T_obs: torch.Tensor) -> torch.Tensor:
        batch_size, max_len = event_times.shape
        device = event_times.device
        intensities = intensities.squeeze(-1)
        
        inter_times = event_times[:, 1:] - event_times[:, :-1]
        inter_times = inter_times.clamp(min=1e-8)
        lambda_i_minus_1 = intensities[:, :-1]
        target_lambda = 1.0 / inter_times
        
        squared_diff = (lambda_i_minus_1 - target_lambda) ** 2
        weighted_diff = inter_times * squared_diff
        
        mask = torch.arange(max_len - 1, device=device)[None, :] < (lengths - 1)[:, None]
        intensity_loss = (weighted_diff * mask.float()).sum()
        
        last_event_idx = (lengths - 1).clamp(min=0)
        last_times = torch.gather(event_times, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_lambdas = torch.gather(intensities, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        survival_time = (T_obs - last_times).clamp(min=0.0)
        survival_loss = (survival_time * last_lambdas ** 2).sum()
        
        total_loss = intensity_loss + survival_loss
        num_intervals = mask.sum().item()
        return total_loss / max(num_intervals, 1)
    
    def compute_type_loss(self, type_logits: torch.Tensor, event_types: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = torch.arange(type_logits.shape[1] - 1, device=type_logits.device)[None, :] < (lengths - 1)[:, None]
        logits = type_logits[:, :-1, :][mask]
        targets = (event_types[:, 1:] - 1)[mask]
        if logits.numel() == 0: 
            return torch.tensor(0.0, device=logits.device)
        return F.cross_entropy(logits, targets)
    
    def compute_loss(self, event_times: torch.Tensor, event_types: torch.Tensor,
                    lengths: torch.Tensor, T_obs: torch.Tensor, alpha: float = 0.5) -> Tuple[torch.Tensor, Dict]:
        intensity, type_logits, _ = self.forward(event_times, event_types, lengths)
        surf_loss = self.compute_surf_loss(intensity, event_times, lengths, T_obs)
        type_loss = self.compute_type_loss(type_logits, event_types, lengths)
        total_loss = surf_loss + alpha * type_loss
        return total_loss, {'total': total_loss.item(), 'surf': surf_loss.item(), 'type': type_loss.item()}
    
    @torch.no_grad()
    def sample_sequence(self, max_time: float, max_events: int = 300) -> EventSequence:
        self.eval()
        device = next(self.parameters()).device
        init_type = np.random.choice(self.num_event_types) + 1
        init_time = np.random.exponential(0.5)
        if init_time > max_time:
            init_time = max_time * 0.1
        
        events = [{'idx_event': 1, 'type_event': init_type, 'time_since_start': init_time, 'time_since_last_event': init_time}]
        history_times, history_types = [init_time], [init_type]
        
        for i in range(1, max_events):
            times_tensor = torch.tensor([history_times], dtype=torch.float32, device=device)
            types_tensor = torch.tensor([history_types], dtype=torch.long, device=device)
            lengths_tensor = torch.tensor([len(history_times)], dtype=torch.long, device=device)
            
            intensity, type_logits, _ = self.forward(times_tensor, types_tensor, lengths_tensor)
            lambda_val = intensity[0, -1, 0].item()
            
            u = np.random.uniform(0, 1)
            inter_time = -np.log(u) / lambda_val
            next_time = history_times[-1] + inter_time
            
            if next_time > max_time:
                break
            
            type_probs = F.softmax(type_logits[0, -1], dim=0).cpu().numpy()
            next_type = np.random.choice(self.num_event_types, p=type_probs) + 1
            
            events.append({'idx_event': i + 1, 'type_event': next_type, 
                          'time_since_start': next_time, 'time_since_last_event': inter_time})
            history_times.append(next_time)
            history_types.append(next_type)
        
        return EventSequence(events, observation_window=max_time)

def train_surf(model: SurFModel, loader: DataLoader, num_epochs: int = 100, batch_size: int = 64, 
               lr: float = 1e-3, device: str = 'cpu', patience: int = 20) -> Tuple[List[float], List[float]]:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    
    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    patience_counter = 0
    
    print(f"\nTraining SurF Model on {device}...")
    for epoch in range(num_epochs):
        model.train()
        epoch_loss, num_batches = 0.0, 0
        train_indices = np.random.permutation(len(loader.train_data))
        
        for i in range(0, len(train_indices), batch_size):
            batch_idx = train_indices[i:i+batch_size]
            times, types, lengths, T_obs = loader.get_batch(loader.train_data, batch_idx, device)
            if times is None: continue
            
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = model.compute_loss(times, types, lengths, T_obs, alpha=0.8)
            
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_train_loss = epoch_loss / max(num_batches, 1)
        train_losses.append(avg_train_loss)
        
        model.eval()
        val_loss, val_batches = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(loader.val_data), batch_size):
                batch_idx = list(range(i, min(i + batch_size, len(loader.val_data))))
                times, types, lengths, T_obs = loader.get_batch(loader.val_data, batch_idx, device)
                if times is None: continue
                loss, _ = model.compute_loss(times, types, lengths, T_obs, alpha=0.5)
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    val_loss += loss.item()
                    val_batches += 1
        
        avg_val_loss = val_loss / max(val_batches, 1)
        val_losses.append(avg_val_loss)
        scheduler.step()
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(f"Epoch {epoch:3d}: Train={avg_train_loss:.4f}, Val={avg_val_loss:.4f}, LR={optimizer.param_groups[0]['lr']:.2e}")
    
    print(f"\nTraining completed! Best val loss: {best_val_loss:.4f}")
    return train_losses, val_losses

def extract_statistics(sequences: List[EventSequence]):
    all_inter_times, all_types = [], []
    for seq in sequences:
        if seq.length > 1: all_inter_times.extend(seq.inter_times[1:])
        all_types.extend(seq.types)
    return {'inter_times': all_inter_times, 'type_counts': Counter(all_types), 'types': all_types}

def plot_comprehensive_comparison(real_seqs: List[EventSequence], gen_seqs: List[EventSequence],
                                  train_losses: List[float], val_losses: List[float],
                                  model: SurFModel, generator: OscillatorySpikeGenerator,
                                  num_types: int = 10, save_dir: str = 'results_10_types'):
    os.makedirs(save_dir, exist_ok=True)
    
    real_stats = extract_statistics(real_seqs)
    gen_stats = extract_statistics(gen_seqs)
    
    # Color palette for 10 types
    spike_colors = plt.cm.tab10(np.linspace(0, 1, num_types))
    
    fig = plt.figure(figsize=(32, 24))
    plt.style.use('seaborn-v0_8-whitegrid')
    gs = fig.add_gridspec(4, 2, hspace=0.4, wspace=0.3)
    
    # Spike Type Distribution
    ax1 = fig.add_subplot(gs[0, 0])
    types = sorted(list(range(1, num_types + 1)))
    real_total, gen_total = len(real_stats['types']) or 1, len(gen_stats['types']) or 1
    real_probs = [real_stats['type_counts'].get(t, 0) / real_total for t in types]
    gen_probs = [gen_stats['type_counts'].get(t, 0) / gen_total for t in types]
    x = np.arange(len(types))
    width = 0.35
    ax1.bar(x - width/2, real_probs, width, label='Real', color='#34495e', alpha=0.8)
    ax1.bar(x + width/2, gen_probs, width, label='Generated', color='#e67e22', alpha=0.8)
    ax1.set_ylabel('Probability', fontsize=12)
    ax1.set_title('Event Type Distribution (10 Types)', fontweight='bold', fontsize=15)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'T{t}' for t in types], rotation=0, fontsize=10)
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)

    # ISI Distribution
    ax2 = fig.add_subplot(gs[0, 1])
    sns.histplot(real_stats['inter_times'], bins=50, color='#3498db', stat='density', 
                 ax=ax2, alpha=0.5, label='Real')
    sns.histplot(gen_stats['inter_times'], bins=50, color='#e74c3c', stat='density', 
                 ax=ax2, alpha=0.5, label='Generated')
    real_mean = np.mean(real_stats['inter_times'])
    gen_mean = np.mean(gen_stats['inter_times'])
    ax2.set_title(f"ISI Distribution (Real μ={real_mean:.3f}s, Gen μ={gen_mean:.3f}s)", 
                  fontweight='bold', fontsize=15)
    ax2.set_xlabel('Inter-Event Interval (s)', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    
    # Real Event Sequences
    ax3 = fig.add_subplot(gs[1, :])
    ax3.set_title('Real Event Sequences (10 Types)', fontweight='bold', fontsize=16)
    for i, seq in enumerate(real_seqs[:20]):
        for t, event_type in zip(seq.times, seq.types):
            ax3.scatter(t, i, c=[spike_colors[event_type-1]], s=80,
                       edgecolors='black', linewidth=0.8, zorder=3, alpha=0.85)
    ax3.set_xlabel('Time (s)', fontsize=13)
    ax3.set_ylabel('Trial', fontsize=13)
    ax3.set_yticks(range(0, 20, 2))
    ax3.grid(True, alpha=0.3, axis='x')
    ax3.set_xlim([0, generator.config.duration])
    
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                  markerfacecolor=spike_colors[i], markersize=8, 
                                  label=f'T{i+1}', markeredgecolor='black', markeredgewidth=1)
                      for i in range(num_types)]
    ax3.legend(handles=legend_elements, loc='upper right', ncol=5, 
              framealpha=0.95, fontsize=10, edgecolor='black')
    
    # Generated Event Sequences
    ax4 = fig.add_subplot(gs[2, :])
    ax4.set_title('Generated Event Sequences (SurF - 10 Types)', fontweight='bold', fontsize=16)
    for i, seq in enumerate(gen_seqs[:20]):
        for t, event_type in zip(seq.times, seq.types):
            ax4.scatter(t, i, c=[spike_colors[event_type-1]], s=80, 
                       edgecolors='black', linewidth=0.8, zorder=3, alpha=0.85)
    ax4.set_xlabel('Time (s)', fontsize=13)
    ax4.set_ylabel('Trial', fontsize=13)
    ax4.set_yticks(range(0, 20, 2))
    ax4.grid(True, alpha=0.3, axis='x')
    ax4.set_xlim([0, generator.config.duration])
    ax4.legend(handles=legend_elements, loc='upper right', ncol=5, 
              framealpha=0.95, fontsize=10, edgecolor='black')
    
    # Intensity Functions
    ax5 = fig.add_subplot(gs[3, :])
    time_grid_fine = np.linspace(0, generator.config.duration, 1500)
    
    # Plot subset of ground truth (first 5 types for clarity in main plot)
    for type_idx in range(min(5, num_types)):
        true_rate = generator.rate_functions[type_idx](time_grid_fine)
        ax5.plot(time_grid_fine, true_rate, lw=3, 
                label=f'Ground Truth Type {type_idx+1}', 
                color=spike_colors[type_idx], alpha=0.85, linestyle='-')
    
    # Add spike markers for first 5 types
    all_spikes_by_type = {i: [] for i in range(num_types)}
    
    for sample_seq in real_seqs[:15]:
        for t, event_type in zip(sample_seq.times, sample_seq.types):
            type_idx = event_type - 1
            if type_idx < 5:  # Only collect first 5 types for display
                all_spikes_by_type[type_idx].append(t)
    
    for type_idx in range(min(5, num_types)):
        y_offset = -2.0 - (type_idx * 1.5)
        spike_times = all_spikes_by_type[type_idx][:40]
        if spike_times:
            ax5.scatter(spike_times, [y_offset] * len(spike_times), 
                       s=200, c=[spike_colors[type_idx]], 
                       marker='|', linewidths=4, zorder=5, alpha=0.9)
    
    spike_legend = [plt.Line2D([0], [0], marker='|', color='w', 
                               markerfacecolor=spike_colors[i], markersize=15,
                               markeredgecolor=spike_colors[i], markeredgewidth=4,
                               label=f'T{i+1} Events', linestyle='None')
                   for i in range(min(5, num_types))]
    
    ax5.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
    ax5.set_title('Ground Truth Firing Rates (First 5 of 10 Types) with Sample Event Trains', 
                 fontweight='bold', fontsize=16)
    ax5.set_xlabel('Time (s)', fontsize=14)
    ax5.set_ylabel('Firing Rate (Hz)', fontsize=14)
    
    handles, labels = ax5.get_legend_handles_labels()
    ax5.legend(handles + spike_legend, labels + [s.get_label() for s in spike_legend],
              fontsize=10, loc='upper right', framealpha=0.95, ncol=2)
    ax5.grid(alpha=0.3)
    ax5.set_xlim([0, generator.config.duration])
    ax5.set_ylim(bottom=-10, top=max(generator.config.peak_rates[:5]) + 3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'surf_10types_analysis.png'), 
                dpi=300, bbox_inches='tight')
    print(f"\nVisualizations saved to '{save_dir}/'")
    plt.close()
    
    # Create additional plot showing ALL 10 types intensity functions
    fig2, axes = plt.subplots(2, 5, figsize=(30, 12))
    fig2.suptitle('Individual Firing Rate Functions for All 10 Event Types', 
                  fontsize=20, fontweight='bold', y=0.995)
    
    for type_idx in range(num_types):
        ax = axes[type_idx // 5, type_idx % 5]
        true_rate = generator.rate_functions[type_idx](time_grid_fine)
        ax.plot(time_grid_fine, true_rate, lw=3, 
               color=spike_colors[type_idx], alpha=0.85)
        ax.fill_between(time_grid_fine, 0, true_rate, 
                        color=spike_colors[type_idx], alpha=0.2)
        
        # Add sample events for this type
        type_events = []
        for sample_seq in real_seqs[:10]:
            for t, event_type in zip(sample_seq.times, sample_seq.types):
                if event_type == type_idx + 1:
                    type_events.append(t)
        
        if type_events:
            y_pos = -1.5
            ax.scatter(type_events[:30], [y_pos] * len(type_events[:30]),
                      s=150, c=[spike_colors[type_idx]], marker='|', 
                      linewidths=3, zorder=5, alpha=0.9)
        
        ax.set_title(f'Type {type_idx+1}', fontweight='bold', fontsize=14)
        ax.set_xlabel('Time (s)', fontsize=11)
        ax.set_ylabel('Rate (Hz)', fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_xlim([0, generator.config.duration])
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'surf_10types_all_rates.png'), 
                dpi=300, bbox_inches='tight')
    print(f"Additional rate plots saved to '{save_dir}/'")
    plt.close()

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    config = SpikeDataConfig(
        num_spike_types=10,
        num_sequences=2000,
        duration=15.0,
        base_rates=[0.5] * 10,
        peak_rates=[10.0 + i * 1.5 for i in range(10)]  # 10.0, 11.5, 13.0, ..., 23.5 Hz
    )
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*70)
    print("  SURF MODEL - 10 EVENT TYPES")
    print("="*70)
    print(f"Configuration:")
    print(f"  - Event Types: {config.num_spike_types}")
    print(f"  - Sequences: {config.num_sequences}")
    print(f"  - Duration: {config.duration}s")
    print(f"  - Base Rates: {config.base_rates[0]:.1f} Hz (all types)")
    print(f"  - Peak Rates: {config.peak_rates[0]:.1f} - {config.peak_rates[-1]:.1f} Hz")
    print("="*70)
    
    print("\n--- GENERATING NON-PERIODIC EVENT TRAINS (10 TYPES) ---")
    generator = OscillatorySpikeGenerator(config)
    train_seqs, val_seqs, test_seqs = generator.generate_dataset()
    loader = DataLoader(train_seqs, val_seqs, test_seqs)
    
    print("\n--- INITIALIZING SURF MODEL ---")
    model = SurFModel(
        num_event_types=config.num_spike_types,
        hidden_dim=32,  # Increased for 10 types
        num_heads=4,
        num_layers=2,
        dropout=0.1,
        max_time=config.duration
    )
    print(f"   Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    print("\n--- TRAINING SURF MODEL ---")
    train_losses, val_losses = train_surf(
        model, loader,
        num_epochs=150,
        batch_size=64,
        lr=5e-4,
        device=device,
        patience=25
    )
    
    print("\n--- GENERATING EVENT SEQUENCES ---")
    model.eval().to(device)
    generated_seqs = [
        model.sample_sequence(max_time=config.duration, max_events=300)
        for _ in range(min(len(test_seqs), 200))
    ]
    generated_seqs = [s for s in generated_seqs if s.length >= 3]
    print(f"   Generated {len(generated_seqs)} valid sequences.")

    print("\n--- CREATING VISUALIZATIONS ---")
    if generated_seqs:
        plot_comprehensive_comparison(
            test_seqs, generated_seqs,
            train_losses, val_losses,
            model, generator,
            num_types=config.num_spike_types
        )
    
    print("\n" + "="*70)
    print("  TRAINING COMPLETE!")
    print("="*70)
    
    # Print summary statistics
    real_stats = extract_statistics(test_seqs)
    gen_stats = extract_statistics(generated_seqs)
    
    print(f"\nSummary Statistics:")
    print(f"  Real sequences: {len(test_seqs)}")
    print(f"  Generated sequences: {len(generated_seqs)}")
    print(f"  Real mean ISI: {np.mean(real_stats['inter_times']):.3f}s")
    print(f"  Generated mean ISI: {np.mean(gen_stats['inter_times']):.3f}s")
    
    print(f"\n  Event type distribution (Real):")
    for t in range(1, config.num_spike_types + 1):
        count = real_stats['type_counts'].get(t, 0)
        prob = count / len(real_stats['types']) if real_stats['types'] else 0
        print(f"    Type {t}: {prob:.3f}")
    
    print(f"\n  Event type distribution (Generated):")
    for t in range(1, config.num_spike_types + 1):
        count = gen_stats['type_counts'].get(t, 0)
        prob = count / len(gen_stats['types']) if gen_stats['types'] else 0
        print(f"    Type {t}: {prob:.3f}")

if __name__ == "__main__":
    main()