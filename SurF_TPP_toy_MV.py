import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.cuda import amp
from scipy.integrate import solve_ivp
import pickle
import os
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
from sklearn.metrics import classification_report, confusion_matrix
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy import stats
import warnings
from collections import defaultdict

warnings.filterwarnings('ignore')

# ==================== MULTIVARIATE SYNTHETIC SPIKE DATA GENERATOR ====================

class MultivariateSpikeGenerator:
    """
    Generate synthetic multivariate spike trains with realistic correlations
    and neural dynamics patterns
    """
    
    def __init__(self, n_channels: int = 4, max_time: float = 10.0, random_seed: int = 42):
        self.n_channels = n_channels
        self.max_time = max_time
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # Generate realistic channel properties
        self.base_rates = np.random.uniform(0.5, 3.0, n_channels)  # Hz
        self.channel_correlations = self._generate_correlation_matrix()
        self.burst_probabilities = np.random.uniform(0.1, 0.4, n_channels)
        self.refractory_periods = np.random.uniform(0.001, 0.005, n_channels)  # seconds
        
    def _generate_correlation_matrix(self) -> np.ndarray:
        """Generate a realistic correlation structure between channels"""
        # Create clusters of correlated channels
        corr_matrix = np.eye(self.n_channels)
        
        # Add local correlations (neighboring channels)
        for i in range(self.n_channels - 1):
            corr_strength = np.random.uniform(0.2, 0.6)
            corr_matrix[i, i+1] = corr_strength
            corr_matrix[i+1, i] = corr_strength
        
        # Add some long-range correlations
        n_long_range = max(1, self.n_channels // 3)
        for _ in range(n_long_range):
            i, j = np.random.choice(self.n_channels, 2, replace=False)
            corr_strength = np.random.uniform(0.1, 0.3)
            corr_matrix[i, j] = corr_strength
            corr_matrix[j, i] = corr_strength
        
        return corr_matrix
    
    def generate_hawkes_spike_train(self, channel_id: int, 
                                   external_spikes: Dict[int, List[float]] = None) -> List[float]:
        """Generate spike train for a single channel using Hawkes process with correlations"""
        spikes = []
        t = 0.0
        base_rate = self.base_rates[channel_id]
        
        while t < self.max_time:
            # Base intensity
            current_intensity = base_rate
            
            # Self-excitation from previous spikes (short-term)
            for spike_time in spikes:
                if t - spike_time < 0.1:  # 100ms window
                    current_intensity += 2.0 * np.exp(-(t - spike_time) / 0.02)
            
            # Cross-excitation from other channels
            if external_spikes:
                for other_channel, other_spikes in external_spikes.items():
                    if other_channel != channel_id:
                        correlation = self.channel_correlations[channel_id, other_channel]
                        for other_spike in other_spikes:
                            if 0 < t - other_spike < 0.05:  # 50ms cross-excitation window
                                current_intensity += correlation * 1.5 * np.exp(-(t - other_spike) / 0.01)
            
            # Refractory period suppression
            if spikes and (t - spikes[-1]) < self.refractory_periods[channel_id]:
                current_intensity *= 0.1
            
            # Sample next event time
            current_intensity = max(current_intensity, 0.1)  # Minimum rate
            inter_spike_interval = np.random.exponential(1.0 / current_intensity)
            t += inter_spike_interval
            
            if t < self.max_time:
                # Add burst behavior
                if np.random.random() < self.burst_probabilities[channel_id]:
                    # Generate burst of 2-5 spikes
                    n_burst_spikes = np.random.randint(2, 6)
                    for i in range(n_burst_spikes):
                        burst_isi = np.random.exponential(0.003)  # 3ms average in burst
                        t += burst_isi
                        if t < self.max_time:
                            spikes.append(t)
                else:
                    spikes.append(t)
        
        return sorted(spikes)
    
    def generate_multivariate_spikes(self, n_trials: int = 20) -> List[Dict[int, List[float]]]:
        """Generate multiple trials of correlated multivariate spike trains"""
        all_trials = []
        
        for trial in range(n_trials):
            trial_spikes = {}
            
            # Generate spikes sequentially to allow for cross-correlations
            for channel in range(self.n_channels):
                # Pass previously generated channels for correlation
                external_spikes = {k: v for k, v in trial_spikes.items() if k != channel}
                channel_spikes = self.generate_hawkes_spike_train(channel, external_spikes)
                trial_spikes[channel] = channel_spikes
            
            all_trials.append(trial_spikes)
        
        return all_trials
    
    def convert_to_event_sequences(self, spike_trials: List[Dict[int, List[float]]]) -> List[Dict]:
        """Convert spike data to event sequence format for SurF training"""
        sequences = []
        
        for trial_idx, trial_spikes in enumerate(spike_trials):
            # Combine all spikes across channels with channel information
            all_events = []
            
            for channel, spike_times in trial_spikes.items():
                for spike_time in spike_times:
                    all_events.append({
                        'time': spike_time,
                        'channel': channel + 1,  # 1-indexed for model compatibility
                        'trial': trial_idx
                    })
            
            # Sort by time
            all_events.sort(key=lambda x: x['time'])
            
            # Convert to EventSequence format
            events = []
            for i, event in enumerate(all_events):
                events.append({
                    'idx_event': i + 1,
                    'type_event': event['channel'],
                    'time_since_start': event['time'],
                    'time_since_last_event': event['time'] - (all_events[i-1]['time'] if i > 0 else 0.0)
                })
            
            if len(events) > 1:  # Only include sequences with multiple events
                sequences.append({'events': events, 'trial_id': trial_idx})
        
        return sequences

# ==================== MULTIVARIATE SURF MODEL ====================

class MultivariateSurFModel(nn.Module):
    """
    Extended SurF model for multivariate spike train generation
    Maintains theoretical foundations while handling multiple channels
    """
    
    def __init__(self, num_channels: int, hidden_dim: int = 64, 
                 num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim
        self.lambda_base = 0.001  # Minimum intensity
        self.lambda_max = 10.0   # Maximum intensity
        
        # Channel embeddings
        self.channel_embedding = nn.Embedding(num_channels + 1, hidden_dim)
        
        # Time encoding
        self.time_encoding = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        
        # Transformer for history encoding
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim * 2,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Channel-specific intensity networks
        self.channel_intensity_nets = nn.ModuleDict({
            str(ch): nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            ) for ch in range(1, num_channels + 1)
        })
        
        # Cross-channel attention for correlations
        self.cross_channel_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Channel prediction network
        self.channel_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_channels)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def encode_history(self, event_times, event_channels, lengths):
        """Encode multivariate event history"""
        batch_size, seq_len = event_times.shape
        
        # Normalize times
        time_scale = torch.max(event_times, dim=1, keepdim=True)[0] + 1e-6
        normalized_times = event_times / time_scale
        
        # Channel embeddings
        channel_emb = self.channel_embedding(event_channels)
        
        # Time embeddings
        time_emb = self.time_encoding(normalized_times.unsqueeze(-1))
        
        # Combine embeddings
        combined = torch.cat([channel_emb, time_emb], dim=-1)
        
        # Create attention mask
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=event_times.device)
        for i, length in enumerate(lengths):
            mask[i, length:] = True
        
        # Transformer encoding
        encoded = self.transformer(combined, src_key_padding_mask=mask)
        
        # Cross-channel attention for correlations
        attended, _ = self.cross_channel_attention(encoded, encoded, encoded, key_padding_mask=mask)
        
        return attended + encoded, mask, time_scale.squeeze()  # Residual connection
    
    def compute_channel_intensities(self, history_encoding, target_channels):
        """Compute intensity for specific channels"""
        batch_size, seq_len = history_encoding.shape[:2]
        
        # Initialize intensities tensor
        intensities = torch.zeros(batch_size, seq_len, device=history_encoding.device)
        
        for i in range(batch_size):
            for j in range(seq_len):
                target_channel = target_channels[i, j].item()
                if str(target_channel) in self.channel_intensity_nets:
                    # Get channel-specific intensity
                    raw_output = self.channel_intensity_nets[str(target_channel)](history_encoding[i, j])
                    bounded_output = torch.sigmoid(raw_output) * (self.lambda_max - self.lambda_base)
                    intensities[i, j] = self.lambda_base + bounded_output.squeeze()
        
        return intensities.unsqueeze(-1)
    
    def compute_nll_efficient(self, event_times, event_channels, lengths):
        """Efficient NLL computation for multivariate case"""
        batch_size = event_times.shape[0]
        device = event_times.device
        
        # Encode history
        history_encoding, mask, time_scale = self.encode_history(event_times, event_channels, lengths)
        
        # Compute channel-specific intensities
        intensities = self.compute_channel_intensities(history_encoding, event_channels)
        
        total_nll = 0.0
        valid_sequences = 0
        
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len <= 1:
                continue
            
            # Extract sequence data
            seq_times = event_times[i, :seq_len]
            seq_intensities = intensities[i, :seq_len].squeeze()
            
            # Compute inter-arrival times
            inter_times = torch.zeros(seq_len, device=device)
            inter_times[1:] = seq_times[1:] - seq_times[:-1]
            inter_times = torch.clamp(inter_times, min=1e-8)
            
            # Rectangular approximation of integral
            integral_term = torch.sum(seq_intensities[:-1] * inter_times[1:])
            
            # Log-likelihood term
            log_intensity_term = torch.sum(torch.log(seq_intensities[1:] + 1e-10))
            
            # NLL = Λ(T) - Σ log λ(t_i)
            seq_nll = integral_term - log_intensity_term
            
            total_nll += seq_nll
            valid_sequences += 1
        
        if valid_sequences > 0:
            total_nll = total_nll / valid_sequences
        else:
            total_nll = torch.tensor(0.1, device=device, requires_grad=True)
        
        return total_nll + 1e-6
    
    def forward(self, event_times, event_channels, lengths):
        """Forward pass for training"""
        # Encode history
        history_encoding, mask, time_scale = self.encode_history(event_times, event_channels, lengths)
        
        # Compute intensities
        intensity = self.compute_channel_intensities(history_encoding, event_channels)
        
        # Channel prediction
        channel_logits = self.channel_predictor(history_encoding)
        
        return intensity, channel_logits
    
    def compute_loss_with_channel(self, intensity, channel_logits, event_times, event_channels, lengths):
        """Combined loss with channel prediction"""
        # Time loss using efficient NLL
        time_nll = self.compute_nll_efficient(event_times, event_channels, lengths)
        
        # Channel prediction loss
        batch_size = event_times.shape[0]
        all_logits = []
        all_targets = []
        
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len > 1:
                # Predict next channel from history
                targets = event_channels[i, 1:seq_len] - 1  # Convert to 0-indexed
                logits = channel_logits[i, :seq_len-1]
                
                # Valid targets only
                valid_mask = (targets >= 0) & (targets < self.num_channels)
                if valid_mask.any():
                    all_logits.append(logits[valid_mask])
                    all_targets.append(targets[valid_mask])
        
        if all_logits:
            all_logits = torch.cat(all_logits, dim=0)
            all_targets = torch.cat(all_targets, dim=0)
            channel_loss = F.cross_entropy(all_logits, all_targets)
        else:
            channel_loss = torch.tensor(0.0, device=event_times.device)
        
        # Combined loss
        total_loss = time_nll + 0.3 * channel_loss
        
        return total_loss

# ==================== MULTIVARIATE SURF GENERATOR ====================

class MultivariateSurFGenerator:
    """
    Generator for multivariate spike trains using trained SurF model
    Implements Time Rescaling Theorem for each channel
    """
    
    def __init__(self, model: MultivariateSurFModel, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
        self.num_channels = model.num_channels
    
    def generate_multivariate_spike_train(self, max_time: float = 10.0, 
                                        max_spikes_per_channel: int = 100) -> Dict[int, List[float]]:
        """Generate correlated multivariate spike train"""
        channel_spikes = {ch: [] for ch in range(1, self.num_channels + 1)}
        
        # Combined event list for history
        all_events = []
        
        with torch.no_grad():
            for step in range(max_spikes_per_channel * self.num_channels):
                if len(all_events) == 0:
                    # First spike - sample uniformly across channels
                    channel = np.random.randint(1, self.num_channels + 1)
                    time = np.random.exponential(0.1)  # Initial time
                    
                    all_events.append({'time': time, 'channel': channel})
                    channel_spikes[channel].append(time)
                    continue
                
                # Prepare history for model
                if len(all_events) > 20:  # Limit history length
                    history_events = all_events[-20:]
                else:
                    history_events = all_events
                
                history_times = [e['time'] for e in history_events]
                history_channels = [e['channel'] for e in history_events]
                
                # Convert to tensors
                times_tensor = torch.tensor(history_times, dtype=torch.float32, device=self.device).unsqueeze(0)
                channels_tensor = torch.tensor(history_channels, dtype=torch.long, device=self.device).unsqueeze(0)
                lengths = torch.tensor([len(history_events)], device=self.device)
                
                try:
                    # Get encoding and predictions
                    history_encoding, _, _ = self.model.encode_history(times_tensor, channels_tensor, lengths)
                    
                    # Sample next channel
                    channel_logits = self.model.channel_predictor(history_encoding[:, -1:])
                    channel_probs = torch.softmax(channel_logits[0, 0], dim=-1)
                    next_channel = torch.multinomial(channel_probs, 1).item() + 1
                    
                    # Get intensity for this channel
                    dummy_channels = torch.tensor([[next_channel]], device=self.device)
                    intensity = self.model.compute_channel_intensities(
                        history_encoding[:, -1:], dummy_channels
                    )
                    
                    # Sample next time using inverse transform
                    lambda_val = intensity[0, 0].item()
                    lambda_val = max(min(lambda_val, self.model.lambda_max), self.model.lambda_base)
                    
                    # Sample inter-arrival time
                    u = np.random.uniform(1e-6, 1.0)
                    next_inter_time = -np.log(u) / lambda_val
                    next_time = history_times[-1] + next_inter_time
                    
                    if next_time >= max_time:
                        break
                    
                    # Add to sequences
                    all_events.append({'time': next_time, 'channel': next_channel})
                    channel_spikes[next_channel].append(next_time)
                    
                    # Check if any channel has too many spikes
                    if max([len(spikes) for spikes in channel_spikes.values()]) >= max_spikes_per_channel:
                        break
                
                except Exception as e:
                    print(f"Generation error at step {step}: {e}")
                    break
        
        # Sort spikes within each channel
        for channel in channel_spikes:
            channel_spikes[channel] = sorted(channel_spikes[channel])
        
        return channel_spikes
    
    def generate_multiple_trials(self, n_trials: int = 10, max_time: float = 10.0) -> List[Dict[int, List[float]]]:
        """Generate multiple independent trials"""
        trials = []
        for trial in range(n_trials):
            trial_spikes = self.generate_multivariate_spike_train(max_time)
            # Only keep trials with reasonable spike counts
            total_spikes = sum(len(spikes) for spikes in trial_spikes.values())
            if total_spikes > 5:  # Minimum viable trial
                trials.append(trial_spikes)
        return trials

# ==================== TRAINING AND EVALUATION ====================

class MultivariateSpikeDataLoader:
    """Data loader for multivariate spike sequences"""
    
    def __init__(self, spike_sequences: List[Dict], device: str = 'cpu'):
        self.sequences = spike_sequences
        self.device = device
        self.num_channels = self._get_num_channels()
    
    def _get_num_channels(self):
        """Determine number of channels from data"""
        max_channel = 0
        for seq in self.sequences:
            for event in seq['events']:
                max_channel = max(max_channel, event['type_event'])
        return max_channel
    
    def get_batch(self, indices, batch_size=None):
        """Create batch from sequence indices"""
        if batch_size is None:
            batch_sequences = [self.sequences[i] for i in indices]
        else:
            batch_sequences = [self.sequences[i] for i in indices[:batch_size]]
        
        if not batch_sequences:
            return None, None, None
        
        batch_size = len(batch_sequences)
        max_len = max(len(seq['events']) for seq in batch_sequences)
        
        # Initialize tensors
        event_times = torch.zeros(batch_size, max_len, device=self.device, dtype=torch.float32)
        event_channels = torch.zeros(batch_size, max_len, device=self.device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=self.device, dtype=torch.long)
        
        for i, seq in enumerate(batch_sequences):
            events = seq['events']
            seq_len = len(events)
            lengths[i] = seq_len
            
            times = [event['time_since_start'] for event in events]
            channels = [event['type_event'] for event in events]
            
            event_times[i, :seq_len] = torch.tensor(times, dtype=torch.float32)
            event_channels[i, :seq_len] = torch.tensor(channels, dtype=torch.long)
        
        return event_times, event_channels, lengths

def train_multivariate_surf(model, train_sequences, num_epochs=50, batch_size=16, 
                           learning_rate=1e-3, device='cpu'):
    """Train multivariate SurF model"""
    
    # Data loader
    loader = MultivariateSpikeDataLoader(train_sequences, device)
    
    # Optimizer with differential learning rates
    param_groups = [
        {'params': list(model.transformer.parameters()), 'lr': learning_rate * 0.5},
        {'params': list(model.channel_intensity_nets.parameters()), 'lr': learning_rate},
        {'params': list(model.channel_predictor.parameters()), 'lr': learning_rate},
        {'params': list(model.channel_embedding.parameters()), 'lr': learning_rate * 2},
    ]
    
    optimizer = optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    model.train()
    train_losses = []
    
    print(f"Training multivariate SurF on {len(train_sequences)} sequences...")
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        # Shuffle sequences
        indices = np.random.permutation(len(train_sequences))
        
        for i in range(0, len(train_sequences), batch_size):
            batch_indices = indices[i:i+batch_size]
            
            event_times, event_channels, lengths = loader.get_batch(batch_indices)
            
            if event_times is None:
                continue
            
            try:
                # Forward pass
                intensity, channel_logits = model(event_times, event_channels, lengths)
                
                # Compute loss
                loss = model.compute_loss_with_channel(
                    intensity, channel_logits, event_times, event_channels, lengths
                )
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                
            except Exception as e:
                print(f"Error in batch: {e}")
                continue
        
        scheduler.step()
        
        if num_batches > 0:
            avg_loss = epoch_loss / num_batches
            train_losses.append(avg_loss)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch:3d} | Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
    
    return train_losses

# ==================== VISUALIZATION ====================

def visualize_multivariate_spikes(original_trials, generated_trials, max_time=10.0):
    """Comprehensive visualization of original vs generated multivariate spike trains"""
    
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    fig.suptitle('Multivariate Spike Train Analysis: Original vs Generated', fontsize=16)
    
    # Extract data for analysis
    def extract_spike_data(trials):
        # Determine actual channels present in data
        all_channels = set()
        for trial in trials:
            all_channels.update(trial.keys())
        
        all_spikes = {ch: [] for ch in all_channels}
        for trial in trials:
            for channel, spikes in trial.items():
                if channel in all_spikes:
                    all_spikes[channel].extend(spikes)
        return all_spikes
    
    orig_spikes = extract_spike_data(original_trials)
    gen_spikes = extract_spike_data(generated_trials)
    
    # Get common channels between original and generated
    common_channels = sorted(set(orig_spikes.keys()) & set(gen_spikes.keys()))
    n_channels = len(common_channels)
    
    if n_channels == 0:
        print("No common channels found between original and generated data")
        return None, None
    
    # 1. Raster plots
    ax1, ax2 = axes[0]
    
    # Original raster
    for trial_idx, trial in enumerate(original_trials[:5]):  # Show first 5 trials
        for channel in common_channels:
            if channel in trial:
                spikes = trial[channel]
                y_pos = trial_idx * n_channels + common_channels.index(channel)
                color_idx = common_channels.index(channel) % 10  # Cycle through colors
                ax1.plot(spikes, [y_pos] * len(spikes), '|', markersize=8, 
                        color=f'C{color_idx}', alpha=0.7)
    
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Trial × Channel')
    ax1.set_title('Original Spike Trains (First 5 Trials)')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, max_time)
    
    # Generated raster
    for trial_idx, trial in enumerate(generated_trials[:5]):
        for channel in common_channels:
            if channel in trial:
                spikes = trial[channel]
                y_pos = trial_idx * n_channels + common_channels.index(channel)
                color_idx = common_channels.index(channel) % 10
                ax2.plot(spikes, [y_pos] * len(spikes), '|', markersize=8, 
                        color=f'C{color_idx}', alpha=0.7)
    
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Trial × Channel')
    ax2.set_title('Generated Spike Trains (First 5 Trials)')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, max_time)
    
    # 2. Firing rate comparison
    ax3, ax4 = axes[1]
    
    # Compute firing rates
    time_bins = np.linspace(0, max_time, 50)
    
    for channel in common_channels:
        color_idx = common_channels.index(channel) % 10
        
        if channel in orig_spikes and orig_spikes[channel]:
            orig_hist, _ = np.histogram(orig_spikes[channel], bins=time_bins)
            orig_rate = orig_hist / (len(original_trials) * (time_bins[1] - time_bins[0]))
            ax3.plot(time_bins[:-1], orig_rate, label=f'Channel {channel}', 
                    color=f'C{color_idx}', linewidth=2)
        
        if channel in gen_spikes and gen_spikes[channel]:
            gen_hist, _ = np.histogram(gen_spikes[channel], bins=time_bins)
            gen_rate = gen_hist / (len(generated_trials) * (time_bins[1] - time_bins[0]))
            ax4.plot(time_bins[:-1], gen_rate, label=f'Channel {channel}', 
                    color=f'C{color_idx}', linewidth=2)
    
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Firing Rate (Hz)')
    ax3.set_title('Original Firing Rates')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Firing Rate (Hz)')
    ax4.set_title('Generated Firing Rates')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 3. Cross-correlation analysis
    ax5, ax6 = axes[2]
    
    def compute_cross_correlations(trials, max_lag=0.1):
        """Compute cross-correlations between channels"""
        # Get all channels from trials
        all_channels = set()
        for trial in trials:
            all_channels.update(trial.keys())
        
        channels_list = sorted(list(all_channels))
        n_ch = len(channels_list)
        
        if n_ch == 0:
            return np.array([[]])
        
        correlations = np.zeros((n_ch, n_ch))
        
        for i, ch1 in enumerate(channels_list):
            for j, ch2 in enumerate(channels_list):
                if ch1 == ch2:
                    correlations[i, j] = 1.0
                    continue
                
                # Collect all spike pairs within max_lag
                coincidences = 0
                total_spikes_ch1 = 0
                
                for trial in trials:
                    if ch1 in trial and ch2 in trial:
                        spikes_ch1 = trial[ch1]
                        spikes_ch2 = trial[ch2]
                        
                        for spike1 in spikes_ch1:
                            total_spikes_ch1 += 1
                            # Count spikes in ch2 within max_lag of spike1
                            for spike2 in spikes_ch2:
                                if abs(spike1 - spike2) <= max_lag:
                                    coincidences += 1
                                    break
                
                if total_spikes_ch1 > 0:
                    correlations[i, j] = coincidences / total_spikes_ch1
        
        return correlations, channels_list
    
    orig_corr, orig_channels = compute_cross_correlations(original_trials)
    gen_corr, gen_channels = compute_cross_correlations(generated_trials)
    
    # Use the smaller correlation matrix for comparison
    min_size = min(len(orig_channels), len(gen_channels))
    if min_size > 0:
        orig_corr_trim = orig_corr[:min_size, :min_size]
        gen_corr_trim = gen_corr[:min_size, :min_size]
        channel_labels = orig_channels[:min_size]
        
        # Plot correlation matrices
        im1 = ax5.imshow(orig_corr_trim, cmap='coolwarm', vmin=0, vmax=1)
        ax5.set_title('Original Cross-Correlations')
        ax5.set_xlabel('Channel')
        ax5.set_ylabel('Channel')
        ax5.set_xticks(range(min_size))
        ax5.set_yticks(range(min_size))
        ax5.set_xticklabels([str(ch) for ch in channel_labels])
        ax5.set_yticklabels([str(ch) for ch in channel_labels])
        
        # Add correlation values as text
        for i in range(min_size):
            for j in range(min_size):
                ax5.text(j, i, f'{orig_corr_trim[i, j]:.2f}', ha='center', va='center', 
                        color='white' if orig_corr_trim[i, j] > 0.5 else 'black')
        
        im2 = ax6.imshow(gen_corr_trim, cmap='coolwarm', vmin=0, vmax=1)
        ax6.set_title('Generated Cross-Correlations')
        ax6.set_xlabel('Channel')
        ax6.set_ylabel('Channel')
        ax6.set_xticks(range(min_size))
        ax6.set_yticks(range(min_size))
        ax6.set_xticklabels([str(ch) for ch in channel_labels])
        ax6.set_yticklabels([str(ch) for ch in channel_labels])
        
        # Add correlation values as text
        for i in range(min_size):
            for j in range(min_size):
                ax6.text(j, i, f'{gen_corr_trim[i, j]:.2f}', ha='center', va='center', 
                        color='white' if gen_corr_trim[i, j] > 0.5 else 'black')
        
        # Add colorbar
        plt.colorbar(im2, ax=[ax5, ax6], shrink=0.6, label='Correlation Strength')
    else:
        ax5.text(0.5, 0.5, 'No correlation\ndata available', 
                transform=ax5.transAxes, ha='center', va='center')
        ax6.text(0.5, 0.5, 'No correlation\ndata available', 
                transform=ax6.transAxes, ha='center', va='center')
    
    plt.tight_layout()
    plt.show()
    
    # Print summary statistics
    print("\nSPIKE TRAIN ANALYSIS SUMMARY")
    print("=" * 50)
    
    print(f"Number of trials - Original: {len(original_trials)}, Generated: {len(generated_trials)}")
    
    print("\nFiring rates (Hz):")
    for channel in common_channels:
        if channel in orig_spikes and orig_spikes[channel]:
            orig_rate = len(orig_spikes[channel]) / (len(original_trials) * max_time)
            gen_rate = len(gen_spikes[channel]) / (len(generated_trials) * max_time) if channel in gen_spikes else 0
            print(f"  Channel {channel}: Original={orig_rate:.2f}, Generated={gen_rate:.2f}")
    
    print("\nCorrelation comparison:")
    if min_size > 0:
        corr_diff = np.mean(np.abs(orig_corr_trim - gen_corr_trim))
        print(f"  Mean correlation difference: {corr_diff:.3f}")
        return orig_corr_trim, gen_corr_trim
    else:
        print("  No correlation data available")
        return None, None

# ==================== COMPREHENSIVE VISUALIZATION AND ANALYSIS ====================
def demonstrate_multivariate_surf():
    """Complete demonstration of multivariate SurF spike train modeling with comprehensive analysis"""
    
    print("🧠 MULTIVARIATE SURF SPIKE TRAIN DEMONSTRATION")
    print("=" * 60)
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create results directory
    results_dir = 'surf_multivariate_results'
    os.makedirs(results_dir, exist_ok=True)
    
    # 1. Generate synthetic multivariate spike data
    print("\n1. Generating synthetic multivariate spike data...")
    spike_generator = MultivariateSpikeGenerator(n_channels=4, max_time=10.0, random_seed=42)
    
    # Generate training data
    training_trials = spike_generator.generate_multivariate_spikes(n_trials=50)
    training_sequences = spike_generator.convert_to_event_sequences(training_trials)
    
    print(f"Generated {len(training_sequences)} training sequences")
    print(f"Channels: {spike_generator.n_channels}")
    print(f"Average spikes per trial: {np.mean([len(seq['events']) for seq in training_sequences]):.1f}")
    
    # 2. Initialize and train multivariate SurF model
    print("\n2. Training multivariate SurF model...")
    model = MultivariateSurFModel(
        num_channels=spike_generator.n_channels,
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        dropout=0.1
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train the model
    train_losses = train_multivariate_surf(
        model=model,
        train_sequences=training_sequences,
        num_epochs=1000,
        batch_size=32,
        learning_rate=1e-3,
        device=device
    )
    
    # 3. Generate new spike trains using trained model
    print("\n3. Generating new spike trains with trained SurF model...")
    generator = MultivariateSurFGenerator(model, device)
    
    # Generate new trials
    generated_trials = generator.generate_multiple_trials(n_trials=20, max_time=10.0)
    
    print(f"Generated {len(generated_trials)} new trials")
    
    # 4. Create comprehensive analysis and visualizations
    print("\n4. Creating comprehensive analysis and visualizations...")
    
    # Create all analysis plots and save as PNG
    analysis_results = create_comprehensive_analysis_plots(
        original_trials=training_trials[:20],  # Use subset for comparison
        generated_trials=generated_trials,
        model=model,
        train_losses=train_losses,
        results_dir=results_dir
    )
    
    # 5. Create summary report
    print("\n5. Creating summary analysis report...")
    
    def create_summary_report(original_trials, generated_trials, analysis_results, results_dir):
        """Create a comprehensive text summary of the analysis"""
        
        orig_isis = analysis_results['original_isis']
        gen_isis = analysis_results['generated_isis']
        z_intervals = analysis_results['z_intervals']
        common_channels = analysis_results['common_channels']
        
        report = []
        report.append("MULTIVARIATE SURF SPIKE TRAIN ANALYSIS REPORT")
        report.append("=" * 60)
        report.append(f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Data summary
        report.append("DATA SUMMARY:")
        report.append(f"  Original trials: {len(original_trials)}")
        report.append(f"  Generated trials: {len(generated_trials)}")
        report.append(f"  Common channels: {common_channels}")
        report.append("")
        
        # Firing rate analysis
        report.append("FIRING RATE ANALYSIS:")
        max_time = 10.0
        for channel in common_channels:
            if channel in orig_isis:
                orig_count = sum(len(trial.get(channel, [])) for trial in original_trials)
                gen_count = sum(len(trial.get(channel, [])) for trial in generated_trials)
                
                orig_rate = orig_count / (len(original_trials) * max_time)
                gen_rate = gen_count / (len(generated_trials) * max_time)
                rate_diff = abs(orig_rate - gen_rate)
                
                report.append(f"  Channel {channel}:")
                report.append(f"    Original rate: {orig_rate:.3f} Hz")
                report.append(f"    Generated rate: {gen_rate:.3f} Hz")
                report.append(f"    Difference: {rate_diff:.3f} Hz ({rate_diff/orig_rate*100:.1f}%)")
        report.append("")
        
        # Inter-spike interval analysis
        report.append("INTER-SPIKE INTERVAL ANALYSIS:")
        for channel in common_channels:
            if channel in orig_isis and channel in gen_isis:
                if len(orig_isis[channel]) > 10 and len(gen_isis[channel]) > 10:
                    # Statistical comparison
                    ks_stat, p_val = stats.ks_2samp(orig_isis[channel], gen_isis[channel])
                    
                    orig_mean = np.mean(orig_isis[channel])
                    gen_mean = np.mean(gen_isis[channel])
                    orig_std = np.std(orig_isis[channel])
                    gen_std = np.std(gen_isis[channel])
                    
                    report.append(f"  Channel {channel}:")
                    report.append(f"    Original: mean={orig_mean:.4f}s, std={orig_std:.4f}s")
                    report.append(f"    Generated: mean={gen_mean:.4f}s, std={gen_std:.4f}s")
                    report.append(f"    KS test: statistic={ks_stat:.4f}, p-value={p_val:.4f}")
                    
                    if p_val > 0.05:
                        report.append(f"    ✓ Distributions match well (p > 0.05)")
                    else:
                        report.append(f"    ⚠ Distributions differ significantly (p ≤ 0.05)")
        report.append("")
        
        # Time Rescaling Theorem validation
        report.append("TIME RESCALING THEOREM VALIDATION:")
        if len(z_intervals) > 10:
            mean_z = np.mean(z_intervals)
            std_z = np.std(z_intervals)
            ks_stat, p_val = stats.kstest(z_intervals, 'expon')
            
            report.append(f"  Total z-intervals analyzed: {len(z_intervals)}")
            report.append(f"  Mean z-interval: {mean_z:.3f} (should be ~1.0)")
            report.append(f"  Std z-interval: {std_z:.3f}")
            report.append(f"  KS test vs Exponential(1): statistic={ks_stat:.4f}, p-value={p_val:.4f}")
            
            if p_val > 0.05 and 0.8 < mean_z < 1.2:
                report.append(f"  ✓ Time Rescaling Theorem satisfied!")
            elif p_val > 0.05:
                report.append(f"  ⚠ TRT partially satisfied (good distribution shape, mean off)")
            else:
                report.append(f"  ⚠ TRT not fully satisfied (distribution shape differs)")
        else:
            report.append(f"  Insufficient z-intervals ({len(z_intervals)}) for TRT validation")
        report.append("")
        
        # Model performance summary
        report.append("MODEL PERFORMANCE SUMMARY:")
        
        # Count successful generations
        successful_trials = sum(1 for trial in generated_trials if sum(len(spikes) for spikes in trial.values()) > 0)
        
        report.append(f"  Successful generation rate: {successful_trials}/{len(generated_trials)} ({successful_trials/len(generated_trials)*100:.1f}%)")
        
        # Check for reasonable spike counts
        orig_spike_counts = [sum(len(spikes) for spikes in trial.values()) for trial in original_trials]
        gen_spike_counts = [sum(len(spikes) for spikes in trial.values()) for trial in generated_trials if sum(len(spikes) for spikes in trial.values()) > 0]
        
        if orig_spike_counts and gen_spike_counts:
            orig_mean_count = np.mean(orig_spike_counts)
            gen_mean_count = np.mean(gen_spike_counts)
            count_ratio = gen_mean_count / orig_mean_count
            
            report.append(f"  Average spikes per trial:")
            report.append(f"    Original: {orig_mean_count:.1f}")
            report.append(f"    Generated: {gen_mean_count:.1f}")
            report.append(f"    Ratio: {count_ratio:.2f}")
            
            if 0.5 < count_ratio < 2.0:
                report.append(f"    ✓ Reasonable spike count match")
            else:
                report.append(f"    ⚠ Spike count mismatch")
        
        report.append("")
        report.append("CONCLUSIONS:")
        
        # Overall assessment
        good_indicators = 0
        total_indicators = 0
        
        # Check firing rates
        for channel in common_channels:
            if channel in orig_isis:
                orig_count = sum(len(trial.get(channel, [])) for trial in original_trials)
                gen_count = sum(len(trial.get(channel, [])) for trial in generated_trials)
                
                if orig_count > 0:
                    orig_rate = orig_count / (len(original_trials) * max_time)
                    gen_rate = gen_count / (len(generated_trials) * max_time)
                    rate_diff_pct = abs(orig_rate - gen_rate) / orig_rate
                    
                    total_indicators += 1
                    if rate_diff_pct < 0.3:  # Within 30%
                        good_indicators += 1
        
        # Check ISI distributions
        for channel in common_channels:
            if (channel in orig_isis and channel in gen_isis and 
                len(orig_isis[channel]) > 10 and len(gen_isis[channel]) > 10):
                ks_stat, p_val = stats.ks_2samp(orig_isis[channel], gen_isis[channel])
                total_indicators += 1
                if p_val > 0.05:
                    good_indicators += 1
        
        # Check TRT
        if len(z_intervals) > 10:
            mean_z = np.mean(z_intervals)
            ks_stat, p_val = stats.kstest(z_intervals, 'expon')
            total_indicators += 1
            if p_val > 0.05 and 0.8 < mean_z < 1.2:
                good_indicators += 1
        
        if total_indicators > 0:
            success_rate = good_indicators / total_indicators
            report.append(f"  Overall validation success: {good_indicators}/{total_indicators} ({success_rate*100:.1f}%)")
            
            if success_rate >= 0.8:
                report.append("  ✓ EXCELLENT: Model successfully learned multivariate spike patterns")
            elif success_rate >= 0.6:
                report.append("  ✓ GOOD: Model reasonably captures spike train characteristics")
            elif success_rate >= 0.4:
                report.append("  ⚠ FAIR: Model partially captures patterns, may need tuning")
            else:
                report.append("  ⚠ POOR: Model struggles to capture spike patterns accurately")
        
        report.append("")
        report.append("FILES GENERATED:")
        report.append("  - distribution_matching_analysis.png")
        report.append("  - intensity_prediction_analysis.png")
        report.append("  - time_rescaling_validation.png")
        report.append("  - detailed_raster_comparison.png")
        report.append("  - analysis_report.txt")
        
        # Save report
        report_text = "\n".join(report)
        with open(os.path.join(results_dir, 'analysis_report.txt'), 'w') as f:
            f.write(report_text)
        
        print("Analysis report saved to analysis_report.txt")
        print("\nKEY FINDINGS:")
        for line in report:
            if line.startswith("  ✓") or line.startswith("  ⚠"):
                print(f"  {line.strip()}")
        
        return report_text
    
    # Generate the summary report
    report = create_summary_report(training_trials, generated_trials, analysis_results, results_dir)
    
    print(f"\n✅ MULTIVARIATE SURF DEMONSTRATION COMPLETE!")
    print(f"\nAll results saved to: {results_dir}/")
    print("Generated files:")
    print("  📊 distribution_matching_analysis.png - Distribution comparisons")
    print("  🎯 intensity_prediction_analysis.png - Intensity function analysis")
    print("  ⏱️  time_rescaling_validation.png - TRT validation")
    print("  🔍 detailed_raster_comparison.png - Spike train raster plots")
    print("  📝 analysis_report.txt - Comprehensive text summary")
    
    return {
        'model': model,
        'generator': generator,
        'original_trials': training_trials,
        'generated_trials': generated_trials,
        'train_losses': train_losses,
        'analysis_results': analysis_results,
        'results_directory': results_dir
    }# Add these imports at the top of your file

def create_comprehensive_analysis_plots(original_trials, generated_trials, model, 
                                       train_losses, results_dir='surf_results'):
    """
    Create comprehensive analysis plots comparing original vs generated spike trains
    and save all plots as PNG files
    """
    import os
    os.makedirs(results_dir, exist_ok=True)
    
    print(f"\nCreating comprehensive analysis plots in {results_dir}/...")
    
    # Extract data for analysis
    def extract_all_spike_data(trials):
        all_channels = set()
        for trial in trials:
            all_channels.update(trial.keys())
        
        spike_data = {ch: [] for ch in all_channels}
        inter_spike_intervals = {ch: [] for ch in all_channels}
        
        for trial in trials:
            for channel, spikes in trial.items():
                spike_data[channel].extend(spikes)
                if len(spikes) > 1:
                    isis = np.diff(spikes)
                    inter_spike_intervals[channel].extend(isis)
        
        return spike_data, inter_spike_intervals, sorted(all_channels)
    
    orig_spikes, orig_isis, orig_channels = extract_all_spike_data(original_trials)
    gen_spikes, gen_isis, gen_channels = extract_all_spike_data(generated_trials)
    common_channels = sorted(set(orig_channels) & set(gen_channels))
    
    if len(common_channels) == 0:
        print("No common channels found for analysis")
        return
    
    # 1. DISTRIBUTION MATCHING ANALYSIS
    print("  Creating distribution matching plots...")
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle('Distribution Matching Analysis: Original vs Generated', fontsize=16)
    
    # Inter-spike interval distributions
    ax = axes[0, 0]
    for i, channel in enumerate(common_channels[:4]):  # Show up to 4 channels
        if channel in orig_isis and len(orig_isis[channel]) > 0:
            ax.hist(orig_isis[channel], bins=50, alpha=0.5, density=True, 
                   label=f'Orig Ch{channel}', color=f'C{i}')
        if channel in gen_isis and len(gen_isis[channel]) > 0:
            ax.hist(gen_isis[channel], bins=50, alpha=0.7, density=True, 
                   label=f'Gen Ch{channel}', color=f'C{i}', histtype='step', linewidth=2)
    
    ax.set_xlabel('Inter-spike Interval (s)')
    ax.set_ylabel('Density')
    ax.set_title('Inter-spike Interval Distributions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, min(0.5, np.percentile(list(orig_isis.values())[0], 95) if orig_isis else 0.5))
    
    # Log-scale ISI distributions
    ax = axes[0, 1]
    for i, channel in enumerate(common_channels[:4]):
        if channel in orig_isis and len(orig_isis[channel]) > 0:
            log_isis_orig = np.log(np.array(orig_isis[channel]) + 1e-6)
            ax.hist(log_isis_orig, bins=50, alpha=0.5, density=True, 
                   label=f'Orig Ch{channel}', color=f'C{i}')
        if channel in gen_isis and len(gen_isis[channel]) > 0:
            log_isis_gen = np.log(np.array(gen_isis[channel]) + 1e-6)
            ax.hist(log_isis_gen, bins=50, alpha=0.7, density=True, 
                   label=f'Gen Ch{channel}', color=f'C{i}', histtype='step', linewidth=2)
    
    ax.set_xlabel('Log Inter-spike Interval')
    ax.set_ylabel('Density')
    ax.set_title('Log Inter-spike Interval Distributions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Spike count distributions per trial
    ax = axes[1, 0]
    orig_counts = []
    gen_counts = []
    
    for trial in original_trials:
        total_spikes = sum(len(spikes) for spikes in trial.values())
        orig_counts.append(total_spikes)
    
    for trial in generated_trials:
        total_spikes = sum(len(spikes) for spikes in trial.values())
        gen_counts.append(total_spikes)
    
    ax.hist(orig_counts, bins=20, alpha=0.6, label='Original', color='blue')
    ax.hist(gen_counts, bins=20, alpha=0.6, label='Generated', color='red')
    ax.set_xlabel('Total Spikes per Trial')
    ax.set_ylabel('Frequency')
    ax.set_title('Spike Count Distribution per Trial')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Firing rate comparison
    ax = axes[1, 1]
    max_time = 10.0
    orig_rates = []
    gen_rates = []
    channel_labels = []
    
    for channel in common_channels:
        if channel in orig_spikes and len(orig_spikes[channel]) > 0:
            orig_rate = len(orig_spikes[channel]) / (len(original_trials) * max_time)
            orig_rates.append(orig_rate)
        else:
            orig_rates.append(0)
        
        if channel in gen_spikes and len(gen_spikes[channel]) > 0:
            gen_rate = len(gen_spikes[channel]) / (len(generated_trials) * max_time)
            gen_rates.append(gen_rate)
        else:
            gen_rates.append(0)
        
        channel_labels.append(f'Ch{channel}')
    
    x = np.arange(len(channel_labels))
    width = 0.35
    
    ax.bar(x - width/2, orig_rates, width, label='Original', alpha=0.7, color='blue')
    ax.bar(x + width/2, gen_rates, width, label='Generated', alpha=0.7, color='red')
    ax.set_xlabel('Channel')
    ax.set_ylabel('Firing Rate (Hz)')
    ax.set_title('Average Firing Rates by Channel')
    ax.set_xticks(x)
    ax.set_xticklabels(channel_labels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Cumulative distribution comparison
    ax = axes[2, 0]
    for i, channel in enumerate(common_channels[:3]):  # Show top 3 channels
        if channel in orig_isis and len(orig_isis[channel]) > 10:
            sorted_orig = np.sort(orig_isis[channel])
            cdf_orig = np.arange(1, len(sorted_orig) + 1) / len(sorted_orig)
            ax.plot(sorted_orig, cdf_orig, label=f'Orig Ch{channel}', 
                   color=f'C{i}', linewidth=2)
        
        if channel in gen_isis and len(gen_isis[channel]) > 10:
            sorted_gen = np.sort(gen_isis[channel])
            cdf_gen = np.arange(1, len(sorted_gen) + 1) / len(sorted_gen)
            ax.plot(sorted_gen, cdf_gen, label=f'Gen Ch{channel}', 
                   color=f'C{i}', linewidth=2, linestyle='--')
    
    ax.set_xlabel('Inter-spike Interval (s)')
    ax.set_ylabel('Cumulative Probability')
    ax.set_title('Cumulative Distribution Functions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 0.2)
    
    # Statistical comparison table
    ax = axes[2, 1]
    ax.axis('off')
    
    # Compute KS test statistics
    table_data = []
    headers = ['Channel', 'KS Statistic', 'p-value', 'Mean Diff', 'Std Diff']
    
    for channel in common_channels[:4]:
        if (channel in orig_isis and channel in gen_isis and 
            len(orig_isis[channel]) > 10 and len(gen_isis[channel]) > 10):
            
            ks_stat, p_val = stats.ks_2samp(orig_isis[channel], gen_isis[channel])
            mean_diff = abs(np.mean(orig_isis[channel]) - np.mean(gen_isis[channel]))
            std_diff = abs(np.std(orig_isis[channel]) - np.std(gen_isis[channel]))
            
            table_data.append([
                f'Ch{channel}',
                f'{ks_stat:.3f}',
                f'{p_val:.3f}',
                f'{mean_diff:.4f}',
                f'{std_diff:.4f}'
            ])
    
    if table_data:
        table = ax.table(cellText=table_data, colLabels=headers,
                        cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        ax.set_title('Statistical Comparison\n(Lower values = better match)', pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'distribution_matching_analysis.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. INTENSITY PREDICTION COMPARISON
    print("  Creating intensity prediction plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Intensity Function Analysis and Predictions', fontsize=16)
    
    # Learned intensity functions
    ax = axes[0, 0]
    t_grid = np.linspace(0.001, 2.0, 1000)
    
    model.eval()
    with torch.no_grad():
        # Get a representative sequence for intensity estimation
        if len(original_trials) > 0:
            sample_trial = original_trials[0]
            # Combine all spikes into one sequence
            all_events = []
            for channel, spike_times in sample_trial.items():
                for t in spike_times:
                    all_events.append((t, channel))
            
            all_events.sort()
            
            if len(all_events) > 5:
                # Use first few events as history
                history_times = [e[0] for e in all_events[:5]]
                history_channels = [e[1] for e in all_events[:5]]
                
                try:
                    times_tensor = torch.tensor(history_times, device='cpu').unsqueeze(0)
                    channels_tensor = torch.tensor(history_channels, device='cpu').unsqueeze(0)
                    lengths = torch.tensor([len(history_times)], device='cpu')
                    
                    encoding, _, _ = model.encode_history(times_tensor, channels_tensor, lengths)
                    
                    # Estimate intensity for each channel
                    for i, channel in enumerate(common_channels[:3]):
                        intensities = []
                        for t in t_grid:
                            # Create dummy input for time t
                            dummy_channels = torch.tensor([[channel]], device='cpu')
                            intensity = model.compute_channel_intensities(
                                encoding[:, -1:], dummy_channels
                            )
                            intensities.append(intensity.item())
                        
                        ax.plot(t_grid, intensities, label=f'Channel {channel}', 
                               color=f'C{i}', linewidth=2)
                    
                    ax.set_xlabel('Time (s)')
                    ax.set_ylabel('Intensity λ(t)')
                    ax.set_title('Learned Intensity Functions')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    
                except Exception as e:
                    ax.text(0.5, 0.5, f'Intensity estimation\nerror: {str(e)[:50]}...', 
                           transform=ax.transAxes, ha='center', va='center')
            else:
                ax.text(0.5, 0.5, 'Insufficient data\nfor intensity estimation', 
                       transform=ax.transAxes, ha='center', va='center')
    
    # Empirical vs predicted spike rates over time
    ax = axes[0, 1]
    time_bins = np.linspace(0, 10, 50)
    bin_centers = (time_bins[:-1] + time_bins[1:]) / 2
    
    for i, channel in enumerate(common_channels[:3]):
        # Empirical rates
        if channel in orig_spikes and len(orig_spikes[channel]) > 0:
            hist, _ = np.histogram(orig_spikes[channel], bins=time_bins)
            emp_rate = hist / (len(original_trials) * (time_bins[1] - time_bins[0]))
            ax.plot(bin_centers, emp_rate, 'o-', label=f'Empirical Ch{channel}', 
                   color=f'C{i}', alpha=0.7)
        
        # Generated rates
        if channel in gen_spikes and len(gen_spikes[channel]) > 0:
            hist, _ = np.histogram(gen_spikes[channel], bins=time_bins)
            gen_rate = hist / (len(generated_trials) * (time_bins[1] - time_bins[0]))
            ax.plot(bin_centers, gen_rate, 's--', label=f'Generated Ch{channel}', 
                   color=f'C{i}', alpha=0.8)
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Spike Rate (Hz)')
    ax.set_title('Empirical vs Generated Spike Rates')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Cross-channel correlation heatmap
    ax = axes[1, 0]
    
    def compute_correlation_matrix(trials, max_lag=0.05):
        channels = sorted(set().union(*[trial.keys() for trial in trials]))
        n_ch = len(channels)
        corr_matrix = np.eye(n_ch)
        
        for i, ch1 in enumerate(channels):
            for j, ch2 in enumerate(channels):
                if i != j:
                    correlations = []
                    for trial in trials:
                        if ch1 in trial and ch2 in trial and len(trial[ch1]) > 0 and len(trial[ch2]) > 0:
                            # Compute cross-correlation
                            spikes1 = np.array(trial[ch1])
                            spikes2 = np.array(trial[ch2])
                            
                            # Count coincidences within max_lag
                            coincidences = 0
                            for s1 in spikes1:
                                if np.any(np.abs(spikes2 - s1) <= max_lag):
                                    coincidences += 1
                            
                            if len(spikes1) > 0:
                                correlations.append(coincidences / len(spikes1))
                    
                    if correlations:
                        corr_matrix[i, j] = np.mean(correlations)
        
        return corr_matrix, channels
    
    orig_corr_matrix, channels = compute_correlation_matrix(original_trials)
    
    im = ax.imshow(orig_corr_matrix, cmap='coolwarm', vmin=0, vmax=1)
    ax.set_title('Original Cross-Channel Correlations')
    ax.set_xticks(range(len(channels)))
    ax.set_yticks(range(len(channels)))
    ax.set_xticklabels([f'Ch{ch}' for ch in channels])
    ax.set_yticklabels([f'Ch{ch}' for ch in channels])
    
    # Add correlation values
    for i in range(len(channels)):
        for j in range(len(channels)):
            ax.text(j, i, f'{orig_corr_matrix[i, j]:.2f}', ha='center', va='center',
                   color='white' if orig_corr_matrix[i, j] > 0.5 else 'black')
    
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    # Training progress and model diagnostics
    ax = axes[1, 1]
    
    if train_losses and len(train_losses) > 0:
        epochs = range(len(train_losses))
        ax.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')
        
        # Add moving average
        if len(train_losses) > 10:
            window = min(10, len(train_losses) // 4)
            moving_avg = np.convolve(train_losses, np.ones(window)/window, mode='valid')
            ax.plot(epochs[window-1:], moving_avg, 'r-', linewidth=2, label='Moving Average')
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Negative Log-Likelihood')
        ax.set_title('Training Progress')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add final loss value
        final_loss = train_losses[-1]
        ax.text(0.02, 0.98, f'Final Loss: {final_loss:.3f}', 
               transform=ax.transAxes, va='top', 
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    else:
        ax.text(0.5, 0.5, 'No training loss\ndata available', 
               transform=ax.transAxes, ha='center', va='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'intensity_prediction_analysis.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. TIME RESCALING THEOREM VALIDATION
    print("  Creating Time Rescaling Theorem validation plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Time Rescaling Theorem Validation', fontsize=16)
    
    # Validate TRT for generated data
    def validate_time_rescaling_detailed(model, trials, device='cpu'):
        model.eval()
        all_z_intervals = []
        channel_z_intervals = {ch: [] for ch in common_channels}
        
        with torch.no_grad():
            for trial in trials[:min(20, len(trials))]:  # Limit for computation
                # Convert trial to event sequence
                all_events = []
                for channel, spike_times in trial.items():
                    for t in spike_times:
                        all_events.append((t, channel))
                
                all_events.sort()
                
                if len(all_events) < 3:
                    continue
                
                times = [e[0] for e in all_events]
                channels = [e[1] for e in all_events]
                
                try:
                    times_tensor = torch.tensor(times, device=device).unsqueeze(0)
                    channels_tensor = torch.tensor(channels, device=device).unsqueeze(0)
                    lengths = torch.tensor([len(times)], device=device)
                    
                    encoding, _, _ = model.encode_history(times_tensor, channels_tensor, lengths)
                    
                    # Compute z-intervals
                    for i in range(1, len(times)):
                        channel = channels[i]
                        dummy_channels = torch.tensor([[channel]], device=device)
                        intensity = model.compute_channel_intensities(
                            encoding[:, i-1:i], dummy_channels
                        )
                        
                        dt = times[i] - times[i-1]
                        z_interval = intensity.item() * dt
                        
                        if 0 < z_interval < 20:  # Reasonable bounds
                            all_z_intervals.append(z_interval)
                            channel_z_intervals[channel].append(z_interval)
                
                except Exception:
                    continue
        
        return all_z_intervals, channel_z_intervals
    
    z_intervals, channel_z_intervals = validate_time_rescaling_detailed(model, generated_trials)
    
    # Overall z-interval distribution
    ax = axes[0, 0]
    if len(z_intervals) > 10:
        ax.hist(z_intervals, bins=30, density=True, alpha=0.7, color='skyblue', 
               label='Observed z-intervals')
        
        # Theoretical exponential
        x_exp = np.linspace(0, min(max(z_intervals), 10), 100)
        y_exp = np.exp(-x_exp)
        ax.plot(x_exp, y_exp, 'r-', linewidth=2, label='Exponential(1)')
        
        ax.set_xlabel('z-interval')
        ax.set_ylabel('Density')
        ax.set_title('Time Rescaling: All Channels')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        mean_z = np.mean(z_intervals)
        ks_stat, p_val = stats.kstest(z_intervals, 'expon')
        ax.text(0.98, 0.98, f'Mean: {mean_z:.3f}\nKS: {ks_stat:.3f}\np: {p_val:.3f}', 
               transform=ax.transAxes, va='top', ha='right',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    else:
        ax.text(0.5, 0.5, 'Insufficient z-intervals\nfor validation', 
               transform=ax.transAxes, ha='center', va='center')
    
    # Q-Q plot
    ax = axes[0, 1]
    if len(z_intervals) > 10:
        stats.probplot(z_intervals, dist=stats.expon, plot=ax)
        ax.set_title('Q-Q Plot vs Exponential Distribution')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Insufficient data\nfor Q-Q plot', 
               transform=ax.transAxes, ha='center', va='center')
    
    # Per-channel z-interval distributions
    ax = axes[1, 0]
    for i, channel in enumerate(common_channels[:4]):
        if channel in channel_z_intervals and len(channel_z_intervals[channel]) > 5:
            z_vals = channel_z_intervals[channel]
            ax.hist(z_vals, bins=20, alpha=0.6, density=True, 
                   label=f'Ch{channel}', color=f'C{i}')
    
    # Theoretical exponential
    if any(len(channel_z_intervals[ch]) > 5 for ch in common_channels[:4]):
        x_exp = np.linspace(0, 5, 100)
        y_exp = np.exp(-x_exp)
        ax.plot(x_exp, y_exp, 'k--', linewidth=2, label='Exponential(1)')
    
    ax.set_xlabel('z-interval')
    ax.set_ylabel('Density')
    ax.set_title('Time Rescaling by Channel')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Summary statistics table
    ax = axes[1, 1]
    ax.axis('off')
    
    table_data = []
    headers = ['Channel', 'Count', 'Mean z', 'KS Stat', 'p-value']
    
    for channel in common_channels[:4]:
        if channel in channel_z_intervals and len(channel_z_intervals[channel]) > 5:
            z_vals = channel_z_intervals[channel]
            mean_z = np.mean(z_vals)
            ks_stat, p_val = stats.kstest(z_vals, 'expon')
            
            table_data.append([
                f'Ch{channel}',
                f'{len(z_vals)}',
                f'{mean_z:.3f}',
                f'{ks_stat:.3f}',
                f'{p_val:.3f}'
            ])
    
    if table_data:
        table = ax.table(cellText=table_data, colLabels=headers,
                        cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.8)
        ax.set_title('Time Rescaling Statistics by Channel\n(p > 0.05 indicates good fit)', pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'time_rescaling_validation.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. DETAILED RASTER PLOT COMPARISON
    print("  Creating detailed raster plot comparison...")
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle('Detailed Spike Train Comparison: Original vs Generated', fontsize=16)
    
    # Original raster plot
    ax = axes[0]
    for trial_idx, trial in enumerate(original_trials[:10]):  # Show first 10 trials
        for channel in common_channels:
            if channel in trial and len(trial[channel]) > 0:
                spikes = trial[channel]
                y_positions = [trial_idx * len(common_channels) + common_channels.index(channel)] * len(spikes)
                color_idx = common_channels.index(channel) % 10
                ax.scatter(spikes, y_positions, s=20, alpha=0.8, 
                          color=f'C{color_idx}', marker='|')
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Trial × Channel')
    ax.set_title('Original Spike Trains (First 10 Trials)')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 10)
    
    # Add channel legend
    legend_elements = [plt.Line2D([0], [0], marker='|', color=f'C{i%10}', 
                                 label=f'Ch{ch}', markersize=10, linestyle='None')
                      for i, ch in enumerate(common_channels)]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.1, 1))
    
    # Generated raster plot
    ax = axes[1]
    for trial_idx, trial in enumerate(generated_trials[:10]):
        for channel in common_channels:
            if channel in trial and len(trial[channel]) > 0:
                spikes = trial[channel]
                y_positions = [trial_idx * len(common_channels) + common_channels.index(channel)] * len(spikes)
                color_idx = common_channels.index(channel) % 10
                ax.scatter(spikes, y_positions, s=20, alpha=0.8, 
                          color=f'C{color_idx}', marker='|')
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Trial × Channel')
    ax.set_title('Generated Spike Trains (First 10 Trials)')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 10)
    
    # Add channel legend
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.1, 1))
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'detailed_raster_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  All analysis plots saved to {results_dir}/")
    print("  Generated files:")
    print("    - distribution_matching_analysis.png")
    print("    - intensity_prediction_analysis.png") 
    print("    - time_rescaling_validation.png")
    print("    - detailed_raster_comparison.png")
    
    return {
        'original_isis': orig_isis,
        'generated_isis': gen_isis,
        'z_intervals': z_intervals,
        'channel_z_intervals': channel_z_intervals,
        'common_channels': common_channels
    }
# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    # Run the complete demonstration
    results = demonstrate_multivariate_surf()
    
    print(f"\nFinal model saved in results dictionary")
    print(f"Use results['generator'] to generate more spike trains")
    print(f"Use results['model'] for further analysis or fine-tuning")