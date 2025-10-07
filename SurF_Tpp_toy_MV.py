import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Callable, Optional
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
    num_spike_types: int = 3
    num_sequences: int = 100
    duration: float = 10.0
    base_rates: List[float] = None
    peak_rates: List[float] = None
    forecast_ratio: float = 0.5
    
    def __post_init__(self):
        if self.base_rates is None:
            self.base_rates = [0.3, 0.3, 0.3]
        if self.peak_rates is None:
            self.peak_rates = [12.0, 15.0, 18.0]

class NonPeriodicRateFunction:
    """Sharp, non-overlapping firing rates with sequential activation pattern"""
    def __init__(self, type_idx: int, num_types: int, duration: float, peak_rate: float, base_rate: float):
        self.type_idx = type_idx
        self.num_types = num_types
        self.duration = duration
        self.peak_rate = peak_rate
        self.base_rate = base_rate
        
        # Extended activation sequence to ensure all types appear
        self.activation_sequence = [0, 1, 2, 0, 2, 1, 0, 1, 2, 0, 2, 1]
        
        num_activations = len(self.activation_sequence)
        window_duration = duration / (num_activations * 1.5)
        gap_duration = window_duration * 0.5
        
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

class MultiTypeSpikeGenerator:
    """FIXED: Generate sequences with ALL event types present"""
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
    
    def generate_multitype_spike_train(self) -> EventSequence:
        """Generate a single sequence with multiple event types using thinning"""
        all_spikes = []
        
        # Generate spikes for each type independently
        for spike_type in range(1, self.config.num_spike_types + 1):
            rate_func = self.rate_functions[spike_type - 1]
            
            t = 0.0
            type_spikes = []
            
            while t < self.config.duration:
                dt = np.random.exponential(1 / self.max_rate)
                t += dt
                
                if t >= self.config.duration:
                    break
                
                current_rate = rate_func(t)
                if np.random.random() < current_rate / self.max_rate:
                    type_spikes.append({
                        'type_event': spike_type,
                        'time_since_start': t
                    })
            
            all_spikes.extend(type_spikes)
        
        # Sort all spikes by time
        all_spikes.sort(key=lambda x: x['time_since_start'])
        
        # Add event indices and inter-arrival times
        events = []
        last_time = 0.0
        for idx, spike in enumerate(all_spikes, 1):
            t = spike['time_since_start']
            inter_time = t - last_time
            events.append({
                'idx_event': idx,
                'type_event': spike['type_event'],
                'time_since_start': t,
                'time_since_last_event': inter_time
            })
            last_time = t
        
        return EventSequence(events, observation_window=self.config.duration)
    
    def generate_dataset(self) -> Tuple[List[EventSequence], List[EventSequence], List[EventSequence]]:
        all_seqs = []
        print(f"Generating {self.config.num_sequences} multi-type spike trains...")
        
        for i in range(self.config.num_sequences):
            if i % 100 == 0:
                print(f"  ... {i}/{self.config.num_sequences}")
            seq = self.generate_multitype_spike_train()
            
            # Verify all types are present
            types_present = set(seq.types)
            if len(types_present) == self.config.num_spike_types and seq.length >= 5:
                all_seqs.append(seq)
        
        print(f"\nGenerated {len(all_seqs)} valid sequences with all event types.")
        
        # Verify dataset coverage
        all_types = []
        for seq in all_seqs:
            all_types.extend(seq.types)
        type_counts = Counter(all_types)
        print(f"Dataset type distribution: {dict(type_counts)}")
        
        n = len(all_seqs)
        n_train, n_val = int(0.7 * n), int(0.15 * n)
        return all_seqs[:n_train], all_seqs[n_train:n_train+n_val], all_seqs[n_train+n_val:]

def split_sequence_for_forecasting(sequence: EventSequence, forecast_ratio: float = 0.5) -> Tuple[EventSequence, EventSequence]:
    """Split sequence into context (observed) and forecast (to predict) portions"""
    split_time = sequence.T * (1 - forecast_ratio)
    
    split_idx = 0
    for i, t in enumerate(sequence.times):
        if t <= split_time:
            split_idx = i + 1
        else:
            break
    
    context_events = sequence.events[:split_idx]
    context_seq = EventSequence(context_events, observation_window=split_time)
    
    forecast_events = sequence.events[split_idx:]
    forecast_seq = EventSequence(forecast_events, observation_window=sequence.T)
    
    return context_seq, forecast_seq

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
    def __init__(self, d_model: int, max_time: float, max_len: int = 1000):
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
    """FIXED: Proper temporal encoding across entire horizon"""
    def __init__(self, num_event_types: int, hidden_dim: int = 128, 
                 num_heads: int = 8, num_layers: int = 4, 
                 dropout: float = 0.1, max_time: float = 50.0):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        self.max_time = max_time
        
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim, padding_idx=0)
        
        # FIXED: Explicit absolute time projection
        self.time_projection = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        
        self.time_encoder = PositionalEncoding(hidden_dim, max_time=max_time)
        self.embedding_norm = nn.LayerNorm(hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4, 
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Time delta encoding for queries
        d_time = hidden_dim // 2
        self.register_buffer('freq_bands', 
                            1.0 / (10000 ** (torch.arange(0, d_time, 2).float() / d_time)))
        
        # Intensity network
        self.intensity_net = nn.Sequential(
            nn.Linear(hidden_dim + d_time, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2), 
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2)
        )
        
        self.type_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), 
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
        """Encode time delta with sinusoidal features"""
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
        """FIXED: Encode history with proper absolute temporal information"""
        batch_size, seq_len = event_times.shape
        device = event_times.device
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)
        
        # FIXED: Add explicit absolute time encoding
        normalized_times = (event_times / self.max_time).unsqueeze(-1)  # [batch, seq, 1]
        time_features = self.time_projection(normalized_times)  # [batch, seq, hidden_dim]
        
        # Combine type + absolute time
        combined_emb = type_emb + time_features
        
        # Add positional encoding
        combined_emb = self.time_encoder(combined_emb, event_times)
        
        input_features = self.embedding_dropout(self.embedding_norm(combined_emb))
        
        # Transformer with causal masking
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)
        padding_mask = torch.arange(seq_len, device=device)[None, :] >= lengths[:, None]
        encoded = self.transformer(input_features, mask=causal_mask, src_key_padding_mask=padding_mask)
        
        return encoded, padding_mask
    
    def compute_intensity_with_slope(self, history_encoding: torch.Tensor, 
                                     time_delta: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        FIXED: Compute intensity at query time with proper time delta encoding
        
        Args:
            history_encoding: [batch, seq_len, hidden_dim]
            time_delta: [batch, seq_len] - time since last event (optional, for querying)
        """
        batch_size, seq_len, hidden_dim = history_encoding.shape
        device = history_encoding.device
        
        if time_delta is None:
            # Training mode: use zero delta (intensity at event time)
            d_time = self.hidden_dim // 2
            time_features = torch.zeros(batch_size, seq_len, d_time, device=device)
        else:
            # Query mode: encode time delta
            time_features = self.encode_query_time(time_delta)
            if time_features.dim() == 2:
                time_features = time_features.unsqueeze(1).expand(-1, seq_len, -1)
        
        combined = torch.cat([history_encoding, time_features], dim=-1)
        
        outputs = self.intensity_net(combined)
        
        log_lambda = outputs[..., 0:1]
        alpha_raw = outputs[..., 1:2]
        
        intensities = F.softplus(log_lambda) + 1e-8
        slopes = alpha_raw
        
        return intensities, slopes
    
    def compute_surf_loss_linear(self, intensities: torch.Tensor, event_times: torch.Tensor,
                                lengths: torch.Tensor, T_obs: torch.Tensor,
                                alpha_slopes: torch.Tensor) -> torch.Tensor:
        batch_size, max_len = event_times.shape
        device = event_times.device
        
        intensities = intensities.squeeze(-1)
        alpha_slopes = alpha_slopes.squeeze(-1)
        
        first_times = event_times[:, 0]
        first_lambdas = intensities[:, 0]
        first_alphas = alpha_slopes[:, 0]
        
        first_integral = first_lambdas * first_times + 0.5 * first_alphas * (first_times ** 2)
        first_mask = (lengths > 0).float()
        total_integral = (first_integral * first_mask).sum()
        
        if max_len > 1:
            inter_times = event_times[:, 1:] - event_times[:, :-1]
            inter_times = inter_times.clamp(min=1e-6)
            
            lambda_i_minus_1 = intensities[:, :-1]
            alpha_i_minus_1 = alpha_slopes[:, :-1]
            
            linear_integral = lambda_i_minus_1 * inter_times
            quadratic_integral = 0.5 * alpha_i_minus_1 * (inter_times ** 2)
            integral_term = linear_integral + quadratic_integral
            
            interval_mask = torch.arange(max_len - 1, device=device)[None, :] < (lengths - 1)[:, None]
            total_integral = total_integral + (integral_term * interval_mask.float()).sum()
        
        last_event_idx = (lengths - 1).clamp(min=0)
        last_times = torch.gather(event_times, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_lambdas = torch.gather(intensities, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_alphas = torch.gather(alpha_slopes, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        
        survival_time = (T_obs - last_times).clamp(min=0.0)
        survival_linear = last_lambdas * survival_time
        survival_quadratic = 0.5 * last_alphas * (survival_time ** 2)
        survival_term = (survival_linear + survival_quadratic).sum()
        
        event_mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
        lambda_clamped = intensities.clamp(min=1e-8)
        log_likelihood = (torch.log(lambda_clamped) * event_mask.float()).sum()
        
        total_loss = total_integral + survival_term - log_likelihood
        num_events = event_mask.sum().item()
        
        return total_loss / max(num_events, 1)
    
    def compute_type_loss(self, type_logits: torch.Tensor, event_types: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = torch.arange(type_logits.shape[1] - 1, device=type_logits.device)[None, :] < (lengths - 1)[:, None]
        logits = type_logits[:, :-1, :][mask]
        targets = (event_types[:, 1:] - 1)[mask]
        if logits.numel() == 0: 
            return torch.tensor(0.0, device=logits.device)
        return F.cross_entropy(logits, targets)
    
    def forward(self, event_times: torch.Tensor, event_types: torch.Tensor, lengths: torch.Tensor):
        history_encoding, mask = self.encode_history(event_times, event_types, lengths)
        intensity, slopes = self.compute_intensity_with_slope(history_encoding)
        type_logits = self.type_predictor(history_encoding)
        return intensity, slopes, type_logits, mask
    
    def compute_loss(self, event_times: torch.Tensor, event_types: torch.Tensor,
                     lengths: torch.Tensor, T_obs: torch.Tensor, 
                     alpha_weight: float = 0.5, loss_type: str = 'mle') -> Tuple[torch.Tensor, Dict]:
        """
        Computes the total loss for the model.

        Args:
            loss_type (str): The type of survival loss to use. Can be 'mle' or 'matching'.
        """
        intensity, slopes, type_logits, _ = self.forward(event_times, event_types, lengths)
        
        if loss_type == 'mle':
            surf_loss = self.compute_surf_loss_linear(intensity, event_times, lengths, T_obs, slopes)
        elif loss_type == 'matching':
            surf_loss = self.compute_intensity_matching_loss(intensity, event_times, lengths, T_obs, slopes)
        else:
            raise ValueError(f"Unknown loss_type: '{loss_type}'. Choose 'mle' or 'matching'.")

        type_loss = self.compute_type_loss(type_logits, event_types, lengths)
        total_loss = surf_loss + alpha_weight * type_loss
        
        return total_loss, {'total': total_loss.item(), 'surf': surf_loss.item(), 'type': type_loss.item()}
    def compute_intensity_matching_loss(self, intensities: torch.Tensor, event_times: torch.Tensor,
                                        lengths: torch.Tensor, T_obs: torch.Tensor,
                                        alpha_slopes: torch.Tensor) -> torch.Tensor:
        """
        Computes the intensity matching loss based on the time rescaling theorem.
        L_match = sum_{i=2 to N} tau_i * (lambda_{i-1} + 0.5*alpha_{i-1}*tau_i - 1/tau_i)^2
                + (T - t_N) * (lambda_N + 0.5*alpha_N*(T-t_N))^2
        """
        batch_size, max_len = event_times.shape
        device = event_times.device

        intensities = intensities.squeeze(-1)
        alpha_slopes = alpha_slopes.squeeze(-1)
        
        # --- 1. Interval Loss Term (for events i=2 to N) ---
        interval_loss = torch.tensor(0.0, device=device)
        if max_len > 1:
            # Get inter-arrival times (tau_i)
            inter_times = event_times[:, 1:] - event_times[:, :-1]
            inter_times = inter_times.clamp(min=1e-6)

            # Get intensity and slope from the previous event (lambda_{i-1}, alpha_{i-1})
            lambda_i_minus_1 = intensities[:, :-1]
            alpha_i_minus_1 = alpha_slopes[:, :-1]

            # Predicted average intensity over the interval
            predicted_avg_rate = lambda_i_minus_1 + 0.5 * alpha_i_minus_1 * inter_times
            
            # Target average intensity (should be 1 / tau_i)
            target_rate = 1.0 / inter_times
            
            # Weighted squared error: tau_i * (pred_avg_rate - target_rate)^2
            squared_error = (predicted_avg_rate - target_rate) ** 2
            weighted_error = inter_times * squared_error
            
            # Create a mask to only include valid intervals in each sequence
            interval_mask = torch.arange(max_len - 1, device=device)[None, :] < (lengths - 1)[:, None]
            interval_loss = (weighted_error * interval_mask.float()).sum()

        # --- 2. Survival Loss Term (from last event t_N to observation end T) ---
        # Get the time, intensity, and slope of the last event in each sequence
        last_event_idx = (lengths - 1).clamp(min=0)
        last_times = torch.gather(event_times, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_lambdas = torch.gather(intensities, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_alphas = torch.gather(alpha_slopes, 1, last_event_idx.unsqueeze(1)).squeeze(1)

        # Duration of the survival period
        survival_time = (T_obs - last_times).clamp(min=0.0)
        
        # Predicted average rate in the survival period
        survival_avg_rate = last_lambdas + 0.5 * last_alphas * survival_time
        
        # Weighted squared value: (T - t_N) * (avg_rate)^2
        # This term penalizes non-zero predicted intensity in the empty period after the last event.
        survival_loss_term = survival_time * (survival_avg_rate ** 2)
        survival_loss = survival_loss_term.sum()
        
        # --- 3. Combine and Normalize ---
        total_loss = interval_loss + survival_loss
        
        # Normalize by the total number of events for stable training
        num_events = (torch.arange(max_len, device=device)[None, :] < lengths[:, None]).sum().item()
        
        return total_loss / max(num_events, 1)
    @torch.no_grad()
    def forecast_sequence(self, context_seq: EventSequence, forecast_horizon: float, max_events: int = 200) -> EventSequence:
        """FIXED: Forecast with proper temporal awareness"""
        self.eval()
        device = next(self.parameters()).device
        
        history_times = list(context_seq.times)
        history_types = list(context_seq.types)
        
        start_time = context_seq.T
        max_time = start_time + forecast_horizon
        
        events = []
        event_idx = 1
        
        for i in range(max_events):
            times_tensor = torch.tensor([history_times], dtype=torch.float32, device=device)
            types_tensor = torch.tensor([history_types], dtype=torch.long, device=device)
            lengths_tensor = torch.tensor([len(history_times)], dtype=torch.long, device=device)
            
            # Get history encoding
            history_encoding, _ = self.encode_history(times_tensor, types_tensor, lengths_tensor)
            
            # Get last encoding and predict with zero time delta (at current position)
            intensity, slopes = self.compute_intensity_with_slope(history_encoding)
            
            lambda_val = intensity[0, -1, 0].item()
            alpha_val = slopes[0, -1, 0].item()
            
            lambda_val = max(lambda_val, 1e-8)
            lambda_val = min(lambda_val, 1000.0)
            
            u = np.random.uniform(0, 1)
            z = -np.log(u)
            
            if abs(alpha_val) > 1e-6:
                discriminant = lambda_val**2 + 2 * alpha_val * z
                
                if discriminant >= 0:
                    inter_time = (-lambda_val + np.sqrt(discriminant)) / alpha_val
                    if inter_time < 0:
                        inter_time = z / lambda_val
                else:
                    inter_time = z / lambda_val
            else:
                inter_time = z / lambda_val
            
            inter_time = max(inter_time, 1e-6)
            inter_time = min(inter_time, forecast_horizon)
            
            next_time = history_times[-1] + inter_time
            
            if next_time > max_time:
                break
            
            # Get type logits
            type_logits = self.type_predictor(history_encoding[0, -1])
            type_probs = F.softmax(type_logits, dim=0).cpu().numpy()
            next_type = np.random.choice(self.num_event_types, p=type_probs) + 1
            
            events.append({
                'idx_event': event_idx,
                'type_event': next_type,
                'time_since_start': next_time,
                'time_since_last_event': inter_time
            })
            history_times.append(next_time)
            history_types.append(next_type)
            event_idx += 1
        
        return EventSequence(events, observation_window=max_time)
    
    @torch.no_grad()
    def predict_intensity_trace(self, sequence: EventSequence, time_grid: np.ndarray) -> np.ndarray:
        """FIXED: Predict intensity with proper time delta encoding"""
        self.eval()
        device = next(self.parameters()).device
        intensities = []
        
        for t in time_grid:
            history_times = [s for s in sequence.times if s < t]
            history_types = [sequence.types[i] for i, s in enumerate(sequence.times) if s < t]
            
            if len(history_times) == 0:
                intensities.append(0.1)  # Base rate
                continue
            
            times_tensor = torch.tensor([history_times], dtype=torch.float32, device=device)
            types_tensor = torch.tensor([history_types], dtype=torch.long, device=device)
            lengths_tensor = torch.tensor([len(history_times)], dtype=torch.long, device=device)
            
            history_encoding, _ = self.encode_history(times_tensor, types_tensor, lengths_tensor)
            
            # Compute time delta from last event
            time_delta = torch.tensor([[t - history_times[-1]]], dtype=torch.float32, device=device)
            
            intensity_vals, slope_vals = self.compute_intensity_with_slope(
                history_encoding, time_delta=time_delta
            )
            
            lambda_last = intensity_vals[0, -1, 0].item()
            alpha_last = slope_vals[0, -1, 0].item()
            
            # Linear extrapolation
            delta_t = t - history_times[-1]
            lambda_t = lambda_last + alpha_last * delta_t
            
            lambda_t = max(lambda_t, 1e-8)
            lambda_t = min(lambda_t, 1000.0)
            
            intensities.append(lambda_t)
        
        return np.array(intensities)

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
            loss, metrics = model.compute_loss(times, types, lengths, T_obs, alpha_weight=2.0, loss_type='matching')
            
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
                loss, metrics = model.compute_loss(times, types, lengths, T_obs, alpha_weight=2.0, loss_type='matching')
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
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    print(f"\nTraining completed! Best val loss: {best_val_loss:.4f}")
    return train_losses, val_losses

def evaluate_forecasting_performance(test_seqs: List[EventSequence], 
                                     model: SurFModel,
                                     forecast_ratio: float = 0.5) -> Dict:
    """Evaluate forecasting performance metrics"""
    print("\n--- EVALUATING FORECASTING PERFORMANCE ---")
    
    total_mae_time = 0.0
    total_mae_count = 0.0
    total_type_accuracy = 0.0
    num_sequences = 0
    
    for seq in test_seqs[:50]:  # Evaluate on subset for speed
        context_seq, forecast_true = split_sequence_for_forecasting(seq, forecast_ratio)
        
        if forecast_true.length == 0:
            continue
        
        forecast_horizon = seq.T - context_seq.T
        forecasted_seq = model.forecast_sequence(context_seq, forecast_horizon, max_events=200)
        
        # Metric 1: Event count error
        count_error = abs(forecasted_seq.length - forecast_true.length)
        total_mae_count += count_error
        
        # Metric 2: Timing error (for matching events)
        min_length = min(forecasted_seq.length, forecast_true.length)
        if min_length > 0:
            time_errors = [abs(forecasted_seq.times[i] - forecast_true.times[i]) 
                          for i in range(min_length)]
            total_mae_time += np.mean(time_errors)
        
        # Metric 3: Type accuracy (for matching events)
        if min_length > 0:
            correct_types = sum([forecasted_seq.types[i] == forecast_true.types[i] 
                                for i in range(min_length)])
            total_type_accuracy += correct_types / min_length
        
        num_sequences += 1
    
    if num_sequences == 0:
        return {}
    
    metrics = {
        'mae_event_count': total_mae_count / num_sequences,
        'mae_event_timing': total_mae_time / num_sequences,
        'type_accuracy': total_type_accuracy / num_sequences
    }
    
    print(f"  MAE Event Count: {metrics['mae_event_count']:.2f} events")
    print(f"  MAE Event Timing: {metrics['mae_event_timing']:.4f} seconds")
    print(f"  Type Accuracy: {metrics['type_accuracy']:.2%}")
    
    return metrics

def extract_statistics(sequences: List[EventSequence]):
    all_inter_times, all_types = [], []
    for seq in sequences:
        if seq.length > 1: all_inter_times.extend(seq.inter_times[1:])
        all_types.extend(seq.types)
    return {'inter_times': all_inter_times, 'type_counts': Counter(all_types), 'types': all_types}

def plot_forecasting_visualization(test_seqs: List[EventSequence], 
                                   model: SurFModel,
                                   generator: MultiTypeSpikeGenerator,
                                   forecast_ratio: float = 0.5,
                                   num_types: int = 3, 
                                   save_dir: str = 'results_forecasting'):
    """Visualization for forecasting task with all event types"""
    os.makedirs(save_dir, exist_ok=True)
    
    spike_colors = ['#e74c3c', '#3498db', '#2ecc71']
    
    fig = plt.figure(figsize=(28, 18))
    plt.style.use('seaborn-v0_8-whitegrid')
    gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.3)
    
    # Select representative sequences
    num_vis_seqs = min(8, len(test_seqs))
    vis_seqs = test_seqs[:num_vis_seqs]
    
    # Row 1: Context (Observed) Spike Trains
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_title('Context (Observed) Portion of Test Sequences', fontweight='bold', fontsize=16)
    
    for seq_idx, full_seq in enumerate(vis_seqs):
        context_seq, _ = split_sequence_for_forecasting(full_seq, forecast_ratio)
        for t, spike_type in zip(context_seq.times, context_seq.types):
            ax1.scatter(t, seq_idx, c=spike_colors[spike_type-1], s=120,
                       edgecolors='black', linewidth=1.0, zorder=3, alpha=0.85, marker='o')
        ax1.axvline(x=context_seq.T, color='red', linestyle='--', linewidth=2, alpha=0.7)
    
    ax1.set_xlabel('Time (s)', fontsize=13)
    ax1.set_ylabel('Sequence', fontsize=13)
    ax1.set_yticks(range(num_vis_seqs))
    ax1.grid(True, alpha=0.3, axis='x')
    ax1.set_xlim([0, generator.config.duration])
    ax1.text(generator.config.duration * (1 - forecast_ratio) + 0.2, num_vis_seqs - 0.5, 
             'Forecast Start ►', fontsize=12, color='red', fontweight='bold')
    
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                  markerfacecolor=spike_colors[i], markersize=10, 
                                  label=f'Type {i+1}', markeredgecolor='black', markeredgewidth=1)
                      for i in range(num_types)]
    ax1.legend(handles=legend_elements, loc='upper left', ncol=num_types, 
              framealpha=0.95, fontsize=12, edgecolor='black')
    
    # Row 2: Ground Truth vs Forecasted Spike Trains
    ax2 = fig.add_subplot(gs[1, :])
    ax2.set_title('Ground Truth (circles) vs Forecasted (triangles) Spike Trains', fontweight='bold', fontsize=16)
    
    for seq_idx, full_seq in enumerate(vis_seqs):
        context_seq, forecast_true = split_sequence_for_forecasting(full_seq, forecast_ratio)
        
        # Plot context (observed) - lighter
        for t, spike_type in zip(context_seq.times, context_seq.types):
            ax2.scatter(t, seq_idx, c=spike_colors[spike_type-1], s=100,
                       edgecolors='black', linewidth=0.8, zorder=2, alpha=0.3, marker='o')
        
        # Plot ground truth forecast portion
        for t, spike_type in zip(forecast_true.times, forecast_true.types):
            ax2.scatter(t, seq_idx, c=spike_colors[spike_type-1], s=120,
                       edgecolors='black', linewidth=1.0, zorder=3, alpha=0.85, marker='o')
        
        # Generate and plot forecasted events
        forecast_horizon = full_seq.T - context_seq.T
        forecasted_seq = model.forecast_sequence(context_seq, forecast_horizon, max_events=200)
        
        for t, spike_type in zip(forecasted_seq.times, forecasted_seq.types):
            ax2.scatter(t, seq_idx, c=spike_colors[spike_type-1], s=140,
                       edgecolors='darkred', linewidth=2.0, zorder=4, alpha=0.85, marker='^')
        
        ax2.axvline(x=context_seq.T, color='red', linestyle='--', linewidth=2, alpha=0.7)
    
    ax2.set_xlabel('Time (s)', fontsize=13)
    ax2.set_ylabel('Sequence', fontsize=13)
    ax2.set_yticks(range(num_vis_seqs))
    ax2.grid(True, alpha=0.3, axis='x')
    ax2.set_xlim([0, generator.config.duration])
    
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
    
    # Row 3: Intensity Functions with Forecast Region
    ax3 = fig.add_subplot(gs[2, :])
    
    time_grid_fine = np.linspace(0, generator.config.duration, 1000)
    split_time = generator.config.duration * (1 - forecast_ratio)
    
    # Plot ground truth intensity functions for ALL types
    for type_idx in range(num_types):
        true_rate = generator.rate_functions[type_idx](time_grid_fine)
        ax3.plot(time_grid_fine, true_rate, lw=4, 
                label=f'Ground Truth λ*(t) Type {type_idx+1}', 
                color=spike_colors[type_idx], alpha=0.85, linestyle='-')
    
    # Add shaded forecast region
    ax3.axvspan(split_time, generator.config.duration, alpha=0.15, color='red', 
                label='Forecast Region', zorder=0)
    ax3.axvline(x=split_time, color='red', linestyle='--', linewidth=2.5, alpha=0.7)
    
    # Plot sample sequence with forecasted intensity
    if len(vis_seqs) > 0:
        sample_seq = vis_seqs[0]
        context_seq, _ = split_sequence_for_forecasting(sample_seq, forecast_ratio)
        
        # Predict intensity for context portion
        time_grid_context = np.linspace(0.1, context_seq.T, 300)
        intensity_context = model.predict_intensity_trace(context_seq, time_grid_context)
        
        # Forecast and predict intensity for forecast portion
        forecast_horizon = sample_seq.T - context_seq.T
        forecasted_seq = model.forecast_sequence(context_seq, forecast_horizon, max_events=50)
        
        # Combine for intensity prediction
        combined_times = list(context_seq.times) + list(forecasted_seq.times)
        combined_types = list(context_seq.types) + list(forecasted_seq.types)
        combined_events = [
            {'idx_event': i+1, 'type_event': t, 'time_since_start': time, 
             'time_since_last_event': time - (combined_times[i-1] if i > 0 else 0)}
            for i, (time, t) in enumerate(zip(combined_times, combined_types))
        ]
        combined_seq = EventSequence(combined_events, observation_window=sample_seq.T)
        
        # Predict intensity for forecast portion
        time_grid_forecast = np.linspace(context_seq.T + 0.01, sample_seq.T, 200)
        intensity_forecast = model.predict_intensity_trace(combined_seq, time_grid_forecast)
        
        # Plot predicted intensities
        ax3.plot(time_grid_context, intensity_context, lw=3.5, 
                label='Model λ(t) - Context', color='purple', alpha=0.8, linestyle='-')
        ax3.plot(time_grid_forecast, intensity_forecast, lw=3.5, 
                label='Model λ(t) - Forecast', color='orange', alpha=0.8, linestyle='--')
    
    # Add spike markers for ALL types
    all_spikes_by_type = {i: [] for i in range(num_types)}
    for sample_seq in vis_seqs[:5]:
        for t, spike_type in zip(sample_seq.times, sample_seq.types):
            type_idx = spike_type - 1
            if len(all_spikes_by_type[type_idx]) < 100:  # Limit for clarity
                all_spikes_by_type[type_idx].append(t)
    
    for type_idx in range(num_types):
        y_offset = -2.0 - (type_idx * 1.5)
        spike_times = all_spikes_by_type[type_idx]
        if spike_times:
            ax3.scatter(spike_times, [y_offset] * len(spike_times), 
                       s=200, c=spike_colors[type_idx], 
                       marker='|', linewidths=4, zorder=5, alpha=0.9)
    
    ax3.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
    ax3.set_title('Intensity Functions: Context vs Forecast Region (All Event Types)', 
                 fontweight='bold', fontsize=16)
    ax3.set_xlabel('Time (s)', fontsize=14)
    ax3.set_ylabel('Firing Rate (Hz)', fontsize=14)
    ax3.legend(fontsize=10, loc='upper right', framealpha=0.95, ncol=2)
    ax3.grid(alpha=0.3)
    ax3.set_xlim([0, generator.config.duration])
    ax3.set_ylim(bottom=-6, top=max(generator.config.peak_rates) + 2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'surf_forecasting_analysis.png'), 
                dpi=300, bbox_inches='tight')
    print(f"\nForecasting visualizations saved to '{save_dir}/'")
    plt.close()

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    config = SpikeDataConfig(
        num_spike_types=3,
        num_sequences=1000,
        duration=10.0,
        base_rates=[0.1, 0.1, 0.1],
        peak_rates=[12.0, 15.0, 18.0],
        forecast_ratio=0.5
    )
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("=" * 80)
    print("SURF MODEL FOR FORECASTING IRREGULAR TIME SERIES")
    print("=" * 80)
    
    print("\n--- GENERATING MULTI-TYPE SPIKE TRAINS (ALL TYPES PRESENT) ---")
    generator = MultiTypeSpikeGenerator(config)
    train_seqs, val_seqs, test_seqs = generator.generate_dataset()
    loader = DataLoader(train_seqs, val_seqs, test_seqs)
    
    print("\n--- INITIALIZING SURF MODEL WITH TEMPORAL ENCODING ---")
    model = SurFModel(
        num_event_types=config.num_spike_types,
        hidden_dim=128,
        num_heads=8,
        num_layers=4,
        dropout=0.1,
        max_time=config.duration
    )
    print(f"   Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"   Task: Forecast last {config.forecast_ratio*100:.0f}% of sequences")
    print(f"   Fixed: Proper absolute temporal encoding across horizon")

    print("\n--- TRAINING SURF MODEL ---")
    train_losses, val_losses = train_surf(
        model, loader,
        num_epochs=2000,
        batch_size=128,
        lr=5e-4,
        device=device,
        patience=30
    )
    
    print("\n--- FORECASTING ON TEST SET ---")
    model.eval().to(device)
    
    # Evaluate forecasting performance
    forecast_metrics = evaluate_forecasting_performance(
        test_seqs, model, forecast_ratio=config.forecast_ratio
    )
    
    print("\n--- CREATING FORECASTING VISUALIZATIONS ---")
    plot_forecasting_visualization(
        test_seqs, model, generator,
        forecast_ratio=config.forecast_ratio,
        num_types=config.num_spike_types
    )
    
    print("\n" + "=" * 80)
    print("FORECASTING EVALUATION COMPLETE")
    print("=" * 80)
    print(f"\nForecast Horizon: {config.forecast_ratio*100:.0f}% of sequence duration")
    if forecast_metrics:
        print(f"Average Event Count Error: {forecast_metrics['mae_event_count']:.2f}")
        print(f"Average Timing Error: {forecast_metrics['mae_event_timing']:.4f}s")
        print(f"Type Classification Accuracy: {forecast_metrics['type_accuracy']:.2%}")

if __name__ == "__main__":
    main()