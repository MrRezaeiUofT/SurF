import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
from collections import Counter, defaultdict
from dataclasses import dataclass
import warnings
import os
from copy import deepcopy
warnings.filterwarnings('ignore')

# ==================== DATA STRUCTURES ====================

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
class DomainConfig:
    domain_name: str
    num_sequences: int = 400
    num_event_types: int = 3
    duration: float = 10.0
    pattern_type: str = 'periodic'

# ==================== IMPROVED SYNTHETIC DATA GENERATORS ====================

class IntensityFunction:
    """Base class for intensity functions"""
    def __init__(self, type_idx: int, config: DomainConfig):
        self.type_idx = type_idx
        self.config = config
    
    def __call__(self, t):
        if isinstance(t, torch.Tensor):
            t = t.cpu().numpy()
        if np.isscalar(t):
            t = np.array([t])
        return self.compute_intensity(t)
    
    def compute_intensity(self, t):
        raise NotImplementedError

class PeriodicIntensity(IntensityFunction):
    """Sharp periodic bursts with type-specific frequencies"""
    def __init__(self, type_idx: int, config: DomainConfig):
        super().__init__(type_idx, config)
        self.base_rate = 0.5
        self.peak_rate = [15.0, 18.0, 12.0][type_idx]
        self.frequency = [2.5, 3.5, 2.0][type_idx]  # Different frequencies
        self.num_peaks = int(self.frequency * config.duration / (2 * np.pi))
    
    def compute_intensity(self, t):
        rates = np.full_like(t, self.base_rate, dtype=float)
        peak_times = np.linspace(0.5, self.config.duration - 0.5, self.num_peaks)
        
        for peak_center in peak_times:
            width = 0.25
            gaussian = np.exp(-0.5 * ((t - peak_center) / width) ** 2)
            rates += (self.peak_rate - self.base_rate) * gaussian
        
        return rates

class BurstyIntensity(IntensityFunction):
    """Clustered bursts with type-specific patterns"""
    def __init__(self, type_idx: int, config: DomainConfig):
        super().__init__(type_idx, config)
        self.base_rate = 0.3
        self.peak_rate = [20.0, 25.0, 22.0][type_idx]
        # Type-specific burst centers
        np.random.seed(42 + type_idx)
        self.burst_centers = np.random.uniform(1.0, config.duration - 1.0, 4)
        self.burst_width = 0.4
    
    def compute_intensity(self, t):
        rates = np.full_like(t, self.base_rate, dtype=float)
        
        for center in self.burst_centers:
            gaussian = np.exp(-0.5 * ((t - center) / self.burst_width) ** 2)
            rates += (self.peak_rate - self.base_rate) * gaussian
        
        return rates

class DecayIntensity(IntensityFunction):
    """Exponentially decaying intensity"""
    def __init__(self, type_idx: int, config: DomainConfig):
        super().__init__(type_idx, config)
        self.initial_rate = [20.0, 25.0, 18.0][type_idx]
        self.final_rate = [1.0, 1.5, 2.0][type_idx]
        self.decay_rate = 2.5
    
    def compute_intensity(self, t):
        progress = t / self.config.duration
        rates = self.initial_rate * np.exp(-self.decay_rate * progress) + self.final_rate
        return rates

class AccelIntensity(IntensityFunction):
    """Accelerating intensity (quadratic growth)"""
    def __init__(self, type_idx: int, config: DomainConfig):
        super().__init__(type_idx, config)
        self.initial_rate = [1.0, 1.5, 2.0][type_idx]
        self.final_rate = [20.0, 22.0, 18.0][type_idx]
    
    def compute_intensity(self, t):
        progress = t / self.config.duration
        rates = self.initial_rate + (self.final_rate - self.initial_rate) * (progress ** 2)
        return rates

class PoissonIntensity(IntensityFunction):
    """Constant homogeneous rate"""
    def __init__(self, type_idx: int, config: DomainConfig):
        super().__init__(type_idx, config)
        self.rate = [8.0, 10.0, 6.0][type_idx]
    
    def compute_intensity(self, t):
        return np.full_like(t, self.rate, dtype=float)

class MultiTypeSequenceGenerator:
    """Generate sequences using thinning algorithm with type-specific intensities"""
    def __init__(self, config: DomainConfig, intensity_class):
        self.config = config
        self.intensity_functions = [
            intensity_class(i, config) for i in range(config.num_event_types)
        ]
        # Compute max rate across all types
        time_grid = np.linspace(0, config.duration, 1000)
        max_rates = []
        for func in self.intensity_functions:
            max_rates.append(np.max(func(time_grid)))
        self.max_rate = max(max_rates) * 1.3
    
    def generate_sequence(self) -> EventSequence:
        """Generate sequence with ALL event types using thinning"""
        all_events = []
        
        # Generate events for each type independently
        for event_type in range(1, self.config.num_event_types + 1):
            intensity_func = self.intensity_functions[event_type - 1]
            
            t = 0.0
            type_events = []
            
            while t < self.config.duration:
                # Sample from homogeneous Poisson with max rate
                dt = np.random.exponential(1 / self.max_rate)
                t += dt
                
                if t >= self.config.duration:
                    break
                
                # Accept/reject based on intensity at this time
                current_rate = intensity_func(t)
                if np.random.random() < current_rate / self.max_rate:
                    type_events.append({
                        'type_event': event_type,
                        'time_since_start': t
                    })
            
            all_events.extend(type_events)
        
        # Sort all events by time
        all_events.sort(key=lambda x: x['time_since_start'])
        
        # Add indices and inter-arrival times
        events = []
        last_time = 0.0
        for idx, evt in enumerate(all_events, 1):
            t = evt['time_since_start']
            events.append({
                'idx_event': idx,
                'type_event': evt['type_event'],
                'time_since_start': t,
                'time_since_last_event': t - last_time
            })
            last_time = t
        
        return EventSequence(events, observation_window=self.config.duration)

class MultiDomainDataset:
    """Manages multiple domains with different temporal patterns"""
    def __init__(self):
        self.domains = {}
        self.intensity_classes = {
            'periodic': PeriodicIntensity,
            'bursty': BurstyIntensity,
            'decay': DecayIntensity,
            'accel': AccelIntensity,
            'poisson': PoissonIntensity
        }
    
    def add_domain(self, config: DomainConfig):
        print(f"\nGenerating domain: {config.domain_name} ({config.pattern_type})")
        intensity_class = self.intensity_classes[config.pattern_type]
        generator = MultiTypeSequenceGenerator(config, intensity_class)
        
        sequences = []
        for i in range(config.num_sequences):
            if i % 100 == 0:
                print(f"  {i}/{config.num_sequences}")
            seq = generator.generate_sequence()
            
            # Ensure all types present and minimum length
            types_present = set(seq.types)
            if len(types_present) == config.num_event_types and seq.length >= 5:
                sequences.append(seq)
        
        n = len(sequences)
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)
        
        self.domains[config.domain_name] = {
            'config': config,
            'train': sequences[:n_train],
            'val': sequences[n_train:n_train + n_val],
            'test': sequences[n_train + n_val:],
            'generator': generator
        }
        
        print(f"  Generated: {len(sequences)} valid sequences")
        print(f"  Train: {n_train}, Val: {n_val}, Test: {len(sequences) - n_train - n_val}")
        
        # Statistics
        avg_length = np.mean([s.length for s in sequences])
        type_counts = Counter([t for s in sequences for t in s.types])
        print(f"  Avg events/seq: {avg_length:.1f}")
        print(f"  Type distribution: {dict(type_counts)}")
    
    def get_all_training_data(self) -> List[Tuple[EventSequence, str]]:
        all_data = []
        for domain_name, domain_data in self.domains.items():
            for seq in domain_data['train']:
                all_data.append((seq, domain_name))
        return all_data

# ==================== DOMAIN ADAPTERS ====================

class DomainAdapter(nn.Module):
    """Lightweight adapter for domain-specific fine-tuning"""
    def __init__(self, hidden_dim: int, bottleneck_dim: int = 64):
        super().__init__()
        self.down_project = nn.Linear(hidden_dim, bottleneck_dim)
        self.up_project = nn.Linear(bottleneck_dim, hidden_dim)
        self.activation = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Initialize to near-identity
        nn.init.normal_(self.down_project.weight, std=0.01)
        nn.init.zeros_(self.down_project.bias)
        nn.init.normal_(self.up_project.weight, std=0.01)
        nn.init.zeros_(self.up_project.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.down_project(x)
        x = self.activation(x)
        x = self.up_project(x)
        return self.layer_norm(residual + 0.1 * x)

# ==================== FOUNDATIONAL SURF MODEL ====================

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

class FoundationalSurFModel(nn.Module):
    """SuRF model with proper temporal encoding and domain adapters"""
    def __init__(self, num_event_types: int, hidden_dim: int = 128,
                 num_heads: int = 8, num_layers: int = 4,
                 dropout: float = 0.1, max_time: float = 10.0,
                 adapter_bottleneck: int = 64):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        self.max_time = max_time
        
        # Type embedding (including padding and mask token)
        self.type_embedding = nn.Embedding(num_event_types + 2, hidden_dim, padding_idx=0)
        
        # Absolute time projection
        self.time_projection = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        
        # Positional encoding
        self.time_encoder = PositionalEncoding(hidden_dim, max_time=max_time)
        self.embedding_norm = nn.LayerNorm(hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        
        # Transformer encoder
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout, activation='gelu',
                batch_first=True, norm_first=True
            )
            for _ in range(num_layers)
        ])
        
        # Domain adapters
        self.domain_adapters = nn.ModuleDict()
        self.adapter_bottleneck = adapter_bottleneck
        
        # Time delta encoding for queries
        d_time = hidden_dim // 2
        self.register_buffer('freq_bands',
                           1.0 / (10000 ** (torch.arange(0, d_time, 2).float() / d_time)))
        
        # Intensity prediction network
        self.intensity_net = nn.Sequential(
            nn.Linear(hidden_dim + d_time, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2)  # [log_lambda, alpha]
        )
        
        # Type prediction network
        self.type_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_event_types)
        )
        
        # Masked reconstruction heads
        self.time_reconstructor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.type_reconstructor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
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
    
    def add_domain_adapter(self, domain_name: str):
        if domain_name not in self.domain_adapters:
            adapters = nn.ModuleList([
                DomainAdapter(self.hidden_dim, self.adapter_bottleneck)
                for _ in range(len(self.transformer_layers))
            ])
            self.domain_adapters[domain_name] = adapters
            device = next(self.parameters()).device
            self.domain_adapters[domain_name].to(device)
    
    def encode_query_time(self, t: torch.Tensor) -> torch.Tensor:
        """Encode time delta with sinusoidal features"""
        if t.dim() == 0:
            t = t.unsqueeze(0)
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        
        angles = t * self.freq_bands.unsqueeze(0)
        d_time = self.hidden_dim // 2
        encoding = torch.zeros(*t.shape[:-1], d_time, device=t.device)
        encoding[..., 0::2] = torch.sin(angles[..., :d_time // 2])
        encoding[..., 1::2] = torch.cos(angles[..., :d_time // 2])
        return encoding
    
    def encode_history(self, event_times: torch.Tensor, event_types: torch.Tensor,
                      lengths: torch.Tensor, domain_name: Optional[str] = None,
                      use_adapters: bool = True):
        """Encode event history with proper temporal information"""
        batch_size, seq_len = event_times.shape
        device = event_times.device
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)
        
        # Absolute time encoding
        normalized_times = (event_times / self.max_time).clamp(0, 1).unsqueeze(-1)
        time_features = self.time_projection(normalized_times)
        
        # Combine type + time
        combined_emb = type_emb + time_features
        
        # Add positional encoding
        combined_emb = self.time_encoder(combined_emb, event_times)
        
        x = self.embedding_dropout(self.embedding_norm(combined_emb))
        
        # Causal mask
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)
        padding_mask = torch.arange(seq_len, device=device)[None, :] >= lengths[:, None]
        
        # Apply transformer with optional adapters
        for i, layer in enumerate(self.transformer_layers):
            x = layer(x, src_mask=causal_mask, src_key_padding_mask=padding_mask)
            
            if use_adapters and domain_name and domain_name in self.domain_adapters:
                x = self.domain_adapters[domain_name][i](x)
        
        return x, padding_mask
    
    def compute_intensity(self, history_encoding: torch.Tensor,
                         time_delta: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute intensity with linear extrapolation"""
        batch_size, seq_len, hidden_dim = history_encoding.shape
        device = history_encoding.device
        
        if time_delta is None:
            d_time = self.hidden_dim // 2
            time_features = torch.zeros(batch_size, seq_len, d_time, device=device)
        else:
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
    
    def compute_surf_loss_mle(self, intensities: torch.Tensor, event_times: torch.Tensor,
                              lengths: torch.Tensor, T_obs: torch.Tensor,
                              alpha_slopes: torch.Tensor) -> torch.Tensor:
        """MLE-based SuRF loss with linear intensity"""
        batch_size, max_len = event_times.shape
        device = event_times.device
        
        intensities = intensities.squeeze(-1)
        alpha_slopes = alpha_slopes.squeeze(-1)
        
        # Integral from 0 to first event
        first_times = event_times[:, 0]
        first_lambdas = intensities[:, 0]
        first_alphas = alpha_slopes[:, 0]
        first_integral = first_lambdas * first_times + 0.5 * first_alphas * (first_times ** 2)
        first_mask = (lengths > 0).float()
        total_integral = (first_integral * first_mask).sum()
        
        # Integral between events
        if max_len > 1:
            inter_times = event_times[:, 1:] - event_times[:, :-1]
            inter_times = inter_times.clamp(min=1e-6)
            
            lambda_prev = intensities[:, :-1]
            alpha_prev = alpha_slopes[:, :-1]
            
            linear_integral = lambda_prev * inter_times
            quadratic_integral = 0.5 * alpha_prev * (inter_times ** 2)
            integral_term = linear_integral + quadratic_integral
            
            interval_mask = torch.arange(max_len - 1, device=device)[None, :] < (lengths - 1)[:, None]
            total_integral = total_integral + (integral_term * interval_mask.float()).sum()
        
        # Survival integral
        last_event_idx = (lengths - 1).clamp(min=0)
        last_times = torch.gather(event_times, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_lambdas = torch.gather(intensities, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_alphas = torch.gather(alpha_slopes, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        
        survival_time = (T_obs - last_times).clamp(min=0.0)
        survival_linear = last_lambdas * survival_time
        survival_quadratic = 0.5 * last_alphas * (survival_time ** 2)
        survival_term = (survival_linear + survival_quadratic).sum()
        
        # Log-likelihood at events
        event_mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
        lambda_clamped = intensities.clamp(min=1e-8)
        log_likelihood = (torch.log(lambda_clamped) * event_mask.float()).sum()
        
        # Total loss
        total_loss = total_integral + survival_term - log_likelihood
        num_events = event_mask.sum().item()
        
        return total_loss / max(num_events, 1)
    
    def compute_surf_loss_matching(self, intensities: torch.Tensor, event_times: torch.Tensor,
                               lengths: torch.Tensor, T_obs: torch.Tensor,
                               alpha_slopes: torch.Tensor) -> torch.Tensor:
        """
        Intensity matching loss based on time rescaling theorem.
        Direct formulation: L = sum (Δz_i - 1)^2 + (Δz_survival)^2
        where Δz_i = λ_{i-1}*τ_i + 0.5*α_{i-1}*τ_i^2
        """
        batch_size, max_len = event_times.shape
        device = event_times.device
        
        intensities = intensities.squeeze(-1)
        alpha_slopes = alpha_slopes.squeeze(-1)
        
        # --- 1. Interval Loss (for i=2 to N) ---
        interval_loss = torch.tensor(0.0, device=device)
        if max_len > 1:
            # Compute inter-arrival times
            inter_times = event_times[:, 1:] - event_times[:, :-1]
            inter_times = inter_times.clamp(min=1e-6)
            
            # Get intensity and slope from previous event
            lambda_prev = intensities[:, :-1]
            alpha_prev = alpha_slopes[:, :-1]
            
            # Compute integrated intensity: Δz_i = λ_{i-1}*τ_i + 0.5*α_{i-1}*τ_i²
            integrated_intensity = lambda_prev * inter_times + 0.5 * alpha_prev * inter_times**2
            
            # Loss: (Δz_i - 1)² (target is 1 for exponential(1) random variables)
            squared_error = (integrated_intensity - 1.0) ** 2
            
            # Mask for valid intervals
            interval_mask = torch.arange(max_len - 1, device=device)[None, :] < (lengths - 1)[:, None]
            interval_loss = (squared_error * interval_mask.float()).sum()
        
        # --- 2. Survival Loss (from t_N to T) ---
        # Get last event information
        last_event_idx = (lengths - 1).clamp(min=0)
        last_times = torch.gather(event_times, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_lambdas = torch.gather(intensities, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_alphas = torch.gather(alpha_slopes, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        
        # Compute survival period duration
        survival_time = (T_obs - last_times).clamp(min=0.0)
        
        # Compute integrated intensity in survival period: Δz_surv = λ_N*(T-t_N) + 0.5*α_N*(T-t_N)²
        survival_integrated_intensity = last_lambdas * survival_time + 0.5 * last_alphas * survival_time**2
        
        # Loss: (Δz_surv)² (target is 0 since no events occur)
        survival_loss = (survival_integrated_intensity ** 2).sum()
        
        # --- 3. Combine and Normalize ---
        total_loss = interval_loss + survival_loss
        
        # Normalize by number of intervals: (N-1) inter-event intervals + batch_size survival intervals
        num_intervals = (lengths - 1).clamp(min=0).sum().item() + batch_size
        
        return total_loss / max(num_intervals, 1)
    def compute_type_loss(self, type_logits: torch.Tensor, event_types: torch.Tensor,
                         lengths: torch.Tensor) -> torch.Tensor:
        mask = torch.arange(type_logits.shape[1] - 1, device=type_logits.device)[None, :] < (lengths - 1)[:, None]
        logits = type_logits[:, :-1, :][mask]
        targets = (event_types[:, 1:] - 1)[mask]
        if logits.numel() == 0:
            return torch.tensor(0.0, device=logits.device)
        return F.cross_entropy(logits, targets)
    
    def compute_masked_reconstruction_loss(self, event_times: torch.Tensor, event_types: torch.Tensor,
                                          lengths: torch.Tensor, mask_ratio: float = 0.15) -> Tuple[torch.Tensor, Dict]:
        batch_size, seq_len = event_times.shape
        device = event_times.device
        
        mask = torch.rand(batch_size, seq_len, device=device) < mask_ratio
        padding_mask = torch.arange(seq_len, device=device)[None, :] >= lengths[:, None]
        mask = mask & ~padding_mask
        mask[:, 0] = False
        
        masked_types = event_types.clone()
        masked_types[mask] = self.num_event_types + 1
        
        encoded, _ = self.encode_history(event_times, masked_types, lengths,
                                        domain_name=None, use_adapters=False)
        
        time_recon = self.time_reconstructor(encoded).squeeze(-1)
        type_recon = self.type_reconstructor(encoded)
        
        if mask.sum() > 0:
            time_loss = F.mse_loss(time_recon[mask], event_times[mask])
            type_loss = F.cross_entropy(type_recon[mask], (event_types - 1)[mask])
            total_loss = time_loss + type_loss
        else:
            total_loss = torch.tensor(0.0, device=device)
            time_loss = torch.tensor(0.0, device=device)
            type_loss = torch.tensor(0.0, device=device)
        
        return total_loss, {'total': total_loss.item(), 'time': time_loss.item(), 'type': type_loss.item()}
    
    def forward(self, event_times: torch.Tensor, event_types: torch.Tensor,
               lengths: torch.Tensor, domain_name: Optional[str] = None,
               use_adapters: bool = True):
        history_encoding, mask = self.encode_history(
            event_times, event_types, lengths,
            domain_name=domain_name, use_adapters=use_adapters
        )
        intensity, slopes = self.compute_intensity(history_encoding)
        type_logits = self.type_predictor(history_encoding)
        return intensity, slopes, type_logits, mask
    
    @torch.no_grad()
    def forecast_sequence(self, context_seq: EventSequence, forecast_horizon: float,
                         domain_name: Optional[str] = None, max_events: int = 200) -> EventSequence:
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
            
            history_encoding, _ = self.encode_history(
                times_tensor, types_tensor, lengths_tensor,
                domain_name=domain_name, use_adapters=(domain_name is not None)
            )
            
            intensity, slopes = self.compute_intensity(history_encoding)
            
            lambda_val = intensity[0, -1, 0].item()
            alpha_val = slopes[0, -1, 0].item()
            
            lambda_val = max(lambda_val, 1e-8)
            lambda_val = min(lambda_val, 100.0)
            
            u = np.random.uniform(0, 1)
            z = -np.log(u)
            
            if abs(alpha_val) > 1e-6:
                discriminant = lambda_val ** 2 + 2 * alpha_val * z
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
    def predict_intensity_trace(self, sequence: EventSequence, time_grid: np.ndarray,
                               domain_name: Optional[str] = None) -> np.ndarray:
        """Predict intensity over time grid"""
        self.eval()
        device = next(self.parameters()).device
        intensities = []
        
        for t in time_grid:
            history_times = [s for s in sequence.times if s < t]
            history_types = [sequence.types[i] for i, s in enumerate(sequence.times) if s < t]
            
            if len(history_times) == 0:
                intensities.append(0.5)
                continue
            
            times_tensor = torch.tensor([history_times], dtype=torch.float32, device=device)
            types_tensor = torch.tensor([history_types], dtype=torch.long, device=device)
            lengths_tensor = torch.tensor([len(history_times)], dtype=torch.long, device=device)
            
            history_encoding, _ = self.encode_history(
                times_tensor, types_tensor, lengths_tensor,
                domain_name=domain_name, use_adapters=(domain_name is not None)
            )
            
            time_delta = torch.tensor([[t - history_times[-1]]], dtype=torch.float32, device=device)
            intensity_vals, slope_vals = self.compute_intensity(history_encoding, time_delta=time_delta)
            
            lambda_last = intensity_vals[0, -1, 0].item()
            alpha_last = slope_vals[0, -1, 0].item()
            
            delta_t = t - history_times[-1]
            lambda_t = lambda_last + alpha_last * delta_t
            lambda_t = max(min(lambda_t, 100.0), 1e-8)
            
            intensities.append(lambda_t)
        
        return np.array(intensities)

# ==================== DATA LOADER ====================

class DataLoader:
    def get_batch(self, sequences, indices, device):
        batch_seqs = [sequences[i] for i in indices if sequences[i].length > 1]
        if not batch_seqs:
            return None, None, None, None
        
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

# ==================== TRAINING ====================

def pretrain_foundational_model(model: FoundationalSurFModel, dataset: MultiDomainDataset,
                                num_epochs: int = 200, batch_size: int = 64,
                                lr: float = 1e-3, device: str = 'cpu',
                                loss_type: str = 'matching'):
    print("\n" + "=" * 80)
    print(f"PRE-TRAINING FOUNDATIONAL MODEL (Loss: {loss_type.upper()})")
    print("=" * 80)
    
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    
    loader = DataLoader()
    all_train_data = dataset.get_all_training_data()
    
    best_loss = float('inf')
    train_losses = []
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_surf = 0.0
        epoch_type = 0.0
        epoch_mask = 0.0
        num_batches = 0
        
        np.random.shuffle(all_train_data)
        
        for i in range(0, len(all_train_data), batch_size):
            batch_data = all_train_data[i:i + batch_size]
            
            domain_batches = defaultdict(list)
            for seq, domain in batch_data:
                domain_batches[domain].append(seq)
            
            for domain_name, seqs in domain_batches.items():
                indices = list(range(len(seqs)))
                times, types, lengths, T_obs = loader.get_batch(seqs, indices, device)
                
                if times is None:
                    continue
                
                optimizer.zero_grad(set_to_none=True)
                
                intensity, slopes, type_logits, _ = model(
                    times, types, lengths, domain_name=None, use_adapters=False
                )
                
                # Choose loss type
                if loss_type == 'mle':
                    surf_loss = model.compute_surf_loss_mle(intensity, times, lengths, T_obs, slopes)
                else:  # matching
                    surf_loss = model.compute_surf_loss_matching(intensity, times, lengths, T_obs, slopes)
                
                type_loss = model.compute_type_loss(type_logits, types, lengths)
                mask_loss, _ = model.compute_masked_reconstruction_loss(times, types, lengths, mask_ratio=0.15)
                
                total_loss = surf_loss + 0.5 * type_loss + 0.3 * mask_loss
                
                if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
                    total_loss.backward()
                    # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    
                    epoch_loss += total_loss.item()
                    epoch_surf += surf_loss.item()
                    epoch_type += type_loss.item()
                    epoch_mask += mask_loss.item()
                    num_batches += 1
        
        avg_loss = epoch_loss / max(num_batches, 1)
        train_losses.append(avg_loss)
        scheduler.step()
        
        if avg_loss < best_loss:
            best_loss = avg_loss
        
        if epoch % 20 == 0 or epoch == num_epochs - 1:
            print(f"Epoch {epoch:3d}: Loss={avg_loss:.4f}, "
                  f"SuRF={epoch_surf/max(num_batches,1):.4f}, "
                  f"Type={epoch_type/max(num_batches,1):.4f}, "
                  f"Mask={epoch_mask/max(num_batches,1):.4f}")
    
    print(f"\nPre-training completed! Best loss: {best_loss:.4f}")
    return best_loss, train_losses

def finetune_with_adapters(model: FoundationalSurFModel, domain_name: str,
                          train_seqs: List[EventSequence], val_seqs: List[EventSequence],
                          num_epochs: int = 150, batch_size: int = 32,
                          lr: float = 1e-3, device: str = 'cpu',
                          loss_type: str = 'matching'):
    print(f"\nFine-tuning on domain: {domain_name} (Loss: {loss_type.upper()})")
    
    model.add_domain_adapter(domain_name)
    model.to(device)
    
    # Freeze base model
    for param in model.parameters():
        param.requires_grad = False
    for param in model.domain_adapters[domain_name].parameters():
        param.requires_grad = True
    
    optimizer = torch.optim.AdamW(
        model.domain_adapters[domain_name].parameters(),
        lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    loader = DataLoader()
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        indices = np.random.permutation(len(train_seqs))
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i:i + batch_size]
            times, types, lengths, T_obs = loader.get_batch(train_seqs, batch_idx, device)
            
            if times is None:
                continue
            
            optimizer.zero_grad(set_to_none=True)
            
            intensity, slopes, type_logits, _ = model(
                times, types, lengths, domain_name=domain_name, use_adapters=True
            )
            
            if loss_type == 'mle':
                surf_loss = model.compute_surf_loss_mle(intensity, times, lengths, T_obs, slopes)
            else:
                surf_loss = model.compute_surf_loss_matching(intensity, times, lengths, T_obs, slopes)
            
            type_loss = model.compute_type_loss(type_logits, types, lengths)
            total_loss = surf_loss + 0.5 * type_loss
            
            if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.domain_adapters[domain_name].parameters(), max_norm=1.0
                )
                optimizer.step()
                
                epoch_loss += total_loss.item()
                num_batches += 1
        
        avg_train_loss = epoch_loss / max(num_batches, 1)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for i in range(0, len(val_seqs), batch_size):
                batch_idx = list(range(i, min(i + batch_size, len(val_seqs))))
                times, types, lengths, T_obs = loader.get_batch(val_seqs, batch_idx, device)
                
                if times is None:
                    continue
                
                intensity, slopes, type_logits, _ = model(
                    times, types, lengths, domain_name=domain_name, use_adapters=True
                )
                
                if loss_type == 'mle':
                    surf_loss = model.compute_surf_loss_mle(intensity, times, lengths, T_obs, slopes)
                else:
                    surf_loss = model.compute_surf_loss_matching(intensity, times, lengths, T_obs, slopes)
                
                type_loss = model.compute_type_loss(type_logits, types, lengths)
                total_loss = surf_loss + 0.5 * type_loss
                
                if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
                    val_loss += total_loss.item()
                    val_batches += 1
        
        avg_val_loss = val_loss / max(val_batches, 1)
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        if epoch % 20 == 0 or epoch == num_epochs - 1:
            print(f"  Epoch {epoch:3d}: Train={avg_train_loss:.4f}, Val={avg_val_loss:.4f}")
        
        if patience_counter >= 20:
            print(f"  Early stopping at epoch {epoch}")
            break
    
    print(f"  Best val loss: {best_val_loss:.4f}")
    return best_val_loss

def evaluate_forecasting(model: FoundationalSurFModel, test_seqs: List[EventSequence],
                        domain_name: str, forecast_ratio: float = 0.5,
                        use_adapters: bool = True) -> Dict:
    model.eval()
    
    total_mae_count = 0.0
    total_mae_time = 0.0
    total_type_accuracy = 0.0
    num_sequences = 0
    
    for seq in test_seqs[:40]:
        split_time = seq.T * (1 - forecast_ratio)
        split_idx = sum(1 for t in seq.times if t <= split_time)
        
        context_events = seq.events[:split_idx]
        forecast_true_events = seq.events[split_idx:]
        
        if len(context_events) == 0 or len(forecast_true_events) == 0:
            continue
        
        context_seq = EventSequence(context_events, observation_window=split_time)
        forecast_true = EventSequence(forecast_true_events, observation_window=seq.T)
        
        forecast_horizon = seq.T - context_seq.T
        forecasted_seq = model.forecast_sequence(
            context_seq, forecast_horizon,
            domain_name=domain_name if use_adapters else None,
            max_events=200
        )
        
        count_error = abs(forecasted_seq.length - forecast_true.length)
        total_mae_count += count_error
        
        min_length = min(forecasted_seq.length, forecast_true.length)
        if min_length > 0:
            time_errors = [abs(forecasted_seq.times[i] - forecast_true.times[i])
                          for i in range(min_length)]
            total_mae_time += np.mean(time_errors)
            
            correct_types = sum([forecasted_seq.types[i] == forecast_true.types[i]
                                for i in range(min_length)])
            total_type_accuracy += correct_types / min_length
        
        num_sequences += 1
    
    if num_sequences == 0:
        return {}
    
    return {
        'mae_count': total_mae_count / num_sequences,
        'mae_time': total_mae_time / num_sequences,
        'type_acc': total_type_accuracy / num_sequences,
        'n_seqs': num_sequences
    }

# ==================== VISUALIZATIONS ====================

def plot_domain_patterns(dataset: MultiDomainDataset, save_path: str = 'results_foundational'):
    """Visualize ground truth intensity patterns"""
    os.makedirs(save_path, exist_ok=True)
    
    fig, axes = plt.subplots(len(dataset.domains), 2, figsize=(20, 5 * len(dataset.domains)))
    if len(dataset.domains) == 1:
        axes = [axes]
    
    spike_colors = ['#e74c3c', '#3498db', '#2ecc71']
    
    for idx, (domain_name, domain_data) in enumerate(dataset.domains.items()):
        generator = domain_data['generator']
        config = domain_data['config']
        
        # Left: Sample sequences
        ax_left = axes[idx][0]
        for seq_idx, seq in enumerate(domain_data['test'][:8]):
            y_offset = seq_idx * 0.8
            for t, event_type in zip(seq.times, seq.types):
                ax_left.scatter(t, y_offset, c=spike_colors[event_type - 1],
                              s=100, edgecolors='black', linewidth=0.8, alpha=0.85, marker='|')
        
        ax_left.set_title(f'{domain_name.upper()} - Sample Event Sequences',
                         fontweight='bold', fontsize=14)
        ax_left.set_xlabel('Time', fontsize=12)
        ax_left.set_ylabel('Sequence ID', fontsize=12)
        ax_left.set_yticks([])
        ax_left.grid(alpha=0.3, axis='x')
        ax_left.set_xlim([0, config.duration])
        
        # Right: Ground truth intensities
        ax_right = axes[idx][1]
        time_grid = np.linspace(0, config.duration, 1000)
        
        for type_id in range(config.num_event_types):
            intensity_func = generator.intensity_functions[type_id]
            intensities = intensity_func(time_grid)
            ax_right.plot(time_grid, intensities, lw=3,
                        color=spike_colors[type_id],
                        label=f'Type {type_id + 1}', alpha=0.85)
        
        ax_right.set_title(f'{domain_name.upper()} - Ground Truth Intensities λ*(t)',
                          fontweight='bold', fontsize=14)
        ax_right.set_xlabel('Time', fontsize=12)
        ax_right.set_ylabel('Intensity λ(t)', fontsize=12)
        ax_right.legend(fontsize=11)
        ax_right.grid(alpha=0.3)
        ax_right.set_xlim([0, config.duration])
        ax_right.set_ylim(bottom=0)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'domain_patterns.png'), dpi=300, bbox_inches='tight')
    print(f"Domain patterns saved to {save_path}/domain_patterns.png")
    plt.close()

def visualize_forecasting(dataset: MultiDomainDataset, models_dict: Dict, domain_name: str,
                         num_examples: int = 4, forecast_ratio: float = 0.5,
                         save_path: str = 'results_foundational'):
    """Comprehensive forecasting visualization"""
    os.makedirs(save_path, exist_ok=True)
    
    domain_data = dataset.domains[domain_name]
    test_seqs = domain_data['test'][:num_examples]
    generator = domain_data['generator']
    config = domain_data['config']
    
    spike_colors = ['#e74c3c', '#3498db', '#2ecc71']
    method_colors = {'scratch': '#95a5a6', 'pretrained': '#f39c12', 'finetuned': '#27ae60'}
    
    fig = plt.figure(figsize=(28, 20))
    plt.style.use('seaborn-v0_8-whitegrid')
    gs = fig.add_gridspec(3, 1, hspace=0.35)
    
    # Row 1: Context sequences
    ax1 = fig.add_subplot(gs[0])
    ax1.set_title(f'{domain_name.upper()}: Context (Observed) Portions',
                 fontweight='bold', fontsize=16)
    
    for seq_idx, seq in enumerate(test_seqs):
        split_time = seq.T * (1 - forecast_ratio)
        for t, spike_type in zip(seq.times, seq.types):
            if t <= split_time:
                ax1.scatter(t, seq_idx, c=spike_colors[spike_type-1], s=120,
                           edgecolors='black', linewidth=1.0, zorder=3, alpha=0.85, marker='o')
        ax1.axvline(x=split_time, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
    
    ax1.axvline(x=split_time, color='red', linestyle='--', linewidth=2, alpha=0.7,
               label='Forecast Start')
    ax1.set_xlabel('Time', fontsize=13)
    ax1.set_ylabel('Sequence ID', fontsize=13)
    ax1.set_yticks(range(len(test_seqs)))
    ax1.grid(True, alpha=0.3, axis='x')
    ax1.set_xlim([0, config.duration])
    ax1.legend(fontsize=12)
    
    # Row 2: Forecasts comparison
    ax2 = fig.add_subplot(gs[1])
    ax2.set_title(f'{domain_name.upper()}: Ground Truth vs Model Forecasts',
                 fontweight='bold', fontsize=16)
    
    for seq_idx, seq in enumerate(test_seqs):
        split_time = seq.T * (1 - forecast_ratio)
        split_idx = sum(1 for t in seq.times if t <= split_time)
        
        # Context (lighter)
        for t, spike_type in zip(seq.times[:split_idx], seq.types[:split_idx]):
            ax2.scatter(t, seq_idx, c=spike_colors[spike_type-1], s=100,
                       edgecolors='black', linewidth=0.8, zorder=2, alpha=0.3, marker='o')
        
        # Ground truth forecast
        for t, spike_type in zip(seq.times[split_idx:], seq.types[split_idx:]):
            ax2.scatter(t, seq_idx, c=spike_colors[spike_type-1], s=120,
                       edgecolors='black', linewidth=1.0, zorder=3, alpha=0.85, marker='o')
        
        # Generate forecasts
        context_events = seq.events[:split_idx]
        if len(context_events) > 0:
            context_seq = EventSequence(context_events, observation_window=split_time)
            forecast_horizon = seq.T - split_time
            
            y_offsets = {'scratch': -0.15, 'pretrained': -0.3, 'finetuned': -0.45}
            markers = {'scratch': 'x', 'pretrained': 's', 'finetuned': '^'}
            
            for method_name, model in models_dict.items():
                model.eval()
                use_adapters = (method_name == 'finetuned')
                domain_for_forecast = domain_name if use_adapters else None
                
                forecasted_seq = model.forecast_sequence(
                    context_seq, forecast_horizon,
                    domain_name=domain_for_forecast, max_events=200
                )
                
                y_pos = seq_idx + y_offsets[method_name]
                for t, spike_type in zip(forecasted_seq.times, forecasted_seq.types):
                    ax2.scatter(t, y_pos, c=method_colors[method_name], s=100,
                               edgecolors='black', linewidth=1.2, zorder=4, alpha=0.8,
                               marker=markers[method_name])
        
        ax2.axvline(x=split_time, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
    
    ax2.set_xlabel('Time', fontsize=13)
    ax2.set_ylabel('Sequence ID', fontsize=13)
    ax2.set_yticks(range(len(test_seqs)))
    ax2.grid(True, alpha=0.3, axis='x')
    ax2.set_xlim([0, config.duration])
    
    # Custom legend
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=8,
                   label='Context', markeredgecolor='black', markeredgewidth=0.8, alpha=0.3),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10,
                   label='Ground Truth', markeredgecolor='black', markeredgewidth=1),
        plt.Line2D([0], [0], marker='x', color='w', markerfacecolor=method_colors['scratch'],
                   markersize=10, label='Scratch', markeredgecolor='black', markeredgewidth=1.2),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor=method_colors['pretrained'],
                   markersize=10, label='Pre-trained', markeredgecolor='black', markeredgewidth=1.2),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor=method_colors['finetuned'],
                   markersize=10, label='Fine-tuned', markeredgecolor='black', markeredgewidth=1.2),
    ]
    ax2.legend(handles=legend_elements, loc='upper left', framealpha=0.95, fontsize=11, ncol=5)
    
    # Row 3: Intensity functions
    ax3 = fig.add_subplot(gs[2])
    ax3.set_title(f'{domain_name.upper()}: Predicted vs Ground Truth Intensity Functions',
                 fontweight='bold', fontsize=16)
    
    time_grid = np.linspace(0, config.duration, 800)
    split_time = config.duration * (1 - forecast_ratio)
    
    # Ground truth intensities
    for type_id in range(config.num_event_types):
        intensity_func = generator.intensity_functions[type_id]
        intensities = intensity_func(time_grid)
        ax3.plot(time_grid, intensities, lw=4,
                color=spike_colors[type_id], alpha=0.4, linestyle='-',
                label=f'True λ*(t) Type {type_id + 1}')
    
    # Predicted intensities for first sequence
    if len(test_seqs) > 0:
        seq = test_seqs[0]
        device = next(models_dict['finetuned'].parameters()).device
        
        for method_name, model in models_dict.items():
            model.eval()
            use_adapters = (method_name == 'finetuned')
            domain_for_pred = domain_name if use_adapters else None
            
            intensities = model.predict_intensity_trace(seq, time_grid, domain_name=domain_for_pred)
            
            linestyle = '-' if method_name == 'finetuned' else ('--' if method_name == 'pretrained' else ':')
            linewidth = 3.0 if method_name == 'finetuned' else 2.5
            ax3.plot(time_grid, intensities,
                    color=method_colors[method_name], linestyle=linestyle,
                    linewidth=linewidth, label=f'{method_name.capitalize()} λ(t)', alpha=0.9)
    
    ax3.axvspan(split_time, config.duration, alpha=0.15, color='red', zorder=0, label='Forecast Region')
    ax3.axvline(x=split_time, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax3.set_xlabel('Time', fontsize=13)
    ax3.set_ylabel('Intensity λ(t)', fontsize=13)
    ax3.legend(fontsize=10, loc='upper right', ncol=2, framealpha=0.95)
    ax3.grid(alpha=0.3)
    ax3.set_xlim([0, config.duration])
    ax3.set_ylim(bottom=0)
    
    plt.tight_layout()
    filename = f'forecasting_{domain_name}.png'
    plt.savefig(os.path.join(save_path, filename), dpi=300, bbox_inches='tight')
    print(f"  Saved: {filename}")
    plt.close()

def plot_metrics_comparison(results: Dict, save_path: str = 'results_foundational'):
    os.makedirs(save_path, exist_ok=True)
    
    domains = list(results.keys())
    methods = ['scratch', 'pretrained', 'finetuned']
    metrics = ['mae_count', 'mae_time', 'type_acc']
    metric_names = ['MAE Event Count', 'MAE Event Timing', 'Type Accuracy']
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    
    for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx]
        x = np.arange(len(domains))
        width = 0.25
        
        for i, method in enumerate(methods):
            values = [results[d][method].get(metric, 0) for d in domains]
            ax.bar(x + i * width, values, width, label=method.capitalize(),
                  color=['#95a5a6', '#f39c12', '#27ae60'][i], alpha=0.8)
        
        ax.set_xlabel('Domain', fontsize=13, fontweight='bold')
        ax.set_ylabel(name, fontsize=13, fontweight='bold')
        ax.set_title(name, fontsize=15, fontweight='bold')
        ax.set_xticks(x + width)
        ax.set_xticklabels(domains, rotation=0)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
    print("Metrics comparison saved")
    plt.close()

def plot_training_curves(train_losses: List[float], save_path: str = 'results_foundational'):
    """Plot training loss curves"""
    os.makedirs(save_path, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_losses, lw=2, color='#3498db', alpha=0.8)
    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Training Loss', fontsize=13, fontweight='bold')
    ax.set_title('Pre-training Loss Curve', fontsize=15, fontweight='bold')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_curves.png'), dpi=300, bbox_inches='tight')
    print("Training curves saved")
    plt.close()

# ==================== MAIN ====================

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    print("\n" + "=" * 80)
    print("FOUNDATIONAL SURF MODEL FOR IRREGULAR TIME SERIES")
    print("=" * 80)
    
    # Create multi-domain dataset
    dataset = MultiDomainDataset()
    domain_configs = [
        DomainConfig('periodic', num_sequences=400, pattern_type='periodic'),
        DomainConfig('bursty', num_sequences=400, pattern_type='bursty'),
        DomainConfig('decay', num_sequences=400, pattern_type='decay'),
        DomainConfig('accel', num_sequences=400, pattern_type='accel'),
        DomainConfig('poisson', num_sequences=400, pattern_type='poisson'),
    ]
    
    for config in domain_configs:
        dataset.add_domain(config)
    
    # Visualize patterns
    print("\n" + "=" * 80)
    print("VISUALIZING DOMAIN PATTERNS")
    print("=" * 80)
    plot_domain_patterns(dataset)
    
    # Initialize model
    model = FoundationalSurFModel(
        num_event_types=3, hidden_dim=128, num_heads=8,
        num_layers=4, dropout=0.1, max_time=10.0, adapter_bottleneck=64
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Pre-train with chosen loss type
    loss_type = 'matching'  # or 'mle'
    best_loss, train_losses = pretrain_foundational_model(
        model, dataset, num_epochs=100, batch_size=64, lr=1e-3, 
        device=device, loss_type=loss_type
    )
    
    # Plot training curves
    plot_training_curves(train_losses)
    
    pretrained_state = deepcopy(model.state_dict())
    
    # Evaluate across domains
    results = {}
    all_models = {}
    
    for domain_name, domain_data in dataset.domains.items():
        print(f"\n{'=' * 80}")
        print(f"EVALUATING: {domain_name.upper()}")
        print(f"{'=' * 80}")
        
        results[domain_name] = {}
        all_models[domain_name] = {}
        loader = DataLoader()
        
        # 1. From scratch
        print("[1/3] Training from scratch...")
        model_scratch = FoundationalSurFModel(
            num_event_types=3, hidden_dim=128, num_heads=8,
            num_layers=4, dropout=0.1, max_time=10.0
        ).to(device)
        
        optimizer = torch.optim.AdamW(model_scratch.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150)
        
        for epoch in range(150):
            model_scratch.train()
            indices = np.random.permutation(len(domain_data['train']))
            for i in range(0, len(indices), 32):
                batch_idx = indices[i:i + 32]
                times, types, lengths, T_obs = loader.get_batch(domain_data['train'], batch_idx, device)
                if times is None:
                    continue
                
                optimizer.zero_grad()
                intensity, slopes, type_logits, _ = model_scratch(times, types, lengths)
                
                if loss_type == 'mle':
                    surf_loss = model_scratch.compute_surf_loss_mle(intensity, times, lengths, T_obs, slopes)
                else:
                    surf_loss = model_scratch.compute_surf_loss_matching(intensity, times, lengths, T_obs, slopes)
                
                type_loss = model_scratch.compute_type_loss(type_logits, types, lengths)
                loss = surf_loss + 0.5 * type_loss
                
                if not torch.isnan(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model_scratch.parameters(), 1.0)
                    optimizer.step()
            scheduler.step()
        
        all_models[domain_name]['scratch'] = model_scratch
        results[domain_name]['scratch'] = evaluate_forecasting(
            model_scratch, domain_data['test'], domain_name, forecast_ratio=0.5, use_adapters=False
        )
        print(f"  Scratch: {results[domain_name]['scratch']}")
        
        # 2. Pre-trained
        print("[2/3] Using pre-trained model...")
        model.domain_adapters = nn.ModuleDict()
        model.load_state_dict(pretrained_state, strict=False)
        model.to(device).eval()
        
        all_models[domain_name]['pretrained'] = deepcopy(model)
        results[domain_name]['pretrained'] = evaluate_forecasting(
            model, domain_data['test'], domain_name, forecast_ratio=0.5, use_adapters=False
        )
        print(f"  Pre-trained: {results[domain_name]['pretrained']}")
        
        # 3. Fine-tuned
        print("[3/3] Fine-tuning with adapters...")
        model.domain_adapters = nn.ModuleDict()
        model.load_state_dict(pretrained_state, strict=False)
        model.to(device)
        
        finetune_with_adapters(
            model, domain_name, domain_data['train'], domain_data['val'],
            num_epochs=150, batch_size=32, lr=1e-3, device=device, loss_type=loss_type
        )
        
        all_models[domain_name]['finetuned'] = deepcopy(model)
        results[domain_name]['finetuned'] = evaluate_forecasting(
            model, domain_data['test'], domain_name, forecast_ratio=0.5, use_adapters=True
        )
        print(f"  Fine-tuned: {results[domain_name]['finetuned']}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    
    for domain_name in results:
        print(f"\n{domain_name.upper()}:")
        for method in ['scratch', 'pretrained', 'finetuned']:
            m = results[domain_name][method]
            print(f"  {method:12s}: Count={m.get('mae_count', 0):5.2f}, "
                  f"Time={m.get('mae_time', 0):5.4f}, Acc={m.get('type_acc', 0):5.2%}")
        
        if results[domain_name]['scratch']['mae_count'] > 0:
            improvement = (results[domain_name]['scratch']['mae_count'] -
                          results[domain_name]['finetuned']['mae_count']) / \
                         results[domain_name]['scratch']['mae_count'] * 100
            print(f"  → Improvement: {improvement:+.1f}%")
    
    # Generate visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    plot_metrics_comparison(results)
    
    for domain_name in dataset.domains.keys():
        print(f"\nVisualizing {domain_name}...")
        visualize_forecasting(dataset, all_models[domain_name], domain_name, num_examples=4)
    
    print("\n" + "=" * 80)
    print("COMPLETE!")
    print("=" * 80)

if __name__ == "__main__":
    main()