# Add these imports at the top of your file
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.cuda import amp  # <-- This was missing!
from scipy.integrate import solve_ivp  # <-- This was also missing for ODE solver!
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

class TPPDataLoader:
    """Enhanced data loader with observation window support"""
    
    def __init__(self, data_dir: str, dataset_name: str, device: str = 'cpu', random_seed: int = 42):
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.device = device
        self.random_seed = random_seed
        self.train_data = None
        self.dev_data = None
        self.test_data = None
        self.num_event_types = 0
        self.max_sequence_length = 0
        self.max_time_horizon = 0.0
        self.data_hash = None
        
    def load_data(self):
        """Load and pre-process data with consistent splits"""
        print(f"Loading {self.dataset_name} dataset with seed {self.random_seed}...")
        
        train_path = os.path.join(self.data_dir, self.dataset_name, 'train.pkl')
        dev_path = os.path.join(self.data_dir, self.dataset_name, 'dev.pkl')
        test_path = os.path.join(self.data_dir, self.dataset_name, 'test.pkl')
        
        load_kwargs = {'encoding': 'latin1'} if self.dataset_name == 'retweet' else {}
        
        with open(train_path, 'rb') as f:
            train_dict = pickle.load(f, **load_kwargs)
        with open(dev_path, 'rb') as f:
            dev_dict = pickle.load(f, **load_kwargs)
        with open(test_path, 'rb') as f:
            test_dict = pickle.load(f, **load_kwargs)
        
        train_raw = train_dict['train'] if 'train' in train_dict else train_dict['sequences']
        dev_raw = dev_dict['dev'] if 'dev' in dev_dict else dev_dict.get('valid', dev_dict.get('sequences', []))
        test_raw = test_dict['test'] if 'test' in test_dict else test_dict['sequences']
        
        self.num_event_types = train_dict.get('dim_process', 
                                            dev_dict.get('dim_process', 
                                                        test_dict.get('dim_process', 10)))
        
        self.train_data = [self._parse_sequence(seq) for seq in train_raw]
        self.dev_data = [self._parse_sequence(seq) for seq in dev_raw]
        self.test_data = [self._parse_sequence(seq) for seq in test_raw]
        
        self.train_data = [seq for seq in self.train_data if seq.length > 1]
        self.dev_data = [seq for seq in self.dev_data if seq.length > 1]
        self.test_data = [seq for seq in self.test_data if seq.length > 1]
        
        self._compute_statistics()
        self._create_data_hash()
        
        print(f"Dataset loaded:")
        print(f"  Train: {len(self.train_data)}")
        print(f"  Dev: {len(self.dev_data)}")
        print(f"  Test: {len(self.test_data)}")
        print(f"  Event types: {self.num_event_types}")

    def _create_data_hash(self):
        import hashlib
        test_repr = []
        for seq in self.test_data[:10]:
            test_repr.append(f"{seq.length}_{seq.times[:3]}_{seq.types[:3]}")
        self.data_hash = hashlib.md5('|'.join(test_repr).encode()).hexdigest()

    def _parse_sequence(self, seq_data):
        """Parse sequence with observation window"""
        events = []
        max_time = 0.0
        
        try:
            if isinstance(seq_data, list):
                for i, event in enumerate(seq_data):
                    if isinstance(event, dict):
                        time_val = event.get('time_since_start', 
                                        event.get('time', 
                                                event.get('timestamp', 
                                                        event.get('t', 0.0))))
                        type_val = event.get('type_event',
                                        event.get('event_type',
                                                event.get('type',
                                                        event.get('mark', 1))))
                        
                        if i == 0:
                            time_since_last = 0.0
                            if time_val == 0.0:
                                time_val = 0.001
                        else:
                            time_since_last = time_val - events[-1]['time_since_start']
                        
                        events.append({
                            'idx_event': i + 1,
                            'type_event': int(type_val),
                            'time_since_start': float(time_val),
                            'time_since_last_event': float(max(time_since_last, 0.001))
                        })
                        max_time = max(max_time, float(time_val))
                    
                    elif isinstance(event, (list, tuple)) and len(event) >= 2:
                        time_val = float(event[0])
                        type_val = int(event[1])
                        
                        if i == 0:
                            time_since_last = 0.0
                            if time_val == 0.0:
                                time_val = 0.001
                        else:
                            time_since_last = time_val - events[-1]['time_since_start']
                        
                        events.append({
                            'idx_event': i + 1,
                            'type_event': type_val,
                            'time_since_start': time_val,
                            'time_since_last_event': float(max(time_since_last, 0.001))
                        })
                        max_time = max(max_time, time_val)
            
            return EventSequence(events, observation_window=max_time * 1.1)
            
        except Exception as e:
            print(f"Error parsing sequence: {e}")
            return EventSequence([])

    def _compute_statistics(self):
        all_sequences = self.train_data + self.dev_data + self.test_data
        self.max_sequence_length = max(seq.length for seq in all_sequences if seq.length > 0)
        self.max_time_horizon = max(seq.T for seq in all_sequences if seq.T > 0)

    def get_batch(self, sequences, indices, device):
        """Create batch with observation windows"""
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None, None, None, None
        
        batch_size = len(batch_sequences)
        max_len = max(seq.length for seq in batch_sequences)
        
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        T_obs = torch.zeros(batch_size, device=device, dtype=torch.float32)
        
        for i, seq in enumerate(batch_sequences):
            seq_len = seq.length
            lengths[i] = seq_len
            T_obs[i] = seq.T
            
            times_tensor = torch.tensor(seq.times, dtype=torch.float32)
            types_tensor = torch.tensor(seq.types, dtype=torch.long)
            
            event_times[i, :seq_len] = times_tensor.to(device)
            event_types[i, :seq_len] = types_tensor.to(device)
        
        return event_times, event_types, lengths, T_obs

    def get_test_sequences_for_prediction(self, max_sequences: int = None):
        if max_sequences is None:
            return self.test_data
        else:
            np.random.seed(self.random_seed)
            indices = np.random.choice(len(self.test_data), 
                                    min(max_sequences, len(self.test_data)), 
                                    replace=False)
            return [self.test_data[i] for i in sorted(indices)]

# ==================== BASELINE MODELS (Enhanced for Multi-step Prediction) ====================
class RMTPPModel(nn.Module):
    """Simplified RMTPP - Single layer, cleaner structure"""
    
    def __init__(self, num_event_types: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        
        # Simple embeddings (padding_idx=0 for compatibility)
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim, padding_idx=0)
        
        # Single LSTM layer
        self.rnn = nn.LSTM(hidden_dim + 1, hidden_dim, batch_first=True)
        
        # Simple output heads
        self.intensity_layer = nn.Linear(hidden_dim, 1)
        self.type_layer = nn.Linear(hidden_dim, num_event_types)
        
    def forward(self, event_times, event_types, lengths):
        batch_size, seq_len = event_times.shape
        
        # Inter-event times
        inter_times = torch.zeros_like(event_times)
        inter_times[:, 1:] = event_times[:, 1:] - event_times[:, :-1]
        inter_times = torch.clamp(inter_times, min=1e-6)
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)
        
        # Combine type + inter-time
        inputs = torch.cat([type_emb, inter_times.unsqueeze(-1)], dim=-1)
        
        # RNN
        rnn_out, _ = self.rnn(inputs)
        
        # Outputs
        intensity = F.softplus(self.intensity_layer(rnn_out)) + 0.01
        type_logits = self.type_layer(rnn_out)
        
        return intensity, type_logits
    
    def predict_next_events(self, history_times: List[float], history_types: List[int], 
                           k_steps: int = 1, max_time: float = None) -> List[Tuple[float, int]]:
        """Predict next k events"""
        self.eval()
        device = next(self.parameters()).device
        predictions = []
        
        with torch.no_grad():
            current_times = history_times.copy()
            current_types = history_types.copy()
            
            for step in range(k_steps):
                times_t = torch.tensor([current_times], dtype=torch.float32, device=device)
                types_t = torch.tensor([current_types], dtype=torch.long, device=device)
                lengths_t = torch.tensor([len(current_times)], device=device)
                
                intensity, type_logits = self.forward(times_t, types_t, lengths_t)
                
                # Sample next time
                lambda_val = max(intensity[0, -1].item(), 1e-6)
                inter_time = np.random.exponential(1.0 / lambda_val)
                next_time = current_times[-1] + inter_time
                
                if max_time and next_time > max_time:
                    break
                
                # Sample type (convert back to 1-indexed)
                type_probs = F.softmax(type_logits[0, -1], dim=0)
                next_type = torch.multinomial(type_probs, 1).item() + 1
                
                predictions.append((next_time, next_type))
                current_times.append(next_time)
                current_types.append(next_type)
        
        return predictions


class NHPModel(nn.Module):
    """Simplified NHP - Basic Hawkes process"""
    
    def __init__(self, num_event_types: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        
        # Simple embeddings
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim, padding_idx=0)
        
        # Single LSTM
        self.rnn = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        
        # Hawkes intensity
        self.base_intensity = nn.Parameter(torch.ones(1) * 0.1)
        self.intensity_layer = nn.Linear(hidden_dim, 1)
        
        # Type prediction
        self.type_layer = nn.Linear(hidden_dim, num_event_types)
        
    def forward(self, event_times, event_types, lengths):
        batch_size, seq_len = event_times.shape
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)
        
        # RNN encoding
        hidden_states, _ = self.rnn(type_emb)
        
        # Intensity: base + learned component
        base = F.softplus(self.base_intensity).expand(batch_size, seq_len, 1)
        learned = F.softplus(self.intensity_layer(hidden_states))
        intensity = base + learned
        intensity = torch.clamp(intensity, min=0.01, max=10.0)
        
        # Type logits
        type_logits = self.type_layer(hidden_states)
        
        return intensity, type_logits
    
    def predict_next_events(self, history_times: List[float], history_types: List[int], 
                           k_steps: int = 1, max_time: float = None) -> List[Tuple[float, int]]:
        """Predict next k events"""
        self.eval()
        device = next(self.parameters()).device
        predictions = []
        
        with torch.no_grad():
            current_times = history_times.copy()
            current_types = history_types.copy()
            
            for step in range(k_steps):
                times_t = torch.tensor([current_times], dtype=torch.float32, device=device)
                types_t = torch.tensor([current_types], dtype=torch.long, device=device)
                lengths_t = torch.tensor([len(current_times)], device=device)
                
                intensity, type_logits = self.forward(times_t, types_t, lengths_t)
                
                # Sample next time
                lambda_val = max(intensity[0, -1].item(), 1e-6)
                inter_time = np.random.exponential(1.0 / lambda_val)
                next_time = current_times[-1] + inter_time
                
                if max_time and next_time > max_time:
                    break
                
                # Sample type (convert back to 1-indexed)
                type_probs = F.softmax(type_logits[0, -1], dim=0)
                next_type = torch.multinomial(type_probs, 1).item() + 1
                
                predictions.append((next_time, next_type))
                current_times.append(next_time)
                current_types.append(next_type)
        
        return predictions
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
class SurFTPPModel(nn.Module):
    """
    Fixed SurF using inter-arrival times (like baselines) instead of absolute times
    """
    
    def __init__(self, num_event_types: int, hidden_dim: int = 128, 
                 num_heads: int = 8, num_layers: int = 4, 
                 dropout: float = 0.1, max_time: float = 50.0):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        self.max_time = max_time
        
        # Type embedding
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim, padding_idx=0)
        
        # Inter-arrival time projection (log-transformed)
        self.time_projection = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.embedding_norm = nn.LayerNorm(hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        
        # Decoder-only transformer
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Time delta encoder for intensity computation
        d_time = hidden_dim // 2
        self.time_delta_encoder = nn.Sequential(
            nn.Linear(1, d_time * 2),
            nn.LayerNorm(d_time * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_time * 2, d_time),
            nn.LayerNorm(d_time),
            nn.GELU(),
            nn.Linear(d_time, d_time)
        )
        
        # Intensity network (outputs lambda and alpha)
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
        
        # Type predictor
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
        """Encode time delta for intensity computation"""
        if t.dim() == 0:
            t = t.unsqueeze(0)
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        elif t.shape[-1] != 1:
            t = t.unsqueeze(-1)
        
        # Log-transform for stability
        log_t = torch.log(t + 1.0)
        encoding = self.time_delta_encoder(log_t)
        
        return encoding
    
    def encode_history(self, event_times: torch.Tensor, event_types: torch.Tensor, lengths: torch.Tensor):
        """
        FIXED: Use inter-arrival times (like baselines) instead of absolute times
        """
        batch_size, seq_len = event_times.shape
        device = event_times.device
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)
        
        # Compute inter-arrival times (like RMTPP/NHP)
        inter_times = torch.zeros_like(event_times)
        inter_times[:, 1:] = event_times[:, 1:] - event_times[:, :-1]
        inter_times = inter_times.clamp(min=1e-6)
        
        # Log-transform for stability (handles high variance in retweet)
        log_inter_times = torch.log(inter_times + 1.0)
        time_features = self.time_projection(log_inter_times.unsqueeze(-1))
        
        # Combine type + time encoding
        combined_emb = type_emb + time_features
        input_features = self.embedding_dropout(self.embedding_norm(combined_emb))
        
        # Decoder-only forward pass
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)
        padding_mask = torch.arange(seq_len, device=device)[None, :] >= lengths[:, None]
        
        decoded = self.decoder(
            tgt=input_features,
            memory=input_features,
            tgt_mask=causal_mask,
            memory_mask=causal_mask,
            tgt_key_padding_mask=padding_mask,
            memory_key_padding_mask=padding_mask
        )
        
        return decoded, padding_mask
    
    def compute_intensity_with_slope(self, history_encoding: torch.Tensor, 
                                     time_delta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute intensity using time delta encoding"""
        batch_size, seq_len, hidden_dim = history_encoding.shape
        
        # Encode time delta
        if time_delta.dim() == 2:
            time_delta = time_delta.unsqueeze(-1)
        
        time_features = self.encode_query_time(time_delta)
        
        # Combine history + time
        combined = torch.cat([history_encoding, time_features], dim=-1)
        outputs = self.intensity_net(combined)
        
        log_lambda = outputs[..., 0:1]
        alpha_raw = outputs[..., 1:2]
        
        # Convert from log-space
        intensities = torch.exp(log_lambda).clamp(min=1e-8, max=100.0)
        slopes = torch.tanh(alpha_raw) * 2.0
        
        return intensities, slopes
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
    def compute_surf_loss_linear(self, intensities: torch.Tensor, event_times: torch.Tensor,
                                 lengths: torch.Tensor, T_obs: torch.Tensor,
                                 alpha_slopes: torch.Tensor) -> torch.Tensor:
        """SurF loss with linear intensity"""
        batch_size, max_len = event_times.shape
        device = event_times.device
        
        intensities = intensities.squeeze(-1)
        alpha_slopes = alpha_slopes.squeeze(-1)
        
        # Integral from 0 to t₁
        first_times = event_times[:, 0]
        first_lambdas = intensities[:, 0]
        first_alphas = alpha_slopes[:, 0]
        
        first_integral = first_lambdas * first_times + 0.5 * first_alphas * (first_times ** 2)
        first_mask = (lengths > 0).float()
        total_integral = (first_integral * first_mask).sum()
        
        # Integral from tᵢ to tᵢ₊₁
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
        
        # Survival term
        last_event_idx = (lengths - 1).clamp(min=0)
        last_times = torch.gather(event_times, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_lambdas = torch.gather(intensities, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_alphas = torch.gather(alpha_slopes, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        
        survival_time = (T_obs - last_times).clamp(min=0.0)
        survival_linear = last_lambdas * survival_time
        survival_quadratic = 0.5 * last_alphas * (survival_time ** 2)
        survival_term = (survival_linear + survival_quadratic).sum()
        
        # Log-likelihood
        event_mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
        lambda_clamped = intensities.clamp(min=1e-8)
        log_likelihood = (torch.log(lambda_clamped) * event_mask.float()).sum()
        
        total_loss = total_integral + survival_term - log_likelihood
        num_events = event_mask.sum().item()
        
        return total_loss / max(num_events, 1)
    
    def compute_type_loss(self, type_logits: torch.Tensor, event_types: torch.Tensor, 
                         lengths: torch.Tensor) -> torch.Tensor:
        """Type prediction loss"""
        batch_size = event_types.shape[0]
        device = event_types.device
        
        all_logits = []
        all_targets = []
        
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len > 1:
                targets = event_types[i, 1:seq_len] - 1
                logits = type_logits[i, :seq_len-1]
                
                valid_mask = (targets >= 0) & (targets < self.num_event_types)
                
                if valid_mask.any():
                    all_logits.append(logits[valid_mask])
                    all_targets.append(targets[valid_mask])
        
        if all_logits:
            return F.cross_entropy(torch.cat(all_logits), torch.cat(all_targets))
        else:
            return torch.tensor(0.0, device=device)
    
    def forward(self, event_times: torch.Tensor, event_types: torch.Tensor, 
                lengths: torch.Tensor):
        """Forward pass"""
        history_encoding, mask = self.encode_history(event_times, event_types, lengths)
        
        # Compute time deltas
        batch_size, seq_len = event_times.shape
        time_deltas = torch.zeros_like(event_times)
        time_deltas[:, 1:] = event_times[:, 1:] - event_times[:, :-1]
        time_deltas = time_deltas.clamp(min=1e-6)
        
        intensity, slopes = self.compute_intensity_with_slope(history_encoding, time_deltas)
        type_logits = self.type_predictor(history_encoding)
        
        return intensity, slopes, type_logits, mask
    
    def predict_next_events(self, history_times: List[float], history_types: List[int], 
                           k_steps: int = 1, max_time: float = None) -> List[Tuple[float, int]]:
        """Multi-step prediction"""
        self.eval()
        device = next(self.parameters()).device
        predictions = []
        
        with torch.no_grad():
            current_times = history_times.copy()
            current_types = history_types.copy()
            
            for step in range(k_steps):
                times_t = torch.tensor([current_times], dtype=torch.float32, device=device)
                types_t = torch.tensor([current_types], dtype=torch.long, device=device)
                lengths_t = torch.tensor([len(current_times)], device=device)
                
                history_encoding, _ = self.encode_history(times_t, types_t, lengths_t)
                
                # Use last inter-arrival time as delta
                last_delta = torch.tensor([[current_times[-1] - current_times[-2]]] if len(current_times) > 1 
                                         else [[1.0]], device=device, dtype=torch.float32)
                
                intensity, slopes = self.compute_intensity_with_slope(
                    history_encoding[:, -1:, :], last_delta
                )
                
                lambda_val = max(intensity[0, 0, 0].item(), 1e-8)
                alpha_val = slopes[0, 0, 0].item()
                
                # Inverse transform sampling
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
                next_time = current_times[-1] + inter_time
                
                if max_time and next_time > max_time:
                    break
                
                # Sample type
                type_logits = self.type_predictor(history_encoding[0, -1])
                type_probs = F.softmax(type_logits, dim=0).cpu().numpy()
                next_type = np.random.choice(self.num_event_types, p=type_probs) + 1
                
                predictions.append((next_time, next_type))
                current_times.append(next_time)
                current_types.append(next_type)
        
        return predictions
def compute_optimal_transport_distance_simple(pred_sequences: List[EventSequence], 
                                            true_sequences: List[EventSequence]) -> float:
    """Simple OTD computation for baseline comparison"""
    def sequence_features(seq):
        if seq.length == 0:
            return np.zeros(3)
        
        times = np.array(seq.times)
        return np.array([
            seq.length,
            times[-1] if len(times) > 0 else 0,
            np.mean(np.diff(times)) if len(times) > 1 else 0
        ])
    
    # Sample sequences for computational efficiency
    max_samples = 50
    pred_sample = pred_sequences[:max_samples]
    true_sample = true_sequences[:max_samples]
    
    pred_features = np.array([sequence_features(seq) for seq in pred_sample])
    true_features = np.array([sequence_features(seq) for seq in true_sample])
    
    # Compute distance matrix
    dist_matrix = cdist(pred_features, true_features, metric='euclidean')
    
    # Solve optimal transport
    row_ind, col_ind = linear_sum_assignment(dist_matrix)
    otd = dist_matrix[row_ind, col_ind].mean()
    
    return otd

def evaluate_multistep_predictions(model, test_sequences: List[EventSequence], 
                                 k_values: List[int], device: str, num_samples: int = None) -> Dict:
    """Evaluate multi-step predictions for k=1,2,...,K on ALL test sequences"""
    model.eval()
    
    # CHANGE: Use ALL sequences if num_samples is None
    if num_samples is None:
        evaluation_sequences = test_sequences
        print(f"  Evaluating on ALL {len(test_sequences)} test sequences")
    else:
        evaluation_sequences = test_sequences[:num_samples]
        print(f"  Evaluating on {len(evaluation_sequences)} test sequences")
    
    multistep_results = {}
    
    for k in k_values:
        print(f"  Evaluating {k}-step prediction...")
        
        k_results = {
            'time_errors': [],
            'type_errors': [],
            'predicted_sequences': [],
            'true_sequences': []
        }
        
        valid_predictions = 0
        
        for seq_idx, seq in enumerate(evaluation_sequences):
            if seq.length <= k + 1:  # Need at least k+1 events for k-step prediction
                continue
            
            # CHANGE: Progress reporting for large datasets
            if seq_idx % 100 == 0 and seq_idx > 0:
                print(f"    Processed {seq_idx}/{len(evaluation_sequences)} sequences")
                
            # Use first part of sequence as history
            history_len = max(2, seq.length - k)
            history_times = seq.times[:history_len]
            history_types = seq.types[:history_len]
            
            # True future events
            true_future = [(seq.times[i], seq.types[i]) for i in range(history_len, min(history_len + k, seq.length))]
            
            if not true_future:
                continue
            
            try:
                # Predict next k events
                max_prediction_time = seq.times[-1] * 1.5  # Reasonable horizon
                predicted_events = model.predict_next_events(
                    history_times, history_types, k_steps=k, max_time=max_prediction_time
                )
                
                if not predicted_events:
                    continue
                
                # Compare predictions with true events
                for i, (pred_time, pred_type) in enumerate(predicted_events):
                    if i < len(true_future):
                        true_time, true_type = true_future[i]
                        
                        # Time error (inter-arrival time)
                        if i == 0:
                            true_inter = true_time - history_times[-1]
                            pred_inter = pred_time - history_times[-1]
                        else:
                            true_inter = true_time - true_future[i-1][0]
                            pred_inter = pred_time - predicted_events[i-1][0]
                        
                        k_results['time_errors'].append(abs(pred_inter - true_inter))
                        k_results['type_errors'].append(int(pred_type != true_type))
                
                # CHANGE: Store sequences for OTD computation (limit for memory)
                if len(predicted_events) > 0 and len(k_results['predicted_sequences']) < 1000:  # Limit for OTD
                    pred_seq_events = []
                    for i, (pred_time, pred_type) in enumerate(predicted_events):
                        pred_seq_events.append({
                            'idx_event': i + 1,
                            'type_event': pred_type,
                            'time_since_start': pred_time,
                            'time_since_last_event': pred_time - (predicted_events[i-1][0] if i > 0 else history_times[-1])
                        })
                    
                    k_results['predicted_sequences'].append(EventSequence(pred_seq_events))
                    
                    true_seq_events = []
                    for i, (true_time, true_type) in enumerate(true_future):
                        true_seq_events.append({
                            'idx_event': i + 1,
                            'type_event': true_type,
                            'time_since_start': true_time,
                            'time_since_last_event': true_time - (true_future[i-1][0] if i > 0 else history_times[-1])
                        })
                    
                    k_results['true_sequences'].append(EventSequence(true_seq_events))
                
                valid_predictions += 1
                
            except Exception as e:
                # CHANGE: Only print occasional errors to avoid spam
                if valid_predictions % 100 == 0:
                    print(f"    Error in sequence {seq_idx}: {e}")
                continue
        
        # Compute metrics
        if k_results['time_errors']:
            k_results['mean_time_error'] = np.mean(k_results['time_errors'])
            k_results['type_error_rate'] = np.mean(k_results['type_errors'])
            
            # Compute OTD if we have sequences
            if k_results['predicted_sequences'] and k_results['true_sequences']:
                k_results['otd'] = compute_optimal_transport_distance_simple(
                    k_results['predicted_sequences'], 
                    k_results['true_sequences']
                )
            else:
                k_results['otd'] = float('inf')
        else:
            k_results['mean_time_error'] = float('inf')
            k_results['type_error_rate'] = 1.0
            k_results['otd'] = float('inf')
        
        k_results['num_predictions'] = valid_predictions
        multistep_results[f'{k}_step'] = k_results
        
        print(f"    {valid_predictions} valid predictions, Time Error: {k_results['mean_time_error']:.4f}, Type Error: {k_results['type_error_rate']:.4f}")
    
    return multistep_results

class UnifiedTrainer:
    """Fixed unified trainer for intensity matching loss"""
    
    def __init__(self, model, model_name: str, device: str, config: dict):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.config = config
        self.is_surf = model_name == "SurF"
        
        base_lr = config['learning_rate']
        if self.is_surf:
            param_groups = [
                {'params': list(model.decoder.parameters()), 'lr': base_lr * 0.5},
                {'params': list(model.intensity_net.parameters()), 'lr': base_lr},
                {'params': list(model.type_predictor.parameters()), 'lr': base_lr},
                {'params': list(model.type_embedding.parameters()), 'lr': base_lr * 2},
                {'params': list(model.time_projection.parameters()), 'lr': base_lr * 1.5},
            ]
            self.optimizer = optim.AdamW(param_groups, weight_decay=config['weight_decay'])
        else:
            self.optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=config['weight_decay'])
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2
        )
        
        self.use_amp = torch.cuda.is_available() and device != 'cpu'
        self.scaler = amp.GradScaler() if self.use_amp else None
        
        self.best_dev_loss = float('inf')
        self.train_history = []
        self.results_dir = config['results_dir']
    
    def compute_loss(self, event_times, event_types, lengths, T_obs=None):
        """Compute loss - different for SurF vs baselines"""
        if self.is_surf:
            # SurF: forward returns (intensity, slopes, type_logits, mask)
            intensity, slopes, type_logits, _ = self.model(event_times, event_types, lengths)
            
            # CHOOSE LOSS TYPE BASED ON CONFIG
            loss_type = self.config.get('loss_type', 'mle')  # Default to 'mle'
            
            if loss_type == 'mle':
                surf_loss = self.model.compute_surf_loss_linear(
                    intensity, event_times, lengths, T_obs, slopes
                )
            elif loss_type == 'matching':
                # Ensure the method exists before calling

                if hasattr(self.model, 'compute_intensity_matching_loss'):
                    surf_loss = self.model.compute_intensity_matching_loss(
                        intensity, event_times, lengths, T_obs, slopes
                    )
                else:
                    raise NotImplementedError("compute_intensity_matching_loss is not implemented in the SurF model.")
            else:
                raise ValueError(f"Unknown loss_type for SurF: {loss_type}")

            # Compute type loss
            type_loss = self.model.compute_type_loss(type_logits, event_types, lengths)
            
            # Combined loss
            type_weight = self.config.get('type_weight', 0.5)
            total_loss = surf_loss + type_weight * type_loss
            
            return total_loss
        else:
            # Baseline models: forward returns (intensity, type_logits)
            intensity, type_logits = self.model(event_times, event_types, lengths)
            
            batch_size = event_times.shape[0]
            total_loss = 0.0
            num_valid = 0
            
            for i in range(batch_size):
                seq_len = lengths[i].item()
                if seq_len <= 1:
                    continue
                
                # Inter-arrival times
                inter_times = event_times[i, 1:seq_len] - event_times[i, :seq_len-1]
                inter_times = torch.clamp(inter_times, min=1e-6)
                
                # Intensity at event times
                seq_intensity = intensity[i, :seq_len-1].squeeze()
                seq_intensity = torch.clamp(seq_intensity, min=1e-6, max=100.0)
                
                # Time NLL
                time_nll = -torch.log(seq_intensity) + seq_intensity * inter_times
                time_loss = torch.mean(time_nll)
                
                # Type loss - FIXED: Convert 1-indexed to 0-indexed
                target_types = event_types[i, 1:seq_len] - 1  # Convert to 0-indexed
                seq_type_logits = type_logits[i, :seq_len-1]
                
                # Validate targets
                valid_mask = (target_types >= 0) & (target_types < self.model.num_event_types)
                if valid_mask.any():
                    type_loss = F.cross_entropy(seq_type_logits[valid_mask], target_types[valid_mask])
                else:
                    type_loss = torch.tensor(0.0, device=self.device)
                
                total_loss += time_loss + type_loss
                num_valid += 1
            
            return total_loss / max(num_valid, 1)
    def train_epoch(self, loader, batch_size: int):
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        indices = np.random.permutation(len(loader.train_data))
        
        for i in range(0, len(loader.train_data), batch_size):
            batch_indices = indices[i:i+batch_size]
            
            # Get batch - SurF needs T_obs
            batch_data = loader.get_batch(loader.train_data, batch_indices, self.device)
            
            if batch_data[0] is None:
                continue
            
            event_times, event_types, lengths, T_obs = batch_data
            
            try:
                self.optimizer.zero_grad(set_to_none=True)
                
                if self.is_surf:
                    loss = self.compute_loss(event_times, event_types, lengths, T_obs)
                else:
                    loss = self.compute_loss(event_times, event_types, lengths, None)
                
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    loss.backward()
                    # grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    # if grad_norm > 10.0:
                    #     print(f"Warning: Large gradient norm {grad_norm:.2f}")
                    self.optimizer.step()
                    total_loss += loss.item()
                    num_batches += 1
            except Exception as e:
                print(f"Error in batch: {e}")
                continue
        
        return total_loss / max(num_batches, 1)
    
    def evaluate(self, loader, data_type: str = 'dev', batch_size: int = 32):
        self.model.eval()
        sequences = loader.dev_data if data_type == 'dev' else loader.test_data
        
        total_loss = 0.0
        all_true_types, all_pred_types = [], []
        all_true_times, all_pred_times = [], []
        num_batches = 0
        
        with torch.no_grad():
            for i in range(0, len(sequences), batch_size):
                batch_indices = list(range(i, min(i + batch_size, len(sequences))))
                
                batch_data = loader.get_batch(sequences, batch_indices, self.device)
                
                if batch_data[0] is None:
                    continue
                
                event_times, event_types, lengths, T_obs = batch_data
                
                try:
                    if self.is_surf:
                        loss = self.compute_loss(event_times, event_types, lengths, T_obs)
                        # Get predictions
                        intensity, slopes, type_logits, _ = self.model(event_times, event_types, lengths)
                    else:
                        loss = self.compute_loss(event_times, event_types, lengths, None)
                        intensity, type_logits = self.model(event_times, event_types, lengths)
                    
                    total_loss += loss.item()
                    num_batches += 1
                    
                    # Collect predictions
                    for j in range(event_times.shape[0]):
                        seq_len = lengths[j].item()
                        if seq_len <= 1:
                            continue
                        
                        for k in range(min(seq_len - 1, type_logits.shape[1])):
                            if k + 1 < seq_len:
                                true_type = event_types[j, k+1].item()
                                pred_type = torch.argmax(type_logits[j, k]).item() + 1
                                
                                true_time = (event_times[j, k+1] - event_times[j, k]).item()
                                pred_intensity = torch.clamp(intensity[j, k], 0.01, 100.0).item()
                                pred_time = 1.0 / pred_intensity
                                
                                if true_type > 0:
                                    all_true_types.append(true_type)
                                    all_pred_types.append(pred_type)
                                    all_true_times.append(true_time)
                                    all_pred_times.append(pred_time)
                except Exception as e:
                    print(f"Error in evaluation batch: {e}")
                    continue
        
        avg_loss = total_loss / max(num_batches, 1)
        
        if all_true_times:
            time_rmse = np.sqrt(np.mean((np.array(all_true_times) - np.array(all_pred_times))**2))
            time_mae = np.mean(np.abs(np.array(all_true_times) - np.array(all_pred_times)))
            type_accuracy = np.mean(np.array(all_true_types) == np.array(all_pred_types))
        else:
            time_rmse, time_mae, type_accuracy = 1.0, 1.0, 0.0
        
        return {
            'loss': avg_loss,
            'time_rmse': time_rmse,
            'time_mae': time_mae,
            'type_accuracy': type_accuracy,
            'type_error_rate': 1.0 - type_accuracy,
            'log_likelihood': -avg_loss,
            'num_predictions': len(all_true_times),
            'true_types': all_true_types,
            'pred_types': all_pred_types,
            'true_times': all_true_times,
            'pred_times': all_pred_times
        }
    
    def train(self, loader, num_epochs: int, batch_size: int):
        print(f"Training {self.model_name}...")
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(loader, batch_size)
            self.scheduler.step()
            
            if epoch % max(1, self.config['eval_interval']) == 0:
                dev_metrics = self.evaluate(loader, 'dev', batch_size)
                dev_loss = dev_metrics['loss']
            else:
                dev_loss = train_loss
            
            self.train_history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'dev_loss': dev_loss
            })
            
            if dev_loss < self.best_dev_loss:
                self.best_dev_loss = dev_loss
                torch.save(self.model.state_dict(), 
                          os.path.join(self.results_dir, f'best_{self.model_name}_{self.config["dataset_name"]}.pth'))
            
            if epoch % max(1, self.config['print_interval']) == 0:
                print(f"Epoch {epoch:3d} | Train: {train_loss:.4f} | Dev: {dev_loss:.4f}")
def run_experiment(model_class, model_name: str, config: dict):
    """Enhanced experiment runner with FULL test data evaluation"""
    print(f"\n{'='*60}")
    print(f"RUNNING {model_name.upper()} EXPERIMENT ON ALL TEST DATA")
    print(f"{'='*60}")
    
    # Load data (consistent across all models)
    loader = TPPDataLoader(config['data_dir'], config['dataset_name'], 
                          config['device'], config['random_seed'])
    loader.load_data()
    
    # Initialize model
    device = config['device']
    print(f"Using device: {device}")
    
    # Create model with appropriate parameters
    model_params = {
        'num_event_types': loader.num_event_types,
        'dropout': config['dropout']
    }
    
    if model_name == "SurF":
        model_params.update({
            'hidden_dim': config['hidden_dim'],
            'num_heads': config.get('num_heads', 8),
            'num_layers': config.get('num_layers', 4),
            'max_time': loader.max_time_horizon  # IMPORTANT: Add max_time
        })
    else:
        model_params['hidden_dim'] = config['hidden_dim'] * 2  # Larger for RMTPP, NHP
    
    model = model_class(**model_params)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    trainer = UnifiedTrainer(model, model_name, device, config)
    trainer.train(
        loader=loader,
        num_epochs=config['num_epochs'],
        batch_size=config['batch_size']
    )
    
    # Load best model for evaluation
    model_path = os.path.join(config['results_dir'], f'best_{model_name}_{config["dataset_name"]}.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded best model from {model_path}")
    
    # Evaluate on test set
    print(f"\nEvaluating {model_name} on ALL test sequences...")
    test_metrics = trainer.evaluate(loader, 'test', config['batch_size'])
    
    # Add multi-step evaluation
    if config.get('evaluate_multistep', True):
        print(f"Running multi-step evaluation on ALL {len(loader.test_data)} test sequences...")
        all_test_sequences = loader.get_test_sequences_for_prediction(max_sequences=None)
        
        multistep_results = evaluate_multistep_predictions(
            model, all_test_sequences, config['k_values'], device, num_samples=None
        )
        test_metrics['multistep'] = multistep_results
    
    print(f"\n{model_name.upper()} TEST RESULTS:")
    print(f"  Time RMSE: {test_metrics['time_rmse']:.4f}")
    print(f"  Type Accuracy: {test_metrics['type_accuracy']:.4f}")
    print(f"  Predictions made: {test_metrics['num_predictions']}")
    
    # Print multi-step results
    if 'multistep' in test_metrics:
        print(f"  Multi-step Results:")
        for k_step, k_results in test_metrics['multistep'].items():
            k = int(k_step.split('_')[0])
            print(f"    {k}-step: Time Error={k_results['mean_time_error']:.4f}, "
                  f"Type Error={k_results['type_error_rate']:.4f}, "
                  f"OTD={k_results['otd']:.4f}")
    
    # Save results
    results = {
        'model_name': model_name,
        'dataset': config['dataset_name'],
        'data_hash': loader.data_hash,
        'test_metrics': test_metrics,
        'model_config': {
            'num_event_types': loader.num_event_types,
            'hidden_dim': model_params.get('hidden_dim', config['hidden_dim']),
            'num_parameters': sum(p.numel() for p in model.parameters())
        },
        'train_history': trainer.train_history,
        'training_time': 0
    }
    
    results_file = os.path.join(config['results_dir'], f'{model_name}_results_{config["dataset_name"]}.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4, default=str)
    
    print(f"Results saved to {results_file}")
    return results

def plot_distribution_histograms(all_results: dict, results_dir: str, dataset_name: str):
    """Create detailed histogram comparisons of inter-arrival times and event types"""
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    from collections import Counter
    import os
    
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Extract models with valid data
    models_data = {}
    for model_name, result in all_results.items():
        if ('test_metrics' in result and 
            result['test_metrics']['num_predictions'] > 0 and
            len(result['test_metrics'].get('true_times', [])) > 0):
            models_data[model_name] = result['test_metrics']
    
    if not models_data:
        print("No valid data for histogram plots")
        return
    
    n_models = len(models_data)
    model_names = list(models_data.keys())
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle(f'Distribution Analysis - {dataset_name.upper()} Dataset', fontsize=16, y=0.98)
    
    # Color scheme - highlight SurF in red
    colors = ['red' if name == 'SurF' else f'C{i}' for i, name in enumerate(model_names)]
    
    # 1. Inter-arrival Time Distributions (Linear Scale)
    ax1 = axes[0, 0]
    for i, (model_name, data) in enumerate(models_data.items()):
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        
        # Filter extreme outliers for better visualization (remove top 5%)
        true_times_filtered = true_times[true_times < np.percentile(true_times, 95)]
        pred_times_filtered = pred_times[pred_times < np.percentile(pred_times, 95)]
        
        color = colors[i]
        ax1.hist(true_times_filtered, bins=40, alpha=0.4, density=True, 
                label=f'{model_name} True', color=color, histtype='stepfilled')
        ax1.hist(pred_times_filtered, bins=40, alpha=0.7, density=True, 
                label=f'{model_name} Pred', color=color, histtype='step', linewidth=2, linestyle='--')
    
    ax1.set_xlabel('Inter-arrival Time')
    ax1.set_ylabel('Density')
    ax1.set_title('Inter-arrival Time Distributions (Linear Scale)')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # 2. Inter-arrival Time Distributions (Log Scale)
    ax2 = axes[0, 1]
    for i, (model_name, data) in enumerate(models_data.items()):
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        
        # Add small epsilon to avoid log(0)
        true_log = np.log(true_times + 1e-8)
        pred_log = np.log(pred_times + 1e-8)
        
        color = colors[i]
        ax2.hist(true_log, bins=40, alpha=0.4, density=True, 
                label=f'{model_name} True', color=color, histtype='stepfilled')
        ax2.hist(pred_log, bins=40, alpha=0.7, density=True, 
                label=f'{model_name} Pred', color=color, histtype='step', linewidth=2, linestyle='--')
    
    ax2.set_xlabel('Log Inter-arrival Time')
    ax2.set_ylabel('Density')
    ax2.set_title('Log Inter-arrival Time Distributions')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # 3. Event Type Distributions
    ax3 = axes[1, 0]
    
    # Get all unique event types
    all_true_types = []
    all_pred_types = []
    for data in models_data.values():
        all_true_types.extend(data['true_types'])
        all_pred_types.extend(data['pred_types'])
    
    unique_types = sorted(set(all_true_types + all_pred_types))
    type_bins = np.arange(min(unique_types), max(unique_types) + 2) - 0.5
    
    # Plot type distributions for each model
    bar_width = 0.8 / (n_models * 2)  # Space for true and pred bars
    for i, (model_name, data) in enumerate(models_data.items()):
        true_types = np.array(data['true_types'])
        pred_types = np.array(data['pred_types'])
        
        # Count frequencies
        true_counts = Counter(true_types)
        pred_counts = Counter(pred_types)
        
        # Normalize to probabilities
        true_total = len(true_types)
        pred_total = len(pred_types)
        
        true_probs = [true_counts[t] / true_total for t in unique_types]
        pred_probs = [pred_counts[t] / pred_total for t in unique_types]
        
        color = colors[i]
        x_positions = np.arange(len(unique_types))
        
        # Plot bars with offset
        offset = (i * 2 * bar_width) - (n_models * bar_width)
        ax3.bar(x_positions + offset, true_probs, bar_width, alpha=0.6, 
               color=color, label=f'{model_name} True')
        ax3.bar(x_positions + offset + bar_width, pred_probs, bar_width, alpha=0.8, 
               color=color, label=f'{model_name} Pred', hatch='///')
    
    ax3.set_xlabel('Event Type')
    ax3.set_ylabel('Probability')
    ax3.set_title('Event Type Distributions')
    ax3.set_xticks(range(len(unique_types)))
    ax3.set_xticklabels(unique_types)
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # 4. Prediction Error Distributions (Time)
    ax4 = axes[1, 1]
    for i, (model_name, data) in enumerate(models_data.items()):
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        
        # Calculate relative errors to handle different scales
        relative_errors = (pred_times - true_times) / (true_times + 1e-8)
        
        # Filter extreme outliers
        filtered_errors = relative_errors[np.abs(relative_errors) < np.percentile(np.abs(relative_errors), 95)]
        
        color = colors[i]
        ax4.hist(filtered_errors, bins=40, alpha=0.6, density=True, 
                label=model_name, color=color)
    
    ax4.set_xlabel('Relative Time Prediction Error (Pred-True)/True')
    ax4.set_ylabel('Density')
    ax4.set_title('Time Prediction Error Distributions')
    ax4.axvline(x=0, color='black', linestyle='--', alpha=0.7, label='Perfect Prediction')
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    # 5. Cumulative Distribution Function (CDF) - Inter-arrival Times
    ax5 = axes[2, 0]
    for i, (model_name, data) in enumerate(models_data.items()):
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        
        # Calculate CDFs
        true_sorted = np.sort(true_times)
        pred_sorted = np.sort(pred_times)
        
        true_cdf = np.arange(1, len(true_sorted) + 1) / len(true_sorted)
        pred_cdf = np.arange(1, len(pred_sorted) + 1) / len(pred_sorted)
        
        color = colors[i]
        ax5.plot(true_sorted, true_cdf, color=color, alpha=0.7, 
                label=f'{model_name} True', linewidth=2)
        ax5.plot(pred_sorted, pred_cdf, color=color, alpha=0.9, 
                label=f'{model_name} Pred', linewidth=2, linestyle='--')
    
    ax5.set_xlabel('Inter-arrival Time')
    ax5.set_ylabel('Cumulative Probability')
    ax5.set_title('Cumulative Distribution Functions')
    ax5.set_xscale('log')
    ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax5.grid(True, alpha=0.3)
    
    # 6. Statistical Summary Table
    ax6 = axes[2, 1]
    ax6.axis('off')
    
    # Create statistical summary
    summary_data = []
    headers = ['Model', 'Time Mean', 'Time Std', 'Type Entropy', 'KL Div (Time)', 'KL Div (Type)']
    
    for model_name, data in models_data.items():
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        true_types = np.array(data['true_types'])
        pred_types = np.array(data['pred_types'])
        
        # Time statistics
        pred_mean = np.mean(pred_times)
        pred_std = np.std(pred_times)
        
        # Type entropy
        type_counts = Counter(pred_types)
        type_probs = np.array(list(type_counts.values())) / len(pred_types)
        type_entropy = -np.sum(type_probs * np.log(type_probs + 1e-8))
        
        # Simple KL divergence approximations
        try:
            # Bin the data for KL calculation
            bins = np.linspace(min(min(true_times), min(pred_times)), 
                             max(max(true_times), max(pred_times)), 20)
            true_hist, _ = np.histogram(true_times, bins=bins, density=True)
            pred_hist, _ = np.histogram(pred_times, bins=bins, density=True)
            
            # Add small epsilon to avoid log(0)
            true_hist = true_hist + 1e-8
            pred_hist = pred_hist + 1e-8
            
            # Normalize
            true_hist = true_hist / np.sum(true_hist)
            pred_hist = pred_hist / np.sum(pred_hist)
            
            kl_time = np.sum(pred_hist * np.log(pred_hist / true_hist))
        except:
            kl_time = float('inf')
        
        try:
            # Type KL divergence
            all_types = sorted(set(true_types) | set(pred_types))
            true_type_counts = Counter(true_types)
            pred_type_counts = Counter(pred_types)
            
            true_type_probs = np.array([true_type_counts[t] / len(true_types) for t in all_types]) + 1e-8
            pred_type_probs = np.array([pred_type_counts[t] / len(pred_types) for t in all_types]) + 1e-8
            
            # Normalize
            true_type_probs = true_type_probs / np.sum(true_type_probs)
            pred_type_probs = pred_type_probs / np.sum(pred_type_probs)
            
            kl_type = np.sum(pred_type_probs * np.log(pred_type_probs / true_type_probs))
        except:
            kl_type = float('inf')
        
        summary_data.append([
            model_name,
            f"{pred_mean:.3f}",
            f"{pred_std:.3f}",
            f"{type_entropy:.3f}",
            f"{kl_time:.3f}" if kl_time != float('inf') else "∞",
            f"{kl_type:.3f}" if kl_type != float('inf') else "∞"
        ])
    
    # Create table
    table = ax6.table(cellText=summary_data, colLabels=headers,
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)
    
    # Highlight SurF row
    for i, (model_name, _) in enumerate(models_data.items()):
        if model_name == 'SurF':
            for j in range(len(headers)):
                table[(i+1, j)].set_facecolor('#ffcccc')
    
    ax6.set_title('Statistical Summary\n(Lower KL divergence = better)', pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f'distribution_histograms_{dataset_name}.png'), 
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(results_dir, f'distribution_histograms_{dataset_name}.svg'), 
                format='svg')
    plt.close()
    
    print(f"Distribution histogram plots saved to {results_dir}")
    
    # Also create individual model plots for detailed analysis
    create_individual_model_histograms(models_data, results_dir, dataset_name, colors)
def plot_time_error_distribution(all_results: dict, results_dir: str, dataset_name: str):
    """Plot time error distributions for all models"""
    
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    
    # Extract valid data
    models_data = {}
    for model_name, result in all_results.items():
        if ('test_metrics' in result and 
            result['test_metrics']['num_predictions'] > 0 and
            len(result['test_metrics'].get('true_times', [])) > 0):
            models_data[model_name] = result['test_metrics']
    
    if not models_data:
        print("No valid data for time error distribution plots")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Time Error Distribution Analysis - {dataset_name.upper()}', fontsize=16)
    
    colors = ['red' if name == 'SurF' else f'C{i}' for i, name in enumerate(models_data.keys())]
    
    # Plot 1: Absolute errors
    ax1 = axes[0, 0]
    for i, (model_name, data) in enumerate(models_data.items()):
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        errors = np.abs(pred_times - true_times)
        
        ax1.hist(errors, bins=50, alpha=0.6, density=True, 
                label=model_name, color=colors[i])
    
    ax1.set_xlabel('Absolute Time Error')
    ax1.set_ylabel('Density')
    ax1.set_title('Absolute Time Error Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Relative errors
    ax2 = axes[0, 1]
    for i, (model_name, data) in enumerate(models_data.items()):
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        relative_errors = (pred_times - true_times) / (true_times + 1e-8)
        
        # Filter extreme outliers
        filtered_errors = relative_errors[np.abs(relative_errors) < 3]
        
        ax2.hist(filtered_errors, bins=50, alpha=0.6, density=True, 
                label=model_name, color=colors[i])
    
    ax2.set_xlabel('Relative Time Error')
    ax2.set_ylabel('Density')
    ax2.set_title('Relative Time Error Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Cumulative errors
    ax3 = axes[1, 0]
    for i, (model_name, data) in enumerate(models_data.items()):
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        errors = np.abs(pred_times - true_times)
        
        sorted_errors = np.sort(errors)
        cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
        
        ax3.plot(sorted_errors, cumulative, label=model_name, 
                color=colors[i], linewidth=2)
    
    ax3.set_xlabel('Absolute Time Error')
    ax3.set_ylabel('Cumulative Probability')
    ax3.set_title('Cumulative Error Distribution')
    ax3.set_xscale('log')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Box plot
    ax4 = axes[1, 1]
    error_data = []
    labels = []
    for model_name, data in models_data.items():
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        errors = np.abs(pred_times - true_times)
        
        # Filter extreme outliers for box plot
        filtered_errors = errors[errors < np.percentile(errors, 95)]
        error_data.append(filtered_errors)
        labels.append(model_name)
    
    bp = ax4.boxplot(error_data, labels=labels, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    
    ax4.set_ylabel('Absolute Time Error')
    ax4.set_title('Error Distribution Box Plot')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f'time_error_distribution_{dataset_name}.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Time error distribution plots saved to {results_dir}")


def plot_event_type_radar_analysis(all_results: dict, results_dir: str, dataset_name: str):
    """Create enhanced radar plots showing per-event-type accuracy and 1/time_rmse with improved presentation"""
    
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict, Counter
    import os
    
    # Set matplotlib parameters for better presentation
    plt.rcParams.update({
        'font.size': 12,
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 11,
        'legend.fontsize': 12,
        'figure.titlesize': 18,
        'font.family': 'serif',  # Use serif font for better readability
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif']
    })
    
    # Extract models with valid data
    models_data = {}
    for model_name, result in all_results.items():
        if ('test_metrics' in result and 
            result['test_metrics']['num_predictions'] > 0 and
            len(result['test_metrics'].get('true_times', [])) > 0):
            models_data[model_name] = result['test_metrics']
    
    if not models_data:
        print("No valid data for radar plots")
        return
    
    # Calculate per-event-type metrics
    def calculate_per_type_metrics(true_times, pred_times, true_types, pred_types):
        """Calculate accuracy and 1/rmse per event type"""
        type_metrics = defaultdict(lambda: {'correct': 0, 'total': 0, 'time_errors': []})
        
        for i in range(len(true_types)):
            event_type = true_types[i]
            
            # Type accuracy
            if pred_types[i] == true_types[i]:
                type_metrics[event_type]['correct'] += 1
            type_metrics[event_type]['total'] += 1
            
            # Time error
            time_error = abs(pred_times[i] - true_times[i])
            type_metrics[event_type]['time_errors'].append(time_error)
        
        # Calculate final metrics
        per_type_accuracy = {}
        per_type_inv_rmse = {}
        
        for event_type, metrics in type_metrics.items():
            # Accuracy
            accuracy = metrics['correct'] / metrics['total'] if metrics['total'] > 0 else 0
            per_type_accuracy[event_type] = accuracy
            
            # 1/RMSE (higher is better)
            if metrics['time_errors']:
                rmse = np.sqrt(np.mean(np.array(metrics['time_errors'])**2))
                inv_rmse = 1 / (rmse + 1e-8)  # Add small epsilon to avoid division by zero
            else:
                inv_rmse = 0
            per_type_inv_rmse[event_type] = inv_rmse
        
        return per_type_accuracy, per_type_inv_rmse
    
    # Get all event types across all models
    all_event_types = set()
    model_type_metrics = {}
    
    for model_name, data in models_data.items():
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        true_types = np.array(data['true_types'])
        pred_types = np.array(data['pred_types'])
        
        all_event_types.update(true_types)
        
        accuracy_per_type, inv_rmse_per_type = calculate_per_type_metrics(
            true_times, pred_times, true_types, pred_types
        )
        
        model_type_metrics[model_name] = {
            'accuracy': accuracy_per_type,
            'inv_rmse': inv_rmse_per_type
        }
    
    # Sort event types for consistent ordering
    event_types = sorted(list(all_event_types))
    
    # Filter event types that have predictions for any model
    final_event_types = []
    for event_type in event_types:
        has_predictions = False
        for model_name in list(model_type_metrics.keys()):
            if (event_type in model_type_metrics[model_name]['accuracy'] and 
                model_type_metrics[model_name]['accuracy'][event_type] > 0):
                has_predictions = True
                break
        if has_predictions:
            final_event_types.append(event_type)
    
    event_types = final_event_types
    
    if len(event_types) < 3:
        print(f"Not enough populated event types ({len(event_types)}) for meaningful radar plot")
        print(f"Available event types: {event_types}")
        return
    
    # Create enhanced radar plot with better spacing
    fig = plt.figure(figsize=(20, 10))
    
    # Main title with better formatting
    fig.suptitle(f'Per-Event-Type Performance Analysis\n{dataset_name.upper()} Dataset', 
                fontsize=20, fontweight='bold', y=0.95)
    
    # Create subplots with better spacing
    ax1 = plt.subplot(121, projection='polar')
    ax2 = plt.subplot(122, projection='polar')
    
    # Enhanced color scheme and styling
    model_names = list(model_type_metrics.keys())
    
    # Professional color palette - highlight SurF distinctly
    colors = []
    markers = []
    linestyles = []
    linewidths = []
    
    for i, name in enumerate(model_names):
        if name == 'SurF':
            colors.append('#E31A1C')  # Bright red for SurF
            markers.append('o')
            linestyles.append('-')
            linewidths.append(3)
        elif name == 'RMTPP':
            colors.append('#1F78B4')  # Blue
            markers.append('s')
            linestyles.append('--')
            linewidths.append(2.5)
        elif name == 'NHP':
            colors.append('#33A02C')  # Green
            markers.append('^')
            linestyles.append('-.')
            linewidths.append(2.5)
        else:
            colors.append(f'C{i}')
            markers.append('o')
            linestyles.append('-')
            linewidths.append(2)
    
    # Calculate angles for radar plot
    angles = np.linspace(0, 2 * np.pi, len(event_types), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))  # Complete the circle
    
    # Plot 1: Type Prediction Accuracy
    ax1.set_title('Type Prediction Accuracy\nby Event Type', 
                  pad=30, fontsize=16, fontweight='bold')
    
    for i, model_name in enumerate(model_names):
        model_metrics = model_type_metrics[model_name]
        
        # Get accuracy values for each event type
        accuracy_values = []
        for event_type in event_types:
            accuracy = model_metrics['accuracy'].get(event_type, 0)
            accuracy_values.append(accuracy)
        
        # Close the polygon
        accuracy_values = accuracy_values + [accuracy_values[0]]
        
        # Plot with enhanced styling
        ax1.plot(angles, accuracy_values, 
                marker=markers[i], linewidth=linewidths[i], 
                label=model_name, color=colors[i], 
                linestyle=linestyles[i], markersize=8,
                markerfacecolor=colors[i], markeredgecolor='white',
                markeredgewidth=1.5, alpha=0.9)
        
        # Fill area with transparency
        ax1.fill(angles, accuracy_values, alpha=0.15, color=colors[i])
    
    # Enhanced customization for accuracy plot
    ax1.set_xticks(angles[:-1])
    
    # Better event type labels
    event_labels = [f'Event\nType {t}' for t in event_types]
    ax1.set_xticklabels(event_labels, fontsize=15, fontweight='bold')
    
    # Y-axis configuration
    ax1.set_ylim(0, 1)
    ax1.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], 
                       fontsize=14, fontweight='bold')
    
    # Enhanced grid
    ax1.grid(True, alpha=0.4, linewidth=1.2)
    ax1.set_facecolor('#fafafa')  # Light background
    
    # Better legend positioning and styling
    legend1 = ax1.legend(loc='center', bbox_to_anchor=(0.5, -0.15), 
                        ncol=len(model_names), fontsize=16, 
                        frameon=True, fancybox=True, shadow=True,
                        framealpha=0.9, edgecolor='black')
    legend1.get_frame().set_facecolor('white')
    
    # Plot 2: 1/Time RMSE (higher is better)
    ax2.set_title('Time Prediction Quality\n(1/RMSE) by Event Type', 
                  pad=30, fontsize=16, fontweight='bold')
    
    # Normalize 1/RMSE values to [0, 1] range for better visualization
    all_inv_rmse_values = []
    for model_name in model_names:
        model_metrics = model_type_metrics[model_name]
        for event_type in event_types:
            inv_rmse = model_metrics['inv_rmse'].get(event_type, 0)
            all_inv_rmse_values.append(inv_rmse)
    
    max_inv_rmse = max(all_inv_rmse_values) if all_inv_rmse_values else 1.0
    
    for i, model_name in enumerate(model_names):
        model_metrics = model_type_metrics[model_name]
        
        # Get normalized 1/RMSE values for each event type
        inv_rmse_values = []
        for event_type in event_types:
            inv_rmse = model_metrics['inv_rmse'].get(event_type, 0)
            normalized_inv_rmse = inv_rmse / max_inv_rmse if max_inv_rmse > 0 else 0
            inv_rmse_values.append(normalized_inv_rmse)
        
        # Close the polygon
        inv_rmse_values = inv_rmse_values + [inv_rmse_values[0]]
        
        # Plot with enhanced styling
        ax2.plot(angles, inv_rmse_values, 
                marker=markers[i], linewidth=linewidths[i], 
                label=model_name, color=colors[i], 
                linestyle=linestyles[i], markersize=8,
                markerfacecolor=colors[i], markeredgecolor='white',
                markeredgewidth=1.5, alpha=0.9)
        
        # Fill area with transparency
        ax2.fill(angles, inv_rmse_values, alpha=0.15, color=colors[i])
    
    # Enhanced customization for 1/RMSE plot
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(event_labels, fontsize=13, fontweight='bold')
    
    # Y-axis configuration with percentage labels
    ax2.set_ylim(0, 1)
    ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], 
                       fontsize=12, fontweight='bold')
    
    # Enhanced grid
    ax2.grid(True, alpha=0.4, linewidth=1.2)
    ax2.set_facecolor('#fafafa')  # Light background
    
    # Better legend positioning and styling
    legend2 = ax2.legend(loc='center', bbox_to_anchor=(0.5, -0.15), 
                        ncol=len(model_names), fontsize=14, 
                        frameon=True, fancybox=True, shadow=True,
                        framealpha=0.9, edgecolor='black')
    legend2.get_frame().set_facecolor('white')
    
    # Add subtitle explaining the metrics
    fig.text(0.5, 0.02, 
            'Left: Higher accuracy is better (perfect prediction = 100%)\n' +
            'Right: Higher 1/RMSE is better (lower time errors = higher values)', 
            ha='center', fontsize=12, style='italic', color='gray')
    
    # Adjust layout with more space
    plt.tight_layout(rect=[0, 0.08, 1, 0.92])
    
    # Save the plots with high quality
    plt.savefig(os.path.join(results_dir, f'event_type_radar_analysis_{dataset_name}.png'), 
                dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.savefig(os.path.join(results_dir, f'event_type_radar_analysis_{dataset_name}.svg'), 
                format='svg')
    plt.close()
    
    # Reset matplotlib parameters
    plt.rcParams.update(plt.rcParamsDefault)
    
    print(f"Enhanced event type radar analysis plots saved to {results_dir}")
    
    # Enhanced summary statistics table
    print(f"\nPer-Event-Type Performance Summary for {dataset_name}:")
    print("=" * 85)
    print(f"{'Model':<10} {'Event Type':<12} {'Accuracy':<12} {'1/RMSE':<12} {'Sample Count':<15}")
    print("=" * 85)
    
    for model_name in model_names:
        for event_type in event_types:
            accuracy = model_type_metrics[model_name]['accuracy'].get(event_type, 0)
            inv_rmse = model_type_metrics[model_name]['inv_rmse'].get(event_type, 0)
            
            # Get sample count for this event type
            data = models_data[model_name]
            true_types = np.array(data['true_types'])
            sample_count = np.sum(true_types == event_type)
            
            # Highlight SurF results
            if model_name == 'SurF':
                print(f">>> {model_name:<7} {event_type:<12} {accuracy:<12.3f} {inv_rmse:<12.3f} {sample_count:<15}")
            else:
                print(f"{model_name:<10} {event_type:<12} {accuracy:<12.3f} {inv_rmse:<12.3f} {sample_count:<15}")
        
        if model_name != model_names[-1]:  # Add separator between models
            print("-" * 85)
def create_individual_model_histograms(models_data: dict, results_dir: str, dataset_name: str, colors: list):
    """Create separate detailed histogram plots for each model"""
    
    for i, (model_name, data) in enumerate(models_data.items()):
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(f'{model_name} - Detailed Distribution Analysis', fontsize=14)
        
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        true_types = np.array(data['true_types'])
        pred_types = np.array(data['pred_types'])
        color = colors[i]
        
        # 1. Inter-arrival times comparison
        ax1 = axes[0, 0]
        ax1.hist(true_times, bins=50, alpha=0.5, density=True, color='blue', label='True')
        ax1.hist(pred_times, bins=50, alpha=0.7, density=True, color=color, label='Predicted')
        ax1.set_xlabel('Inter-arrival Time')
        ax1.set_ylabel('Density')
        ax1.set_title('Inter-arrival Time Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Q-Q plot
        ax2 = axes[0, 1]
        from scipy import stats
        stats.probplot(pred_times, dist=stats.expon, plot=ax2, fit=True)
        ax2.set_title('Q-Q Plot vs Exponential Distribution')
        ax2.grid(True, alpha=0.3)
        
        # 3. Event type comparison
        ax3 = axes[1, 0]
        unique_types = sorted(set(true_types) | set(pred_types))
        
        true_counts = [list(true_types).count(t) for t in unique_types]
        pred_counts = [list(pred_types).count(t) for t in unique_types]
        
        x = np.arange(len(unique_types))
        width = 0.35
        
        ax3.bar(x - width/2, true_counts, width, label='True', alpha=0.7, color='blue')
        ax3.bar(x + width/2, pred_counts, width, label='Predicted', alpha=0.7, color=color)
        
        ax3.set_xlabel('Event Type')
        ax3.set_ylabel('Count')
        ax3.set_title('Event Type Distribution')
        ax3.set_xticks(x)
        ax3.set_xticklabels(unique_types)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Error analysis
        ax4 = axes[1, 1]
        time_errors = pred_times - true_times
        type_errors = (pred_types != true_types).astype(int)
        
        ax4.hist(time_errors, bins=50, alpha=0.7, color=color, density=True)
        ax4.axvline(x=0, color='red', linestyle='--', label='Perfect Prediction')
        ax4.set_xlabel('Prediction Error (Pred - True)')
        ax4.set_ylabel('Density')
        ax4.set_title(f'Time Prediction Errors\nType Error Rate: {np.mean(type_errors):.3f}')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f'{model_name}_detailed_distributions_{dataset_name}.png'), 
                    dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(results_dir, f'{model_name}_detailed_distributions_{dataset_name}.svg'), 
                    format='svg')
        plt.close()
    
    print(f"Individual model distribution plots saved to {results_dir}")
import argparse
from config_loader import get_config_for_experiment, print_config, validate_config


def main():
    """Enhanced main function with YAML-based configuration loading"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Run TPP experiments with configurable datasets')
    parser.add_argument('--dataset', type=str, required=True,
                       choices=['taxi', 'amazon', 'retweet', 'taobao', 'earthquake', 'stackoverflow'],
                       help='Dataset name to use for the experiment')
    parser.add_argument('--config', type=str, default='dataset_configs.yaml',
                       help='Path to configuration YAML file')
    
    # Optional parameter overrides
    parser.add_argument('--learning_rate', type=float, help='Override learning rate')
    parser.add_argument('--type_weight', type=float, help='Override type loss weight (alpha)')
    parser.add_argument('--num_epochs', type=int, help='Override number of epochs')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--hidden_dim', type=int, help='Override hidden dimension')
    parser.add_argument('--num_heads', type=int, help='Override number of attention heads')
    parser.add_argument('--num_layers', type=int, help='Override number of layers')
    parser.add_argument('--dropout', type=float, help='Override dropout rate')
    
    args = parser.parse_args()
    
    # Build custom parameters from command line arguments
    custom_params = {}
    if args.learning_rate is not None:
        custom_params['learning_rate'] = args.learning_rate
    if args.type_weight is not None:
        custom_params['type_weight'] = args.type_weight
    if args.num_epochs is not None:
        custom_params['num_epochs'] = args.num_epochs
    if args.batch_size is not None:
        custom_params['batch_size'] = args.batch_size
    if args.hidden_dim is not None:
        custom_params['hidden_dim'] = args.hidden_dim
    if args.num_heads is not None:
        custom_params['num_heads'] = args.num_heads
    if args.num_layers is not None:
        custom_params['num_layers'] = args.num_layers
    if args.dropout is not None:
        custom_params['dropout'] = args.dropout
    
    # Load configuration
    config = get_config_for_experiment(args.dataset, custom_params)
    
    # Validate configuration
    try:
        validate_config(config)
    except ValueError as e:
        print(f"Configuration validation failed: {e}")
        return
    
    # Print configuration
    print_config(config)
    
    # Set random seeds for reproducibility
    torch.manual_seed(config['random_seed'])
    np.random.seed(config['random_seed'])
    
    # Create results directory
    os.makedirs(config['results_dir'], exist_ok=True)
    
    print("SURF VS BASELINES - FULL TEST DATA EVALUATION")
    print("="*60)
    print(f"Dataset: {config['dataset_name']}")
    print(f"Device: {config['device']}")
    print(f"Multi-step evaluation on ALL test data: {config['k_values']}")
    print(f"Results will be saved to: {config['results_dir']}")
    print("="*60)
    
    # Define models to compare
    models = [
        (SurFTPPModel, "SurF"),
        (RMTPPModel, "RMTPP"),
        (NHPModel, "NHP")
    ]
    
    all_results = {}
    
    # Run experiments
    for model_class, model_name in models:
        try:
            start_time = time.time()
            results = run_experiment(model_class, model_name, config)
            end_time = time.time()
            
            results['training_time'] = end_time - start_time
            all_results[model_name] = results
            
            print(f"✓ {model_name} completed in {end_time - start_time:.2f} seconds")
            
        except Exception as e:
            print(f"✗ Error running {model_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Verify data consistency across models
    print(f"\nDATA CONSISTENCY CHECK:")
    unique_hashes = set()
    for model_name, result in all_results.items():
        if 'data_hash' in result:
            unique_hashes.add(result['data_hash'])
            print(f"  {model_name}: {result['data_hash'][:8]}...")
    
    if len(unique_hashes) == 1:
        print("✓ All models used identical test data")
    else:
        print("⚠ Warning: Models used different test data!")
    
    # Generate visualizations
    plot_time_error_distribution(all_results, config['results_dir'], config['dataset_name'])
    plot_event_type_radar_analysis(all_results, config['results_dir'], config['dataset_name'])
    plot_distribution_histograms(all_results, config['results_dir'], config['dataset_name'])
    
    # Print final comprehensive summary
    print(f"\nCOMPREHENSIVE COMPARISON SUMMARY - FULL TEST DATA")
    print("="*100)
    print(f"{'Model':<8} {'Params':<8} {'Time RMSE':<10} {'Type Acc':<10} {'OTD':<10} {'1-step TE':<10} {'2-step TE':<10} {'3-step TE':<10}")
    print("-"*100)
    
    for model_name, result in all_results.items():
        if 'test_metrics' in result and result['test_metrics']['num_predictions'] > 0:
            metrics = result['test_metrics']
            params = result['model_config']['num_parameters']
            
            # Extract multi-step errors
            step1_error = "N/A"
            step2_error = "N/A"
            step3_error = "N/A"
            if 'multistep' in metrics:
                if '1_step' in metrics['multistep']:
                    step1_error = f"{metrics['multistep']['1_step']['mean_time_error']:.4f}"
                if '2_step' in metrics['multistep']:
                    step2_error = f"{metrics['multistep']['2_step']['mean_time_error']:.4f}"
                if '3_step' in metrics['multistep']:
                    step3_error = f"{metrics['multistep']['3_step']['mean_time_error']:.4f}"
            
            otd_str = f"{metrics.get('otd', float('inf')):.4f}" if metrics.get('otd', float('inf')) != float('inf') else "N/A"
            
            print(f"{model_name:<8} {params//1000:>5}k {metrics['time_rmse']:<10.4f} "
                  f"{metrics['type_accuracy']:<10.4f} {otd_str:<10} {step1_error:<10} {step2_error:<10} {step3_error:<10}")
    
    print("="*100)
    print("Legend: TE = Time Error, OTD = Optimal Transport Distance")
    print("✓ FULL TEST DATA EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("   - Multi-step prediction evaluation on ALL test sequences")
    print("   - Optimal Transport Distance computation on ALL data")
    print("   - Consistent data splits across all models")
    print("   - Time Rescaling Theorem validation for SurF on ALL sequences")
    
    # Save final configuration used
    import json
    config_save_path = os.path.join(config['results_dir'], 'experiment_config.json')
    with open(config_save_path, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"\nConfiguration saved to: {config_save_path}")



def plot_event_type_radar_analysis(all_results: dict, results_dir: str, dataset_name: str):
    """Create radar plots showing per-event-type accuracy and 1/time_rmse"""
    
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict, Counter
    import os
    
    # Extract models with valid data
    models_data = {}
    for model_name, result in all_results.items():
        if ('test_metrics' in result and 
            result['test_metrics']['num_predictions'] > 0 and
            len(result['test_metrics'].get('true_times', [])) > 0):
            models_data[model_name] = result['test_metrics']
    
    if not models_data:
        print("No valid data for radar plots")
        return
    
    # Calculate per-event-type metrics
    def calculate_per_type_metrics(true_times, pred_times, true_types, pred_types):
        """Calculate accuracy and 1/rmse per event type"""
        type_metrics = defaultdict(lambda: {'correct': 0, 'total': 0, 'time_errors': []})
        
        for i in range(len(true_types)):
            event_type = true_types[i]
            
            # Type accuracy
            if pred_types[i] == true_types[i]:
                type_metrics[event_type]['correct'] += 1
            type_metrics[event_type]['total'] += 1
            
            # Time error
            time_error = abs(pred_times[i] - true_times[i])
            type_metrics[event_type]['time_errors'].append(time_error)
        
        # Calculate final metrics
        per_type_accuracy = {}
        per_type_inv_rmse = {}
        
        for event_type, metrics in type_metrics.items():
            # Accuracy
            accuracy = metrics['correct'] / metrics['total'] if metrics['total'] > 0 else 0
            per_type_accuracy[event_type] = accuracy
            
            # 1/RMSE (higher is better)
            if metrics['time_errors']:
                rmse = np.sqrt(np.mean(np.array(metrics['time_errors'])**2))
                inv_rmse = 1 / (rmse + 1e-8)  # Add small epsilon to avoid division by zero
            else:
                inv_rmse = 0
            per_type_inv_rmse[event_type] = inv_rmse
        
        return per_type_accuracy, per_type_inv_rmse
    
    # Get all event types across all models
    all_event_types = set()
    model_type_metrics = {}
    
    for model_name, data in models_data.items():
        true_times = np.array(data['true_times'])
        pred_times = np.array(data['pred_times'])
        true_types = np.array(data['true_types'])
        pred_types = np.array(data['pred_types'])
        
        all_event_types.update(true_types)
        
        accuracy_per_type, inv_rmse_per_type = calculate_per_type_metrics(
            true_times, pred_times, true_types, pred_types
        )
        
        model_type_metrics[model_name] = {
            'accuracy': accuracy_per_type,
            'inv_rmse': inv_rmse_per_type
        }
    
    # Sort event types for consistent ordering
    event_types = sorted(list(all_event_types))
    
    # Also remove event types that have no predictions for any model
    final_event_types = []
    for event_type in event_types:
        has_predictions = False
        for model_name in list(model_type_metrics.keys()):
            if (event_type in model_type_metrics[model_name]['accuracy'] and 
                model_type_metrics[model_name]['accuracy'][event_type] > 0):
                has_predictions = True
                break
        if has_predictions:
            final_event_types.append(event_type)
    
    event_types = final_event_types
    
    if len(event_types) < 3:
        print(f"Not enough populated event types ({len(event_types)}) for meaningful radar plot")
        print(f"Available event types: {event_types}")
        return
    
    # Create radar plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8), subplot_kw=dict(projection='polar'))
    fig.suptitle(f'Per-Event-Type Performance Analysis - {dataset_name.upper()}', fontsize=16, y=0.98)
    
    # Colors for models - highlight SurF in red
    colors = ['red' if name == 'SurF' else f'C{i}' for i, name in enumerate(list(model_type_metrics.keys()))]
    linestyles = ['-', '--', '-.', ':']
    
    # Calculate angles for radar plot
    angles = np.linspace(0, 2 * np.pi, len(event_types), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))  # Complete the circle
    
    # Plot 1: Type Prediction Accuracy
    ax1.set_title('Type Prediction Accuracy by Event Type', pad=20, fontsize=14)
    
    for i, model_name in enumerate(list(model_type_metrics.keys())):
        model_metrics = model_type_metrics[model_name]
        
        # Get accuracy values for each event type
        accuracy_values = []
        for event_type in event_types:
            accuracy = model_metrics['accuracy'].get(event_type, 0)
            accuracy_values.append(accuracy)
        
        # Close the polygon
        accuracy_values = accuracy_values + [accuracy_values[0]]
        
        # Plot
        color = colors[i]
        linestyle = linestyles[i % len(linestyles)]
        ax1.plot(angles, accuracy_values, 'o-', linewidth=2, label=model_name, 
                color=color, linestyle=linestyle, markersize=6)
        ax1.fill(angles, accuracy_values, alpha=0.15, color=color)
    
    # Customize accuracy plot
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels([f'Type {t}' for t in event_types], fontsize=10)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0), fontsize=10)
    
    # Plot 2: 1/Time RMSE (higher is better)
    ax2.set_title('Time Prediction Quality (1/RMSE) by Event Type', pad=20, fontsize=14)
    
    # First, normalize 1/RMSE values to [0, 1] range for better visualization
    all_inv_rmse_values = []
    for model_name in list(model_type_metrics.keys()):
        model_metrics = model_type_metrics[model_name]
        for event_type in event_types:
            inv_rmse = model_metrics['inv_rmse'].get(event_type, 0)
            all_inv_rmse_values.append(inv_rmse)
    
    max_inv_rmse = max(all_inv_rmse_values) if all_inv_rmse_values else 1.0
    
    for i, model_name in enumerate(list(model_type_metrics.keys())):
        model_metrics = model_type_metrics[model_name]
        
        # Get normalized 1/RMSE values for each event type
        inv_rmse_values = []
        for event_type in event_types:
            inv_rmse = model_metrics['inv_rmse'].get(event_type, 0)
            normalized_inv_rmse = inv_rmse / max_inv_rmse if max_inv_rmse > 0 else 0
            inv_rmse_values.append(normalized_inv_rmse)
        
        # Close the polygon
        inv_rmse_values = inv_rmse_values + [inv_rmse_values[0]]
        
        # Plot
        color = colors[i]
        linestyle = linestyles[i % len(linestyles)]
        ax2.plot(angles, inv_rmse_values, 'o-', linewidth=2, label=model_name, 
                color=color, linestyle=linestyle, markersize=6)
        ax2.fill(angles, inv_rmse_values, alpha=0.15, color=color)
    
    # Customize 1/RMSE plot
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels([f'Type {t}' for t in event_types], fontsize=10)
    ax2.set_ylim(0, 1)
    ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0), fontsize=10)
    
    plt.tight_layout()
    
    # Save the plots
    plt.savefig(os.path.join(results_dir, f'event_type_radar_analysis_{dataset_name}.png'), 
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(results_dir, f'event_type_radar_analysis_{dataset_name}.svg'), 
                format='svg')
    plt.close()
    
    print(f"Event type radar analysis plots saved to {results_dir}")
    
    # Print summary statistics
    print(f"\nPer-Event-Type Performance Summary for {dataset_name}:")
    print("-" * 80)
    print(f"{'Model':<8} {'Event Type':<10} {'Accuracy':<10} {'1/RMSE':<10} {'Sample Count':<12}")
    print("-" * 80)
    
    for model_name in list(model_type_metrics.keys()):
        for event_type in event_types:
            accuracy = model_type_metrics[model_name]['accuracy'].get(event_type, 0)
            inv_rmse = model_type_metrics[model_name]['inv_rmse'].get(event_type, 0)
            
            # Get sample count for this event type
            data = models_data[model_name]
            true_types = np.array(data['true_types'])
            sample_count = np.sum(true_types == event_type)
            
            print(f"{model_name:<8} {event_type:<10} {accuracy:<10.3f} {inv_rmse:<10.3f} {sample_count:<12}")
        print("-" * 80)
if __name__ == "__main__":
    main()