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
    """Class to handle event sequence data"""
    def __init__(self, events: List[Dict]):
        self.events = events
        self.times = [e['time_since_start'] for e in events]
        self.types = [e['type_event'] for e in events]
        self.inter_times = [e['time_since_last_event'] for e in events]
        self.length = len(events)
        self.max_time = max(self.times) if self.times else 0.0

class TPPDataLoader:
    """Enhanced data loader with consistent splits and verification"""
    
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
        self.data_hash = None  # For verification
        
    def load_data(self):
        """Load and pre-process data with consistent splits"""
        print(f"Loading {self.dataset_name} dataset with seed {self.random_seed}...")
        
        # Load pickle files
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
        
        # Extract sequences from dictionary format
        train_raw = train_dict['train'] if 'train' in train_dict else train_dict['sequences']
        dev_raw = dev_dict['dev'] if 'dev' in dev_dict else dev_dict.get('valid', dev_dict.get('sequences', []))
        test_raw = test_dict['test'] if 'test' in test_dict else test_dict['sequences']
        
        # Get number of event types
        self.num_event_types = train_dict.get('dim_process', 
                                            dev_dict.get('dim_process', 
                                                        test_dict.get('dim_process', 10)))
        
        # Convert to EventSequence objects
        self.train_data = [self._parse_sequence(seq) for seq in train_raw]
        self.dev_data = [self._parse_sequence(seq) for seq in dev_raw]
        self.test_data = [self._parse_sequence(seq) for seq in test_raw]
        
        # Filter out invalid sequences
        self.train_data = [seq for seq in self.train_data if seq.length > 1]
        self.dev_data = [seq for seq in self.dev_data if seq.length > 1]
        self.test_data = [seq for seq in self.test_data if seq.length > 1]
        
        # Compute dataset statistics
        self._compute_statistics()
        
        # Create data hash for verification
        self._create_data_hash()
        
        print(f"Dataset loaded and verified:")
        print(f"  Train sequences: {len(self.train_data)}")
        print(f"  Dev sequences: {len(self.dev_data)}")
        print(f"  Test sequences: {len(self.test_data)}")
        print(f"  Event types: {self.num_event_types}")
        print(f"  Max sequence length: {self.max_sequence_length}")
        print(f"  Max time horizon: {self.max_time_horizon:.4f}")
        print(f"  Data hash: {self.data_hash[:8]}...")

    def _create_data_hash(self):
        """Create hash for data verification across models"""
        import hashlib
        
        # Create deterministic string from test set for verification
        test_repr = []
        for seq in self.test_data[:10]:  # First 10 sequences
            test_repr.append(f"{seq.length}_{seq.times[:3]}_{seq.types[:3]}")
        
        self.data_hash = hashlib.md5('|'.join(test_repr).encode()).hexdigest()

    def _parse_sequence(self, seq_data):
        """Parse sequence data"""
        events = []
        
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
            
            return EventSequence(events)
            
        except Exception as e:
            print(f"Error parsing sequence: {e}")
            return EventSequence([])

    def _compute_statistics(self):
        """Compute dataset statistics"""
        all_sequences = self.train_data + self.dev_data + self.test_data
        self.max_sequence_length = max(seq.length for seq in all_sequences if seq.length > 0)
        self.max_time_horizon = max(seq.max_time for seq in all_sequences if seq.max_time > 0)

    def get_batch(self, sequences, indices, device):
        """Create batch from sequences"""
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None, None, None
        
        batch_size = len(batch_sequences)
        max_len = max(seq.length for seq in batch_sequences)
        
        # Initialize tensors
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        
        for i, seq in enumerate(batch_sequences):
            seq_len = seq.length
            lengths[i] = seq_len
            
            times_tensor = torch.tensor(seq.times, dtype=torch.float32)
            types_tensor = torch.tensor(seq.types, dtype=torch.long)
            
            event_times[i, :seq_len] = times_tensor.to(device)
            event_types[i, :seq_len] = types_tensor.to(device)
        
        return event_times, event_types, lengths

    def get_test_sequences_for_prediction(self, max_sequences: int = None):
        """Get ALL test sequences for multi-step prediction evaluation"""
        # CHANGE: Return ALL test sequences instead of sampling
        if max_sequences is None:
            return self.test_data
        else:
            # Use deterministic sampling for consistency across models
            np.random.seed(self.random_seed)
            indices = np.random.choice(len(self.test_data), 
                                    min(max_sequences, len(self.test_data)), 
                                    replace=False)
            return [self.test_data[i] for i in sorted(indices)]
# ==================== BASELINE MODELS (Enhanced for Multi-step Prediction) ====================

class RMTPPModel(nn.Module):
    """Recurrent Marked Temporal Point Process (RMTPP) - Enhanced for multi-step prediction"""
    
    def __init__(self, num_event_types: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        
        # Embeddings
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim)
        
        # RNN layer - increased size for parameter balance
        self.rnn = nn.LSTM(hidden_dim + 1, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        
        # Output layers
        self.intensity_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()
        )
        self.type_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_event_types)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)
        
    def forward(self, event_times, event_types, lengths):
        batch_size, seq_len = event_times.shape
        
        # Compute inter-event times
        inter_times = torch.zeros_like(event_times)
        inter_times[:, 1:] = event_times[:, 1:] - event_times[:, :-1]
        inter_times = torch.clamp(inter_times, min=1e-6)
        
        # Embeddings
        type_emb = self.type_embedding(event_types)
        
        # Combine with time
        inputs = torch.cat([type_emb, inter_times.unsqueeze(-1)], dim=-1)
        
        # RNN forward pass
        rnn_out, (hidden, cell) = self.rnn(inputs)
        
        # Predictions
        intensity = self.intensity_layer(rnn_out) + 0.01  # Ensure positive
        type_logits = self.type_layer(rnn_out)
        
        return intensity, type_logits
    
    def predict_next_events(self, history_times: List[float], history_types: List[int], 
                           k_steps: int = 1, max_time: float = None) -> List[Tuple[float, int]]:
        """Predict next k events"""
        self.eval()
        with torch.no_grad():
            predictions = []
            current_times = history_times.copy()
            current_types = history_types.copy()
            
            for step in range(k_steps):
                # Prepare input
                times_tensor = torch.tensor([current_times], dtype=torch.float32, device=next(self.parameters()).device)
                types_tensor = torch.tensor([current_types], dtype=torch.long, device=next(self.parameters()).device)
                lengths_tensor = torch.tensor([len(current_times)], device=next(self.parameters()).device)
                
                # Forward pass
                intensity, type_logits = self.forward(times_tensor, types_tensor, lengths_tensor)
                
                # Sample next event
                last_intensity = intensity[0, -1].item()
                next_inter_time = np.random.exponential(1.0 / max(last_intensity, 1e-6))
                next_time = current_times[-1] + next_inter_time
                
                if max_time and next_time > max_time:
                    break
                
                # Sample type
                type_probs = torch.softmax(type_logits[0, -1], dim=-1)
                next_type = torch.multinomial(type_probs, 1).item() + 1
                
                predictions.append((next_time, next_type))
                current_times.append(next_time)
                current_types.append(next_type)
            
            return predictions

class NHPModel(nn.Module):
    """Neural Hawkes Process (NHP) - Enhanced for multi-step prediction"""
    
    def __init__(self, num_event_types: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        
        # Embeddings
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim)
        
        # RNN for history encoding - increased size
        self.rnn = nn.LSTM(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        
        # Hawkes process parameters
        self.base_intensity = nn.Parameter(torch.ones(num_event_types) * 0.1)
        self.alpha = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_event_types),
            nn.Softplus()
        )
        self.beta = nn.Parameter(torch.ones(num_event_types) * 1.0)
        
        # Type prediction
        self.type_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_event_types)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, event_times, event_types, lengths):
        batch_size, seq_len = event_times.shape
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)
        
        # RNN forward pass
        hidden_states, _ = self.rnn(type_emb)
        
        # Compute simplified intensities
        alpha_weights = self.alpha(hidden_states)
        base = F.softplus(self.base_intensity).unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)
        
        # Simplified intensity computation
        total_intensity = (base + alpha_weights * 0.1).sum(dim=-1, keepdim=True)
        total_intensity = torch.clamp(total_intensity, min=0.01, max=10.0)
        
        # Type predictions
        type_logits = self.type_layer(hidden_states)
        
        return total_intensity, type_logits
    
    def predict_next_events(self, history_times: List[float], history_types: List[int], 
                           k_steps: int = 1, max_time: float = None) -> List[Tuple[float, int]]:
        """Predict next k events"""
        self.eval()
        with torch.no_grad():
            predictions = []
            current_times = history_times.copy()
            current_types = history_types.copy()
            
            for step in range(k_steps):
                # Prepare input
                times_tensor = torch.tensor([current_times], dtype=torch.float32, device=next(self.parameters()).device)
                types_tensor = torch.tensor([current_types], dtype=torch.long, device=next(self.parameters()).device)
                lengths_tensor = torch.tensor([len(current_times)], device=next(self.parameters()).device)
                
                # Forward pass
                intensity, type_logits = self.forward(times_tensor, types_tensor, lengths_tensor)
                
                # Sample next event
                last_intensity = intensity[0, -1].item()
                next_inter_time = np.random.exponential(1.0 / max(last_intensity, 1e-6))
                next_time = current_times[-1] + next_inter_time
                
                if max_time and next_time > max_time:
                    break
                
                # Sample type
                type_probs = torch.softmax(type_logits[0, -1], dim=-1)
                next_type = torch.multinomial(type_probs, 1).item() + 1
                
                predictions.append((next_time, next_type))
                current_times.append(next_time)
                current_types.append(next_type)
            
            return predictions


class SurFTPPModel(nn.Module):
    """
    Corrected SurF implementation aligned with the theoretical paper.
    Key changes:
    - Efficient rectangular approximation for integral computation
    - Proper intensity bounds enforcement
    - Simplified but theoretically correct loss computation
    """
    
    def __init__(self, num_event_types: int, hidden_dim: int = 64, 
                 num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        self.lambda_base = 0.01  # Minimum intensity for invertibility
        self.lambda_max = 50.0   # Maximum intensity bound
        
        # Event type embedding
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim)
        
        # Time encoding with proper normalization
        self.time_encoding = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, hidden_dim)
        )
        
        # Transformer encoder for history encoding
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
        
        # Intensity network with bounded output
        self.intensity_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Type prediction network
        self.type_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_event_types)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def encode_history(self, event_times, event_types, lengths):
        """Encode event history using Transformer"""
        batch_size, seq_len = event_times.shape
        
        # Normalize times for stability
        time_scale = torch.max(event_times, dim=1, keepdim=True)[0] + 1e-6
        normalized_times = event_times / time_scale
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)
        
        # Time embeddings
        time_emb = self.time_encoding(normalized_times.unsqueeze(-1))
        
        # Combine embeddings
        combined = torch.cat([type_emb, time_emb], dim=-1)
        
        # Create attention mask
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=event_times.device)
        for i, length in enumerate(lengths):
            mask[i, length:] = True
        
        # Transformer encoding
        encoded = self.transformer(combined, src_key_padding_mask=mask)
        
        return encoded, mask, time_scale.squeeze()
    
    def compute_intensity(self, history_encoding):
        """
        Compute bounded intensity λ_θ(t|H_t) = λ_base + σ(f_θ(h))
        where σ is a bounded activation (sigmoid scaled to [0, λ_max - λ_base])
        """
        raw_output = self.intensity_net(history_encoding)
        # Use sigmoid to bound the output, then scale
        bounded_output = torch.sigmoid(raw_output) * (self.lambda_max - self.lambda_base)
        intensity = self.lambda_base + bounded_output
        return intensity
    
    def compute_nll_efficient(self, event_times, event_types, lengths):
        """
        Efficient NLL computation using rectangular approximation.
        This matches the theoretical loss: L = Λ(T) - Σ log λ(t_i|H_{t_i})
        """
        batch_size = event_times.shape[0]
        device = event_times.device
        
        # Encode history
        history_encoding, mask, time_scale = self.encode_history(event_times, event_types, lengths)
        
        # Compute intensities at event times
        intensities = self.compute_intensity(history_encoding)
        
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
            inter_times = torch.zeros(seq_len)
            inter_times[1:] = seq_times[1:] - seq_times[:-1]
            inter_times = torch.clamp(inter_times, min=1e-8)
            
            # Rectangular approximation of integral
            # For each interval [t_{i-1}, t_i], use intensity at t_{i-1}
            # This gives Λ(T) ≈ Σ λ(t_{i-1}) * Δt_i
            integral_term = torch.sum(seq_intensities[:-1] * inter_times[1:])
            
            # Log-likelihood term: Σ log λ(t_i) for i=1,...,N-1
            # We sum from event 1 onwards (not event 0)
            log_intensity_term = torch.sum(torch.log(seq_intensities[1:] + 1e-10))
            
            # NLL = Λ(T) - Σ log λ(t_i)
            seq_nll = integral_term - log_intensity_term
            
            total_nll += seq_nll
            valid_sequences += 1
        
        if valid_sequences > 0:
            total_nll = total_nll / valid_sequences
        else:
            total_nll = torch.tensor(0.1, device=device, requires_grad=True)
        
        # Add small regularization for numerical stability
        total_nll = total_nll + 1e-6
        
        return total_nll
    
    def forward(self, event_times, event_types, lengths):
        """Forward pass for compatibility with training loop"""
        # Encode history
        history_encoding, mask, time_scale = self.encode_history(event_times, event_types, lengths)
        
        # Compute intensity
        intensity = self.compute_intensity(history_encoding)
        
        # Type prediction
        type_logits = self.type_predictor(history_encoding)
        
        return intensity, type_logits
    
    def compute_loss_with_type(self, intensity, type_logits, event_times, event_types, lengths):
        """
        Combined loss function with efficient NLL and type prediction loss.
        """
        # Time loss using efficient NLL computation
        time_nll = self.compute_nll_efficient(event_times, event_types, lengths)
        
        # Type prediction loss (vectorized for efficiency)
        batch_size = event_times.shape[0]
        all_logits = []
        all_targets = []
        
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len > 1:
                # Predict next event type from history
                targets = event_types[i, 1:seq_len] - 1  # Convert to 0-indexed
                logits = type_logits[i, :seq_len-1]
                
                # Valid targets only
                valid_mask = (targets >= 0) & (targets < self.num_event_types)
                if valid_mask.any():
                    all_logits.append(logits[valid_mask])
                    all_targets.append(targets[valid_mask])
        
        if all_logits:
            all_logits = torch.cat(all_logits, dim=0)
            all_targets = torch.cat(all_targets, dim=0)
            type_loss = F.cross_entropy(all_logits, all_targets)
        else:
            type_loss = torch.tensor(0.0, device=event_times.device)
        
        # Combined loss with weighting
        total_loss = time_nll + 0.5 * type_loss
        
        return total_loss
    
    def predict_next_events(self, history_times: List[float], history_types: List[int], 
                           k_steps: int = 1, max_time: float = None) -> List[Tuple[float, int]]:
        """
        Simplified prediction using inverse transform sampling.
        Since exact ODE solving is expensive, we use a simple approximation.
        """
        self.eval()
        device = next(self.parameters()).device
        predictions = []
        
        with torch.no_grad():
            current_times = history_times.copy()
            current_types = history_types.copy()
            
            for step in range(k_steps):
                # Prepare current history
                times_tensor = torch.tensor(current_times, dtype=torch.float32, device=device).unsqueeze(0)
                types_tensor = torch.tensor(current_types, dtype=torch.long, device=device).unsqueeze(0)
                lengths = torch.tensor([len(current_times)], device=device)
                
                # Get encoding and intensity
                history_encoding, _, _ = self.encode_history(times_tensor, types_tensor, lengths)
                intensity = self.compute_intensity(history_encoding[:, -1:])
                
                # Sample next inter-arrival time using inverse transform
                # For exponential distribution with rate λ: τ = -log(U)/λ
                u = torch.rand(1, device=device)
                lambda_val = intensity[0, 0].item()
                lambda_val = max(min(lambda_val, self.lambda_max), self.lambda_base)
                
                # Sample inter-arrival time
                next_inter_time = -torch.log(u).item() / lambda_val
                next_time = current_times[-1] + next_inter_time
                
                if max_time and next_time > max_time:
                    break
                
                # Predict event type
                type_logits = self.type_predictor(history_encoding[:, -1:])
                type_probs = torch.softmax(type_logits[0, 0], dim=-1)
                next_type = torch.multinomial(type_probs, 1).item() + 1
                
                predictions.append((next_time, next_type))
                current_times.append(next_time)
                current_types.append(next_type)
        
        return predictions

    # Add these methods to replace the complex ones
    def negative_log_likelihood(self, event_times, event_types, lengths, T=None):
        """Alias for efficient NLL computation"""
        return self.compute_nll_efficient(event_times, event_types, lengths)
    
    def simplified_negative_log_likelihood(self, event_times, event_types, lengths):
        """Alias for compatibility"""
        return self.compute_nll_efficient(event_times, event_types, lengths)
    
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
    """
    Enhanced unified trainer with acceleration techniques for all models.
    Maintains compatibility with SurF, RMTPP, and NHP while adding optimizations.
    """
    
    def __init__(self, model, model_name: str, device: str, config: dict):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.config = config
        self.is_surf = hasattr(model, 'monte_carlo_integral') or hasattr(model, 'vectorized_monte_carlo_nll')
        
        # Learning rate configuration with model-specific adjustments
        base_lr = config['learning_rate']
        if self.is_surf:
            # For SurF: different learning rates for different components
            if hasattr(model, 'transformer'):
                param_groups = [
                    {'params': list(model.transformer.parameters()), 'lr': base_lr * 0.5},
                    {'params': list(model.intensity_net.parameters()), 'lr': base_lr},
                    {'params': list(model.type_predictor.parameters()), 'lr': base_lr},
                ]
                # Add embedding parameters if they exist
                embedding_params = []
                if hasattr(model, 'type_embedding'):
                    embedding_params.extend(list(model.type_embedding.parameters()))
                if hasattr(model, 'time_encoding'):
                    embedding_params.extend(list(model.time_encoding.parameters()))
                if embedding_params:
                    param_groups.append({
                        'params': embedding_params,
                        'lr': base_lr * 2
                    })
                
                self.optimizer = optim.AdamW(param_groups, weight_decay=config['weight_decay'])
            else:
                # Fallback for SurF without explicit components
                self.optimizer = optim.AdamW(
                    model.parameters(),
                    lr=base_lr * 0.5,
                    weight_decay=config['weight_decay']
                )
        else:
            # For baseline models (RMTPP, NHP)
            lr_multiplier = 2.0 if model_name in ['RMTPP', 'NHP'] else 1.0
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=base_lr * lr_multiplier,
                weight_decay=config['weight_decay']
            )
        
        # Enhanced scheduler - Cosine Annealing with Warm Restarts
        use_cosine = config.get('use_cosine_scheduler', True)
        if use_cosine:
            self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=config.get('cosine_T_0', 10),
                T_mult=config.get('cosine_T_mult', 2)
            )
        else:
            # Fallback to StepLR
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=config['scheduler_step'],
                gamma=config['scheduler_gamma']
            )
        
        # Mixed precision training setup
        self.use_amp = (
            torch.cuda.is_available() and 
            device != 'cpu' and 
            config.get('use_mixed_precision', True)
        )
        self.scaler = amp.GradScaler() if self.use_amp else None
        
        # Gradient accumulation for effective larger batch sizes
        self.accumulation_steps = config.get('gradient_accumulation_steps', 1)
        self.accumulated_steps = 0
        
        # Training state
        self.best_dev_loss = float('inf')
        self.train_history = []
        self.results_dir = config['results_dir']
        
        # Performance monitoring
        self.step_times = []
        self.grad_norms = []
    def compute_loss(self, intensity, type_logits, event_times, event_types, lengths):
        """
        Enhanced loss computation that properly handles SurF's efficient NLL.
        """
        batch_size = event_times.shape[0]
        
        # Enable mixed precision context if available
        with amp.autocast(enabled=self.use_amp):
            if self.is_surf:
                # For SurF model, use the efficient loss computation
                if hasattr(self.model, 'compute_loss_with_type'):
                    # Use the combined loss method directly
                    total_loss = self.model.compute_loss_with_type(
                        intensity, type_logits, event_times, event_types, lengths
                    )
                elif hasattr(self.model, 'compute_nll_efficient'):
                    # Use efficient NLL + separate type loss
                    nll = self.model.compute_nll_efficient(event_times, event_types, lengths)
                    type_loss = self._compute_vectorized_type_loss(
                        type_logits, event_types, lengths, batch_size
                    )
                    total_loss = nll + 0.2 * type_loss
                else:
                    # Fallback (shouldn't happen with corrected SurF)
                    total_loss = self._compute_basic_nll(intensity, event_times, event_types, lengths)
            else:
                # Baseline models - use existing vectorized computation
                total_loss = self._compute_baseline_loss_vectorized(
                    intensity, type_logits, event_times, event_types, lengths
                )
        
        # Handle numerical issues
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"Warning: Invalid loss detected in {self.model_name}")
            total_loss = torch.tensor(1.0, device=self.device, requires_grad=True)
        
        return total_loss
    def _compute_vectorized_type_loss(self, type_logits, event_types, lengths, batch_size):
        """Vectorized type loss computation for efficiency"""
        # Flatten logits and targets for batch processing
        all_logits = []
        all_targets = []
        
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len > 1:
                # Target types (next event types)
                targets = event_types[i, 1:seq_len] - 1
                logits = type_logits[i, :seq_len-1]
                
                # Filter valid targets
                valid_mask = (targets >= 0) & (targets < self.model.num_event_types)
                if valid_mask.any():
                    all_logits.append(logits[valid_mask])
                    all_targets.append(targets[valid_mask])
        
        if all_logits:
            all_logits = torch.cat(all_logits, dim=0)
            all_targets = torch.cat(all_targets, dim=0)
            type_loss = F.cross_entropy(all_logits, all_targets)
        else:
            type_loss = torch.tensor(0.0, device=self.device)
        
        return type_loss
    
    def _compute_baseline_loss_vectorized(self, intensity, type_logits, 
                                         event_times, event_types, lengths):
        """Vectorized loss computation for baseline models"""
        batch_size = event_times.shape[0]
        
        # Prepare masks for valid sequences
        valid_mask = lengths > 1
        if not valid_mask.any():
            return torch.tensor(0.0, device=self.device, requires_grad=True)
        
        total_loss = 0.0
        num_valid = 0
        
        # Process in smaller chunks for memory efficiency
        chunk_size = min(8, batch_size)
        for chunk_start in range(0, batch_size, chunk_size):
            chunk_end = min(chunk_start + chunk_size, batch_size)
            chunk_indices = range(chunk_start, chunk_end)
            
            chunk_loss = 0.0
            for i in chunk_indices:
                if lengths[i] <= 1:
                    continue
                
                seq_len = lengths[i].item()
                
                # Inter-event times
                inter_times = event_times[i, 1:seq_len] - event_times[i, :seq_len-1]
                inter_times = torch.clamp(inter_times, min=1e-6)
                
                # Time loss (exponential distribution)
                seq_intensity = intensity[i, :seq_len-1].squeeze()
                seq_intensity = torch.clamp(seq_intensity, min=1e-6, max=100.0)
                
                time_nll = -torch.log(seq_intensity) + seq_intensity * inter_times
                time_loss = torch.mean(time_nll)
                
                # Type loss
                target_types = event_types[i, 1:seq_len] - 1
                seq_type_logits = type_logits[i, :seq_len-1]
                
                valid_type_mask = (target_types >= 0) & (target_types < self.model.num_event_types)
                if valid_type_mask.any():
                    type_loss = F.cross_entropy(
                        seq_type_logits[valid_type_mask],
                        target_types[valid_type_mask]
                    )
                else:
                    type_loss = torch.tensor(0.0, device=self.device)
                
                chunk_loss += time_loss + type_loss
                num_valid += 1
            
            if num_valid > 0:
                total_loss += chunk_loss
        
        if num_valid > 0:
            total_loss = total_loss / num_valid
        
        return total_loss
    
    def _compute_basic_nll(self, intensity, event_times, event_types, lengths):
        """Fallback NLL computation if model doesn't have specialized method"""
        batch_size = event_times.shape[0]
        total_nll = 0.0
        valid_sequences = 0
        
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len <= 1:
                continue
            
            # Simple rectangular approximation of integral
            inter_times = event_times[i, 1:seq_len] - event_times[i, :seq_len-1]
            inter_times = torch.clamp(inter_times, min=1e-8)
            
            seq_intensities = intensity[i, :seq_len-1].squeeze()
            seq_intensities = torch.clamp(seq_intensities, min=1e-8)
            
            # NLL components
            log_intensities = torch.log(seq_intensities)
            integral_approx = seq_intensities * inter_times
            
            seq_nll = -torch.sum(log_intensities) + torch.sum(integral_approx)
            total_nll += seq_nll
            valid_sequences += 1
        
        if valid_sequences > 0:
            total_nll = total_nll / valid_sequences
        
        return total_nll
    
    def train_epoch(self, loader, batch_size: int):
        """Enhanced training epoch with gradient accumulation and mixed precision"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        # Get all training sequences
        train_sequences = loader.train_data
        indices = np.random.permutation(len(train_sequences))
        
        # Progress tracking
        epoch_grad_norms = []
        
        for batch_idx, i in enumerate(range(0, len(train_sequences), batch_size)):
            batch_indices = indices[i:i+batch_size]
            
            event_times, event_types, lengths = loader.get_batch(
                train_sequences, batch_indices, self.device
            )
            
            if event_times is None or event_times.shape[0] == 0:
                continue
            
            try:
                # Forward pass with mixed precision
                if self.use_amp:
                    with amp.autocast():
                        intensity, type_logits = self.model(event_times, event_types, lengths)
                        loss = self.compute_loss(intensity, type_logits, 
                                               event_times, event_types, lengths)
                else:
                    intensity, type_logits = self.model(event_times, event_types, lengths)
                    loss = self.compute_loss(intensity, type_logits, 
                                           event_times, event_types, lengths)
                
                # Scale loss for gradient accumulation
                loss = loss / self.accumulation_steps
                
                # Backward pass
                if self.use_amp:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                
                self.accumulated_steps += 1
                
                # Update weights when accumulation is complete
                if self.accumulated_steps >= self.accumulation_steps:
                    if self.use_amp:
                        self.scaler.unscale_(self.optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=1.0
                        )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=1.0
                        )
                        self.optimizer.step()
                    
                    self.optimizer.zero_grad()
                    self.accumulated_steps = 0
                    epoch_grad_norms.append(grad_norm.item() if hasattr(grad_norm, 'item') else grad_norm)
                
                total_loss += loss.item() * self.accumulation_steps
                num_batches += 1
                
            except Exception as e:
                print(f"Error in training batch for {self.model_name}: {e}")
                if self.accumulated_steps > 0:
                    self.optimizer.zero_grad()
                    self.accumulated_steps = 0
                continue
        
        # Record gradient norms for monitoring
        if epoch_grad_norms:
            self.grad_norms.append(np.mean(epoch_grad_norms))
        
        return total_loss / max(num_batches, 1)
    
    def evaluate(self, loader, data_type: str = 'dev', batch_size: int = 32):
        """Enhanced evaluation with efficient batch processing"""
        self.model.eval()
        
        sequences = loader.dev_data if data_type == 'dev' else loader.test_data
        valid_sequences = [seq for seq in sequences if seq.length > 1]
        
        total_loss = 0.0
        all_true_types = []
        all_pred_types = []
        all_true_times = []
        all_pred_times = []
        num_batches = 0
        
        with torch.no_grad():
            # Process with larger batches during evaluation for efficiency
            eval_batch_size = batch_size * 2
            
            for i in range(0, len(valid_sequences), eval_batch_size):
                batch_sequences = valid_sequences[i:i+eval_batch_size]
                batch_indices = list(range(len(batch_sequences)))
                
                event_times, event_types, lengths = loader.get_batch(
                    batch_sequences, batch_indices, self.device
                )
                
                if event_times is None or event_times.shape[0] == 0:
                    continue
                
                try:
                    # Forward pass (no mixed precision needed for evaluation)
                    intensity, type_logits = self.model(event_times, event_types, lengths)
                    
                    # Compute loss
                    loss = self.compute_loss(intensity, type_logits, 
                                           event_times, event_types, lengths)
                    total_loss += loss.item()
                    num_batches += 1
                    
                    # Collect predictions for metrics
                    for j, seq in enumerate(batch_sequences):
                        seq_len = lengths[j].item()
                        if seq_len <= 1:
                            continue
                        
                        # Process predictions
                        for k in range(min(seq_len - 1, type_logits.shape[1])):
                            if k + 1 < seq_len:
                                # True values
                                true_type = event_types[j, k+1].item()
                                true_time = (event_times[j, k+1] - event_times[j, k]).item()
                                
                                # Predictions
                                pred_type = torch.argmax(type_logits[j, k]).item() + 1
                                pred_intensity = intensity[j, k].item()
                                pred_intensity = max(min(pred_intensity, 100.0), 0.01)
                                pred_time = 1.0 / pred_intensity
                                
                                if true_type > 0:
                                    all_true_types.append(true_type)
                                    all_pred_types.append(pred_type)
                                    all_true_times.append(true_time)
                                    all_pred_times.append(pred_time)
                
                except Exception as e:
                    print(f"Error in evaluation batch for {self.model_name}: {e}")
                    continue
        
        # Compute metrics
        avg_loss = total_loss / max(num_batches, 1)
        
        if len(all_true_times) > 0:
            true_times_arr = np.array(all_true_times)
            pred_times_arr = np.array(all_pred_times)
            
            # Filter outliers for stable metrics
            valid_mask = (true_times_arr < 100) & (pred_times_arr < 100) & \
                        (true_times_arr > 0) & (pred_times_arr > 0)
            
            if valid_mask.sum() > 0:
                filtered_true = true_times_arr[valid_mask]
                filtered_pred = pred_times_arr[valid_mask]
                
                time_rmse = np.sqrt(np.mean((filtered_true - filtered_pred)**2))
                time_mae = np.mean(np.abs(filtered_true - filtered_pred))
            else:
                time_rmse = 1.0
                time_mae = 1.0
            
            type_accuracy = np.mean(np.array(all_true_types) == np.array(all_pred_types))
        else:
            time_rmse = 1.0
            time_mae = 1.0
            type_accuracy = 0.0
        
        results = {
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
        
        # Add multi-step evaluation if configured
        if data_type == 'test' and self.config.get('evaluate_multistep', True):
            # This would call the existing evaluate_multistep_predictions function
            # Not reimplemented here to keep focus on the trainer
            pass
        
        return results
    
    def train(self, loader, num_epochs: int, batch_size: int):
        """Enhanced training loop with optimizations"""
        print(f"Training {self.model_name} model with enhanced optimizations...")
        print(f"  Mixed Precision: {self.use_amp}")
        print(f"  Gradient Accumulation Steps: {self.accumulation_steps}")
        print(f"  Effective Batch Size: {batch_size * self.accumulation_steps}")
        print(f"  Training on {len(loader.train_data)} sequences")
        
        import time
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # Train
            train_loss = self.train_epoch(loader, batch_size)
            
            # Step scheduler
            self.scheduler.step()
            
            # Evaluate periodically
            if epoch % max(1, self.config['eval_interval']) == 0 or epoch == num_epochs - 1:
                dev_metrics = self.evaluate(loader, 'dev', batch_size)
                dev_loss = dev_metrics['loss']
            else:
                dev_loss = train_loss
                dev_metrics = {'loss': dev_loss, 'time_rmse': 0.0, 
                             'type_error_rate': 0.0, 'log_likelihood': -dev_loss,
                             'num_predictions': 0}
            
            # Record history
            epoch_time = time.time() - epoch_start
            self.train_history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'dev_loss': dev_loss,
                'dev_time_rmse': dev_metrics['time_rmse'],
                'dev_type_error': dev_metrics['type_error_rate'],
                'dev_log_likelihood': dev_metrics['log_likelihood'],
                'epoch_time': epoch_time,
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'grad_norm': self.grad_norms[-1] if self.grad_norms else 0.0
            })
            
            # Save best model
            if dev_loss < self.best_dev_loss:
                self.best_dev_loss = dev_loss
                model_path = os.path.join(
                    self.results_dir, 
                    f'best_{self.model_name}_{self.config["dataset_name"]}.pth'
                )
                torch.save(self.model.state_dict(), model_path)
            
            # Print progress
            if epoch % max(1, self.config['print_interval']) == 0:
                print(f"Epoch {epoch:3d} | {self.model_name:5s} | "
                      f"Train: {train_loss:.4f} | Dev: {dev_loss:.4f} | "
                      f"Time: {epoch_time:.1f}s | LR: {self.optimizer.param_groups[0]['lr']:.2e}")
        
        print(f"{self.model_name} training completed! Best dev loss: {self.best_dev_loss:.4f}")
        
        # Print optimization statistics
        if self.grad_norms:
            print(f"  Average gradient norm: {np.mean(self.grad_norms):.4f}")
        if self.train_history:
            avg_epoch_time = np.mean([h['epoch_time'] for h in self.train_history])
            print(f"  Average epoch time: {avg_epoch_time:.1f}s")
# ==================== ENHANCED VISUALIZATION ====================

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
            'num_heads': config.get('num_heads', 4),
            'num_layers': config.get('num_layers', 2)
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
    
    # Evaluate on test set with multi-step and OTD
    print(f"\nEvaluating {model_name} on ALL test sequences...")
    test_metrics = trainer.evaluate(loader, 'test', config['batch_size'])
    
    # CHANGE: Add multi-step evaluation on ALL test data
    if config.get('evaluate_multistep', True):
        print(f"Running multi-step evaluation on ALL {len(loader.test_data)} test sequences...")
        
        # Get ALL test sequences (not sampled)
        all_test_sequences = loader.get_test_sequences_for_prediction(max_sequences=None)
        
        # Run multi-step evaluation on ALL sequences
        multistep_results = evaluate_multistep_predictions(
            model, all_test_sequences, config['k_values'], device, num_samples=None
        )
        test_metrics['multistep'] = multistep_results
    
    print(f"\n{model_name.upper()} TEST RESULTS:")
    print(f"  Time RMSE: {test_metrics['time_rmse']:.4f}")
    print(f"  Type Accuracy: {test_metrics['type_accuracy']:.4f}")
    print(f"  OTD: {test_metrics.get('otd', 'N/A')}")
    print(f"  Predictions made: {test_metrics['num_predictions']}")
    
    # Print multi-step results
    if 'multistep' in test_metrics:
        print(f"  Multi-step Results:")
        for k_step, k_results in test_metrics['multistep'].items():
            k = int(k_step.split('_')[0])
            print(f"    {k}-step: Time Error={k_results['mean_time_error']:.4f}, "
                  f"Type Error={k_results['type_error_rate']:.4f}, "
                  f"OTD={k_results['otd']:.4f}")
    
    # CHANGE: Test Time Rescaling property for SurF on ALL sequences
    if model_name == "SurF" and test_metrics['num_predictions'] > 0:
        print("\nTesting Time Rescaling Theorem for SurF on ALL test sequences...")
        with torch.no_grad():
            all_z = []
            # Use ALL test sequences instead of sampling
            test_sequences = loader.test_data  # Use all sequences
            
            processed_sequences = 0
            for seq_idx, seq in enumerate(test_sequences):
                if seq.length > 2:
                    if seq_idx % 200 == 0 and seq_idx > 0:
                        print(f"  Processed {seq_idx}/{len(test_sequences)} sequences for time rescaling")
                        
                    times = torch.tensor(seq.times, device=device).unsqueeze(0)
                    types = torch.tensor(seq.types, device=device).unsqueeze(0)
                    lengths = torch.tensor([seq.length], device=device)
                    
                    try:
                        history_encoding, mask, time_scale = model.encode_history(times, types, lengths)
                        
                        # Simplified z-transform for validation
                        intensities = model.compute_intensity(history_encoding)
                        inter_times = torch.diff(times[0])
                        z_intervals = intensities[0, :-1].squeeze() * inter_times
                        
                        all_z.extend(z_intervals.cpu().numpy())
                        processed_sequences += 1
                    except:
                        continue
            
            print(f"  Processed {processed_sequences} sequences for time rescaling validation")
            
            if len(all_z) > 20:
                all_z = np.array(all_z)
                all_z = all_z[all_z > 0]
                
                ks_stat, p_value = stats.kstest(all_z, 'expon')
                print(f"  KS test statistic: {ks_stat:.4f}")
                print(f"  p-value: {p_value:.4f}")
                print(f"  Mean of z: {np.mean(all_z):.3f} (should be ~1.0)")
                
                # Add to test metrics for plotting
                test_metrics['time_rescaling'] = {
                    'z_intervals': all_z.tolist()[:1000],  # Limit for JSON serialization
                    'ks_statistic': ks_stat,
                    'p_value': p_value,
                    'mean_z': float(np.mean(all_z)),
                    'num_sequences_processed': processed_sequences
                }
                
                if p_value > 0.05:
                    print("  ✓ Time Rescaling property validated on ALL test data!")
                else:
                    print("  ⚠ Time Rescaling property not fully satisfied on ALL test data")
    
    # Save results
    results = {
        'model_name': model_name,
        'dataset': config['dataset_name'],
        'data_hash': loader.data_hash,  # For consistency verification
        'test_metrics': test_metrics,
        'model_config': {
            'num_event_types': loader.num_event_types,
            'hidden_dim': model_params.get('hidden_dim', config['hidden_dim']),
            'num_parameters': sum(p.numel() for p in model.parameters())
        },
        'train_history': trainer.train_history,
        'training_time': 0  # Will be set by caller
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
def main():
    """Enhanced main function with FULL test data evaluation"""
    
    # CHANGE: Configuration for full test data evaluation
    dataset_name = 'taxi'  # Change as needed
    config = {
        'data_dir': '../data',
        'dataset_name': dataset_name,
        'results_dir': f'results/full_test_surf_vs_baselines_{dataset_name}',  # Changed name
        'hidden_dim': 64,
        'num_heads': 4,
        'num_layers': 2,
        'dropout': 0.1,
        'num_epochs': 100,
        'batch_size': 32,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'scheduler_step': 8,
        'scheduler_gamma': 0.9,
        'eval_interval': 3,
        'print_interval': 3,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'random_seed': 42,
        
        # CHANGE: Full test data evaluation settings
        'evaluate_multistep': True,
        'k_values': [1, 2, 3],  # Reduced for computational feasibility on full data
        'use_full_test_data': True,  # New flag
    }
    
    # Set random seeds for reproducibility
    torch.manual_seed(config['random_seed'])
    np.random.seed(config['random_seed'])
    
    # Create results directory
    os.makedirs(config['results_dir'], exist_ok=True)
    
    print("🚀 SURF VS BASELINES - FULL TEST DATA EVALUATION")
    print("="*60)
    print(f"Dataset: {config['dataset_name']}")
    print(f"Device: {config['device']}")
    print(f"Multi-step evaluation on ALL test data: {config['k_values']}")
    print(f"Results will be saved to: {config['results_dir']}")
    print("="*60)
    
    # Define models to compare
    models = [
        (SurFTPPModel, "SurF"),     # Our model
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
            
            print(f"✅ {model_name} completed in {end_time - start_time:.2f} seconds")
            
        except Exception as e:
            print(f"❌ Error running {model_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # Verify data consistency across models
    print(f"\n🔍 DATA CONSISTENCY CHECK:")
    unique_hashes = set()
    for model_name, result in all_results.items():
        if 'data_hash' in result:
            unique_hashes.add(result['data_hash'])
            print(f"  {model_name}: {result['data_hash'][:8]}...")
    
    if len(unique_hashes) == 1:
        print("✅ All models used identical test data")
    else:
        print("⚠️ Warning: Models used different test data!")
    
    plot_time_error_distribution(all_results, config['results_dir'], config['dataset_name'])
    plot_event_type_radar_analysis(all_results, config['results_dir'], config['dataset_name'])
    # Print final comprehensive summary
    print(f"\n📊 COMPREHENSIVE COMPARISON SUMMARY - FULL TEST DATA")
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
    print("✅ FULL TEST DATA EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("   - Multi-step prediction evaluation on ALL test sequences")
    print("   - Optimal Transport Distance computation on ALL data")
    print("   - Consistent data splits across all models") 
    print("   - Time Rescaling Theorem validation for SurF on ALL sequences")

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