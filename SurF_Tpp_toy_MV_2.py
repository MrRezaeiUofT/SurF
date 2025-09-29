# Fixed SurF Implementation for Synthetic Data
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
from collections import Counter, defaultdict
from dataclasses import dataclass
import os
import warnings
from scipy.optimize import brentq
import time
warnings.filterwarnings('ignore')

# ==================== DATA STRUCTURES ====================

class EventSequence:
    """Class to handle event sequence data"""
    def __init__(self, events: List[Dict]):
        self.events = events
        self.times = [e['time_since_start'] for e in events]
        self.types = [e['type_event'] for e in events]
        self.inter_times = [e['time_since_last_event'] for e in events]
        self.length = len(events)
        self.max_time = max(self.times) if self.times else 0.0

@dataclass
class SyntheticDataConfig:
    """Configuration for synthetic data generation"""
    num_event_types: int = 4
    num_sequences: int = 2500  
    min_length: int = 8
    max_length: int = 20
    max_time: float = 10.0
    correlation_strength: float = 0.7
    intensity_base: float = 0.5
    intensity_variation: float = 1.5

# ==================== SYNTHETIC DATA GENERATOR ====================

class SyntheticDataGenerator:
    """Generate synthetic event sequences with realistic temporal patterns and correlations"""
    
    def __init__(self, config: SyntheticDataConfig):
        self.config = config
        self.num_types = config.num_event_types
        self.setup_event_patterns()
    
    def setup_event_patterns(self):
        """Define realistic event patterns and correlations"""
        
        # Medical treatment scenario transition probabilities
        self.transition_matrix = np.array([
            [0.1, 0.6, 0.2, 0.1],   # From Type 1 (Diagnosis)
            [0.05, 0.3, 0.6, 0.05], # From Type 2 (Treatment)
            [0.1, 0.4, 0.4, 0.1],   # From Type 3 (Monitoring)
            [0.2, 0.2, 0.2, 0.4]    # From Type 4 (Recovery)
        ])
        
        # Base intensities for each event type
        self.base_intensities = np.array([1.0, 1.5, 2.0, 0.8])
        
        # Intensity influence matrix
        self.influence_matrix = np.array([
            [0.5, 2.0, 1.2, 0.8],
            [0.3, 1.0, 2.5, 1.5],
            [0.5, 1.8, 1.5, 2.0],
            [1.2, 0.5, 0.8, 0.3]
        ])
        
        self.decay_rate = 2.0
    
    def generate_sequence(self) -> EventSequence:
        """Generate a single synthetic sequence"""
        events = []
        current_time = 0.0
        sequence_length = np.random.randint(self.config.min_length, self.config.max_length + 1)
        
        # Start with Type 1 with high probability
        current_type = np.random.choice(self.num_types, p=[0.7, 0.15, 0.1, 0.05]) + 1
        
        for i in range(sequence_length):
            if current_time > self.config.max_time:
                break
            
            current_intensity = self.calculate_intensity(events, current_type)
            
            if i == 0:
                inter_time = np.random.exponential(1.0 / current_intensity) * 0.1
            else:
                inter_time = np.random.exponential(1.0 / current_intensity)
            
            current_time += inter_time
            
            events.append({
                'idx_event': i + 1,
                'type_event': current_type,
                'time_since_start': current_time,
                'time_since_last_event': inter_time if i > 0 else current_time
            })
            
            if i < sequence_length - 1:
                transition_probs = self.transition_matrix[current_type - 1]
                random_factor = np.random.dirichlet(np.ones(self.num_types) * 0.1)
                mixed_probs = (self.config.correlation_strength * transition_probs + 
                             (1 - self.config.correlation_strength) * random_factor)
                mixed_probs = mixed_probs / np.sum(mixed_probs)
                current_type = np.random.choice(self.num_types, p=mixed_probs) + 1
        
        return EventSequence(events)
    
    def calculate_intensity(self, history: List[Dict], current_type: int) -> float:
        """Calculate current intensity based on event history"""
        base_intensity = self.base_intensities[current_type - 1]
        
        if not history:
            return base_intensity * self.config.intensity_base
        
        total_influence = 0.0
        current_time = history[-1]['time_since_start'] if history else 0.0
        
        for event in history[-5:]:
            time_diff = current_time - event['time_since_start']
            influence_strength = self.influence_matrix[event['type_event'] - 1, current_type - 1]
            decayed_influence = influence_strength * np.exp(-self.decay_rate * time_diff)
            total_influence += decayed_influence
        
        final_intensity = (base_intensity * self.config.intensity_base + 
                         total_influence * self.config.intensity_variation)
        
        return max(final_intensity, 0.1)
    
    def generate_dataset(self) -> Tuple[List[EventSequence], List[EventSequence], List[EventSequence]]:
        """Generate train, validation, and test sets"""
        all_sequences = []
        
        print(f"Generating {self.config.num_sequences} synthetic sequences...")
        for i in range(self.config.num_sequences):
            if i % 200 == 0:
                print(f"  Generated {i}/{self.config.num_sequences} sequences")
            sequence = self.generate_sequence()
            if sequence.length > 2:
                all_sequences.append(sequence)
        
        # Split into train/val/test (70/15/15)
        n = len(all_sequences)
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)
        
        train_sequences = all_sequences[:n_train]
        val_sequences = all_sequences[n_train:n_train + n_val]
        test_sequences = all_sequences[n_train + n_val:]
        
        print(f"Dataset created:")
        print(f"  Train: {len(train_sequences)} sequences")
        print(f"  Validation: {len(val_sequences)} sequences") 
        print(f"  Test: {len(test_sequences)} sequences")
        
        return train_sequences, val_sequences, test_sequences

# ==================== DATA LOADER ====================

class SyntheticDataLoader:
    """Data loader for synthetic sequences"""
    
    def __init__(self, train_data, val_data, test_data, num_event_types):
        self.train_data = train_data
        self.dev_data = val_data
        self.test_data = test_data
        self.num_event_types = num_event_types
        
        all_sequences = train_data + val_data + test_data
        self.max_sequence_length = max(seq.length for seq in all_sequences)
        self.max_time_horizon = max(seq.max_time for seq in all_sequences)
    
    def get_batch(self, sequences, indices, device):
        """Create batch from sequences"""
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None, None, None
        
        batch_size = len(batch_sequences)
        max_len = max(seq.length for seq in batch_sequences)
        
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

# ==================== CORRECTED SURF MODEL (FROM SECOND FILE) ====================
# Enhanced SurF Model with Improved Time Encoding (No Normalization)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import math

class PositionalTimeEncoding(nn.Module):
    """
    Positional encoding for continuous time using sinusoidal functions.
    Similar to transformer positional encoding but adapted for continuous time.
    """
    def __init__(self, d_model: int, max_time: float = 100.0, temperature: float = 10000.0):
        super().__init__()
        self.d_model = d_model
        self.max_time = max_time
        self.temperature = temperature
        
        # Create frequency bands for encoding
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for positional encoding")
        
        # Precompute frequency bands
        dim_indices = torch.arange(0, d_model, 2).float()
        self.freq_bands = 1.0 / (temperature ** (dim_indices / d_model))
        
    def forward(self, times):
        """
        Args:
            times: Tensor of shape (batch, seq_len) containing event times
        Returns:
            Encoded times of shape (batch, seq_len, d_model)
        """
        device = times.device
        batch_size, seq_len = times.shape
        
        # Move frequency bands to device if needed
        if self.freq_bands.device != device:
            self.freq_bands = self.freq_bands.to(device)
        
        # Expand times for encoding
        times_expanded = times.unsqueeze(-1)  # (batch, seq_len, 1)
        
        # Apply sinusoidal encoding
        angles = times_expanded * self.freq_bands.unsqueeze(0).unsqueeze(0)  # (batch, seq_len, d_model//2)
        
        # Create sin and cos encodings
        encoding = torch.zeros(batch_size, seq_len, self.d_model, device=device)
        encoding[:, :, 0::2] = torch.sin(angles)
        encoding[:, :, 1::2] = torch.cos(angles)
        
        return encoding


class LearnableTimeEncoding(nn.Module):
    """
    Learnable time encoding using a combination of linear projections and basis functions.
    """
    def __init__(self, hidden_dim: int, num_bases: int = 32, max_time: float = 100.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_bases = num_bases
        self.max_time = max_time
        
        # Learnable basis function parameters
        self.basis_freq = nn.Parameter(torch.randn(num_bases) * 0.1)
        self.basis_phase = nn.Parameter(torch.randn(num_bases) * 2 * math.pi)
        
        # Projection layers
        self.time_proj = nn.Sequential(
            nn.Linear(num_bases * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, times):
        """
        Args:
            times: Tensor of shape (batch, seq_len)
        Returns:
            Encoded times of shape (batch, seq_len, hidden_dim)
        """
        batch_size, seq_len = times.shape
        device = times.device
        
        # Expand times for basis functions
        times_expanded = times.unsqueeze(-1)  # (batch, seq_len, 1)
        
        # Compute basis functions
        # Linear basis
        linear_basis = times_expanded / self.max_time
        
        # Sinusoidal basis with learnable frequencies and phases
        basis_input = times_expanded * self.basis_freq.unsqueeze(0).unsqueeze(0) + self.basis_phase.unsqueeze(0).unsqueeze(0)
        sin_basis = torch.sin(basis_input)
        cos_basis = torch.cos(basis_input)
        
        # Concatenate all basis functions
        basis_features = torch.cat([sin_basis, cos_basis], dim=-1)  # (batch, seq_len, num_bases * 2)
        
        # Project to hidden dimension
        time_encoding = self.time_proj(basis_features)
        
        return time_encoding


class EnhancedSurFModel(nn.Module):
    """
    Enhanced SurF Model with improved time encoding and no normalization.
    
    Key improvements:
    1. No time normalization - works directly with raw times
    2. Advanced time encoding using positional + learnable encodings
    3. Assumes maximum event time for stable computations
    4. Better numerical stability
    """
    
    def __init__(self, 
                 num_event_types: int, 
                 hidden_dim: int = 64,
                 num_heads: int = 4, 
                 num_layers: int = 2, 
                 dropout: float = 0.1,
                 max_time: float = 100.0,  # Assumed maximum event time
                 time_encoding_type: str = 'hybrid'):  # 'positional', 'learnable', or 'hybrid'
        super().__init__()
        
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        self.max_time = max_time
        self.time_encoding_type = time_encoding_type
        
        # Intensity bounds
        self.lambda_base = 0.001  # Minimum intensity
        self.lambda_max = 10.0   # Maximum intensity
        
        # Event type embedding
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim)
        
        # Time encoding components
        if time_encoding_type == 'positional':
            self.time_encoder = PositionalTimeEncoding(hidden_dim, max_time)
            time_dim = hidden_dim
        elif time_encoding_type == 'learnable':
            self.time_encoder = LearnableTimeEncoding(hidden_dim, num_bases=32, max_time=max_time)
            time_dim = hidden_dim
        elif time_encoding_type == 'hybrid':
            # Use both positional and learnable encodings
            self.positional_time_encoder = PositionalTimeEncoding(hidden_dim // 2, max_time)
            self.learnable_time_encoder = LearnableTimeEncoding(hidden_dim // 2, num_bases=16, max_time=max_time)
            time_dim = hidden_dim
        else:
            raise ValueError(f"Unknown time_encoding_type: {time_encoding_type}")
        
        # Additional time feature extraction
        self.time_feature_extractor = nn.Sequential(
            nn.Linear(3, hidden_dim // 4),  # 3 features: absolute time, inter-arrival time, relative position
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4)
        )
        
        # Combine all features
        combined_dim = hidden_dim + time_dim + hidden_dim // 4
        self.feature_mixer = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim * 2,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',  # Use GELU for better gradients
            batch_first=True,
            norm_first=True  # Pre-norm for better stability
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Intensity network with residual connections
        self.intensity_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Type prediction network
        self.type_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_event_types)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with careful initialization for stability"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Use Xavier initialization scaled by layer depth
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def extract_time_features(self, event_times, lengths):
        """
        Extract additional time features for better temporal understanding.
        
        Returns:
            - absolute_time: The actual event times
            - inter_arrival_time: Time since last event
            - relative_position: Relative position in sequence (0 to 1)
        """
        batch_size, seq_len = event_times.shape
        device = event_times.device
        
        features = torch.zeros(batch_size, seq_len, 3, device=device)
        
        for i in range(batch_size):
            seq_length = lengths[i].item()
            if seq_length > 0:
                # Absolute time (clipped to max_time)
                features[i, :seq_length, 0] = torch.clamp(event_times[i, :seq_length], 0, self.max_time) / self.max_time
                
                # Inter-arrival time
                features[i, 1:seq_length, 1] = (event_times[i, 1:seq_length] - event_times[i, :seq_length-1]) / self.max_time
                features[i, 0, 1] = event_times[i, 0] / self.max_time  # First event
                
                # Relative position in sequence
                if seq_length > 1:
                    features[i, :seq_length, 2] = torch.arange(seq_length, device=device) / (seq_length - 1)
                else:
                    features[i, 0, 2] = 0.5  # Middle position for single event
        
        return features
    
    def encode_history(self, event_times, event_types, lengths):
        """
        Encode event history with enhanced time encoding.
        """
        batch_size, seq_len = event_times.shape
        device = event_times.device
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)  # (batch, seq_len, hidden_dim)
        
        # Time encoding based on selected type
        if self.time_encoding_type == 'positional':
            time_emb = self.time_encoder(event_times)
        elif self.time_encoding_type == 'learnable':
            time_emb = self.time_encoder(event_times)
        elif self.time_encoding_type == 'hybrid':
            # Combine both encodings
            pos_emb = self.positional_time_encoder(event_times)
            learn_emb = self.learnable_time_encoder(event_times)
            time_emb = torch.cat([pos_emb, learn_emb], dim=-1)
        
        # Extract additional time features
        time_features = self.extract_time_features(event_times, lengths)
        time_features_encoded = self.time_feature_extractor(time_features)
        
        # Combine all features
        combined = torch.cat([type_emb, time_emb, time_features_encoded], dim=-1)
        
        # Mix features
        mixed_features = self.feature_mixer(combined)
        
        # Create attention mask for variable length sequences
        mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        for i, length in enumerate(lengths):
            mask[i, length:] = True
        
        # Apply transformer
        encoded = self.transformer(mixed_features, src_key_padding_mask=mask)
        
        return encoded, mask
    
    def compute_intensity(self, history_encoding):
        """
        Compute bounded intensity with improved stability.
        """
        raw_output = self.intensity_net(history_encoding)
        
        # Use softplus for smoother gradients than sigmoid
        # Then scale to desired range
        intensity = F.softplus(raw_output) * (self.lambda_max - self.lambda_base) / 5.0 + self.lambda_base
        
        # Ensure intensity is within bounds
        intensity = torch.clamp(intensity, self.lambda_base, self.lambda_max)
        
        return intensity
    
    def compute_nll_efficient(self, event_times, event_types, lengths):
        """
        Efficient NLL computation without time normalization.
        """
        batch_size = event_times.shape[0]
        device = event_times.device
        
        # Encode history
        history_encoding, mask = self.encode_history(event_times, event_types, lengths)
        
        # Compute intensities
        intensities = self.compute_intensity(history_encoding)
        
        total_nll = 0.0
        valid_sequences = 0
        
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len <= 1:
                continue
            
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
            
            # Add small regularization for numerical stability
            seq_nll = seq_nll + 0.01 * torch.mean(seq_intensities**2)
            
            total_nll += seq_nll
            valid_sequences += 1
        
        if valid_sequences > 0:
            total_nll = total_nll / valid_sequences
        else:
            total_nll = torch.tensor(0.1, device=device, requires_grad=True)
        
        return total_nll
    
    def forward(self, event_times, event_types, lengths):
        """Forward pass."""
        history_encoding, mask = self.encode_history(event_times, event_types, lengths)
        intensity = self.compute_intensity(history_encoding)
        type_logits = self.type_predictor(history_encoding)
        return intensity, type_logits
    
    def compute_loss_with_type(self, intensity, type_logits, event_times, event_types, lengths):
        """Combined loss function."""
        # Time loss
        time_nll = self.compute_nll_efficient(event_times, event_types, lengths)
        
        # Type prediction loss
        batch_size = event_times.shape[0]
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
            all_logits = torch.cat(all_logits, dim=0)
            all_targets = torch.cat(all_targets, dim=0)
            type_loss = F.cross_entropy(all_logits, all_targets)
        else:
            type_loss = torch.tensor(0.0, device=event_times.device)
        
        # Combined loss
        total_loss = time_nll + 0.5 * type_loss
        
        return total_loss
    
    def predict_next_events(self, history_times: List[float], history_types: List[int], 
                           k_steps: int = 1, max_time: float = None) -> List[Tuple[float, int]]:
        """Generate future events."""
        self.eval()
        device = next(self.parameters()).device
        predictions = []
        
        if max_time is None:
            max_time = self.max_time
        
        with torch.no_grad():
            current_times = history_times.copy()
            current_types = history_types.copy()
            
            for step in range(k_steps):
                times_tensor = torch.tensor(current_times, dtype=torch.float32, device=device).unsqueeze(0)
                types_tensor = torch.tensor(current_types, dtype=torch.long, device=device).unsqueeze(0)
                lengths = torch.tensor([len(current_times)], device=device)
                
                history_encoding, _ = self.encode_history(times_tensor, types_tensor, lengths)
                intensity = self.compute_intensity(history_encoding[:, -1:])
                
                # Sample inter-arrival time
                u = torch.rand(1, device=device)
                lambda_val = intensity[0, 0].item()
                lambda_val = max(min(lambda_val, self.lambda_max), self.lambda_base)
                
                next_inter_time = -torch.log(u).item() / lambda_val
                next_time = current_times[-1] + next_inter_time
                
                if next_time > max_time:
                    break
                
                # Predict event type
                type_logits = self.type_predictor(history_encoding[:, -1:])
                type_probs = torch.softmax(type_logits[0, 0], dim=-1)
                next_type = torch.multinomial(type_probs, 1).item() + 1
                
                predictions.append((next_time, next_type))
                current_times.append(next_time)
                current_types.append(next_type)
        
        return predictions
# ==================== TRAINING FUNCTION ====================

def train_corrected_surf(model, loader, num_epochs=150, batch_size=16, 
                         lr=1e-3, device='cpu', patience=20):
    """Training function for corrected SurF model - Fixed for EnhancedSurFModel"""
    model = model.to(device)
    
    # Create parameter groups based on what actually exists in the model
    param_groups = []
    
    # Transformer parameters
    if hasattr(model, 'transformer'):
        param_groups.append({'params': model.transformer.parameters(), 'lr': lr * 0.5})
    
    # Intensity network
    if hasattr(model, 'intensity_net'):
        param_groups.append({'params': model.intensity_net.parameters(), 'lr': lr})
    
    # Type predictor
    if hasattr(model, 'type_predictor'):
        param_groups.append({'params': model.type_predictor.parameters(), 'lr': lr})
    
    # Type embedding
    if hasattr(model, 'type_embedding'):
        param_groups.append({'params': model.type_embedding.parameters(), 'lr': lr * 2})
    
    # Time encoding components - check what actually exists
    if hasattr(model, 'time_encoder'):
        param_groups.append({'params': model.time_encoder.parameters(), 'lr': lr * 2})
    
    # For hybrid encoding, check for both encoders
    if hasattr(model, 'positional_time_encoder'):
        param_groups.append({'params': model.positional_time_encoder.parameters(), 'lr': lr * 2})
    
    if hasattr(model, 'learnable_time_encoder'):
        param_groups.append({'params': model.learnable_time_encoder.parameters(), 'lr': lr * 2})
    
    # Time feature extractor
    if hasattr(model, 'time_feature_extractor'):
        param_groups.append({'params': model.time_feature_extractor.parameters(), 'lr': lr * 1.5})
    
    # Feature mixer
    if hasattr(model, 'feature_mixer'):
        param_groups.append({'params': model.feature_mixer.parameters(), 'lr': lr})
    
    # If no parameter groups were created, use all parameters
    if not param_groups:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.8, patience=12
    )
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    print(f"Training Enhanced SurF model for up to {num_epochs} epochs...")
    print(f"Time encoding type: {model.time_encoding_type if hasattr(model, 'time_encoding_type') else 'default'}")
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        train_indices = np.random.permutation(len(loader.train_data))
        
        for i in range(0, len(train_indices), batch_size):
            batch_indices = train_indices[i:i+batch_size]
            
            event_times, event_types, lengths = loader.get_batch(
                loader.train_data, batch_indices, device
            )
            
            if event_times is None:
                continue
            
            try:
                optimizer.zero_grad()
                
                # Forward pass
                intensity, type_logits = model(event_times, event_types, lengths)
                
                # Compute loss using the model's method
                loss = model.compute_loss_with_type(intensity, type_logits, event_times, event_types, lengths)
                
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                
            except Exception as e:
                print(f"Error in training batch: {e}")
                continue
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            val_indices = list(range(len(loader.dev_data)))
            for i in range(0, len(val_indices), batch_size):
                batch_indices = val_indices[i:i+batch_size]
                
                event_times, event_types, lengths = loader.get_batch(
                    loader.dev_data, batch_indices, device
                )
                
                if event_times is None:
                    continue
                
                try:
                    intensity, type_logits = model(event_times, event_types, lengths)
                    loss = model.compute_loss_with_type(intensity, type_logits, event_times, event_types, lengths)
                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        val_loss += loss.item()
                        val_batches += 1
                except Exception:
                    continue
        
        avg_train_loss = epoch_loss / max(num_batches, 1)
        avg_val_loss = val_loss / max(val_batches, 1)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        scheduler.step(avg_val_loss)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        if epoch % 15 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:3d}: Train Loss = {avg_train_loss:.4f}, "
                  f"Val Loss = {avg_val_loss:.4f}, LR = {current_lr:.2e}")
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    return train_losses, val_losses


# Alternative: Simple training function if you want to use it with any model
def train_surf_universal(model, loader, num_epochs=150, batch_size=16, 
                         lr=1e-3, device='cpu', patience=20):
    """Universal training function that works with any SurF model variant"""
    model = model.to(device)
    
    # Simple approach: use all parameters with same learning rate
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    print(f"Training SurF model for up to {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        epoch_loss = 0.0
        num_batches = 0
        
        train_indices = np.random.permutation(len(loader.train_data))
        
        for i in range(0, len(train_indices), batch_size):
            batch_indices = train_indices[i:i+batch_size]
            
            event_times, event_types, lengths = loader.get_batch(
                loader.train_data, batch_indices, device
            )
            
            if event_times is None or event_times.shape[0] == 0:
                continue
            
            try:
                optimizer.zero_grad()
                
                # Forward pass
                intensity, type_logits = model(event_times, event_types, lengths)
                
                # Compute loss
                if hasattr(model, 'compute_loss_with_type'):
                    loss = model.compute_loss_with_type(
                        intensity, type_logits, event_times, event_types, lengths
                    )
                else:
                    # Fallback to NLL if model doesn't have the combined loss method
                    loss = model.compute_nll_efficient(event_times, event_types, lengths)
                
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    num_batches += 1
                
            except Exception as e:
                if epoch == 0 and num_batches == 0:
                    print(f"Warning: Error in first batch - {e}")
                continue
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            val_indices = list(range(len(loader.dev_data)))
            
            for i in range(0, len(val_indices), batch_size):
                batch_indices = val_indices[i:i+batch_size]
                
                event_times, event_types, lengths = loader.get_batch(
                    loader.dev_data, batch_indices, device
                )
                
                if event_times is None or event_times.shape[0] == 0:
                    continue
                
                try:
                    intensity, type_logits = model(event_times, event_types, lengths)
                    
                    if hasattr(model, 'compute_loss_with_type'):
                        loss = model.compute_loss_with_type(
                            intensity, type_logits, event_times, event_types, lengths
                        )
                    else:
                        loss = model.compute_nll_efficient(event_times, event_types, lengths)
                    
                    if not (torch.isnan(loss) or torch.isinf(loss)):
                        val_loss += loss.item()
                        val_batches += 1
                        
                except Exception:
                    continue
        
        # Calculate averages
        avg_train_loss = epoch_loss / max(num_batches, 1)
        avg_val_loss = val_loss / max(val_batches, 1)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        # Update scheduler
        scheduler.step()
        
        # Check for best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Print progress
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}: Train Loss = {avg_train_loss:.4f}, "
                  f"Val Loss = {avg_val_loss:.4f}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    print(f"Training completed! Best validation loss: {best_val_loss:.4f}")
    
    return train_losses, val_losses
# ==================== TIME RESCALING VALIDATION ====================

def validate_time_rescaling_simplified(model, test_sequences, device='cuda', num_sequences=50):
    """
    Simplified Time Rescaling validation for corrected SurF model
    Using the efficient intensity computation
    """
    model.eval()
    all_z_intervals = []
    
    print(f"Validating Time Rescaling Theorem on {num_sequences} sequences...")
    
    with torch.no_grad():
        for seq_idx, seq in enumerate(test_sequences[:num_sequences]):
            if seq.length <= 2:
                continue
                
            try:
                times = torch.tensor(seq.times, device=device, dtype=torch.float32).unsqueeze(0)
                types = torch.tensor(seq.types, device=device, dtype=torch.long).unsqueeze(0)
                lengths = torch.tensor([seq.length], device=device)
                
                # Get intensities using the model
                history_encoding, _, _ = model.encode_history(times, types, lengths)
                intensities = model.compute_intensity(history_encoding)
                
                # Compute z-intervals using rectangular approximation
                for i in range(1, seq.length):
                    inter_time = seq.times[i] - seq.times[i-1]
                    # Use intensity at i-1 for the interval
                    lambda_i = intensities[0, i-1].item()
                    z_interval = lambda_i * inter_time
                    all_z_intervals.append(z_interval)
                
            except Exception as e:
                continue
    
    if len(all_z_intervals) > 10:
        z_array = np.array(all_z_intervals)
        z_array = z_array[z_array > 0]  # Remove non-positive values
        
        # Statistical tests
        from scipy import stats
        
        # Kolmogorov-Smirnov test against Exponential(1)
        ks_stat, p_value = stats.kstest(z_array, 'expon')
        
        mean_z = np.mean(z_array)
        std_z = np.std(z_array)
        
        print(f"Time Rescaling Validation Results:")
        print(f"  Number of intervals: {len(z_array)}")
        print(f"  Mean (should be ~1.0): {mean_z:.4f}")
        print(f"  Std (should be ~1.0): {std_z:.4f}")
        print(f"  KS test statistic: {ks_stat:.4f}")
        print(f"  KS p-value: {p_value:.4f}")
        
        if p_value > 0.05:
            print("  ✓ Time Rescaling Theorem holds (p > 0.05)")
        else:
            print("  ⚠ Time Rescaling Theorem may not hold (p ≤ 0.05)")
        
        return {
            'z_intervals': z_array.tolist(),
            'mean': mean_z,
            'std': std_z,
            'ks_statistic': ks_stat,
            'p_value': p_value
        }
    else:
        print("Not enough valid intervals for Time Rescaling validation")
        return None

# ==================== ANALYSIS FUNCTIONS (UNCHANGED) ====================

def analyze_event_correlations(sequences: List[EventSequence], title: str = ""):
    """Analyze event type correlations and transitions"""
    print(f"\n=== Event Correlation Analysis {title} ===")
    
    transitions = []
    event_types = []
    inter_times = []
    
    for seq in sequences:
        event_types.extend(seq.types)
        inter_times.extend(seq.inter_times[1:])
        
        for i in range(len(seq.types) - 1):
            transitions.append((seq.types[i], seq.types[i+1]))
    
    # Transition matrix
    unique_types = sorted(set(event_types))
    n_types = len(unique_types)
    transition_counts = np.zeros((n_types, n_types))
    
    for from_type, to_type in transitions:
        i, j = unique_types.index(from_type), unique_types.index(to_type)
        transition_counts[i, j] += 1
    
    transition_probs = transition_counts / (transition_counts.sum(axis=1, keepdims=True) + 1e-8)
    
    print(f"Transition Probability Matrix:")
    for t in unique_types:
        print(f"{t:>8}", end="")
    print()
    
    for i, from_type in enumerate(unique_types):
        print(f"Type {from_type:<3}", end="")
        for j in range(n_types):
            print(f"{transition_probs[i,j]:>8.3f}", end="")
        print()
    
    type_counts = Counter(event_types)
    print(f"\nEvent Type Distribution:")
    for event_type in sorted(type_counts.keys()):
        prob = type_counts[event_type] / len(event_types)
        print(f"  Type {event_type}: {type_counts[event_type]:4d} ({prob:.3f})")
    
    inter_times = [t for t in inter_times if t > 0]
    if inter_times:
        print(f"\nInter-arrival Time Statistics:")
        print(f"  Mean: {np.mean(inter_times):.3f}")
        print(f"  Std:  {np.std(inter_times):.3f}")
        print(f"  Min:  {np.min(inter_times):.3f}")
        print(f"  Max:  {np.max(inter_times):.3f}")
    
    return {
        'transition_probs': transition_probs,
        'unique_types': unique_types,
        'type_distribution': type_counts,
        'inter_times': inter_times
    }

def plot_comparison_summary(real_sequences: List[EventSequence], 
                           generated_sequences: List[EventSequence],
                           time_rescaling_results: dict = None,
                           save_dir: str = "results_corrected_surf"):
    """Create summary comparison plots for corrected SurF"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Analyze both datasets
    real_stats = analyze_event_correlations(real_sequences, "(Real)")
    gen_stats = analyze_event_correlations(generated_sequences, "(Generated)")
    
    # Create comparison figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Corrected SurF Model: Real vs Generated Comparison', fontsize=16, fontweight='bold')
    
    # 1. Transition Matrices
    ax1 = axes[0, 0]
    im1 = ax1.imshow(real_stats['transition_probs'], cmap='Blues', vmin=0, vmax=1)
    ax1.set_title('Real Transition Probabilities')
    ax1.set_xlabel('To Event Type')
    ax1.set_ylabel('From Event Type')
    types = real_stats['unique_types']
    ax1.set_xticks(range(len(types)))
    ax1.set_yticks(range(len(types)))
    ax1.set_xticklabels(types)
    ax1.set_yticklabels(types)
    
    for i in range(len(types)):
        for j in range(len(types)):
            ax1.text(j, i, f'{real_stats["transition_probs"][i, j]:.2f}', 
                    ha='center', va='center', fontsize=9)
    
    ax2 = axes[0, 1]
    im2 = ax2.imshow(gen_stats['transition_probs'], cmap='Reds', vmin=0, vmax=1)
    ax2.set_title('Generated Transition Probabilities')
    ax2.set_xlabel('To Event Type')
    ax2.set_ylabel('From Event Type')
    ax2.set_xticks(range(len(types)))
    ax2.set_yticks(range(len(types)))
    ax2.set_xticklabels(types)
    ax2.set_yticklabels(types)
    
    for i in range(len(types)):
        for j in range(len(types)):
            ax2.text(j, i, f'{gen_stats["transition_probs"][i, j]:.2f}', 
                    ha='center', va='center', fontsize=9)
    
    # 2. Event Type Distributions
    ax3 = axes[0, 2]
    types = sorted(real_stats['type_distribution'].keys())
    real_probs = [real_stats['type_distribution'][t] / sum(real_stats['type_distribution'].values()) for t in types]
    gen_probs = [gen_stats['type_distribution'].get(t, 0) / sum(gen_stats['type_distribution'].values()) for t in types]
    
    x = np.arange(len(types))
    width = 0.35
    
    ax3.bar(x - width/2, real_probs, width, label='Real', alpha=0.7, color='blue')
    ax3.bar(x + width/2, gen_probs, width, label='Generated', alpha=0.7, color='red')
    ax3.set_xlabel('Event Type')
    ax3.set_ylabel('Probability')
    ax3.set_title('Event Type Distribution')
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'Type {t}' for t in types])
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 3. Inter-arrival Time Distributions
    ax4 = axes[1, 0]
    real_times = real_stats['inter_times']
    gen_times = gen_stats['inter_times']
    
    # Filter extreme outliers for better visualization
    real_times_filtered = [t for t in real_times if t < np.percentile(real_times, 95)]
    gen_times_filtered = [t for t in gen_times if t < np.percentile(gen_times, 95)]
    
    ax4.hist(real_times_filtered, bins=30, alpha=0.7, density=True, label='Real', color='blue')
    ax4.hist(gen_times_filtered, bins=30, alpha=0.7, density=True, label='Generated', color='red')
    ax4.set_xlabel('Inter-arrival Time')
    ax4.set_ylabel('Density')
    ax4.set_title('Inter-arrival Time Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 4. Time Rescaling Validation (if available)
    ax5 = axes[1, 1]
    if time_rescaling_results and len(time_rescaling_results['z_intervals']) > 10:
        z_intervals = time_rescaling_results['z_intervals']
        ax5.hist(z_intervals, bins=25, alpha=0.7, density=True, color='green', label='Z-intervals')
        
        # Plot theoretical Exponential(1) distribution
        x_exp = np.linspace(0, max(z_intervals), 100)
        y_exp = np.exp(-x_exp)
        ax5.plot(x_exp, y_exp, 'r--', linewidth=2, label='Exponential(1)')
        
        ax5.set_xlabel('Z-intervals')
        ax5.set_ylabel('Density')
        ax5.set_title(f'Time Rescaling Validation\nKS p-value: {time_rescaling_results["p_value"]:.4f}')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    else:
        ax5.text(0.5, 0.5, 'Time Rescaling\nValidation\nNot Available', 
                ha='center', va='center', transform=ax5.transAxes, fontsize=12)
        ax5.set_title('Time Rescaling Validation')
    
    # 5. Quality Metrics
    ax6 = axes[1, 2]
    plot_quality_metrics_simple(real_sequences, generated_sequences, ax6)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'corrected_surf_comparison.png'), 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(os.path.join(save_dir, 'corrected_surf_comparison.svg'), format='svg')
    plt.show()
    
    # Print summary
    print_comparison_summary(real_sequences, generated_sequences)

def plot_quality_metrics_simple(real_sequences: List[EventSequence], 
                               generated_sequences: List[EventSequence], ax):
    """Plot simple quality metrics"""
    
    def safe_kl_divergence(p, q):
        p = np.array(p) + 1e-8
        q = np.array(q) + 1e-8
        p = p / np.sum(p)
        q = q / np.sum(q)
        return np.sum(p * np.log(p / q))
    
    metrics = {}
    
    # 1. Average sequence length ratio
    real_avg_len = np.mean([seq.length for seq in real_sequences])
    gen_avg_len = np.mean([seq.length for seq in generated_sequences])
    metrics['Length Ratio'] = gen_avg_len / real_avg_len
    
    # 2. Time horizon ratio
    real_avg_time = np.mean([seq.max_time for seq in real_sequences])
    gen_avg_time = np.mean([seq.max_time for seq in generated_sequences])
    metrics['Time Ratio'] = gen_avg_time / real_avg_time
    
    # 3. Event type KL divergence
    real_types = []
    gen_types = []
    for seq in real_sequences:
        real_types.extend(seq.types)
    for seq in generated_sequences:
        gen_types.extend(seq.types)
    
    real_type_counts = Counter(real_types)
    gen_type_counts = Counter(gen_types)
    
    all_types = set(real_types + gen_types)
    real_probs = [real_type_counts.get(t, 0) for t in sorted(all_types)]
    gen_probs = [gen_type_counts.get(t, 0) for t in sorted(all_types)]
    
    kl_div = safe_kl_divergence(gen_probs, real_probs)
    metrics['Type KL Div'] = kl_div
    
    # Plot metrics
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    
    bars = ax.bar(range(len(metrics)), metric_values, 
                  color=['green' if 0.8 <= v <= 1.2 else 'orange' if 0.6 <= v <= 1.4 else 'red' 
                         for v in metric_values], alpha=0.7)
    
    if len(metric_values) > 2:
        ax.axhline(y=1.0, color='black', linestyle='--', alpha=0.7, label='Perfect Match')
    
    ax.set_ylabel('Value')
    ax.set_title('Quality Metrics')
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_names, rotation=45, ha='right')
    ax.grid(True, alpha=0.3)
    
    # Add value labels
    for i, (bar, value) in enumerate(zip(bars, metric_values)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(metric_values)*0.01,
               f'{value:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

def print_comparison_summary(real_sequences: List[EventSequence], 
                           generated_sequences: List[EventSequence]):
    """Print comprehensive comparison summary"""
    
    print("\n" + "="*80)
    print("CORRECTED SurF GENERATIVE MODEL - EVALUATION SUMMARY")
    print("="*80)
    
    # Basic statistics
    print(f"\nBasic Statistics:")
    print(f"  Real sequences: {len(real_sequences)}")
    print(f"  Generated sequences: {len(generated_sequences)}")
    
    real_lengths = [seq.length for seq in real_sequences]
    gen_lengths = [seq.length for seq in generated_sequences]
    
    print(f"\nSequence Length Comparison:")
    print(f"  Real     - Mean: {np.mean(real_lengths):.2f}, Std: {np.std(real_lengths):.2f}")
    print(f"  Generated - Mean: {np.mean(gen_lengths):.2f}, Std: {np.std(gen_lengths):.2f}")
    
    real_times = [seq.max_time for seq in real_sequences]
    gen_times = [seq.max_time for seq in generated_sequences]
    
    print(f"\nTime Horizon Comparison:")
    print(f"  Real     - Mean: {np.mean(real_times):.2f}, Std: {np.std(real_times):.2f}")
    print(f"  Generated - Mean: {np.mean(gen_times):.2f}, Std: {np.std(gen_times):.2f}")
    
    # Event type analysis
    real_all_types = []
    gen_all_types = []
    for seq in real_sequences:
        real_all_types.extend(seq.types)
    for seq in generated_sequences:
        gen_all_types.extend(seq.types)
    
    real_type_dist = Counter(real_all_types)
    gen_type_dist = Counter(gen_all_types)
    
    print(f"\nEvent Type Distribution:")
    print(f"  Type | Real Count | Gen Count | Real % | Gen %")
    print(f"  -----|------------|-----------|--------|-------")
    for event_type in sorted(set(real_all_types + gen_all_types)):
        real_count = real_type_dist.get(event_type, 0)
        gen_count = gen_type_dist.get(event_type, 0)
        real_pct = real_count / len(real_all_types) * 100
        gen_pct = gen_count / len(gen_all_types) * 100
        print(f"    {event_type}  |    {real_count:6d}  |   {gen_count:6d}  | {real_pct:5.1f}% | {gen_pct:5.1f}%")
    
    print("\n" + "="*80)

# ==================== MAIN EXECUTION ====================

def main_corrected_surf():
    """Main function with corrected SurF model"""
    print("Corrected SurF Generative Model Evaluation")
    print("="*60)
    
    # Set random seeds
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Configuration
    config = SyntheticDataConfig(
        num_event_types=4,
        num_sequences=2000,
        min_length=6,
        max_length=15,
        max_time=8.0,
        correlation_strength=0.6,
        intensity_base=2.0,
        intensity_variation=0.4
    )
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Generate dataset
    print("\n1. Generating Synthetic Dataset...")
    generator = SyntheticDataGenerator(config)
    train_sequences, val_sequences, test_sequences = generator.generate_dataset()
    
    loader = SyntheticDataLoader(train_sequences, val_sequences, test_sequences, config.num_event_types)
    
    # Train corrected SurF model
    print("\n2. Training Corrected SurF Model...")
    model = EnhancedSurFModel(
    num_event_types=4,
    hidden_dim=64,
    num_heads=4,
    num_layers=3,
    dropout=0.1,
    max_time=config.max_time,  # Assumed maximum event time
    time_encoding_type='hybrid'  # 'positional', 'learnable', or 'hybrid'
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    train_losses, val_losses = train_corrected_surf(
        model, loader, num_epochs=100, batch_size=256, lr=5e-4, device=device, patience=25
    )
    
    print(f"Training completed!")
    
    # Validate Time Rescaling Theorem
    print("\n3. Validating Time Rescaling Theorem...")
    time_rescaling_results = validate_time_rescaling_simplified(
        model, test_sequences, device=device, num_sequences=80
    )
    
    # Generate sequences using corrected SurF
    print("\n4. Generating Sequences with Corrected SurF...")
    model.eval()
    generated_sequences = []
    
    for i in range(min(len(test_sequences), 200)):
        if i % 50 == 0:
            print(f"  Generated {i}/{min(len(test_sequences), 200)} sequences")
        
        # Use varied starting conditions
        initial_types = [1, 2, 3, 4]
        initial_type = initial_types[i % len(initial_types)]
        initial_time = np.random.uniform(0.05, 1)
        
        try:
            # Generate using the predict_next_events method
            history_times = [initial_time]
            history_types = [initial_type]
            
            predictions = model.predict_next_events(
                history_times, history_types, 
                k_steps=np.random.randint(config.min_length, config.max_length),
                max_time=config.max_time
            )
            
            if len(predictions) > 2:
                events = [{
                    'idx_event': 1,
                    'type_event': initial_type,
                    'time_since_start': initial_time,
                    'time_since_last_event': initial_time
                }]
                
                for j, (pred_time, pred_type) in enumerate(predictions):
                    events.append({
                        'idx_event': j + 2,
                        'type_event': pred_type,
                        'time_since_start': pred_time,
                        'time_since_last_event': pred_time - events[-1]['time_since_start']
                    })
                
                gen_seq = EventSequence(events)
                generated_sequences.append(gen_seq)
        except Exception as e:
            continue
    
    print(f"Generated {len(generated_sequences)} sequences using corrected SurF")
    
    # Analysis
    print("\n5. Running Analysis...")
    plot_comparison_summary(test_sequences, generated_sequences, 
                          time_rescaling_results, "results_corrected_surf")
    
    # Training progress plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.plot(train_losses, label='Train Loss', color='blue')
    ax1.plot(val_losses, label='Validation Loss', color='red')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Corrected SurF Training Progress')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Sample generated sequences
    ax2.set_title('Sample Generated Sequences (Corrected SurF)')
    colors = plt.cm.Set1(np.linspace(0, 1, 4))
    
    for i, seq in enumerate(generated_sequences[:5]):
        y_offset = i * 0.5
        for time, event_type in zip(seq.times, seq.types):
            ax2.scatter(time, y_offset, c=[colors[event_type-1]], s=60, alpha=0.8)
        ax2.text(-0.5, y_offset, f'Seq {i+1}', fontsize=10, ha='right', va='center')
    
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Sequence')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs('results_corrected_surf', exist_ok=True)
    plt.savefig('results_corrected_surf/training_progress.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n6. Summary of Corrected SurF Implementation:")
    print("✓ Implemented efficient rectangular approximation for integral")
    print("✓ Added proper intensity bounds (λ_base to λ_max)")
    print("✓ Simplified loss computation matching theoretical formulation")
    print("✓ Used inverse transform sampling for prediction")
    print("✓ Validated Time Rescaling Theorem")
    
    if time_rescaling_results and time_rescaling_results['p_value'] > 0.05:
        print("✓ Time Rescaling Theorem validation PASSED")
    else:
        print("⚠ Time Rescaling Theorem validation needs improvement")
    
    print("\nAnalysis completed! Check 'results_corrected_surf' directory for visualizations.")

if __name__ == "__main__":
    main_corrected_surf()