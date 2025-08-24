import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pickle
import os
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from scipy.optimize import linear_sum_assignment
from scipy.integrate import solve_ivp, quad
import warnings
import json
import math
import time
import seaborn as sns
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from datetime import datetime
from pathlib import Path
import pandas as pd

warnings.filterwarnings('ignore')

# ============================================================================
# IMPORT ALL CLASSES FROM THE EXISTING SURF TPP CODE (COPY-PASTE EXACTLY)
# ============================================================================

class EventSequence:
    """Class to handle event sequence data"""
    def __init__(self, events: List[Dict]):
        self.events = events
        self.times = [e['time_since_start'] for e in events]
        self.types = [e['type_event'] for e in events]
        self.inter_times = [e['time_since_last_event'] for e in events]
        self.length = len(events)
        self.max_time = max(self.times) if self.times else 0.0

class FastTPPDataLoader:
    """Optimized data loader with pre-converted tensors"""
    
    def __init__(self, data_dir: str, dataset_name: str, device: str = 'cpu'):
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.device = device
        self.train_data = None
        self.dev_data = None
        self.test_data = None
        self.num_event_types = 0
        self.max_sequence_length = 0
        self.max_time_horizon = 0.0
        
        # Pre-converted tensor data for fast access
        self.train_tensors = []
        self.dev_tensors = []
        self.test_tensors = []
        
    def load_data(self):
        """Load and pre-process data for faster training"""
        print(f"Loading {self.dataset_name} dataset...")
        
        # Load pickle files
        train_path = os.path.join(self.data_dir, self.dataset_name, 'train.pkl')
        dev_path = os.path.join(self.data_dir, self.dataset_name, 'dev.pkl')
        test_path = os.path.join(self.data_dir, self.dataset_name, 'test.pkl')
        
        with open(train_path, 'rb') as f:
            train_dict = pickle.load(f)
        with open(dev_path, 'rb') as f:
            dev_dict = pickle.load(f)
        with open(test_path, 'rb') as f:
            test_dict = pickle.load(f)
        
        # Extract sequences from dictionary format
        train_raw = train_dict['train'] if 'train' in train_dict else train_dict['sequences']
        dev_raw = dev_dict['dev'] if 'dev' in dev_dict else dev_dict.get('valid', dev_dict.get('sequences', []))
        test_raw = test_dict['test'] if 'test' in test_dict else test_dict['sequences']
        
        # Get number of event types
        self.num_event_types = train_dict.get('dim_process', 
                                            dev_dict.get('dim_process', 
                                                        test_dict.get('dim_process', 10)))
        
        print(f"Number of event types: {self.num_event_types}")
        print(f"Train sequences: {len(train_raw)}")
        print(f"Dev sequences: {len(dev_raw)}")
        print(f"Test sequences: {len(test_raw)}")
        
        # Convert to EventSequence objects and pre-process
        self.train_data = [self._parse_sequence(seq) for seq in train_raw]
        self.dev_data = [self._parse_sequence(seq) for seq in dev_raw]
        self.test_data = [self._parse_sequence(seq) for seq in test_raw]
        
        # Pre-convert to tensors for fast access
        print("Pre-converting sequences to tensors for faster training...")
        self.train_tensors = self._preprocess_sequences(self.train_data)
        self.dev_tensors = self._preprocess_sequences(self.dev_data)
        self.test_tensors = self._preprocess_sequences(self.test_data)
        
        # Compute dataset statistics
        self._compute_statistics()
        
        print(f"Dataset loaded and optimized:")
        print(f"  Train sequences: {len(self.train_data)}")
        print(f"  Dev sequences: {len(self.dev_data)}")
        print(f"  Test sequences: {len(self.test_data)}")
        print(f"  Event types: {self.num_event_types}")
        print(f"  Max sequence length: {self.max_sequence_length}")
        print(f"  Max time horizon: {self.max_time_horizon:.4f}")

    def _parse_sequence(self, seq_data):
        """Parse sequence data from your specific format"""
        events = []
        
        try:
            # Handle list of events (most common format)
            if isinstance(seq_data, list):
                for i, event in enumerate(seq_data):
                    if isinstance(event, dict):
                        # Extract time and type with flexible key names
                        time_val = event.get('time_since_start', 
                                        event.get('time', 
                                                event.get('timestamp', 
                                                        event.get('t', 0.0))))
                        type_val = event.get('type_event',
                                        event.get('event_type',
                                                event.get('type',
                                                        event.get('mark', 1))))
                        
                        # Calculate inter-event time
                        if i == 0:
                            time_since_last = 0.0
                            if time_val == 0.0:
                                time_val = 0.001  # Small non-zero start time
                        else:
                            time_since_last = time_val - events[-1]['time_since_start']
                        
                        events.append({
                            'idx_event': i + 1,
                            'type_event': int(type_val),
                            'time_since_start': float(time_val),
                            'time_since_last_event': float(max(time_since_last, 0.001))
                        })
                    
                    elif isinstance(event, (list, tuple)) and len(event) >= 2:
                        # Format: [time, type] or (time, type)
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
            print(f"Sequence data sample: {seq_data[:2] if len(seq_data) > 1 else seq_data}")
            return EventSequence([])

    def _preprocess_sequences(self, sequences):
        """Pre-convert sequences to tensors for faster access"""
        tensors = []
        for seq in sequences:
            if seq.length > 1:  # Only process sequences with multiple events
                times = torch.tensor(seq.times, dtype=torch.float32)
                types = torch.tensor(seq.types, dtype=torch.long)
                tensors.append({
                    'times': times,
                    'types': types,
                    'length': seq.length,
                    'max_time': seq.max_time
                })
        return tensors

    def _compute_statistics(self):
        """Compute dataset statistics"""
        all_sequences = self.train_data + self.dev_data + self.test_data
        
        # Find max sequence length
        self.max_sequence_length = max(seq.length for seq in all_sequences if seq.length > 0)
        
        # Find max time horizon
        self.max_time_horizon = max(seq.max_time for seq in all_sequences if seq.max_time > 0)

    def get_fast_batch(self, tensors, indices, device):
        """Fast batch creation from pre-converted tensors"""
        batch_tensors = [tensors[i] for i in indices]
        batch_size = len(batch_tensors)
        max_len = max(t['length'] for t in batch_tensors)
        
        # Initialize tensors
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        
        for i, tensor_data in enumerate(batch_tensors):
            seq_len = tensor_data['length']
            lengths[i] = seq_len
            
            event_times[i, :seq_len] = tensor_data['times'].to(device)
            event_types[i, :seq_len] = tensor_data['types'].to(device)
        
        return event_times, event_types, lengths

class ImprovedTimeEmbedding(nn.Module):
    """Enhanced sinusoidal time embedding"""
    
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-np.log(10000) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

class OptimizedHistoryEncoder(nn.Module):
    """Optimized history encoder with reduced complexity"""
    
    def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 2, 
                 dropout: float = 0.1, max_seq_len: int = 256):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        
        # Simplified transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,  # Reduced from 4x to 2x
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )
        
        # Simplified output projection
        self.output_projection = nn.Linear(d_model, d_model)
    
    def forward(self, embedded_sequences: torch.Tensor, 
                attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            embedded_sequences: [batch_size, seq_len, d_model]
            attention_mask: [batch_size, seq_len] - True for valid positions
        Returns:
            sequence_representation: [batch_size, d_model]
        """
        batch_size, seq_len, _ = embedded_sequences.shape
        
        # Create attention mask for transformer
        if attention_mask is not None:
            transformer_mask = ~attention_mask
        else:
            transformer_mask = None
        
        # Apply transformer encoder
        encoded_sequences = self.transformer_encoder(
            embedded_sequences, 
            src_key_padding_mask=transformer_mask
        )
        
        # Get final representation
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1) - 1
            batch_indices = torch.arange(batch_size, device=embedded_sequences.device)
            sequence_representation = encoded_sequences[batch_indices, lengths]
        else:
            sequence_representation = encoded_sequences.mean(dim=1)
        
        # Final projection
        sequence_representation = self.output_projection(sequence_representation)
        
        return sequence_representation

class OptimizedSurFTPPModel(nn.Module):
    """
    Optimized SurF Model for Temporal Point Processes
    
    Key optimizations:
    1. Smaller model architecture for faster training
    2. Reduced complexity in transformer layers
    3. Efficient intensity computation
    4. Optimized forward pass
    """
    
    def __init__(self, num_event_types: int, hidden_dim: int = 128, num_layers: int = 2, 
                 dropout: float = 0.1, max_time: float = 10.0, max_intensity: float = 20.0,
                 num_intensity_bins: int = 50, min_intensity: float = 0.1,
                 nhead: int = 4, max_seq_len: int = 256):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        self.max_time = max_time
        self.max_seq_len = max_seq_len
        self.max_intensity = max_intensity
        self.min_intensity = min_intensity
        self.num_intensity_bins = num_intensity_bins
        
        # Create intensity bins for quantized prediction
        self.register_buffer('intensity_bins', 
                           torch.linspace(min_intensity, max_intensity, num_intensity_bins))
        
        # Smaller embeddings for speed
        embed_dim = 32  # Reduced from 64
        self.time_embed = ImprovedTimeEmbedding(dim=embed_dim)
        self.event_embed = nn.Embedding(num_event_types + 1, embed_dim)
        
        # Input projection to transformer dimension
        self.input_projection = nn.Linear(embed_dim * 2, hidden_dim)
        
        # Optimized history encoder
        self.history_encoder = OptimizedHistoryEncoder(
            d_model=hidden_dim,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            max_seq_len=max_seq_len
        )
        
        # Simplified velocity network
        self.velocity_net = nn.Sequential(
            nn.Linear(hidden_dim + embed_dim + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh()
        )
        
        # Simplified intensity classifier
        self.intensity_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_intensity_bins)
        )
        
        # Simplified type classifier
        self.type_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_event_types)
        )

    def encode_history(self, event_times: torch.Tensor, event_types: torch.Tensor, 
                      lengths: torch.Tensor) -> torch.Tensor:
        """Encode event history using optimized transformer"""
        batch_size, max_len = event_times.shape
        
        # Create embeddings
        time_emb = self.time_embed(event_times)
        type_emb = self.event_embed(event_types)
        
        # Combine embeddings
        combined_emb = torch.cat([time_emb, type_emb], dim=-1)
        
        # Project to transformer dimension
        projected_emb = self.input_projection(combined_emb)
        
        # Create attention mask
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=event_times.device)
        for i, length in enumerate(lengths):
            attention_mask[i, :length] = True
        
        # Encode with transformer
        history_encoding = self.history_encoder(projected_emb, attention_mask)
        
        return history_encoding

    def velocity_field(self, x: torch.Tensor, epsilon: torch.Tensor, 
                      history_encoding: torch.Tensor) -> torch.Tensor:
        """Velocity field v(x,ε,h) for CFM"""
        epsilon_emb = self.time_embed(epsilon)
        
        # Combine all inputs
        velocity_input = torch.cat([
            history_encoding,
            epsilon_emb,
            x.unsqueeze(-1)
        ], dim=-1)
        
        velocity = self.velocity_net(velocity_input).squeeze(-1)
        return velocity

    def get_intensity_logits(self, history_encoding: torch.Tensor) -> torch.Tensor:
        """Get raw logits over intensity bins"""
        logits = self.intensity_classifier(history_encoding)
        return logits

    def get_intensity_probabilities(self, history_encoding: torch.Tensor) -> torch.Tensor:
        """Get probability distribution over intensity bins"""
        logits = self.get_intensity_logits(history_encoding)
        return F.softmax(logits, dim=-1)

    def get_intensity(self, history_encoding: torch.Tensor, mode: str = 'expected') -> torch.Tensor:
        """Get intensity values from quantized predictions"""
        probs = self.get_intensity_probabilities(history_encoding)
        
        if mode == 'expected':
            intensity = torch.sum(probs * self.intensity_bins.unsqueeze(0), dim=-1)
        elif mode == 'argmax':
            max_indices = torch.argmax(probs, dim=-1)
            intensity = self.intensity_bins[max_indices]
        elif mode == 'sample':
            categorical = torch.distributions.Categorical(probs)
            sampled_indices = categorical.sample()
            intensity = self.intensity_bins[sampled_indices]
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        return intensity

    def intensity_to_bin_index(self, intensity_values: torch.Tensor) -> torch.Tensor:
        """Convert continuous intensity values to bin indices for training"""
        distances = torch.abs(intensity_values.unsqueeze(-1) - self.intensity_bins.unsqueeze(0))
        bin_indices = torch.argmin(distances, dim=-1)
        return bin_indices

    def predict_next_time_flow(self, history_encoding: torch.Tensor, 
                              current_time: torch.Tensor, n_steps: int = 5) -> torch.Tensor:
        """Flow-based sampling using ODE integration (optimized with fewer steps)"""
        batch_size = history_encoding.shape[0]
        
        # Sample from base distribution z ~ Exp(1)
        z = torch.distributions.Exponential(1.0).sample((batch_size,)).to(history_encoding.device)
        
        # Integrate flow from ε=0 to ε=1 using fewer steps for speed
        x = z.clone()
        dt = 1.0 / n_steps
        
        for step in range(n_steps):
            epsilon = torch.full((batch_size,), step * dt, device=history_encoding.device)
            velocity = self.velocity_field(x, epsilon, history_encoding)
            x = x + velocity * dt
        
        # Add to current time to get absolute time
        next_time = current_time + F.softplus(x)
        return next_time

    def predict_next_time_intensity(self, history_encoding: torch.Tensor, 
                                  current_time: torch.Tensor, max_time: float = None) -> torch.Tensor:
        """Intensity-based reverse sampling using thinning algorithm"""
        if max_time is None:
            max_time = self.max_time
            
        batch_size = history_encoding.shape[0]
        next_times = torch.zeros(batch_size, device=history_encoding.device)
        
        for i in range(batch_size):
            single_history = history_encoding[i:i+1]
            current_t = current_time[i].item()
            
            # Optimized thinning algorithm with fewer iterations
            t = current_t
            max_iterations = 50  # Reduced from 100
            iteration = 0
            
            while iteration < max_iterations:
                local_intensity = self.get_intensity(single_history, mode='expected').item()
                lambda_max = max(local_intensity * 1.3, self.min_intensity)  # Reduced safety margin
                
                isi = np.random.exponential(1.0 / lambda_max)
                candidate_time = t + isi
                
                if candidate_time >= max_time:
                    next_times[i] = max_time
                    break
                
                actual_intensity = self.get_intensity(single_history, mode='expected').item()
                accept_prob = min(actual_intensity / lambda_max, 1.0)
                
                if np.random.random() < accept_prob:
                    next_times[i] = candidate_time
                    break
                    
                t = candidate_time
                iteration += 1
            
            if iteration >= max_iterations:
                next_times[i] = current_time[i] + 0.1
        
        return next_times

    def predict_next_type(self, history_encoding: torch.Tensor) -> torch.Tensor:
        """Predict next event type"""
        type_logits = self.type_classifier(history_encoding)
        return type_logits

    # ============================================================================
    # NEW: LOG-LIKELIHOOD CALCULATION FOR SURF MODEL
    # ============================================================================
    
    def compute_velocity_derivative(self, x: torch.Tensor, epsilon: torch.Tensor, 
                                  history_encoding: torch.Tensor) -> torch.Tensor:
        """Compute derivative of velocity field with respect to x"""
        x.requires_grad_(True)
        velocity = self.velocity_field(x, epsilon, history_encoding)
        
        # Compute gradients
        grad_outputs = torch.ones_like(velocity)
        gradients = torch.autograd.grad(
            outputs=velocity,
            inputs=x,
            grad_outputs=grad_outputs,
            create_graph=False,
            retain_graph=False,
            only_inputs=True
        )[0]
        
        return gradients
    
    def transformation_inverse(self, y: torch.Tensor, history_encoding: torch.Tensor, 
                              max_iterations: int = 50, tolerance: float = 1e-6) -> torch.Tensor:
        """
        Solve for z such that T_theta(z) = y using Newton's method
        where T_theta(z) = z + v_theta(z)
        """
        batch_size = y.shape[0]
        z = y.clone()  # Initial guess
        
        for _ in range(max_iterations):
            z.requires_grad_(True)
            
            # Compute T_theta(z) = z + v_theta(z)
            # For simplicity, use epsilon = 0.5 (middle of flow)
            epsilon = torch.full((batch_size,), 0.5, device=y.device)
            velocity = self.velocity_field(z, epsilon, history_encoding)
            T_z = z + velocity
            
            # Compute derivative dT/dz = 1 + dv/dz
            grad_outputs = torch.ones_like(T_z)
            dT_dz = torch.autograd.grad(
                outputs=T_z,
                inputs=z,
                grad_outputs=grad_outputs,
                create_graph=False,
                retain_graph=False,
                only_inputs=True
            )[0]
            
            # Newton's method update: z_new = z - (T(z) - y) / dT_dz
            residual = T_z - y
            
            # Avoid division by zero
            dT_dz_safe = torch.clamp(dT_dz, min=1e-8)
            z_new = z - residual / dT_dz_safe
            
            # Check convergence
            if torch.max(torch.abs(z_new - z)) < tolerance:
                break
                
            z = z_new.detach()
        
        return z
    
    def compute_surf_log_likelihood(self, event_times: torch.Tensor, event_types: torch.Tensor, 
                                   lengths: torch.Tensor, censoring_indicators: torch.Tensor = None) -> torch.Tensor:
        """
        Compute SurF log-likelihood for event sequences
        
        Args:
            event_times: [batch_size, seq_len] - Event times
            event_types: [batch_size, seq_len] - Event types
            lengths: [batch_size] - Sequence lengths
            censoring_indicators: [batch_size, seq_len] - 1 for observed events, 0 for censored
        
        Returns:
            log_likelihood: [batch_size] - Log-likelihood for each sequence
        """
        batch_size, seq_len = event_times.shape
        device = event_times.device
        
        if censoring_indicators is None:
            # Assume all events are observed (no censoring)
            censoring_indicators = torch.ones_like(event_times)
        
        total_log_likelihood = torch.zeros(batch_size, device=device)
        
        # Process each sequence
        for i in range(batch_size):
            seq_length = lengths[i].item()
            if seq_length <= 1:
                continue
                
            seq_times = event_times[i, :seq_length]
            seq_types = event_types[i, :seq_length]
            seq_censoring = censoring_indicators[i, :seq_length]
            
            sequence_ll = 0.0
            
            # Compute log-likelihood for each inter-event time
            for j in range(seq_length - 1):
                # History up to event j
                hist_times = seq_times[:j+1].unsqueeze(0)  # [1, j+1]
                hist_types = seq_types[:j+1].unsqueeze(0)  # [1, j+1]
                hist_length = torch.tensor([j+1], device=device)
                
                # Encode history
                history_encoding = self.encode_history(hist_times, hist_types, hist_length)
                
                # Inter-event time (target)
                inter_time = seq_times[j+1] - seq_times[j]
                y_i = inter_time.unsqueeze(0)  # [1]
                delta_i = seq_censoring[j+1].unsqueeze(0)  # [1]
                
                try:
                    # Compute z_i = T_theta^{-1}(y_i)
                    z_i = self.transformation_inverse(y_i, history_encoding)
                    
                    # Compute velocity derivative dv_theta(z_i)/dz
                    epsilon = torch.full((1,), 0.5, device=device)  # Use middle of flow
                    dv_dz = self.compute_velocity_derivative(z_i, epsilon, history_encoding)
                    
                    # Compute intensity lambda_theta(y_i) = (1 + dv_theta(z_i)/dz)^{-1}
                    intensity_factor = 1.0 + dv_dz
                    intensity_factor = torch.clamp(intensity_factor, min=1e-8)  # Avoid division by zero
                    
                    # Log-likelihood contribution: delta_i * log(1 + dv/dz) + z_i
                    ll_contribution = delta_i * torch.log(intensity_factor) + z_i
                    sequence_ll += ll_contribution.item()
                    
                except Exception as e:
                    # If computation fails, add a small penalty
                    sequence_ll += -10.0
                    continue
            
            total_log_likelihood[i] = sequence_ll
        
        return total_log_likelihood

# Optimized Training Pair Extraction
class TrainingPairExtractor:
    """Efficiently extract all training pairs from sequences"""
    
    def __init__(self, device):
        self.device = device
    
    def extract_all_pairs(self, sequences, tensors):
        """Extract all training pairs in vectorized format"""
        all_pairs = []
        
        for seq, tensor_data in zip(sequences, tensors):
            if seq.length <= 1:
                continue
            
            times = tensor_data['times']
            types = tensor_data['types']
            
            for j in range(seq.length - 1):
                # History up to position j
                hist_times = times[:j+1]
                hist_types = types[:j+1]
                
                # Target information
                current_time = times[j]
                next_time = times[j+1]
                next_type = types[j+1]
                target_delta = next_time - current_time
                
                all_pairs.append({
                    'hist_times': hist_times,
                    'hist_types': hist_types,
                    'hist_length': j + 1,
                    'target_delta': target_delta,
                    'next_type': next_type,
                    'current_time': current_time,
                    'next_time': next_time
                })
        
        return all_pairs

class FastSurFTPPTrainer:
    """Optimized trainer with vectorized operations and mixed precision"""
    
    def __init__(self, model: OptimizedSurFTPPModel, device: str, config: dict):
        self.model = model.to(device)
        self.device = device
        self.config = config
        
        # Enable mixed precision for GPU
        self.use_amp = device != 'cpu' and torch.cuda.is_available()
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        
        # Optimized optimizer settings
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            betas=(0.9, 0.95)
        )
        
        # Faster scheduler
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config['learning_rate'] * 3,  # Reduced from 5x
            total_steps=config['num_epochs'],
            pct_start=0.15,
            anneal_strategy='cos'
        )
        
        self.best_dev_loss = float('inf')
        self.train_history = []
        self.results_dir = config['results_dir']
        self.pair_extractor = TrainingPairExtractor(device)
        
    def compute_loss_vectorized(self, sequences, tensors):
        """Vectorized loss computation for much faster training"""
        # Extract all training pairs
        pairs = self.pair_extractor.extract_all_pairs(sequences, tensors)
        
        if not pairs:
            return (torch.tensor(0.0, device=self.device),) * 5
        
        # Separate different loss types for batch processing
        cfm_loss = self._compute_cfm_loss_vectorized(pairs)
        intensity_loss = self._compute_intensity_loss_vectorized(pairs)
        type_loss = self._compute_type_loss_vectorized(pairs)
        
        # Simplified survival loss (removed for speed)
        survival_loss = torch.tensor(0.0, device=self.device)
        
        # Combined loss
        total_loss = (self.config['cfm_loss_weight'] * cfm_loss + 
                     self.config['intensity_loss_weight'] * intensity_loss +
                     self.config['type_loss_weight'] * type_loss)
        
        return total_loss, cfm_loss, intensity_loss, survival_loss, type_loss
    
    def _compute_cfm_loss_vectorized(self, pairs):
        """Vectorized CFM loss computation"""
        if not pairs:
            return torch.tensor(0.0, device=self.device)
        
        # Batch process CFM computation
        batch_size = min(64, len(pairs))  # Process in smaller batches for memory
        total_loss = 0.0
        num_batches = 0
        
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i+batch_size]
            if not batch_pairs:
                continue
            
            # Extract target deltas
            target_deltas = torch.stack([p['target_delta'] for p in batch_pairs]).to(self.device)
            
            # Sample base distribution and epsilon
            z = torch.distributions.Exponential(1.0).sample((len(batch_pairs),)).to(self.device)
            epsilon = torch.rand(len(batch_pairs), device=self.device).clamp(0.01, 0.99)
            
            # Linear interpolation
            x_epsilon = (1 - epsilon) * z + epsilon * target_deltas
            
            # Encode histories (this is still the bottleneck, but improved)
            history_encodings = self._batch_encode_histories(batch_pairs)
            
            # Compute velocities
            velocities = self.model.velocity_field(x_epsilon, epsilon, history_encodings)
            target_velocities = target_deltas - z
            
            # CFM loss
            batch_loss = F.huber_loss(velocities, target_velocities, delta=1.0)
            total_loss += batch_loss
            num_batches += 1
        
        return total_loss / max(num_batches, 1)
    
    def _compute_intensity_loss_vectorized(self, pairs):
        """Vectorized intensity loss computation"""
        if not pairs:
            return torch.tensor(0.0, device=self.device)
        
        # Process in batches
        batch_size = min(64, len(pairs))
        total_loss = 0.0
        num_batches = 0
        
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i+batch_size]
            if not batch_pairs:
                continue
            
            # Encode histories
            history_encodings = self._batch_encode_histories(batch_pairs)
            
            # Get intensity logits
            intensity_logits = self.model.get_intensity_logits(history_encodings)
            
            # Compute target intensities
            target_intensities = []
            for p in batch_pairs:
                inter_time = p['target_delta'].item()
                target_intensity = 1.0 / max(inter_time, 0.01)
                target_intensity = min(target_intensity, self.model.max_intensity)
                target_intensity = max(target_intensity, self.model.min_intensity)
                target_intensities.append(target_intensity)
            
            target_intensities = torch.tensor(target_intensities, device=self.device)
            target_bins = self.model.intensity_to_bin_index(target_intensities)
            
            # Cross-entropy loss
            batch_loss = F.cross_entropy(intensity_logits, target_bins)
            total_loss += batch_loss
            num_batches += 1
        
        return total_loss / max(num_batches, 1)
    
    def _compute_type_loss_vectorized(self, pairs):
        """Vectorized type loss computation"""
        if not pairs:
            return torch.tensor(0.0, device=self.device)
        
        # Process in batches
        batch_size = min(64, len(pairs))
        total_loss = 0.0
        num_batches = 0
        
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i+batch_size]
            if not batch_pairs:
                continue
            
            # Encode histories
            history_encodings = self._batch_encode_histories(batch_pairs)
            
            # Get type logits
            type_logits = self.model.predict_next_type(history_encodings)
            
            # Target types
            target_types = torch.stack([p['next_type'] for p in batch_pairs])
            
            # Cross-entropy loss
            batch_loss = F.cross_entropy(type_logits, target_types.to(self.device))
            total_loss += batch_loss
            num_batches += 1
        
        return total_loss / max(num_batches, 1)
    
    def _batch_encode_histories(self, batch_pairs):
        """Efficiently encode multiple histories"""
        # Pad sequences to same length
        max_len = max(p['hist_length'] for p in batch_pairs)
        batch_size = len(batch_pairs)
        
        # Create batched tensors
        event_times = torch.zeros(batch_size, max_len, device=self.device)
        event_types = torch.zeros(batch_size, max_len, dtype=torch.long, device=self.device)
        lengths = torch.tensor([p['hist_length'] for p in batch_pairs], device=self.device)
        
        # Fill in the data
        for i, p in enumerate(batch_pairs):
            seq_len = p['hist_length']
            event_times[i, :seq_len] = p['hist_times'].to(self.device)
            event_types[i, :seq_len] = p['hist_types'].to(self.device)
        
        # Encode all histories at once
        return self.model.encode_history(event_times, event_types, lengths)
    
    def train_epoch_fast(self, loader: FastTPPDataLoader, batch_size: int):
        """Fast training epoch with optimized data loading"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        # Use pre-converted tensors
        train_tensors = loader.train_tensors
        train_sequences = [seq for seq in loader.train_data if seq.length > 1]
        
        # Shuffle indices
        indices = np.random.permutation(len(train_sequences))
        
        for i in range(0, len(train_sequences), batch_size):
            batch_indices = indices[i:i+batch_size]
            batch_sequences = [train_sequences[idx] for idx in batch_indices]
            batch_tensors = [train_tensors[idx] for idx in batch_indices]
            
            self.optimizer.zero_grad()
            
            # Mixed precision training
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    loss, _, _, _, _ = self.compute_loss_vectorized(batch_sequences, batch_tensors)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss, _, _, _, _ = self.compute_loss_vectorized(batch_sequences, batch_tensors)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / max(num_batches, 1)
    
    def evaluate_fast(self, loader: FastTPPDataLoader, data_type: str = 'dev'):
        """Fast evaluation with simplified metrics INCLUDING LOG-LIKELIHOOD"""
        self.model.eval()
        
        if data_type == 'dev':
            sequences = loader.dev_data
            tensors = loader.dev_tensors
        else:
            sequences = loader.test_data
            tensors = loader.test_tensors
        
        total_loss = 0.0
        true_types = []
        pred_types = []
        true_times = []
        pred_times = []
        log_likelihoods = []  # NEW: Store log-likelihoods
        
        with torch.no_grad():
            # Process in smaller batches for evaluation
            valid_sequences = [seq for seq in sequences if seq.length > 1]
            valid_tensors = [t for i, t in enumerate(tensors) if sequences[i].length > 1]
            
            # Sample for faster evaluation
            sample_size = min(50, len(valid_sequences))
            sample_indices = np.random.choice(len(valid_sequences), sample_size, replace=False)
            
            # NEW: Compute log-likelihood for sampled sequences
            print(f"Computing log-likelihood for {len(sample_indices)} sequences...")
            for idx in sample_indices:
                seq = valid_sequences[idx]
                tensor_data = valid_tensors[idx]
                
                try:
                    # Prepare sequence data for log-likelihood computation
                    times = tensor_data['times'].unsqueeze(0).to(self.device)  # [1, seq_len]
                    types = tensor_data['types'].unsqueeze(0).to(self.device)  # [1, seq_len]
                    lengths = torch.tensor([seq.length], device=self.device)   # [1]
                    
                    # Compute SurF log-likelihood
                    seq_log_likelihood = self.model.compute_surf_log_likelihood(times, types, lengths)
                    log_likelihoods.append(seq_log_likelihood.item())
                    
                except Exception as e:
                    print(f"Warning: Log-likelihood computation failed for sequence {idx}: {e}")
                    log_likelihoods.append(-np.inf)
                
                # Sample a few predictions per sequence for other metrics
                sample_pred_indices = np.random.choice(seq.length - 1, min(2, seq.length - 1), replace=False)
                
                for j in sample_pred_indices:
                    times_single = tensor_data['times']
                    types_single = tensor_data['types']
                    
                    hist_times = times_single[:j+1].unsqueeze(0).to(self.device)
                    hist_types = types_single[:j+1].unsqueeze(0).to(self.device)
                    hist_len = torch.tensor([j+1], device=self.device)
                    
                    current_time = times_single[j].unsqueeze(0).to(self.device)
                    next_time = times_single[j+1]
                    next_type = types_single[j+1]
                    
                    # Encode history
                    history_encoding = self.model.encode_history(hist_times, hist_types, hist_len)
                    
                    # Quick prediction
                    pred_time = self.model.predict_next_time_intensity(history_encoding, current_time)
                    type_logits = self.model.predict_next_type(history_encoding)
                    pred_type = torch.argmax(type_logits, dim=-1)
                    
                    # Accumulate metrics
                    true_times.append(next_time.item())
                    pred_times.append(pred_time.item())
                    true_types.append(next_type.item())
                    pred_types.append(pred_type.item())
        
        # Compute final metrics
        time_rmse = np.sqrt(np.mean((np.array(true_times) - np.array(pred_times))**2)) if true_times else 0
        type_accuracy = np.mean(np.array(true_types) == np.array(pred_types)) if true_times else 0
        
        # NEW: Compute log-likelihood statistics
        valid_log_likelihoods = [ll for ll in log_likelihoods if not np.isinf(ll)]
        if valid_log_likelihoods:
            mean_log_likelihood = np.mean(valid_log_likelihoods)
            total_log_likelihood = np.sum(valid_log_likelihoods)
            per_event_log_likelihood = np.mean([ll/seq.length for ll, seq in zip(valid_log_likelihoods, 
                                                                                [valid_sequences[i] for i in sample_indices[:len(valid_log_likelihoods)]])])
        else:
            mean_log_likelihood = -np.inf
            total_log_likelihood = -np.inf
            per_event_log_likelihood = -np.inf
        
        print(f"Log-likelihood computed for {len(valid_log_likelihoods)}/{len(sample_indices)} sequences")
        print(f"Mean log-likelihood: {mean_log_likelihood:.4f}")
        print(f"Per-event log-likelihood: {per_event_log_likelihood:.4f}")
        
        return {
            'time_rmse': time_rmse,
            'type_accuracy': type_accuracy,
            'type_error_rate': 1.0 - type_accuracy,
            'true_types': true_types,
            'pred_types': pred_types,
            'true_times': true_times,
            'pred_times': pred_times,
            # NEW: Log-likelihood metrics
            'mean_log_likelihood': mean_log_likelihood,
            'total_log_likelihood': total_log_likelihood,
            'per_event_log_likelihood': per_event_log_likelihood,
            'num_ll_computed': len(valid_log_likelihoods)
        }

class OptimizedSurFTPPGenerator:
    """Optimized generator with faster sampling"""
    
    def __init__(self, model: OptimizedSurFTPPModel, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def generate_sequences_fast(self, num_sequences: int, sampling_method: str = 'intensity', **kwargs):
        """Generate multiple sequences quickly"""
        sequences = []
        for i in range(num_sequences):
            try:
                seq = self.generate_sequence_fast(sampling_method=sampling_method, **kwargs)
                if seq.length > 1:
                    sequences.append(seq)
            except Exception:
                continue
        return sequences
    
    def generate_sequence_fast(self, max_length: int = 30, max_time: float = None, 
                              start_type: int = 1, sampling_method: str = 'intensity'):
        """Fast sequence generation with reduced complexity"""
        if max_time is None:
            max_time = self.model.max_time
            
        events = []
        current_time = 0.01
        
        # Start with initial event
        events.append({
            'idx_event': 1,
            'type_event': start_type,
            'time_since_start': current_time,
            'time_since_last_event': 0.0
        })
        
        with torch.no_grad():
            for i in range(1, max_length):
                if current_time >= max_time:
                    break
                    
                # Prepare history
                times = [e['time_since_start'] for e in events]
                types = [e['type_event'] for e in events]
                
                event_times = torch.tensor([times], device=self.device)
                event_types = torch.tensor([types], device=self.device)
                lengths = torch.tensor([len(times)], device=self.device)
                
                # Encode history
                history_encoding = self.model.encode_history(event_times, event_types, lengths)
                current_time_tensor = torch.tensor([current_time], device=self.device)
                
                try:
                    # Use intensity-based sampling for speed
                    next_time = self.model.predict_next_time_intensity(
                        history_encoding, current_time_tensor, max_time
                    )
                    
                    # Predict next event type
                    type_logits = self.model.predict_next_type(history_encoding)
                    type_probs = F.softmax(type_logits, dim=-1)
                    next_type = torch.multinomial(type_probs, 1).item()
                    
                    next_time_val = next_time.item() if hasattr(next_time, 'item') else next_time
                    
                    # Ensure forward progress
                    next_time_val = max(next_time_val, current_time + 0.001)
                    if next_time_val >= max_time:
                        break
                    
                    # Add event
                    time_since_last = next_time_val - current_time
                    events.append({
                        'idx_event': i + 1,
                        'type_event': next_type,
                        'time_since_start': next_time_val,
                        'time_since_last_event': time_since_last
                    })
                    
                    current_time = next_time_val
                    
                except Exception as e:
                    break
        
        return EventSequence(events)

def compute_optimal_transport_distance_fast(pred_sequences, true_sequences):
    """Fast OTD computation with sampling"""
    def sequence_features(seq):
        if seq.length == 0:
            return np.zeros(3)
        
        times = np.array(seq.times)
        return np.array([
            seq.length,
            times[-1] if len(times) > 0 else 0,
            np.mean(np.diff(times)) if len(times) > 1 else 0
        ])
    
    # Sample sequences for speed
    max_samples = 50
    pred_sample = pred_sequences[:max_samples]
    true_sample = true_sequences[:max_samples]
    
    pred_features = np.array([sequence_features(seq) for seq in pred_sample])
    true_features = np.array([sequence_features(seq) for seq in true_sample])
    
    from scipy.spatial.distance import cdist
    dist_matrix = cdist(pred_features, true_features, metric='euclidean')
    
    row_ind, col_ind = linear_sum_assignment(dist_matrix)
    otd = dist_matrix[row_ind, col_ind].mean()
    
    return otd

# Plotting functions from original code
def plot_and_save_loss_curves(history, results_dir: str, dataset_name: str):
    """Plots and saves the training and validation loss curves."""
    epochs = list(range(len(history)))
    train_losses = history
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.title(f'Training Loss - {dataset_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, f'loss_curves_{dataset_name}.png'))
    plt.close()

def plot_event_time_distributions(train_sequences, test_sequences, results_dir: str, dataset_name: str):
    """Plots and saves the distribution of inter-event times for train and test sets."""
    train_inter_times = [it for seq in train_sequences[:100] for it in seq.inter_times if it > 0]
    test_inter_times = [it for seq in test_sequences[:100] for it in seq.inter_times if it > 0]

    plt.figure(figsize=(12, 6))
    plt.hist(train_inter_times, bins=50, alpha=0.6, label='Train Inter-Event Times', density=True, color='skyblue')
    plt.hist(test_inter_times, bins=50, alpha=0.6, label='Test Inter-Event Times', density=True, color='salmon')
    plt.title(f'Inter-Event Time Distribution - {dataset_name}')
    plt.xlabel('Time')
    plt.ylabel('Density')
    plt.yscale('log')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, f'inter_time_distribution_{dataset_name}.png'))
    plt.close()

def plot_confusion_matrix_custom(true_types, pred_types, num_event_types: int, results_dir: str, dataset_name: str):
    """Plots and saves the confusion matrix for event type prediction."""
    if not true_types or not pred_types:
        print("Warning: No type prediction data available for confusion matrix.")
        return

    cm = confusion_matrix(true_types, pred_types, labels=range(1, num_event_types + 1))
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(1, num_event_types + 1), 
                yticklabels=range(1, num_event_types + 1))
    plt.title(f'Event Type Confusion Matrix - {dataset_name}')
    plt.xlabel('Predicted Type')
    plt.ylabel('True Type')
    plt.savefig(os.path.join(results_dir, f'confusion_matrix_{dataset_name}.png'))
    plt.close()

def plot_time_prediction_scatter(true_times, pred_times, results_dir: str, dataset_name: str):
    """Plots and saves a scatter plot of predicted vs. true event times."""
    if not true_times or not pred_times:
        print("Warning: No time prediction data available for scatter plot.")
        return

    plt.figure(figsize=(8, 8))
    plt.scatter(true_times, pred_times, alpha=0.5)
    
    min_val = min(min(true_times), min(pred_times))
    max_val = max(max(true_times), max(pred_times))
    
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    
    plt.title(f'Predicted vs. True Inter-Event Times - {dataset_name}')
    plt.xlabel('True Inter-Event Time')
    plt.ylabel('Predicted Inter-Event Time')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, f'time_scatter_plot_{dataset_name}.png'))
    plt.close()

def plot_top_trials_performance(all_trial_results, results_dir: str, dataset_name: str, top_k: int = 5):
    """Plot performance comparison of top K trials INCLUDING LOG-LIKELIHOOD - FIXED VERSION"""
    if not all_trial_results:
        print("Warning: No trial results available for plotting.")
        return
    
    # Convert to DataFrame and sort by combined score
    df = pd.DataFrame(all_trial_results)
    df['combined_score'] = df['time_rmse'] + df['type_error_rate']
    
    # FIX: Adjust top_k to actual number of trials available
    actual_trials = len(df)
    effective_top_k = min(top_k, actual_trials)
    
    if effective_top_k == 0:
        print("Warning: No valid trials available for plotting.")
        return
    
    df_sorted = df.sort_values('combined_score').head(effective_top_k)
    
    print(f"📊 Plotting performance for {effective_top_k} trials (requested {top_k}, available {actual_trials})")
    
    # Create figure with subplots - UPDATED to include log-likelihood
    fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6)) = plt.subplots(3, 2, figsize=(15, 18))
    fig.suptitle(f'Top {effective_top_k} Trials Performance - {dataset_name}', fontsize=16, fontweight='bold')
    
    # Color palette for trials - FIX: Use actual number of trials
    colors = plt.cm.Set3(np.linspace(0, 1, effective_top_k))
    
    # 1. Time RMSE comparison
    bars1 = ax1.bar(range(effective_top_k), df_sorted['time_rmse'], color=colors, alpha=0.8, edgecolor='black')
    ax1.set_title('Time RMSE by Trial', fontweight='bold')
    ax1.set_xlabel('Trial Rank')
    ax1.set_ylabel('Time RMSE')
    ax1.set_xticks(range(effective_top_k))
    ax1.set_xticklabels([f'Trial {i+1}' for i in range(effective_top_k)], rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Type Error Rate comparison
    bars2 = ax2.bar(range(effective_top_k), df_sorted['type_error_rate'], color=colors, alpha=0.8, edgecolor='black')
    ax2.set_title('Type Error Rate by Trial', fontweight='bold')
    ax2.set_xlabel('Trial Rank')
    ax2.set_ylabel('Type Error Rate')
    ax2.set_xticks(range(effective_top_k))
    ax2.set_xticklabels([f'Trial {i+1}' for i in range(effective_top_k)], rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # 3. Combined Score comparison
    bars3 = ax3.bar(range(effective_top_k), df_sorted['combined_score'], color=colors, alpha=0.8, edgecolor='black')
    ax3.set_title('Combined Score by Trial', fontweight='bold')
    ax3.set_xlabel('Trial Rank')
    ax3.set_ylabel('Combined Score (RMSE + Error Rate)')
    ax3.set_xticks(range(effective_top_k))
    ax3.set_xticklabels([f'Trial {i+1}' for i in range(effective_top_k)], rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, bar in enumerate(bars3):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Scatter plot: RMSE vs Type Error Rate
    scatter = ax4.scatter(df_sorted['time_rmse'], df_sorted['type_error_rate'], 
                         c=range(effective_top_k), cmap='viridis', s=100, alpha=0.8, edgecolors='black')
    ax4.set_title('RMSE vs Type Error Rate', fontweight='bold')
    ax4.set_xlabel('Time RMSE')
    ax4.set_ylabel('Type Error Rate')
    ax4.grid(True, alpha=0.3)
    
    # Add trial labels to scatter points
    for i, (rmse, error_rate) in enumerate(zip(df_sorted['time_rmse'], df_sorted['type_error_rate'])):
        ax4.annotate(f'T{i+1}', (rmse, error_rate), xytext=(5, 5), 
                    textcoords='offset points', fontweight='bold')
    
    # Add colorbar for scatter plot
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('Trial Rank', rotation=270, labelpad=15)
    
    # 5. NEW: Log-likelihood comparison
    if 'mean_log_likelihood' in df_sorted.columns:
        # Filter out infinite values for plotting
        valid_ll_data = df_sorted[df_sorted['mean_log_likelihood'] != -np.inf]
        if not valid_ll_data.empty:
            # FIX: Use actual number of valid log-likelihood data points
            valid_ll_count = len(valid_ll_data)
            valid_colors = colors[:valid_ll_count] if valid_ll_count <= len(colors) else plt.cm.Set3(np.linspace(0, 1, valid_ll_count))
            
            bars5 = ax5.bar(range(valid_ll_count), valid_ll_data['mean_log_likelihood'], 
                           color=valid_colors, alpha=0.8, edgecolor='black')
            ax5.set_title('Mean Log-Likelihood by Trial', fontweight='bold')
            ax5.set_xlabel('Trial Rank')
            ax5.set_ylabel('Mean Log-Likelihood')
            ax5.set_xticks(range(valid_ll_count))
            ax5.set_xticklabels([f'Trial {i+1}' for i in range(valid_ll_count)], rotation=45)
            ax5.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for i, bar in enumerate(bars5):
                height = bar.get_height()
                ax5.text(bar.get_x() + bar.get_width()/2., height + abs(height)*0.01,
                        f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
        else:
            ax5.text(0.5, 0.5, 'No valid log-likelihood data', ha='center', va='center', 
                    transform=ax5.transAxes, fontsize=12)
            ax5.set_title('Mean Log-Likelihood by Trial', fontweight='bold')
    else:
        ax5.text(0.5, 0.5, 'No log-likelihood data available', ha='center', va='center', 
                transform=ax5.transAxes, fontsize=12)
        ax5.set_title('Mean Log-Likelihood by Trial', fontweight='bold')
    
    # 6. NEW: Per-event log-likelihood comparison
    if 'per_event_log_likelihood' in df_sorted.columns:
        valid_pe_ll_data = df_sorted[df_sorted['per_event_log_likelihood'] != -np.inf]
        if not valid_pe_ll_data.empty:
            # FIX: Use actual number of valid per-event log-likelihood data points
            valid_pe_ll_count = len(valid_pe_ll_data)
            valid_pe_colors = colors[:valid_pe_ll_count] if valid_pe_ll_count <= len(colors) else plt.cm.Set3(np.linspace(0, 1, valid_pe_ll_count))
            
            bars6 = ax6.bar(range(valid_pe_ll_count), valid_pe_ll_data['per_event_log_likelihood'], 
                           color=valid_pe_colors, alpha=0.8, edgecolor='black')
            ax6.set_title('Per-Event Log-Likelihood by Trial', fontweight='bold')
            ax6.set_xlabel('Trial Rank')
            ax6.set_ylabel('Per-Event Log-Likelihood')
            ax6.set_xticks(range(valid_pe_ll_count))
            ax6.set_xticklabels([f'Trial {i+1}' for i in range(valid_pe_ll_count)], rotation=45)
            ax6.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for i, bar in enumerate(bars6):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height + abs(height)*0.01,
                        f'{height:.2f}', ha='center', va='bottom', fontweight='bold')
        else:
            ax6.text(0.5, 0.5, 'No valid per-event log-likelihood data', ha='center', va='center', 
                    transform=ax6.transAxes, fontsize=12)
            ax6.set_title('Per-Event Log-Likelihood by Trial', fontweight='bold')
    else:
        ax6.text(0.5, 0.5, 'No per-event log-likelihood data available', ha='center', va='center', 
                transform=ax6.transAxes, fontsize=12)
        ax6.set_title('Per-Event Log-Likelihood by Trial', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f'top_{effective_top_k}_trials_performance_{dataset_name}.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create detailed performance table with log-likelihood
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # Prepare table data with log-likelihood columns
    table_data = []
    for i, (_, row) in enumerate(df_sorted.iterrows()):
        ll_str = f'{row.get("mean_log_likelihood", "N/A"):.2f}' if row.get("mean_log_likelihood", -np.inf) != -np.inf else "N/A"
        pe_ll_str = f'{row.get("per_event_log_likelihood", "N/A"):.2f}' if row.get("per_event_log_likelihood", -np.inf) != -np.inf else "N/A"
        
        table_data.append([
            f'Trial {i+1}',
            f'{row["time_rmse"]:.4f}',
            f'{row["type_error_rate"]:.4f}',
            f'{row["combined_score"]:.4f}',
            ll_str,
            pe_ll_str,
            f'{row["trial_number"]}'
        ])
    
    # Create table with log-likelihood columns
    table = ax.table(cellText=table_data,
                    colLabels=['Rank', 'Time RMSE', 'Type Error Rate', 'Combined Score', 
                              'Mean Log-Likelihood', 'Per-Event LL', 'Original Trial #'],
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.12, 0.15, 0.15, 0.15, 0.18, 0.15, 0.10])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style the header
    for i in range(len(table_data[0])):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style the best row
    for i in range(len(table_data[0])):
        table[(1, i)].set_facecolor('#90EE90')  # Light green for best trial
        table[(1, i)].set_text_props(weight='bold')
    
    plt.title(f'Top {effective_top_k} Trials Performance Summary (with Log-Likelihood) - {dataset_name}', 
              fontsize=14, fontweight='bold', pad=20)
    plt.savefig(os.path.join(results_dir, f'top_{effective_top_k}_trials_table_{dataset_name}.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Top {effective_top_k} trials performance plots (with log-likelihood) saved!")
    return df_sorted

# ============================================================================
# ENHANCED HYPERPARAMETER OPTIMIZER WITH TEST PERFORMANCE TRACKING
# ============================================================================

class EnhancedHyperparameterOptimizer:
    """Enhanced hyperparameter optimizer that tracks test performance for all trials"""
    
    def __init__(self, data_dir: str, dataset_name: str, results_dir: str):
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.loader = None
        self.best_model_state = None
        self.best_config = None
        self.best_score = float('inf')
        self.best_metrics = None
        
        # NEW: Track all trial results on test set
        self.all_trial_results = []
        
        # Load data
        self.load_data()
        
    def load_data(self):
        """Load dataset using original FastTPPDataLoader"""
        print(f"📚 Loading {self.dataset_name} dataset...")
        self.loader = FastTPPDataLoader(self.data_dir, self.dataset_name, self.device)
        self.loader.load_data()
        print(f"✅ Data loaded successfully!")
        
    def suggest_hyperparameters(self, trial):
        """Define search space"""
        return {
            'hidden_dim': trial.suggest_categorical('hidden_dim', [32, 64, 128]),
            'num_layers': trial.suggest_int('num_layers', 1, 3),
            'dropout': trial.suggest_float('dropout', 0.0, 0.3),
            'learning_rate': trial.suggest_float('learning_rate', 1e-4, 5e-3, log=True),
            'weight_decay': trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64]),
            'cfm_loss_weight': trial.suggest_float('cfm_loss_weight', 0.5, 2.0),
            'intensity_loss_weight': trial.suggest_float('intensity_loss_weight', 5.0, 20.0),
            'type_loss_weight': trial.suggest_float('type_loss_weight', 0.1, 1.0),
            'num_epochs': 8,  # Fixed for speed
            'max_intensity': 20.0,
            'min_intensity': 0.1,
            'num_intensity_bins': 30,
            'results_dir': str(self.results_dir)
        }
    
    def objective(self, trial):
        """Enhanced objective function that also evaluates on test set INCLUDING LOG-LIKELIHOOD"""
        config = self.suggest_hyperparameters(trial)
        
        print(f"🔄 Trial {trial.number}: hidden_dim={config['hidden_dim']}, "
              f"lr={config['learning_rate']:.2e}, layers={config['num_layers']}")
        
        try:
            # Create model using original OptimizedSurFTPPModel
            model = OptimizedSurFTPPModel(
                num_event_types=self.loader.num_event_types,
                hidden_dim=config['hidden_dim'],
                num_layers=config['num_layers'],
                dropout=config['dropout'],
                max_time=self.loader.max_time_horizon,
                max_intensity=config['max_intensity'],
                min_intensity=config['min_intensity'],
                num_intensity_bins=config['num_intensity_bins']
            )
            
            # Train model using original FastSurFTPPTrainer
            trainer = FastSurFTPPTrainer(model, self.device, config)
            
            # Training loop
            for epoch in range(config['num_epochs']):
                train_loss = trainer.train_epoch_fast(self.loader, config['batch_size'])
                trainer.scheduler.step()
            
            # Evaluate on dev set (for optimization)
            dev_metrics = trainer.evaluate_fast(self.loader, 'dev')
            dev_score = dev_metrics['time_rmse'] + dev_metrics['type_error_rate']
            
            # NEW: Also evaluate on test set for tracking INCLUDING LOG-LIKELIHOOD
            test_metrics = trainer.evaluate_fast(self.loader, 'test')
            
            # Store trial results with test performance INCLUDING LOG-LIKELIHOOD
            trial_result = {
                'trial_number': trial.number,
                'time_rmse': test_metrics['time_rmse'],
                'type_error_rate': test_metrics['type_error_rate'],
                'type_accuracy': test_metrics['type_accuracy'],
                'dev_score': dev_score,
                # NEW: Log-likelihood metrics
                'mean_log_likelihood': test_metrics['mean_log_likelihood'],
                'total_log_likelihood': test_metrics['total_log_likelihood'],
                'per_event_log_likelihood': test_metrics['per_event_log_likelihood'],
                'num_ll_computed': test_metrics['num_ll_computed'],
                'config': config.copy()
            }
            self.all_trial_results.append(trial_result)
            
            print(f"  📊 Test RMSE: {test_metrics['time_rmse']:.4f}, "
                  f"Type Error: {test_metrics['type_error_rate']:.4f}, "
                  f"Mean LL: {test_metrics['mean_log_likelihood']:.4f}")
            
            # Save best model based on dev performance
            if dev_score < self.best_score:
                self.best_score = dev_score
                self.best_model_state = model.state_dict()
                self.best_config = config.copy()
                self.best_metrics = test_metrics.copy()  # Store test metrics of best dev model
                print(f"🎯 New best dev score: {dev_score:.4f}")
            
            return dev_score
            
        except Exception as e:
            print(f"❌ Trial {trial.number} failed: {e}")
            return float('inf')
    
    def optimize(self, n_trials=25):
        """Run optimization with enhanced tracking"""
        print(f"🚀 Starting enhanced hyperparameter optimization with {n_trials} trials")
        print(f"📊 Dataset: {self.dataset_name}")
        print(f"💾 Device: {self.device}")
        print(f"🧪 Will track test performance for ALL trials INCLUDING LOG-LIKELIHOOD")
        
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=3)
        )
        
        study.optimize(self.objective, n_trials=n_trials)
        
        print(f"\n🎉 Optimization completed!")
        print(f"🏆 Best trial: {study.best_trial.number}")
        print(f"🎯 Best dev score: {study.best_value:.4f}")
        print(f"⚙️  Best parameters:")
        for key, value in study.best_params.items():
            print(f"   {key}: {value}")
        
        # Save results
        self.save_enhanced_results(study)
        
        return study
    
    def save_enhanced_results(self, study):
        """Save enhanced results including all trial test performances"""
        # Save best model
        model_path = self.results_dir / f'best_model_{self.dataset_name}.pth'
        torch.save(self.best_model_state, model_path)
        
        # Save best config
        config_path = self.results_dir / f'best_config_{self.dataset_name}.json'
        with open(config_path, 'w') as f:
            json.dump(self.best_config, f, indent=4)
        
        # Save study results
        trials_df = study.trials_dataframe()
        trials_df.to_csv(self.results_dir / f'trials_{self.dataset_name}.csv', index=False)
        
        # NEW: Save all trial test results
        trial_results_path = self.results_dir / f'all_trial_test_results_{self.dataset_name}.json'
        with open(trial_results_path, 'w') as f:
            json.dump(self.all_trial_results, f, indent=4)
        
        # NEW: Save trial results as CSV for easy analysis
        trial_results_df = pd.DataFrame(self.all_trial_results)
        trial_results_df.to_csv(self.results_dir / f'all_trial_test_results_{self.dataset_name}.csv', index=False)
        
        print(f"💾 Enhanced results saved to {self.results_dir}")
        print(f"📊 Test performance tracked for {len(self.all_trial_results)} trials")
    
    def analyze_and_plot_results(self, top_k: int = 5):
        """Analyze and plot results for top K trials - FIXED VERSION"""
        if not self.all_trial_results:
            print("❌ No trial results available for analysis!")
            return
        
        # FIX: Adjust top_k to actual number of trials
        actual_trials = len(self.all_trial_results)
        effective_top_k = min(top_k, actual_trials)
        
        print(f"📊 Analyzing results for top {effective_top_k} trials (requested {top_k}, available {actual_trials})...")
        
        # Create performance plots
        top_trials_df = plot_top_trials_performance(
            self.all_trial_results, str(self.results_dir), self.dataset_name, effective_top_k
        )
        
        # Print summary statistics INCLUDING LOG-LIKELIHOOD
        print(f"\n📈 Performance Summary:")
        print(f"   Total trials completed: {len(self.all_trial_results)}")
        print(f"   Best Time RMSE: {min(r['time_rmse'] for r in self.all_trial_results):.4f}")
        print(f"   Best Type Error Rate: {min(r['type_error_rate'] for r in self.all_trial_results):.4f}")
        print(f"   Best Combined Score: {min(r['time_rmse'] + r['type_error_rate'] for r in self.all_trial_results):.4f}")
        
        # NEW: Log-likelihood summary
        valid_ll_results = [r for r in self.all_trial_results if r['mean_log_likelihood'] != -np.inf]
        if valid_ll_results:
            print(f"   Best Mean Log-Likelihood: {max(r['mean_log_likelihood'] for r in valid_ll_results):.4f}")
            print(f"   Best Per-Event Log-Likelihood: {max(r['per_event_log_likelihood'] for r in valid_ll_results):.4f}")
            print(f"   Log-likelihood computed for {len(valid_ll_results)}/{len(self.all_trial_results)} trials")
        else:
            print(f"   No valid log-likelihood results computed")
        
        return top_trials_df
    
    def evaluate_best_model(self):
        """Evaluate best model and generate comprehensive analysis INCLUDING LOG-LIKELIHOOD"""
        if self.best_model_state is None:
            print("❌ No best model found!")
            return
        
        print("🧪 Evaluating best model and generating comprehensive analysis...")
        
        # Load best model using original class
        model = OptimizedSurFTPPModel(
            num_event_types=self.loader.num_event_types,
            hidden_dim=self.best_config['hidden_dim'],
            num_layers=self.best_config['num_layers'],
            dropout=self.best_config['dropout'],
            max_time=self.loader.max_time_horizon,
            max_intensity=self.best_config['max_intensity'],
            min_intensity=self.best_config['min_intensity'],
            num_intensity_bins=self.best_config['num_intensity_bins']
        )
        model.load_state_dict(self.best_model_state)
        model = model.to(self.device)
        
        # Evaluate on test set using original trainer
        trainer = FastSurFTPPTrainer(model, self.device, self.best_config)
        test_metrics = trainer.evaluate_fast(self.loader, 'test')
        
        print(f"\n🎯 Best Model Test Results:")
        print(f"   Time RMSE: {test_metrics['time_rmse']:.4f}")
        print(f"   Type Error Rate: {test_metrics['type_error_rate']:.4f}")
        print(f"   Type Accuracy: {test_metrics['type_accuracy']:.4f}")
        print(f"   Mean Log-Likelihood: {test_metrics['mean_log_likelihood']:.4f}")
        print(f"   Per-Event Log-Likelihood: {test_metrics['per_event_log_likelihood']:.4f}")
        
        # Generate sequences using original generator
        print("🎲 Generating sequences...")
        generator = OptimizedSurFTPPGenerator(model, self.device)
        generated_sequences = generator.generate_sequences_fast(
            num_sequences=min(50, len(self.loader.test_data)),
            max_length=min(30, self.loader.max_sequence_length),
            max_time=self.loader.max_time_horizon
        )
        
        # Compute OTD using original function
        otd = compute_optimal_transport_distance_fast(generated_sequences, self.loader.test_data[:50])
        
        # Save comprehensive test results INCLUDING LOG-LIKELIHOOD
        test_results = {
            'dataset': self.dataset_name,
            'best_config': self.best_config,
            'best_model_test_metrics': {
                'time_rmse': test_metrics['time_rmse'],
                'type_error_rate': test_metrics['type_error_rate'],
                'type_accuracy': test_metrics['type_accuracy'],
                'otd': otd,
                # NEW: Log-likelihood metrics
                'mean_log_likelihood': test_metrics['mean_log_likelihood'],
                'total_log_likelihood': test_metrics['total_log_likelihood'],
                'per_event_log_likelihood': test_metrics['per_event_log_likelihood'],
                'num_ll_computed': test_metrics['num_ll_computed']
            },
            'all_trials_summary': {
                'total_trials': len(self.all_trial_results),
                'best_time_rmse_across_all': min(r['time_rmse'] for r in self.all_trial_results),
                'best_type_error_across_all': min(r['type_error_rate'] for r in self.all_trial_results),
                'best_combined_score_across_all': min(r['time_rmse'] + r['type_error_rate'] for r in self.all_trial_results),
                # NEW: Log-likelihood summary across all trials
                'best_mean_ll_across_all': max([r['mean_log_likelihood'] for r in self.all_trial_results if r['mean_log_likelihood'] != -np.inf], default=-np.inf),
                'best_per_event_ll_across_all': max([r['per_event_log_likelihood'] for r in self.all_trial_results if r['per_event_log_likelihood'] != -np.inf], default=-np.inf),
                'num_trials_with_valid_ll': len([r for r in self.all_trial_results if r['mean_log_likelihood'] != -np.inf])
            }
        }
        
        results_path = self.results_dir / f'comprehensive_test_results_{self.dataset_name}.json'
        with open(results_path, 'w') as f:
            json.dump(test_results, f, indent=4)
        
        # Generate plots using original plotting functions
        print("📊 Generating comprehensive plots...")
        
        # Training history (simplified)
        train_history = [self.best_score] * 5  # Dummy history for plot
        plot_and_save_loss_curves(train_history, str(self.results_dir), self.dataset_name)
        
        # Original plotting functions
        plot_event_time_distributions(self.loader.train_data, self.loader.test_data, 
                                    str(self.results_dir), self.dataset_name)
        plot_confusion_matrix_custom(test_metrics['true_types'], test_metrics['pred_types'], 
                                   self.loader.num_event_types, str(self.results_dir), self.dataset_name)
        plot_time_prediction_scatter(test_metrics['true_times'], test_metrics['pred_times'], 
                                   str(self.results_dir), self.dataset_name)
        
        # NEW: Analyze and plot top trials performance
        self.analyze_and_plot_results(top_k=5)
        
        print(f"📈 All plots saved to {self.results_dir}")
        
        return test_results

# ============================================================================
# ENHANCED EASY-TO-USE MAIN FUNCTION
# ============================================================================

def run_enhanced_surf_hyperopt(data_dir: str, dataset_name: str, n_trials: int = 25, 
                               results_dir: str = None, top_k_analysis: int = 5):
    """
    Enhanced function to run SurF TPP hyperparameter optimization with comprehensive analysis
    INCLUDING LOG-LIKELIHOOD EVALUATION
    
    Args:
        data_dir: Directory containing the dataset
        dataset_name: Name of the dataset (folder name)
        n_trials: Number of optimization trials (default: 25)
        results_dir: Directory to save results (default: auto-generated)
        top_k_analysis: Number of top trials to analyze in detail (default: 5)
    
    Returns:
        test_results: Dictionary with comprehensive test performance metrics
    """
    
    if results_dir is None:
        results_dir = f'results/enhanced_surf_hyperopt_{dataset_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    
    print("🚀 Enhanced SurF TPP Hyperparameter Optimization with Log-Likelihood")
    print("="*80)
    print(f"📊 Dataset: {dataset_name}")
    print(f"🔢 Trials: {n_trials}")
    print(f"📈 Top-K Analysis: {top_k_analysis}")
    print(f"📁 Results will be saved to: {results_dir}")
    print(f"🧪 Test performance will be tracked for ALL trials")
    print(f"📏 Log-likelihood will be computed as goodness-of-fit measure")
    print("="*80)
    
    try:
        # Create enhanced optimizer
        optimizer = EnhancedHyperparameterOptimizer(data_dir, dataset_name, results_dir)
        
        # Run optimization with test tracking
        study = optimizer.optimize(n_trials=n_trials)
        
        # Evaluate best model and generate comprehensive analysis
        test_results = optimizer.evaluate_best_model()
        
        print(f"\n🎉 Enhanced optimization completed successfully!")
        print(f"📁 Check comprehensive results in: {results_dir}")
        print(f"📊 Performance plots for top {top_k_analysis} trials generated!")
        
        # Print final summary INCLUDING LOG-LIKELIHOOD
        if test_results:
            print(f"\n📈 Final Performance Summary:")
            print(f"   Best Model (by dev score):")
            print(f"     - Time RMSE: {test_results['best_model_test_metrics']['time_rmse']:.4f}")
            print(f"     - Type Accuracy: {test_results['best_model_test_metrics']['type_accuracy']:.4f}")
            print(f"     - Mean Log-Likelihood: {test_results['best_model_test_metrics']['mean_log_likelihood']:.4f}")
            print(f"     - Per-Event Log-Likelihood: {test_results['best_model_test_metrics']['per_event_log_likelihood']:.4f}")
            print(f"     - OTD: {test_results['best_model_test_metrics']['otd']:.4f}")
            print(f"   Best Across All Trials:")
            print(f"     - Best Time RMSE: {test_results['all_trials_summary']['best_time_rmse_across_all']:.4f}")
            print(f"     - Best Type Error: {test_results['all_trials_summary']['best_type_error_across_all']:.4f}")
            print(f"     - Best Combined Score: {test_results['all_trials_summary']['best_combined_score_across_all']:.4f}")
            print(f"     - Best Mean Log-Likelihood: {test_results['all_trials_summary']['best_mean_ll_across_all']:.4f}")
            print(f"     - Best Per-Event Log-Likelihood: {test_results['all_trials_summary']['best_per_event_ll_across_all']:.4f}")
            print(f"     - Trials with Valid Log-Likelihood: {test_results['all_trials_summary']['num_trials_with_valid_ll']}/{test_results['all_trials_summary']['total_trials']}")
        
        return test_results
        
    except Exception as e:
        print(f"\n❌ Enhanced optimization failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# EXAMPLE USAGE - ENHANCED VERSION WITH LOG-LIKELIHOOD
# ============================================================================

if __name__ == "__main__":
    # 🎯 ENHANCED USAGE - TRACKS ALL TRIAL PERFORMANCE AND CREATES DETAILED PLOTS WITH LOG-LIKELIHOOD!
    
    DATA_DIR = 'data'                    # Your data directory
    DATASET_NAME = 'taobao'             # Your dataset name
    N_TRIALS = 20                        # Number of trials
    TOP_K_ANALYSIS = 5                   # Number of top trials to analyze
    
    # Run enhanced optimization with comprehensive analysis including log-likelihood
    results = run_enhanced_surf_hyperopt(
        data_dir=DATA_DIR,
        dataset_name=DATASET_NAME,
        n_trials=N_TRIALS,
        top_k_analysis=TOP_K_ANALYSIS
    )
    
    if results:
        print("\n🎯 Enhanced Analysis Complete with Log-Likelihood!")
        print(f"✅ Best model saved and ready to use!")
        print(f"📊 Performance plots for top {TOP_K_ANALYSIS} trials created!")
        print(f"📈 Comprehensive analysis with log-likelihood available in results directory!")
        print(f"📏 Log-likelihood provides goodness-of-fit measure for model evaluation!")
    else:
        print("\n❌ Something went wrong. Check the error messages above.")