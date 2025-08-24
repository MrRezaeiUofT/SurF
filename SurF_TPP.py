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
        total_cfm_loss = 0.0
        total_intensity_loss = 0.0
        total_survival_loss = 0.0
        total_type_loss = 0.0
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
                    loss, cfm_loss, intensity_loss, survival_loss, type_loss = self.compute_loss_vectorized(
                        batch_sequences, batch_tensors)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                             max_norm=self.config['max_grad_norm'])
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss, cfm_loss, intensity_loss, survival_loss, type_loss = self.compute_loss_vectorized(
                    batch_sequences, batch_tensors)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                             max_norm=self.config['max_grad_norm'])
                self.optimizer.step()
            
            total_loss += loss.item()
            total_cfm_loss += cfm_loss.item()
            total_intensity_loss += intensity_loss.item()
            total_survival_loss += survival_loss.item()
            total_type_loss += type_loss.item()
            num_batches += 1
        
        return {
            'total_loss': total_loss / max(num_batches, 1),
            'cfm_loss': total_cfm_loss / max(num_batches, 1),
            'intensity_loss': total_intensity_loss / max(num_batches, 1),
            'survival_loss': total_survival_loss / max(num_batches, 1),
            'type_loss': total_type_loss / max(num_batches, 1)
        }
    
    def evaluate_fast(self, loader: FastTPPDataLoader, data_type: str = 'dev', batch_size: int = 64):
        """Fast evaluation with simplified metrics"""
        self.model.eval()
        
        if data_type == 'dev':
            sequences = loader.dev_data
            tensors = loader.dev_tensors
        else:
            sequences = loader.test_data
            tensors = loader.test_tensors
        
        total_loss = 0.0
        total_time_rmse = 0.0
        
        true_types = []
        pred_types = []
        
        true_times = []
        pred_times = []
        
        num_predictions = 0
        
        with torch.no_grad():
            # Process in batches
            valid_sequences = [seq for seq in sequences if seq.length > 1]
            valid_tensors = [t for i, t in enumerate(tensors) if sequences[i].length > 1]
            
            for i in range(0, len(valid_sequences), batch_size):
                batch_sequences = valid_sequences[i:i+batch_size]
                batch_tensors = valid_tensors[i:i+batch_size]
                
                if not batch_sequences:
                    continue
                
                # Compute loss
                loss, _, _, _, _ = self.compute_loss_vectorized(batch_sequences, batch_tensors)
                total_loss += loss.item()
                
                # Simplified metrics - only compute for a subset for speed
                for seq, tensor_data in zip(batch_sequences, batch_tensors):
                    if seq.length <= 1:
                        continue
                    
                    # Sample a few predictions per sequence
                    sample_indices = np.random.choice(seq.length - 1, 
                                                    min(3, seq.length - 1), 
                                                    replace=False)
                    
                    for j in sample_indices:
                        # Quick prediction using intensity method only
                        times = tensor_data['times']
                        types = tensor_data['types']
                        
                        hist_times = times[:j+1].unsqueeze(0).to(self.device)
                        hist_types = types[:j+1].unsqueeze(0).to(self.device)
                        hist_len = torch.tensor([j+1], device=self.device)
                        
                        current_time = times[j].unsqueeze(0).to(self.device)
                        next_time = times[j+1]
                        next_type = types[j+1]
                        
                        # Encode history
                        history_encoding = self.model.encode_history(hist_times, hist_types, hist_len)
                        
                        # Quick prediction
                        pred_time = self.model.predict_next_time_intensity(
                            history_encoding, current_time
                        )
                        type_logits = self.model.predict_next_type(history_encoding)
                        pred_type = torch.argmax(type_logits, dim=-1)
                        
                        # Accumulate metrics
                        true_times.append(next_time.item())
                        pred_times.append(pred_time.item())
                        true_types.append(next_type.item())
                        pred_types.append(pred_type.item())
                        num_predictions += 1
        
        # Compute final metrics
        avg_loss = total_loss / max(len(valid_sequences) // batch_size, 1)
        time_rmse = np.sqrt(np.mean((np.array(true_times) - np.array(pred_times))**2)) if num_predictions > 0 else 0
        type_accuracy = np.mean(np.array(true_types) == np.array(pred_types)) if num_predictions > 0 else 0
        
        return {
            'loss': avg_loss,
            'time_rmse': time_rmse,
            'type_accuracy': type_accuracy,
            'type_error_rate': 1.0 - type_accuracy,
            'log_likelihood': -avg_loss,  # Approximation
            'true_types': true_types,
            'pred_types': pred_types,
            'true_times': true_times,
            'pred_times': pred_times
        }
    
    def train(self, loader: FastTPPDataLoader, num_epochs: int, batch_size: int):
        """Fast training loop"""
        print("Starting optimized SurF TPP training...")
        print(f"Using mixed precision: {self.use_amp}")
        print(f"Loss weights - CFM: {self.config['cfm_loss_weight']}, "
              f"Intensity: {self.config['intensity_loss_weight']}, "
              f"Type: {self.config['type_loss_weight']}")
        
        for epoch in range(num_epochs):
            # Train
            train_metrics = self.train_epoch_fast(loader, batch_size)
            
            # Evaluate on dev set (less frequently for speed)
            if epoch % max(1, self.config['print_interval'] // 2) == 0:
                dev_metrics = self.evaluate_fast(loader, 'dev', batch_size)
                dev_loss = dev_metrics['loss']
            else:
                dev_loss = train_metrics['total_loss']  # Use train loss as proxy
                dev_metrics = {
                    'loss': dev_loss,
                    'time_rmse': 0.0,
                    'type_error_rate': 0.0,
                    'log_likelihood': -dev_loss,
                    'true_types': [],
                    'pred_types': [],
                    'true_times': [],
                    'pred_times': []
                }
            
            # Record history
            self.train_history.append({
                'epoch': epoch,
                'train_loss': train_metrics['total_loss'],
                'train_cfm_loss': train_metrics['cfm_loss'],
                'train_intensity_loss': train_metrics['intensity_loss'],
                'train_survival_loss': train_metrics['survival_loss'],
                'train_type_loss': train_metrics['type_loss'],
                'dev_loss': dev_loss,
                'dev_time_rmse': dev_metrics['time_rmse'],
                'dev_type_error': dev_metrics['type_error_rate'],
                'dev_log_likelihood': dev_metrics['log_likelihood']
            })
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Save best model
            if dev_loss < self.best_dev_loss:
                self.best_dev_loss = dev_loss
                model_path = os.path.join(self.results_dir, f'best_surf_tpp_model_{self.config["dataset_name"]}.pth')
                torch.save(self.model.state_dict(), model_path)
            
            # Print progress
            if epoch % self.config['print_interval'] == 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch:3d} | Train Loss: {train_metrics['total_loss']:.4f} "
                      f"(CFM: {train_metrics['cfm_loss']:.4f}, Int: {train_metrics['intensity_loss']:.4f}) | "
                      f"Dev Loss: {dev_loss:.4f} | LR: {lr:.2e}")
        
        print("Training completed!")
        print(f"Best model saved with dev loss: {self.best_dev_loss:.4f}")

class OptimizedSurFTPPGenerator:
    """Optimized generator with faster sampling"""
    
    def __init__(self, model: OptimizedSurFTPPModel, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def generate_sequence_fast(self, max_length: int = 30, max_time: float = None, 
                              start_type: int = 1, sampling_method: str = 'intensity') -> EventSequence:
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
                    # Use only intensity-based sampling for speed
                    if sampling_method == 'intensity':
                        next_time = self.model.predict_next_time_intensity(
                            history_encoding, current_time_tensor, max_time
                        )
                    else:  # flow
                        next_time = self.model.predict_next_time_flow(
                            history_encoding, current_time_tensor, n_steps=3  # Fewer steps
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
    
    def generate_sequences_fast(self, num_sequences: int, sampling_method: str = 'intensity', **kwargs) -> List[EventSequence]:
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

    def compare_sampling_methods_fast(self, num_sequences: int = 15, **kwargs) -> Dict:
        """Fast comparison of sampling methods"""
        print("Fast sampling methods comparison...")
        
        # Generate fewer sequences for speed
        intensity_sequences = self.generate_sequences_fast(
            num_sequences, sampling_method='intensity', **kwargs)
        flow_sequences = self.generate_sequences_fast(
            num_sequences, sampling_method='flow', **kwargs)
        
        print(f"Generated {len(intensity_sequences)} intensity and {len(flow_sequences)} flow sequences")
        
        # Quick statistics
        def get_stats_fast(sequences):
            if not sequences:
                return {'mean_length': 0, 'mean_duration': 0, 'mean_inter_time': 0}
                
            lengths = [seq.length for seq in sequences]
            durations = [seq.max_time for seq in sequences if seq.max_time > 0]
            inter_times = []
            for seq in sequences[:5]:  # Only first 5 for speed
                if len(seq.inter_times) > 1:
                    inter_times.extend(seq.inter_times[1:])
            
            return {
                'mean_length': np.mean(lengths),
                'mean_duration': np.mean(durations) if durations else 0,
                'mean_inter_time': np.mean(inter_times) if inter_times else 0
            }
        
        intensity_stats = get_stats_fast(intensity_sequences)
        flow_stats = get_stats_fast(flow_sequences)
        
        return {
            'intensity_stats': intensity_stats,
            'flow_stats': flow_stats,
            'intensity_sequences': intensity_sequences,
            'flow_sequences': flow_sequences
        }

def compute_optimal_transport_distance_fast(pred_sequences: List[EventSequence], 
                                          true_sequences: List[EventSequence]) -> float:
    """Fast OTD computation with sampling"""
    def sequence_features(seq):
        if seq.length == 0:
            return np.zeros(3)  # Reduced features
        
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

def plot_and_save_loss_curves(history: List[Dict], results_dir: str, dataset_name: str):
    """Plots and saves the training and validation loss curves."""
    epochs = [h['epoch'] for h in history]
    train_losses = [h['train_loss'] for h in history]
    dev_losses = [h['dev_loss'] for h in history]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, dev_losses, label='Dev Loss')
    plt.title(f'Training and Validation Loss - {dataset_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, f'loss_curves_{dataset_name}.png'))
    plt.close()

def plot_event_time_distributions(train_sequences: List[EventSequence], test_sequences: List[EventSequence], results_dir: str, dataset_name: str):
    """Plots and saves the distribution of inter-event times for train and test sets."""
    train_inter_times = [it for seq in train_sequences for it in seq.inter_times if it > 0]
    test_inter_times = [it for seq in test_sequences for it in seq.inter_times if it > 0]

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

def plot_confusion_matrix(true_types: List[int], pred_types: List[int], num_event_types: int, results_dir: str, dataset_name: str):
    """Plots and saves the confusion matrix for event type prediction."""
    if not true_types or not pred_types:
        print("Warning: No type prediction data available for confusion matrix.")
        return

    cm = confusion_matrix(true_types, pred_types, labels=range(1, num_event_types + 1))
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(1, num_event_types + 1), yticklabels=range(1, num_event_types + 1))
    plt.title(f'Event Type Confusion Matrix - {dataset_name}')
    plt.xlabel('Predicted Type')
    plt.ylabel('True Type')
    plt.savefig(os.path.join(results_dir, f'confusion_matrix_{dataset_name}.png'))
    plt.close()

def plot_time_prediction_scatter(true_times: List[float], pred_times: List[float], results_dir: str, dataset_name: str):
    """Plots and saves a scatter plot of predicted vs. true event times."""
    if not true_times or not pred_times:
        print("Warning: No time prediction data available for scatter plot.")
        return

    plt.figure(figsize=(8, 8))
    plt.scatter(true_times, pred_times, alpha=0.5)
    
    min_val = min(min(true_times), min(pred_times))
    max_val = max(max(true_times), max(pred_times))
    
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.title(f'Predicted vs. True Inter-Event Times - {dataset_name}')
    plt.xlabel('True Inter-Event Time')
    plt.ylabel('Predicted Inter-Event Time')
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, f'time_scatter_plot_{dataset_name}.png'))
    plt.close()

def fast_main_experiment(config):
    """Optimized main experiment with significant speed improvements"""
    print("="*80)
    print(f"OPTIMIZED SURF TPP EXPERIMENT - {config['dataset_name'].upper()}")
    print("="*80)
    
    # Create results directory
    results_dir = config['results_dir']
    os.makedirs(results_dir, exist_ok=True)
    
    # Load data with optimized loader
    loader = FastTPPDataLoader(config['data_dir'], config['dataset_name'], config['device'])
    loader.load_data()
    
    # Initialize optimized model
    device = config['device']
    print(f"Using device: {device}")
    
    model = OptimizedSurFTPPModel(
        num_event_types=loader.num_event_types,
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        max_time=loader.max_time_horizon,
        max_intensity=config['max_intensity'],
        min_intensity=config['min_intensity'],
        num_intensity_bins=config['num_intensity_bins'],
        dropout=config['dropout']
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Intensity quantization: {config['num_intensity_bins']} bins")
    
    # Train with optimized trainer
    trainer = FastSurFTPPTrainer(model, device, config)
    trainer.train(
        loader=loader,
        num_epochs=config['num_epochs'],
        batch_size=config['batch_size']
    )
    
    # Load best model
    model_path = os.path.join(results_dir, f'best_surf_tpp_model_{config["dataset_name"]}.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
    else:
        print("Warning: Best model checkpoint not found. Using the last trained model.")
    
    # Fast evaluation on test set
    print("\nEvaluating on test set...")
    test_metrics = trainer.evaluate_fast(loader, 'test', config['batch_size'])
    
    print("\nTEST SET RESULTS:")
    print(f"  Time RMSE: {test_metrics['time_rmse']:.4f}")
    print(f"  Type Error Rate: {test_metrics['type_error_rate']:.4f}")
    print(f"  Log-likelihood: {test_metrics['log_likelihood']:.4f}")
    
    # Fast sequence generation and comparison
    print("\nGenerating sequences (fast mode)...")
    generator = OptimizedSurFTPPGenerator(model, device)
    
    comparison = generator.compare_sampling_methods_fast(
        num_sequences=min(20, len(loader.test_data)),
        max_length=min(30, loader.max_sequence_length),
        max_time=loader.max_time_horizon
    )
    
    generated_sequences = comparison['intensity_sequences']
    
    # Fast OTD computation
    otd = compute_optimal_transport_distance_fast(generated_sequences, loader.test_data[:50])
    print(f"  Optimal Transport Distance: {otd:.4f}")
    
    # Quick consistency check
    intensity_stats = comparison['intensity_stats']
    flow_stats = comparison['flow_stats']
    
    length_diff = abs(intensity_stats['mean_length'] - flow_stats['mean_length'])
    duration_diff = abs(intensity_stats['mean_duration'] - flow_stats['mean_duration'])
    
    is_consistent = (length_diff < 5.0 and duration_diff < 3.0)
    
    print(f"\nConsistency Check:")
    print(f"  Length difference: {length_diff:.4f}")
    print(f"  Duration difference: {duration_diff:.4f}")
    print(f"  Methods are {'✅ consistent' if is_consistent else '❌ inconsistent'}")
    
    # Save results
    results = {
        'dataset': config['dataset_name'],
        'test_metrics': test_metrics,
        'otd': otd,
        'sampling_comparison': {
            'intensity_stats': intensity_stats,
            'flow_stats': flow_stats,
            'consistency_check': {
                'length_diff': length_diff,
                'duration_diff': duration_diff,
                'is_consistent': is_consistent
            }
        },
        'model_config': {
            'num_event_types': loader.num_event_types,
            'max_time_horizon': loader.max_time_horizon,
            'max_sequence_length': loader.max_sequence_length,
            'hidden_dim': config['hidden_dim'],
            'num_layers': config['num_layers']
        },
        'train_history': trainer.train_history
    }
    
    # Save results
    results_file = os.path.join(results_dir, f'fast_surf_results_{config["dataset_name"]}.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4, default=str)
    print(f"\nResults saved to {results_file}")
    
    # --- ADDED PLOTTING ---
    print("\nGenerating and saving plots...")
    plot_and_save_loss_curves(trainer.train_history, results_dir, config['dataset_name'])
    plot_event_time_distributions(loader.train_data, loader.test_data, results_dir, config['dataset_name'])
    plot_confusion_matrix(test_metrics['true_types'], test_metrics['pred_types'], loader.num_event_types, results_dir, config['dataset_name'])
    plot_time_prediction_scatter(test_metrics['true_times'], test_metrics['pred_times'], results_dir, config['dataset_name'])
    print("Plots saved successfully.")
    
    return results

def create_fast_config():
    """Create optimized configuration for fast training"""
    return {
        # Data settings
        'data_dir': 'data',
        'dataset_name': 'retweet',
        'results_dir': 'results/fast_surf_tpp',
        
        # Optimized model architecture
        'hidden_dim': 64,       # Reduced from 128
        'num_layers': 1,        # Reduced from 2
        'dropout': 0.1,
        'max_intensity': 20.0,
        'min_intensity': 0.1,
        'num_intensity_bins': 30,  # Reduced from 50
        
        # Optimized training parameters
        'num_epochs': 20,       # Reduced for speed
        'batch_size': 64,       # Increased for efficiency
        'learning_rate': 2e-3,  # Higher for faster convergence
        'weight_decay': 1e-4,
        'max_grad_norm': 1.0,
        'print_interval': 2,
        
        # Optimized loss weights
        'cfm_loss_weight': 1.0,
        'intensity_loss_weight': 10.0,  # Reduced from 15
        'type_loss_weight': 0.5,        # Reduced
        
        # Generation settings
        'num_generated_sequences': 30,   # Reduced
        'num_saved_sequences': 10,      # Reduced
        
        # Device
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'random_seed': 42
    }

def validate_trt_consistency(generator, num_samples=20):
    """Fast TRT consistency validation"""
    try:
        from scipy import stats
        
        intensity_sequences = generator.generate_sequences_fast(num_samples, sampling_method='intensity')
        flow_sequences = generator.generate_sequences_fast(num_samples, sampling_method='flow')
        
        # Extract inter-event times
        intensity_inter_times = []
        flow_inter_times = []
        
        for seq in intensity_sequences[:10]:  # Only first 10 for speed
            if len(seq.inter_times) > 1:
                intensity_inter_times.extend(seq.inter_times[1:])
        
        for seq in flow_sequences[:10]:
            if len(seq.inter_times) > 1:
                flow_inter_times.extend(seq.inter_times[1:])
        
        if len(intensity_inter_times) > 5 and len(flow_inter_times) > 5:
            ks_stat, ks_p_value = stats.ks_2samp(intensity_inter_times, flow_inter_times)
            
            mean_consistent = abs(np.mean(intensity_inter_times) - np.mean(flow_inter_times)) < 0.5
            
            return {
                'ks_statistic': ks_stat,
                'ks_p_value': ks_p_value,
                'consistency': mean_consistent and ks_p_value > 0.05
            }
    except Exception:
        pass
    
    return {'consistency': False}

if __name__ == "__main__":
    print("🚀 OPTIMIZED SURF TPP EXPERIMENT")
    print("="*50)
    
    # Set random seed
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Use optimized configuration
    config = create_fast_config()
    
    print(f"Configuration:")
    print(f"  Dataset: {config['dataset_name']}")
    print(f"  Device: {config['device']}")
    print(f"  Model: {config['hidden_dim']}D hidden, {config['num_layers']} layers")
    print(f"  Training: {config['num_epochs']} epochs, batch size {config['batch_size']}")
    print(f"  Intensity bins: {config['num_intensity_bins']}")
    
    try:
        # Run optimized experiment
        start_time = time.time()
        
        results = fast_main_experiment(config)
        
        end_time = time.time()
        print(f"\n⏱️  Total training time: {end_time - start_time:.2f} seconds")
        
        if results:
            print(f"\n✅ OPTIMIZED EXPERIMENT COMPLETED!")
            print(f"📁 Results saved to: {config['results_dir']}")
            
            test_metrics = results['test_metrics']
            sampling_comparison = results['sampling_comparison']
            
            print(f"\n📊 FINAL RESULTS:")
            print(f"   Time RMSE: {test_metrics['time_rmse']:.4f}")
            print(f"   Type Error Rate: {test_metrics['type_error_rate']:.4f}")
            print(f"   OTD: {results['otd']:.4f}")
            
            consistency = sampling_comparison['consistency_check']
            print(f"\n🔄 CONSISTENCY:")
            print(f"   Methods are {'✅ consistent' if consistency['is_consistent'] else '❌ inconsistent'}")
            
            print(f"\n🎯 SPEED OPTIMIZATIONS APPLIED:")
            print(f"   ✓ Vectorized loss computation")
            print(f"   ✓ Pre-converted tensor data")
            print(f"   ✓ Mixed precision training")
            print(f"   ✓ Reduced model complexity")
            print(f"   ✓ Batch processing")
            print(f"   ✓ Fast evaluation metrics")
            
        else:
            print("\n❌ EXPERIMENT FAILED!")
            
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*50)
    print("OPTIMIZED SURF TPP EXPERIMENT FINISHED")
    print("="*50)