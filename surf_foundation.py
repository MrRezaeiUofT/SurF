# SurF Foundation Model for Temporal Point Processes
# Enhanced with Improved Temporal Scaling and Fine-tuning

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.cuda import amp
import pickle
import os
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import warnings
import argparse
from dataclasses import dataclass

warnings.filterwarnings('ignore')

# ==================== DATA STRUCTURES ====================
class EventSequence:
    def __init__(self, events: List[Dict], observation_window: float = None, domain: str = None):
        self.events = events
        self.times = [e['time_since_start'] for e in events]
        self.types = [e['type_event'] for e in events]
        self.inter_times = [e['time_since_last_event'] for e in events]
        self.length = len(events)
        self.max_time = max(self.times) if self.times else 0.0
        self.T = observation_window if observation_window else self.max_time
        self.domain = domain

# ==================== ENHANCED TEMPORAL SCALE NORMALIZATION ====================
class EnhancedTemporalScaleNormalizer(nn.Module):
    """
    Enhanced temporal scale normalizer with:
    - Per-domain statistics tracking
    - Adaptive normalization
    - Learnable scale and shift
    - Robust handling of different time horizons
    """
    
    def __init__(self, num_domains: int, hidden_dim: int = 64):
        super().__init__()
        self.num_domains = num_domains
        
        # Per-domain learnable parameters
        self.domain_log_scales = nn.Parameter(torch.zeros(num_domains, 1))
        self.domain_shifts = nn.Parameter(torch.zeros(num_domains, 1))
        
        # Running statistics for adaptive normalization
        self.register_buffer('domain_time_means', torch.ones(num_domains, 1))
        self.register_buffer('domain_time_stds', torch.ones(num_domains, 1))
        self.register_buffer('domain_time_mins', torch.ones(num_domains, 1))
        self.register_buffer('domain_time_maxs', torch.ones(num_domains, 1))
        self.register_buffer('update_count', torch.zeros(num_domains))
        
        # Adaptive transformation network
        self.adaptive_net = nn.Sequential(
            nn.Linear(3, hidden_dim),  # [log_time, domain_stat, position_encoding]
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2)  # [scale_adjust, shift_adjust]
        )
        
        self.momentum = 0.1
        
    def update_domain_statistics(self, times: torch.Tensor, domain_ids: torch.Tensor):
        """Update running statistics for each domain"""
        if not self.training:
            return
            
        with torch.no_grad():
            for domain_id in torch.unique(domain_ids):
                mask = domain_ids == domain_id
                domain_times = times[mask]
                
                if domain_times.numel() > 0:
                    # Compute statistics
                    mean = domain_times.mean()
                    std = domain_times.std() + 1e-6
                    min_val = domain_times.min()
                    max_val = domain_times.max()
                    
                    idx = domain_id.item()
                    
                    # Update with momentum
                    if self.update_count[idx] == 0:
                        self.domain_time_means[idx] = mean
                        self.domain_time_stds[idx] = std
                        self.domain_time_mins[idx] = min_val
                        self.domain_time_maxs[idx] = max_val
                    else:
                        self.domain_time_means[idx] = (
                            (1 - self.momentum) * self.domain_time_means[idx] + 
                            self.momentum * mean
                        )
                        self.domain_time_stds[idx] = (
                            (1 - self.momentum) * self.domain_time_stds[idx] + 
                            self.momentum * std
                        )
                        self.domain_time_mins[idx] = torch.min(
                            self.domain_time_mins[idx], min_val
                        )
                        self.domain_time_maxs[idx] = torch.max(
                            self.domain_time_maxs[idx], max_val
                        )
                    
                    self.update_count[idx] += 1
    
    def forward(self, times: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            times: [batch, seq_len] or [batch, seq_len, 1]
            domain_ids: [batch] - integer domain IDs
        Returns:
            normalized_times: [batch, seq_len, 1]
        """
        if times.dim() == 2:
            times = times.unsqueeze(-1)
        
        batch_size, seq_len = times.shape[0], times.shape[1]
        device = times.device
        
        # Update domain statistics
        times_flat = times.reshape(-1)
        domain_ids_expanded = domain_ids.unsqueeze(1).expand(-1, seq_len).reshape(-1)
        self.update_domain_statistics(times_flat, domain_ids_expanded)
        
        # Get domain-specific parameters
        log_scales = self.domain_log_scales[domain_ids]  # [batch, 1]
        shifts = self.domain_shifts[domain_ids]  # [batch, 1]
        
        # Get domain statistics
        means = self.domain_time_means[domain_ids]  # [batch, 1]
        stds = self.domain_time_stds[domain_ids]  # [batch, 1]
        
        # Multi-scale normalization
        # 1. Log transformation for scale invariance
        log_times = torch.log(times + 1e-6)
        
        # 2. Z-score normalization using domain statistics
        z_normalized = (log_times - torch.log(means.unsqueeze(1) + 1e-6)) / (stds.unsqueeze(1) + 1e-6)
        
        # 3. Learnable domain-specific scaling
        scales = torch.exp(log_scales)  # Ensure positive
        base_normalized = scales.unsqueeze(1) * z_normalized + shifts.unsqueeze(1)
        
        # 4. Adaptive refinement using neural network
        # Create position encoding
        position_encoding = torch.arange(seq_len, device=device).float() / seq_len
        position_encoding = position_encoding.unsqueeze(0).unsqueeze(-1).expand(batch_size, seq_len, 1)
        
        # Domain statistics feature
        domain_stat = (stds.unsqueeze(1) / (means.unsqueeze(1) + 1e-6)).expand(-1, seq_len, 1)
        
        # Combine features
        adaptive_features = torch.cat([
            log_times,
            domain_stat,
            position_encoding
        ], dim=-1)
        
        # Get adaptive adjustments
        adjustments = self.adaptive_net(adaptive_features)
        scale_adjust = torch.sigmoid(adjustments[..., 0:1])  # [0, 1]
        shift_adjust = torch.tanh(adjustments[..., 1:2])  # [-1, 1]
        
        # Apply adaptive adjustments
        normalized = base_normalized * (0.5 + scale_adjust) + shift_adjust * 0.1
        
        return normalized
    
    def denormalize(self, normalized_times: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
        """Convert normalized times back to original scale"""
        log_scales = self.domain_log_scales[domain_ids]
        shifts = self.domain_shifts[domain_ids]
        means = self.domain_time_means[domain_ids]
        stds = self.domain_time_stds[domain_ids]
        
        scales = torch.exp(log_scales)
        
        # Reverse the normalization process (approximate)
        z_normalized = (normalized_times - shifts.unsqueeze(1)) / (scales.unsqueeze(1) + 1e-8)
        log_times = z_normalized * (stds.unsqueeze(1) + 1e-6) + torch.log(means.unsqueeze(1) + 1e-6)
        times = torch.exp(log_times) - 1e-6
        
        return times.clamp(min=1e-8)

# ==================== IMPROVED DOMAIN ADAPTER ====================
class ImprovedDomainAdapter(nn.Module):
    """
    Enhanced domain adapter with:
    - Larger capacity
    - Better initialization
    - Gating mechanism
    """
    
    def __init__(self, hidden_dim: int, adapter_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.adapter_dim = adapter_dim
        
        # Gating mechanism to control adapter influence
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, adapter_dim),
            nn.LayerNorm(adapter_dim),
            nn.Sigmoid()
        )
        
        # Adapter pathway
        self.down_proj = nn.Linear(hidden_dim, adapter_dim)
        self.activation = nn.GELU()
        self.layer_norm = nn.LayerNorm(adapter_dim)
        self.dropout = nn.Dropout(dropout)
        self.up_proj = nn.Linear(adapter_dim, hidden_dim)
        
        # Better initialization for faster adaptation
        nn.init.normal_(self.down_proj.weight, std=0.01)
        nn.init.zeros_(self.down_proj.bias)
        nn.init.normal_(self.up_proj.weight, std=0.01)
        nn.init.zeros_(self.up_proj.bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        # Compute gate values
        gate_values = self.gate(x)
        
        # Adapter transformation
        adapted = self.down_proj(x)
        adapted = self.activation(adapted)
        adapted = self.layer_norm(adapted)
        
        # Apply gating
        adapted = adapted * gate_values
        
        adapted = self.dropout(adapted)
        adapted = self.up_proj(adapted)
        
        # Residual connection with adaptive scaling
        return residual + adapted

# ==================== MASKED RECONSTRUCTION MODULE ====================
class MaskedReconstructionHead(nn.Module):
    """Predicts masked events for pre-training"""
    
    def __init__(self, hidden_dim: int, num_event_types: int):
        super().__init__()
        
        # Time prediction head with uncertainty estimation
        self.time_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2)  # [mean, log_std]
        )
        
        # Type prediction head
        self.type_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_event_types)
        )
        
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        time_params = self.time_predictor(hidden_states)
        time_mean = time_params[..., 0:1]
        time_log_std = time_params[..., 1:2].clamp(min=-5, max=2)  # Stabilize
        
        type_logits = self.type_predictor(hidden_states)
        
        return time_mean, time_log_std, type_logits

# ==================== ENHANCED FOUNDATION SURF MODEL ====================
class EnhancedFoundationSurFModel(nn.Module):
    """
    Enhanced Foundation SurF Model with improved temporal scaling
    """
    
    def __init__(self, 
                 num_event_types: int,
                 num_domains: int,
                 hidden_dim: int = 128,
                 num_heads: int = 8,
                 num_layers: int = 4,
                 adapter_dim: int = 64,
                 dropout: float = 0.1,
                 use_adapters: bool = True):
        super().__init__()
        
        self.num_event_types = num_event_types
        self.num_domains = num_domains
        self.hidden_dim = hidden_dim
        self.use_adapters = use_adapters
        
        # Enhanced temporal scale normalization
        self.scale_normalizer = EnhancedTemporalScaleNormalizer(num_domains, hidden_dim // 2)
        
        # Type embedding
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim, padding_idx=0)
        
        # Enhanced time projection
        self.time_projection = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        self.embedding_norm = nn.LayerNorm(hidden_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        
        # Transformer decoder layers with domain adapters
        self.decoder_layers = nn.ModuleList()
        self.domain_adapters = nn.ModuleList() if use_adapters else None
        
        for _ in range(num_layers):
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True
            )
            self.decoder_layers.append(decoder_layer)
            
            if use_adapters:
                domain_adapters_for_layer = nn.ModuleList([
                    ImprovedDomainAdapter(hidden_dim, adapter_dim, dropout)
                    for _ in range(num_domains)
                ])
                self.domain_adapters.append(domain_adapters_for_layer)
        
        # Time delta encoder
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
        
        # Type predictor
        self.type_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_event_types)
        )
        
        # Masked reconstruction head
        self.reconstruction_head = MaskedReconstructionHead(hidden_dim, num_event_types)
        
        # Mask token
        self.mask_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
    
    def freeze_foundation(self):
        """Freeze all parameters except domain adapters"""
        for name, param in self.named_parameters():
            if 'domain_adapters' not in name and 'gate' not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
    
    def unfreeze_all(self):
        """Unfreeze all parameters"""
        for param in self.parameters():
            param.requires_grad = True
    
    def encode_history(self, event_times: torch.Tensor, event_types: torch.Tensor, 
                      lengths: torch.Tensor, domain_ids: torch.Tensor,
                      mask_positions: Optional[torch.Tensor] = None):
        batch_size, seq_len = event_times.shape
        device = event_times.device
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)
        
        # Apply mask token
        if mask_positions is not None:
            mask_expanded = mask_positions.unsqueeze(-1).expand_as(type_emb)
            mask_token_expanded = self.mask_token.expand(batch_size, seq_len, -1)
            type_emb = torch.where(mask_expanded.bool(), mask_token_expanded, type_emb)
        
        # Compute inter-arrival times
        inter_times = torch.zeros_like(event_times)
        inter_times[:, 1:] = event_times[:, 1:] - event_times[:, :-1]
        inter_times = inter_times.clamp(min=1e-8)
        
        # Enhanced temporal normalization
        normalized_times = self.scale_normalizer(inter_times, domain_ids)
        
        # Project times
        time_features = self.time_projection(normalized_times)
        
        # Combine embeddings
        combined_emb = type_emb + time_features
        input_features = self.embedding_dropout(self.embedding_norm(combined_emb))
        
        # Transformer with adapters
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=device)
        padding_mask = torch.arange(seq_len, device=device)[None, :] >= lengths[:, None]
        
        hidden_states = input_features
        
        for layer_idx, decoder_layer in enumerate(self.decoder_layers):
            # Transformer layer
            hidden_states = decoder_layer(
                tgt=hidden_states,
                memory=hidden_states,
                tgt_mask=causal_mask,
                memory_mask=causal_mask,
                tgt_key_padding_mask=padding_mask,
                memory_key_padding_mask=padding_mask
            )
            
            # Domain adapter
            if self.use_adapters and self.domain_adapters is not None:
                adapted_hidden = []
                for i in range(batch_size):
                    domain_id = domain_ids[i].item()
                    adapter = self.domain_adapters[layer_idx][domain_id]
                    adapted = adapter(hidden_states[i:i+1])
                    adapted_hidden.append(adapted)
                hidden_states = torch.cat(adapted_hidden, dim=0)
        
        return hidden_states, padding_mask, normalized_times
    
    def compute_intensity_with_slope(self, history_encoding: torch.Tensor, 
                                     time_delta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if time_delta.dim() == 2:
            time_delta = time_delta.unsqueeze(-1)
        
        # Stabilized log delta
        log_delta = torch.log(time_delta.clamp(min=1e-8) + 1e-6)
        time_features = self.time_delta_encoder(log_delta)
        
        combined = torch.cat([history_encoding, time_features], dim=-1)
        outputs = self.intensity_net(combined)
        
        log_lambda = outputs[..., 0:1]
        alpha_raw = outputs[..., 1:2]
        
        intensities = torch.exp(log_lambda).clamp(min=1e-8, max=100.0)
        slopes = torch.tanh(alpha_raw) * 2.0
        
        return intensities, slopes
    
    def forward(self, event_times: torch.Tensor, event_types: torch.Tensor, 
                lengths: torch.Tensor, domain_ids: torch.Tensor,
                mask_positions: Optional[torch.Tensor] = None):
        history_encoding, mask, normalized_times = self.encode_history(
            event_times, event_types, lengths, domain_ids, mask_positions
        )
        
        # Time deltas
        batch_size, seq_len = event_times.shape
        time_deltas = torch.zeros_like(event_times)
        time_deltas[:, 1:] = event_times[:, 1:] - event_times[:, :-1]
        time_deltas = time_deltas.clamp(min=1e-8)
        
        intensity, slopes = self.compute_intensity_with_slope(history_encoding, time_deltas)
        type_logits = self.type_predictor(history_encoding)
        
        if mask_positions is not None:
            time_mean, time_log_std, recon_type_logits = self.reconstruction_head(history_encoding)
            reconstruction_outputs = {
                'time_mean': time_mean,
                'time_log_std': time_log_std,
                'type_logits': recon_type_logits,
                'mask_positions': mask_positions
            }
            return intensity, slopes, type_logits, mask, reconstruction_outputs
        
        return intensity, slopes, type_logits, mask

# ==================== DATA LOADER ====================
class MultiDomainTPPDataLoader:
    """Multi-domain data loader"""
    
    def __init__(self, data_dir: str, device: str = 'cpu', random_seed: int = 42):
        self.data_dir = data_dir
        self.device = device
        self.random_seed = random_seed
        self.domains = {}
        self.domain_data = {}
        self.num_event_types_per_domain = {}
        self.max_event_types = 0
        
    def load_domain(self, domain_name: str):
        print(f"Loading {domain_name} domain...")
        
        domain_path = os.path.join(self.data_dir, domain_name)
        train_path = os.path.join(domain_path, 'train.pkl')
        dev_path = os.path.join(domain_path, 'dev.pkl')
        test_path = os.path.join(domain_path, 'test.pkl')
        
        if not all(os.path.exists(p) for p in [train_path, dev_path, test_path]):
            print(f"Warning: {domain_name} data files not found, skipping...")
            return False
        
        load_kwargs = {'encoding': 'latin1'} if domain_name == 'retweet' else {}
        
        try:
            with open(train_path, 'rb') as f:
                train_dict = pickle.load(f, **load_kwargs)
            with open(dev_path, 'rb') as f:
                dev_dict = pickle.load(f, **load_kwargs)
            with open(test_path, 'rb') as f:
                test_dict = pickle.load(f, **load_kwargs)
            
            train_raw = train_dict['train'] if 'train' in train_dict else train_dict['sequences']
            dev_raw = dev_dict['dev'] if 'dev' in dev_dict else dev_dict.get('valid', dev_dict.get('sequences', []))
            test_raw = test_dict['test'] if 'test' in test_dict else test_dict['sequences']
            
            num_types = train_dict.get('dim_process', 
                                      dev_dict.get('dim_process', 
                                                  test_dict.get('dim_process', 10)))
            
            domain_id = len(self.domains)
            self.domains[domain_name] = domain_id
            
            train_seqs = [self._parse_sequence(seq, domain_name) for seq in train_raw]
            dev_seqs = [self._parse_sequence(seq, domain_name) for seq in dev_raw]
            test_seqs = [self._parse_sequence(seq, domain_name) for seq in test_raw]
            
            train_seqs = [s for s in train_seqs if s.length > 1]
            dev_seqs = [s for s in dev_seqs if s.length > 1]
            test_seqs = [s for s in test_seqs if s.length > 1]
            
            self.domain_data[domain_name] = {
                'train': train_seqs,
                'dev': dev_seqs,
                'test': test_seqs
            }
            
            self.num_event_types_per_domain[domain_name] = num_types
            self.max_event_types = max(self.max_event_types, num_types)
            
            print(f"  {domain_name}: Train={len(train_seqs)}, Dev={len(dev_seqs)}, "
                  f"Test={len(test_seqs)}, Types={num_types}")
            
            return True
            
        except Exception as e:
            print(f"Error loading {domain_name}: {e}")
            return False
    
    def _parse_sequence(self, seq_data, domain: str):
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
            
            return EventSequence(events, observation_window=max_time * 1.1, domain=domain)
            
        except Exception as e:
            print(f"Error parsing sequence: {e}")
            return EventSequence([], domain=domain)
    
    def get_combined_data(self, split: str = 'train'):
        combined = []
        for domain_name in self.domain_data:
            combined.extend(self.domain_data[domain_name][split])
        return combined
    
    def get_domain_data(self, domain_name: str, split: str = 'train'):
        return self.domain_data[domain_name][split]
    
    def create_masked_batch(self, sequences, indices, device, mask_prob: float = 0.15):
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None
        
        batch_size = len(batch_sequences)
        max_len = max(seq.length for seq in batch_sequences)
        
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        T_obs = torch.zeros(batch_size, device=device, dtype=torch.float32)
        domain_ids = torch.zeros(batch_size, device=device, dtype=torch.long)
        mask_positions = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        
        for i, seq in enumerate(batch_sequences):
            seq_len = seq.length
            lengths[i] = seq_len
            T_obs[i] = seq.T
            domain_ids[i] = self.domains[seq.domain]
            
            times_tensor = torch.tensor(seq.times, dtype=torch.float32)
            types_tensor = torch.tensor(seq.types, dtype=torch.long)
            
            event_times[i, :seq_len] = times_tensor.to(device)
            event_types[i, :seq_len] = types_tensor.to(device)
            
            # Mask events (not first)
            if seq_len > 1:
                mask_candidates = torch.rand(seq_len - 1) < mask_prob
                mask_positions[i, 1:seq_len] = mask_candidates.float().to(device)
        
        return event_times, event_types, lengths, T_obs, domain_ids, mask_positions
    
    def get_batch(self, sequences, indices, device):
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None
        
        batch_size = len(batch_sequences)
        max_len = max(seq.length for seq in batch_sequences)
        
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        T_obs = torch.zeros(batch_size, device=device, dtype=torch.float32)
        domain_ids = torch.zeros(batch_size, device=device, dtype=torch.long)
        
        for i, seq in enumerate(batch_sequences):
            seq_len = seq.length
            lengths[i] = seq_len
            T_obs[i] = seq.T
            domain_ids[i] = self.domains[seq.domain]
            
            times_tensor = torch.tensor(seq.times, dtype=torch.float32)
            types_tensor = torch.tensor(seq.types, dtype=torch.long)
            
            event_times[i, :seq_len] = times_tensor.to(device)
            event_types[i, :seq_len] = types_tensor.to(device)
        
        return event_times, event_types, lengths, T_obs, domain_ids

# ==================== ENHANCED TRAINING FRAMEWORK ====================
class EnhancedFoundationModelTrainer:
    """Enhanced trainer with detailed tracking and stable loss computation"""
    
    def __init__(self, model, loader: MultiDomainTPPDataLoader, device: str, config: dict):
        self.model = model.to(device)
        self.loader = loader
        self.device = device
        self.config = config
        
        self.use_amp = torch.cuda.is_available() and device != 'cpu'
        self.scaler = amp.GradScaler() if self.use_amp else None
        
        self.results_dir = config['results_dir']
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Enhanced tracking
        self.training_history = {
            'pretrain': {
                'epochs': [],
                'surf_loss': [],
                'recon_loss': [],
                'total_loss': [],
                'learning_rate': [],
                'time_per_epoch': []
            },
            'finetune': {}
        }
        
        self.setup_logging()
        
    def setup_logging(self):
        import logging
        
        log_dir = os.path.join(self.results_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        
        log_file = os.path.join(log_dir, f'training_{time.strftime("%Y%m%d_%H%M%S")}.log')
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        self.logger = logging.getLogger(__name__)
        self.logger.info("="*80)
        self.logger.info("Enhanced Foundation Model Training")
        self.logger.info("="*80)
        self.logger.info(f"Configuration: {json.dumps(self.config, indent=2)}")
        self.logger.info("="*80)
        
        self.metrics_log = os.path.join(log_dir, 'metrics.csv')
        with open(self.metrics_log, 'w') as f:
            f.write("phase,domain,epoch,batch,train_loss,surf_loss,recon_loss,dev_loss,"
                   "dev_accuracy,time_rmse,time_mae,type_accuracy,learning_rate\n")
    
    def log_metrics(self, phase: str, domain: str, epoch: int, batch: int, metrics: dict):
        """Log metrics to CSV"""
        with open(self.metrics_log, 'a') as f:
            f.write(f"{phase},{domain},{epoch},{batch},"
                   f"{metrics.get('train_loss', 'N/A')},"
                   f"{metrics.get('surf_loss', 'N/A')},"
                   f"{metrics.get('recon_loss', 'N/A')},"
                   f"{metrics.get('dev_loss', 'N/A')},"
                   f"{metrics.get('dev_accuracy', 'N/A')},"
                   f"{metrics.get('time_rmse', 'N/A')},"
                   f"{metrics.get('time_mae', 'N/A')},"
                   f"{metrics.get('type_accuracy', 'N/A')},"
                   f"{metrics.get('learning_rate', 'N/A')}\n")
    
    def compute_stabilized_mle_loss(self, intensity, slopes, type_logits, event_times,
                                    event_types, lengths, T_obs):
        """Stabilized MLE loss with better numerical properties"""
        batch_size, max_len = event_times.shape
        device = event_times.device
        epsilon = 1e-8
        
        intensities = intensity.squeeze(-1).clamp(min=epsilon, max=100.0)
        alpha_slopes = slopes.squeeze(-1).clamp(min=-100.0, max=100.0)
        
        # Integral from 0 to t₁
        first_times = event_times[:, 0].clamp(min=epsilon)
        first_lambdas = intensities[:, 0]
        first_alphas = alpha_slopes[:, 0]
        
        first_integral = first_lambdas * first_times + 0.5 * first_alphas * (first_times ** 2)
        first_mask = (lengths > 0).float()
        total_integral = (first_integral * first_mask).sum()
        
        # Intervals
        if max_len > 1:
            inter_times = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=epsilon)
            
            lambda_i_minus_1 = intensities[:, :-1]
            alpha_i_minus_1 = alpha_slopes[:, :-1]
            
            linear_integral = lambda_i_minus_1 * inter_times
            quadratic_integral = 0.5 * alpha_i_minus_1 * (inter_times ** 2)
            integral_term = linear_integral + quadratic_integral
            
            interval_mask = torch.arange(max_len - 1, device=device)[None, :] < (lengths - 1)[:, None]
            total_integral = total_integral + (integral_term * interval_mask.float()).sum()
        
        # Survival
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
        log_likelihood = (torch.log(intensities + epsilon) * event_mask.float()).sum()
        
        # Type loss
        type_loss = 0.0
        num_type_events = 0
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len > 1:
                targets = event_types[i, 1:seq_len] - 1
                logits = type_logits[i, :seq_len-1]
                
                valid_mask = (targets >= 0) & (targets < self.model.num_event_types)
                if valid_mask.any():
                    type_loss += F.cross_entropy(logits[valid_mask], targets[valid_mask], reduction='sum')
                    num_type_events += valid_mask.sum().item()
        
        if num_type_events > 0:
            type_loss = type_loss / num_type_events
        
        num_events = event_mask.sum().item()
        time_nll = (total_integral + survival_term - log_likelihood) / max(num_events, 1)
        
        total_loss = time_nll + self.config.get('type_weight', 0.5) * type_loss
        
        return total_loss, time_nll, type_loss
    
    def compute_stabilized_matching_loss(self, intensity, slopes, type_logits, event_times,
                                    event_types, lengths, T_obs):
        """
        Stabilized matching loss with direct integrated intensity formulation.
        L = sum (Δz_i - 1)^2 + (Δz_survival)^2
        where Δz_i = λ_{i-1}*τ_i + 0.5*α_{i-1}*τ_i^2
        """
        batch_size, max_len = event_times.shape
        device = event_times.device
        epsilon = 1e-6
        
        # Clamp intensities and slopes for numerical stability
        intensities = intensity.squeeze(-1).clamp(min=epsilon, max=100.0)
        alpha_slopes = slopes.squeeze(-1).clamp(min=-5.0, max=5.0)
        
        # --- 1. Interval Loss (for i=2 to N) ---
        interval_loss = torch.tensor(0.0, device=device)
        if max_len > 1:
            # Compute inter-arrival times
            inter_times = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=epsilon)
            
            # Get intensity and slope from previous event
            lambda_i_minus_1 = intensities[:, :-1]
            alpha_i_minus_1 = alpha_slopes[:, :-1]
            
            # Compute integrated intensity: Δz_i = λ_{i-1}*τ_i + 0.5*α_{i-1}*τ_i²
            integrated_intensity = lambda_i_minus_1 * inter_times + 0.5 * alpha_i_minus_1 * inter_times**2
            
            # Direct squared error: (Δz_i - 1)²
            # Target is 1 because Δz_i should be exponential(1) with E[Δz_i] = 1
            squared_error = (integrated_intensity - 1.0) ** 2
            
            # Mask for valid intervals
            interval_mask = torch.arange(max_len - 1, device=device)[None, :] < (lengths - 1)[:, None]
            interval_loss = (squared_error * interval_mask.float()).sum()
        
        # --- 2. Survival Loss (from t_N to T) ---
        last_event_idx = (lengths - 1).clamp(min=0)
        last_times = torch.gather(event_times, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_lambdas = torch.gather(intensities, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_alphas = torch.gather(alpha_slopes, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        
        # Compute survival period duration
        survival_time = (T_obs - last_times).clamp(min=0.0)
        
        # Compute integrated intensity in survival period: Δz_surv = λ_N*(T-t_N) + 0.5*α_N*(T-t_N)²
        survival_integrated_intensity = last_lambdas * survival_time + 0.5 * last_alphas * survival_time**2
        
        # Loss: (Δz_surv)² (target is 0 since no events should occur)
        survival_loss = (survival_integrated_intensity ** 2).sum()
        
        # --- 3. Type Prediction Loss ---
        type_loss = torch.tensor(0.0, device=device)
        num_type_events = 0
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len > 1:
                targets = event_types[i, 1:seq_len] - 1
                logits = type_logits[i, :seq_len-1]
                
                valid_mask = (targets >= 0) & (targets < self.model.num_event_types)
                if valid_mask.any():
                    type_loss += F.cross_entropy(logits[valid_mask], targets[valid_mask], reduction='sum')
                    num_type_events += valid_mask.sum().item()
        
        if num_type_events > 0:
            type_loss = type_loss / num_type_events
        
        # --- 4. Combine and Normalize ---
        # Normalize time loss by number of intervals
        num_intervals = (lengths - 1).clamp(min=0).sum().item() + batch_size  # inter-event + survival
        time_loss = (interval_loss + survival_loss) / max(num_intervals, 1)
        
        # Combined loss
        total_loss = time_loss + self.config.get('type_weight', 0.5) * type_loss
        
        return total_loss, time_loss, type_loss
    def compute_masked_reconstruction_loss(self, model_outputs, event_times, event_types, mask_positions):
        """Reconstruction loss for pre-training"""
        time_mean = model_outputs['time_mean']
        time_log_std = model_outputs['time_log_std']
        type_logits = model_outputs['type_logits']
        
        batch_size, seq_len = event_times.shape
        epsilon = 1e-8
        
        total_loss = 0.0
        num_masked = 0
        
        for i in range(batch_size):
            masked_positions = mask_positions[i].bool()
            
            if masked_positions.any():
                # Time reconstruction
                masked_times = event_times[i][masked_positions].clamp(min=epsilon)
                pred_mean = time_mean[i][masked_positions].squeeze()
                pred_log_std = time_log_std[i][masked_positions].squeeze()
                
                # Gaussian NLL
                time_loss = 0.5 * (
                    pred_log_std + 
                    ((torch.log(masked_times + epsilon) - pred_mean) ** 2) / 
                    (2 * torch.exp(2 * pred_log_std) + epsilon)
                )
                
                # Type reconstruction
                masked_types = event_types[i][masked_positions] - 1
                pred_logits = type_logits[i][masked_positions]
                
                valid_mask = (masked_types >= 0) & (masked_types < self.model.num_event_types)
                if valid_mask.any():
                    type_loss = F.cross_entropy(
                        pred_logits[valid_mask], 
                        masked_types[valid_mask],
                        reduction='sum'
                    )
                    
                    total_loss += time_loss.sum() + type_loss
                    num_masked += valid_mask.sum().item()
        
        return total_loss / max(num_masked, 1)
    
    def pretrain_epoch(self, batch_size: int, mask_prob: float = 0.15):
        """Pre-training epoch"""
        self.model.train()
        
        combined_data = self.loader.get_combined_data('train')
        indices = np.random.permutation(len(combined_data))
        
        total_surf_loss = 0.0
        total_recon_loss = 0.0
        total_combined_loss = 0.0
        num_batches = 0
        
        loss_type = self.config.get('loss_type', 'mle')
        
        for i in range(0, len(combined_data), batch_size):
            batch_indices = indices[i:i+batch_size]
            
            batch_data = self.loader.create_masked_batch(
                combined_data, batch_indices, self.device, mask_prob
            )
            
            if batch_data is None:
                continue
            
            event_times, event_types, lengths, T_obs, domain_ids, mask_positions = batch_data
            
            self.optimizer.zero_grad(set_to_none=True)
            
            # Forward
            intensity, slopes, type_logits, padding_mask, recon_outputs = self.model(
                event_times, event_types, lengths, domain_ids, mask_positions
            )
            
            # Compute losses
            if loss_type == 'matching':
                surf_loss, time_loss, type_loss = self.compute_stabilized_matching_loss(
                    intensity, slopes, type_logits, event_times, event_types, lengths, T_obs
                )
            else:
                surf_loss, time_loss, type_loss = self.compute_stabilized_mle_loss(
                    intensity, slopes, type_logits, event_times, event_types, lengths, T_obs
                )
            
            recon_loss = self.compute_masked_reconstruction_loss(
                recon_outputs, event_times, event_types, mask_positions
            )
            
            recon_weight = self.config.get('reconstruction_weight', 1.0)
            total_loss = surf_loss + recon_weight * recon_loss
            
            # Check for NaN
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                self.logger.warning(f"NaN/Inf loss detected in batch {num_batches}, skipping")
                continue
            
            # Backward
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_surf_loss += surf_loss.item()
            total_recon_loss += recon_loss.item()
            total_combined_loss += total_loss.item()
            num_batches += 1
            
            # Log batch metrics
            if num_batches % 50 == 0:
                self.log_metrics('pretrain', 'all_domains', -1, num_batches, {
                    'train_loss': total_loss.item(),
                    'surf_loss': surf_loss.item(),
                    'recon_loss': recon_loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
        
        avg_surf = total_surf_loss / max(num_batches, 1)
        avg_recon = total_recon_loss / max(num_batches, 1)
        avg_total = total_combined_loss / max(num_batches, 1)
        
        return avg_surf, avg_recon, avg_total
    
    def finetune_epoch(self, domain_name: str, batch_size: int):
        """Fine-tuning epoch"""
        self.model.train()
        
        domain_data = self.loader.get_domain_data(domain_name, 'train')
        indices = np.random.permutation(len(domain_data))
        
        total_loss = 0.0
        total_time_loss = 0.0
        total_type_loss = 0.0
        num_batches = 0
        
        loss_type = self.config.get('loss_type', 'mle')
        
        for i in range(0, len(domain_data), batch_size):
            batch_indices = indices[i:i+batch_size]
            
            batch_data = self.loader.get_batch(domain_data, batch_indices, self.device)
            
            if batch_data is None:
                continue
            
            event_times, event_types, lengths, T_obs, domain_ids = batch_data
            
            self.optimizer.zero_grad(set_to_none=True)
            
            # Forward
            intensity, slopes, type_logits, padding_mask = self.model(
                event_times, event_types, lengths, domain_ids
            )
            
            # Compute loss
            if loss_type == 'matching':
                loss, time_loss, type_loss = self.compute_stabilized_matching_loss(
                    intensity, slopes, type_logits, event_times, event_types, lengths, T_obs
                )
            else:
                loss, time_loss, type_loss = self.compute_stabilized_mle_loss(
                    intensity, slopes, type_logits, event_times, event_types, lengths, T_obs
                )
            
            if torch.isnan(loss) or torch.isinf(loss):
                self.logger.warning(f"NaN/Inf loss in fine-tuning batch {num_batches}, skipping")
                continue
            
            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            total_time_loss += time_loss.item()
            total_type_loss += type_loss.item()
            num_batches += 1
            
            # Log batch metrics
            if num_batches % 20 == 0:
                self.log_metrics('finetune', domain_name, -1, num_batches, {
                    'train_loss': loss.item(),
                    'surf_loss': time_loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
        
        return total_loss / max(num_batches, 1)
    
    def evaluate_domain(self, domain_name: str, split: str = 'test', batch_size: int = 32):
        """Comprehensive evaluation"""
        self.model.eval()
        
        domain_data = self.loader.get_domain_data(domain_name, split)
        
        total_loss = 0.0
        all_true_types, all_pred_types = [], []
        all_true_times, all_pred_times = [], []
        num_batches = 0
        
        loss_type = self.config.get('loss_type', 'mle')
        
        with torch.no_grad():
            for i in range(0, len(domain_data), batch_size):
                batch_indices = list(range(i, min(i + batch_size, len(domain_data))))
                
                batch_data = self.loader.get_batch(domain_data, batch_indices, self.device)
                
                if batch_data is None:
                    continue
                
                event_times, event_types, lengths, T_obs, domain_ids = batch_data
                
                intensity, slopes, type_logits, padding_mask = self.model(
                    event_times, event_types, lengths, domain_ids
                )
                
                # Compute loss
                if loss_type == 'matching':
                    loss, _, _ = self.compute_stabilized_matching_loss(
                        intensity, slopes, type_logits, event_times, event_types, lengths, T_obs
                    )
                else:
                    loss, _, _ = self.compute_stabilized_mle_loss(
                        intensity, slopes, type_logits, event_times, event_types, lengths, T_obs
                    )
                
                if not (torch.isnan(loss) or torch.isinf(loss)):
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
            'num_predictions': len(all_true_times)
        }
    
    def pretrain(self, num_epochs: int, batch_size: int, learning_rate: float):
        """Multi-domain pre-training with detailed tracking"""
        self.logger.info("\n" + "="*80)
        self.logger.info("PHASE 1: MULTI-DOMAIN PRE-TRAINING")
        self.logger.info("="*80)
        
        self.model.unfreeze_all()
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=learning_rate,
            weight_decay=self.config.get('weight_decay', 1e-4)
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2
        )
        
        best_loss = float('inf')
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            surf_loss, recon_loss, total_loss = self.pretrain_epoch(batch_size, self.config.get('mask_prob', 0.15))
            
            self.scheduler.step()
            epoch_time = time.time() - epoch_start
            
            # Track history
            self.training_history['pretrain']['epochs'].append(epoch)
            self.training_history['pretrain']['surf_loss'].append(surf_loss)
            self.training_history['pretrain']['recon_loss'].append(recon_loss)
            self.training_history['pretrain']['total_loss'].append(total_loss)
            self.training_history['pretrain']['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            self.training_history['pretrain']['time_per_epoch'].append(epoch_time)
            
            # Log
            self.log_metrics('pretrain', 'all_domains', epoch, -1, {
                'train_loss': total_loss,
                'surf_loss': surf_loss,
                'recon_loss': recon_loss,
                'learning_rate': self.optimizer.param_groups[0]['lr']
            })
            
            if total_loss < best_loss:
                best_loss = total_loss
                torch.save(self.model.state_dict(),
                          os.path.join(self.results_dir, 'pretrained_foundation.pth'))
                self.logger.info(f"  → Epoch {epoch}: New best (loss: {best_loss:.6f})")
            
            if epoch % 5 == 0:
                self.logger.info(
                    f"Epoch {epoch:3d}/{num_epochs} | "
                    f"SurF: {surf_loss:.6f} | Recon: {recon_loss:.6f} | "
                    f"Total: {total_loss:.6f} | Time: {epoch_time:.2f}s | "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
                )
        
        self.logger.info(f"\nPre-training completed. Best loss: {best_loss:.6f}")
        
        # Save history
        with open(os.path.join(self.results_dir, 'pretrain_history.json'), 'w') as f:
            json.dump(self.training_history['pretrain'], f, indent=2)
        
        return self.training_history['pretrain']
    
    def finetune_on_domain(self, domain_name: str, num_epochs: int, batch_size: int,
                          learning_rate: float, freeze_foundation: bool = True):
        """Fine-tune with comprehensive tracking"""
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"PHASE 2: FINE-TUNING ON {domain_name.upper()}")
        self.logger.info(f"{'='*80}")
        
        # Load pre-trained
        pretrain_path = os.path.join(self.results_dir, 'pretrained_foundation.pth')
        if os.path.exists(pretrain_path):
            self.model.load_state_dict(torch.load(pretrain_path, map_location=self.device))
            self.logger.info("✓ Loaded pre-trained foundation model")
        
        # Freeze/unfreeze
        if freeze_foundation:
            self.model.freeze_foundation()
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.model.parameters())
            self.logger.info(f"✓ Training adapters only: {trainable:,}/{total:,} ({trainable/total*100:.2f}%)")
        else:
            self.model.unfreeze_all()
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.logger.info(f"✓ Training all parameters: {trainable:,}")
        
        # Optimizer
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(trainable_params, lr=learning_rate,
                                    weight_decay=self.config.get('weight_decay', 1e-4))
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=5, T_mult=2)
        
        # Initialize domain history
        self.training_history['finetune'][domain_name] = {
            'epochs': [],
            'train_loss': [],
            'dev_loss': [],
            'dev_accuracy': [],
            'dev_time_rmse': [],
            'dev_time_mae': [],
            'learning_rate': [],
            'time_per_epoch': []
        }
        
        best_dev_loss = float('inf')
        patience_counter = 0
        patience = 10
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            train_loss = self.finetune_epoch(domain_name, batch_size)
            self.scheduler.step()
            
            # Evaluate
            dev_metrics = self.evaluate_domain(domain_name, 'dev', batch_size)
            epoch_time = time.time() - epoch_start
            
            # Track
            hist = self.training_history['finetune'][domain_name]
            hist['epochs'].append(epoch)
            hist['train_loss'].append(train_loss)
            hist['dev_loss'].append(dev_metrics['loss'])
            hist['dev_accuracy'].append(dev_metrics['type_accuracy'])
            hist['dev_time_rmse'].append(dev_metrics['time_rmse'])
            hist['dev_time_mae'].append(dev_metrics['time_mae'])
            hist['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            hist['time_per_epoch'].append(epoch_time)
            
            # Log
            self.log_metrics('finetune', domain_name, epoch, -1, {
                'train_loss': train_loss,
                'dev_loss': dev_metrics['loss'],
                'dev_accuracy': dev_metrics['type_accuracy'],
                'time_rmse': dev_metrics['time_rmse'],
                'time_mae': dev_metrics['time_mae'],
                'learning_rate': self.optimizer.param_groups[0]['lr']
            })
            
            # Save best
            if dev_metrics['loss'] < best_dev_loss:
                best_dev_loss = dev_metrics['loss']
                patience_counter = 0
                torch.save(self.model.state_dict(),
                          os.path.join(self.results_dir, f'finetuned_{domain_name}.pth'))
                self.logger.info(f"  → Epoch {epoch}: New best (dev loss: {best_dev_loss:.6f})")
            else:
                patience_counter += 1
            
            if epoch % 5 == 0 or epoch == num_epochs - 1:
                self.logger.info(
                    f"Epoch {epoch:3d}/{num_epochs} | Train: {train_loss:.6f} | "
                    f"Dev: {dev_metrics['loss']:.6f} | Acc: {dev_metrics['type_accuracy']:.4f} | "
                    f"RMSE: {dev_metrics['time_rmse']:.4f} | Time: {epoch_time:.2f}s"
                )
            
            if patience_counter >= patience:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        self.logger.info(f"\nFine-tuning completed. Best dev loss: {best_dev_loss:.6f}")
        
        return self.training_history['finetune'][domain_name]

# Rest of the code (visualization, experiment runner, main) remains the same...
# Due to length constraints, I'll provide the key additions

def run_enhanced_experiment(config: dict):
    """Run enhanced foundation model experiment"""
    
    print("\n" + "="*80)
    print("ENHANCED SURF FOUNDATION MODEL EXPERIMENT")
    print("="*80)
    
    # Initialize
    loader = MultiDomainTPPDataLoader(config['data_dir'], config['device'], config['random_seed'])
    
    # Load domains
    loaded_domains = []
    for domain_name in config['domains']:
        if loader.load_domain(domain_name):
            loaded_domains.append(domain_name)
    
    print(f"\nLoaded {len(loaded_domains)} domains: {', '.join(loaded_domains)}")
    
    # Initialize enhanced model
    model = EnhancedFoundationSurFModel(
        num_event_types=loader.max_event_types,
        num_domains=len(loader.domains),
        hidden_dim=config['hidden_dim'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        adapter_dim=config['adapter_dim'],
        dropout=config['dropout'],
        use_adapters=config['use_adapters']
    )
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize trainer
    trainer = EnhancedFoundationModelTrainer(model, loader, config['device'], config)
    
    # Pre-train
    if config.get('do_pretrain', True):
        trainer.pretrain(config['pretrain_epochs'], config['batch_size'], config['pretrain_lr'])
    
    # Evaluate baseline
    pretrain_baseline_results = {}
    pretrain_path = os.path.join(config['results_dir'], 'pretrained_foundation.pth')
    
    if os.path.exists(pretrain_path):
        model.load_state_dict(torch.load(pretrain_path, map_location=config['device']))
        
        print("\n" + "="*80)
        print("BASELINE EVALUATION (Pre-trained Only)")
        print("="*80)
        
        for domain_name in loaded_domains:
            baseline = trainer.evaluate_domain(domain_name, 'test', config['batch_size'])
            pretrain_baseline_results[domain_name] = baseline
            print(f"{domain_name:>15}: RMSE={baseline['time_rmse']:.6f}, "
                  f"MAE={baseline['time_mae']:.6f}, Acc={baseline['type_accuracy']:.4f}")
    
    # Fine-tune on each domain
    all_results = {}
    
    for domain_name in loaded_domains:
        # Fine-tune
        trainer.finetune_on_domain(
            domain_name,
            config['finetune_epochs'],
            config['batch_size'],
            config['finetune_lr'],
            config['freeze_foundation']
        )
        
        # Load best and test
        finetuned_path = os.path.join(config['results_dir'], f'finetuned_{domain_name}.pth')
        if os.path.exists(finetuned_path):
            model.load_state_dict(torch.load(finetuned_path, map_location=config['device']))
        
        test_metrics = trainer.evaluate_domain(domain_name, 'test', config['batch_size'])
        
        # Calculate improvement
        if domain_name in pretrain_baseline_results:
            baseline = pretrain_baseline_results[domain_name]
            rmse_imp = ((baseline['time_rmse'] - test_metrics['time_rmse']) / baseline['time_rmse']) * 100
            acc_imp = ((test_metrics['type_accuracy'] - baseline['type_accuracy']) / baseline['type_accuracy']) * 100
            
            print(f"\n{domain_name.upper()} RESULTS:")
            print(f"  Baseline RMSE: {baseline['time_rmse']:.6f} → Fine-tuned: {test_metrics['time_rmse']:.6f} ({rmse_imp:+.2f}%)")
            print(f"  Baseline Acc:  {baseline['type_accuracy']:.4f} → Fine-tuned: {test_metrics['type_accuracy']:.4f} ({acc_imp:+.2f}%)")
        
        all_results[domain_name] = {
            'baseline_metrics': pretrain_baseline_results.get(domain_name, {}),
            'finetune_history': trainer.training_history['finetune'][domain_name],
            'test_metrics': test_metrics
        }
    
    # Save results
    results_file = os.path.join(config['results_dir'], 'enhanced_results.json')
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\n✓ Results saved to: {results_file}")
    
    return all_results

def main():
    parser = argparse.ArgumentParser(description='Enhanced SurF Foundation Model')
    
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--results_dir', type=str, default='./enhanced_surf_results')
    parser.add_argument('--domains', type=str, nargs='+', 
                       default=['taxi', 'amazon', 'stackoverflow', 'taobao'])
    
    parser.add_argument('--pretrain_epochs', type=int, default=50)
    parser.add_argument('--pretrain_lr', type=float, default=1e-3)
    parser.add_argument('--finetune_epochs', type=int, default=30)
    parser.add_argument('--finetune_lr', type=float, default=5e-4)
    parser.add_argument('--freeze_foundation', action='store_true')
    parser.add_argument('--loss_type', type=str, default='mle', choices=['mle', 'matching'])
    
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--adapter_dim', type=int, default=64)
    parser.add_argument('--use_adapters', action='store_true', default=True)
    
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--type_weight', type=float, default=0.5)
    parser.add_argument('--mask_prob', type=float, default=0.15)
    parser.add_argument('--reconstruction_weight', type=float, default=1.0)
    
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--no_pretrain', action='store_true')
    
    args = parser.parse_args()
    
    # Set seeds
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    
    # Build config
    config = vars(args)
    config['do_pretrain'] = not args.no_pretrain
    
    os.makedirs(config['results_dir'], exist_ok=True)
    
    with open(os.path.join(config['results_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Run
    results = run_enhanced_experiment(config)
    
    print("\n✓ Enhanced foundation model experiment completed!")

if __name__ == "__main__":
    main()