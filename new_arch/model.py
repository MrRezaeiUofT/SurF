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
import hydra
from data import EventSequence

warnings.filterwarnings('ignore')

class SurFModel(nn.Module):
    def __init__(self, 
                 num_types: int, 
                 time_embedding_dim: int,
                 type_embedding_dim: int,
                 pred_net_hidden_dim: int,
                 transformer_ff_dim: int,
                 transformer_layers: int = 6,
                 transformer_heads: int = 8,
                 dropout: float = 0.1,
                 epsilon: float = 1e-4):
        super(SurFModel, self).__init__()
        self.epsilon = epsilon

        # Learnable time normalization parameters
        self.register_buffer('abs_time_mean', torch.tensor(0.0))
        self.register_buffer('abs_time_std', torch.tensor(1.0))
        self.register_buffer('inter_time_mean', torch.tensor(0.0))
        self.register_buffer('inter_time_std', torch.tensor(1.0))
        
        # Type embedding

        self.type_embedding = nn.Embedding(num_types, type_embedding_dim)

        # Absolute time embedding
        self.absolute_time_embedding = nn.Sequential(
            nn.Linear(1, time_embedding_dim),
            nn.LayerNorm(time_embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.LayerNorm(time_embedding_dim)
        )

        d_time = time_embedding_dim // 2
        self.dtime = d_time
        self.inter_time_embedding = nn.Sequential(
            nn.Linear(1, d_time * 2),
            nn.LayerNorm(d_time * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_time * 2, d_time),
            nn.LayerNorm(d_time),
            nn.GELU(),
            nn.Linear(d_time, d_time)
        )

        # Transformer Encoder Layers

        d_model = time_embedding_dim + type_embedding_dim + d_time
        self.d_model = d_model

        transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=transformer_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            transformer_encoder_layer, num_layers=transformer_layers
        )

        # Type predictor

        self.type_net = nn.Sequential(
            nn.Linear(d_model, pred_net_hidden_dim),
            nn.LayerNorm(pred_net_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(pred_net_hidden_dim, type_embedding_dim)
        )

        # self.type_net = nn.Sequential(
        #     nn.Linear(hidden_dim, hidden_dim * 2),
        #     nn.LayerNorm(hidden_dim * 2),
        #     nn.GELU(),
        #     nn.Dropout(transformer_dropout),
        #     nn.Linear(hidden_dim * 2, hidden_dim),
        #     nn.LayerNorm(hidden_dim),
        #     nn.GELU(),
        #     nn.Linear(hidden_dim, hidden_dim)
        # )

       # Intensity network
        self.intensity_net = nn.Sequential(
            nn.Linear(d_model, pred_net_hidden_dim * 2),
            nn.LayerNorm(pred_net_hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pred_net_hidden_dim * 2, pred_net_hidden_dim),
            nn.LayerNorm(pred_net_hidden_dim),
            nn.GELU(),
            nn.Linear(pred_net_hidden_dim, 1)
        )

# 0, t1, ..., tN
# lambda1: 0
# lambda2: 0, t1
# lambda_n: 0, t1, .., tN-1
# lambdan+1: 0, t1, .., tN -> slope
# lambdas: t1, .., tN, lambdan+1 (slope at tN)
# tN and T slope

    def set_time_statistics(self, abs_times: torch.Tensor, inter_times: torch.Tensor):
        """Call this once on training data before training"""
        # Use log-transform then compute stats
        log_abs = torch.log1p(abs_times)
        log_inter = torch.log1p(inter_times)
        
        self.abs_time_mean = log_abs.mean()
        self.abs_time_std = log_abs.std() + 1e-8
        self.inter_time_mean = log_inter.mean()
        self.inter_time_std = log_inter.std() + 1e-8
    
    def normalize_times(self, abs_time_seq, inter_time_seq):
        # Log transform
        abs_time_seq = torch.log1p(abs_time_seq)
        inter_time_seq = torch.log1p(inter_time_seq)
        
        # Standardize to mean=0, std=1
        abs_time_seq = (abs_time_seq - self.abs_time_mean) / self.abs_time_std
        inter_time_seq = (inter_time_seq - self.inter_time_mean) / self.inter_time_std
        
        return abs_time_seq, inter_time_seq

    def forward(self, 
                abs_time_seq: torch.Tensor, 
                inter_time_seq: torch.Tensor,
                type_seq: torch.Tensor, 
                causal_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None,
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the SurFModel.

        Args:
            type_seq (torch.Tensor): Tensor of shape (batch_size, seq_len) containing type indices.
            abs_time_seq (torch.Tensor): Tensor of shape (batch_size, seq_len, 1) containing absolute times.
            inter_time_seq (torch.Tensor): Tensor of shape (batch_size, seq_len, 1) containing inter-event times.
            attention_mask (Optional[torch.Tensor]): Optional attention mask for transformer.
            causal_mask (Optional[torch.Tensor]): Optional causal mask for transformer.
            eos_mask (Optional[torch.Tensor]): Optional end-of-sequence mask for transformer.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Type logits and intensity predictions.
        """
        # print("In forward pass of SurFModel. Shapes:")
        # print(f"abs_time_seq: {abs_time_seq.shape}")
        # print(f"inter_time_seq: {inter_time_seq.shape}")
        # print(f"type_seq: {type_seq.shape}")
        # print(f"attention_mask: {attention_mask.shape if attention_mask is not None else 'None'}")
        # print(f"causal_mask: {causal_mask.shape if causal_mask is not None else 'None'}")
        # print(f"eos_mask: {eos_mask.shape if eos_mask is not None else 'None'}")


        abs_time_seq, inter_time_seq = self.normalize_times(abs_time_seq, inter_time_seq)
        # Type embedding
        type_emb = self.type_embedding(type_seq) # (batch_size, seq_len, type_embedding_dim)

        # Absolute time embedding
        abs_time_emb = self.absolute_time_embedding(abs_time_seq) # (batch_size, seq_len, time_embedding_dim)

        # Inter-event time embedding
        inter_time_emb = self.inter_time_embedding(inter_time_seq) # (batch_size, seq_len, d_time)

        # Combine embeddings
        history_input = torch.concat([type_emb, abs_time_emb, inter_time_emb], dim=-1) # (batch_size, seq_len, d_model)
                                                                                        # where d_model = type_embedding_dim + time_embedding_dim + d_time

        # Transformer encoding

        x = self.transformer_encoder(history_input, src_key_padding_mask=src_key_padding_mask, mask=causal_mask) # (batch_size, seq_len, d_model)

        # Type prediction
        type_logits = self.type_net(x) # (batch_size, seq_len, type_embedding_dim)

        # Intensity prediction
        intensity_preds = self.intensity_net(x) # (batch_size, seq_len, 1)

        return type_logits, intensity_preds
    
    def unfreeze_all(self):
        """Unfreeze all parameters"""
        for param in self.parameters():
            param.requires_grad = True


    @torch.no_grad()
    def forecast_sequence(self, context_seqs: List[EventSequence], forecast_horizon: int) -> List[EventSequence]:
        # Assumption: All context sequences have the same length and are from the same domain
        self.eval()
        device = next(self.parameters()).device

        history_times = torch.tensor([list(context_seq.times) for context_seq in context_seqs]).to(device)
        history_types = torch.tensor([list(context_seq.types) for context_seq in context_seqs]).to(device)

        batch_size, seq_len = history_times.shape

        time_deltas = torch.tensor([list(context_seq.inter_times) for context_seq in context_seqs]).to(device)
        # time_deltas = torch.zeros_like(history_times).to(device)
        # time_deltas[:, 1:] = torch.abs(history_times[:, 1:] - history_times[:, :-1])
        
        events = [[] for _ in range(batch_size)]
        event_idx = 1
        
        for i in range(forecast_horizon):
            times_tensor = torch.tensor(history_times, dtype=torch.float32, device=device)
            types_tensor = torch.tensor(history_types, dtype=torch.long, device=device)
            time_deltas_tensor = torch.tensor(time_deltas, dtype=torch.float32, device=device)
            causal_mask = torch.triu(torch.ones((times_tensor.shape[1], times_tensor.shape[1]), device=device), diagonal=1).bool()
            type_outputs, lambdas = self.forward(
                abs_time_seq=times_tensor.unsqueeze(-1),
                inter_time_seq=time_deltas_tensor.unsqueeze(-1),
                type_seq=types_tensor,
                causal_mask=causal_mask,
                src_key_padding_mask=None
            )

            all_type_embeddings = self.type_embedding.weight
        
            # compute dot product between outputs and all_type_embeddings for every combination
            type_logits = torch.bmm(type_outputs, all_type_embeddings.transpose(0, 1).unsqueeze(0).expand(batch_size, -1, -1))
            next_types = type_logits.argmax(dim=-1)[:, -1:]  # (batch_size,)

            lambdas = lambdas.squeeze(-1).clamp(min=self.epsilon)  # (batch_size, max_len)

            lambda_sum = torch.clamp(lambdas[:, 1:] + lambdas[:, :-1], min=self.epsilon)[:, -1:]  # (batch_size, 1)
    
            lambdas = lambdas[:, -1:]  # (batch_size, 1)

            u = torch.rand(lambdas.shape).to(device)
            z = -torch.log(u).to(device)

            inter_times = z / (2 * lambda_sum)
            # inter_times = (lambda_diff * history_times[:, -1:] - z) / lambda_sum

            inter_times = torch.where(inter_times < 0, z / lambdas, inter_times)

            inter_times = torch.clamp(inter_times, self.epsilon, None)

            next_times = history_times[:, -1:] + inter_times # (batch_size, max_len-1)

            # print(next_times.shape, next_types.shape, inter_times.shape, history_times[:, -1].shape)

            for i in range(batch_size):
                events[i].append({
                    'idx_event': event_idx,
                    'type_event': next_types[i].item(),
                    'time_since_start': next_times[i].item(),
                    'time_since_last_event': inter_times[i].item()
                })

            history_times = torch.cat([history_times, next_times.to(device)], dim=1).to(history_times)
            history_types = torch.cat([history_types, torch.tensor(next_types, dtype=torch.long).to(device)], dim=1).to(history_types)
            time_deltas = torch.cat([time_deltas, inter_times.to(device)], dim=1).to(time_deltas)
            event_idx += 1
            print(f"Forecasted event {event_idx-1} / {forecast_horizon}")
        
        event_sequences = [EventSequence(evts) for evts in events]
        
        return event_sequences
    
    def init_weights(self, type='kaiming'):
        """Initialize model weights"""
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                if type == 'kaiming':
                    nn.init.kaiming_normal_(param)
                elif type == 'xavier':
                    nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

            ###############################################################
            
        #     intensity, slopes = self.compute_intensity_with_slope(history_encoding, time_deltas_tensor) # add time deltas
            
        #     lambda_vals = intensity[:, -1, 0]
        #     alpha_vals = slopes[:, -1, 0]

        #     lambda_vals = torch.clamp(lambda_vals, min=1e-8, max=100.0)

        #     u = torch.rand(batch_size).to(device)
        #     z = -torch.log(u).to(device)
        #     # u = np.random.uniform(0, 1, batch_size)
        #     # z = -np.log(u)

        #     alpha_vals_mask = (alpha_vals < 1e-6).bool()
        #     alpha_vals = torch.where(alpha_vals_mask, torch.tensor(1e-6, device=device), alpha_vals)

        #     discriminant = lambda_vals ** 2 + 2 * alpha_vals * z

        #     discriminant_mask = (discriminant < 0).bool()
        #     discriminant = torch.where(discriminant_mask, torch.tensor(0.0, device=device), discriminant)

        #     inter_times = (-lambda_vals + torch.sqrt(discriminant)) / alpha_vals
        #     inter_times = torch.where(inter_times < 0 | discriminant_mask | alpha_vals_mask, z / lambda_vals, inter_times)

        #     inter_times = torch.clamp(inter_times, 1e-6, forecast_horizon)

        #     next_times = history_times[:, -1] + inter_times
            
        #     type_logits = self.type_predictor(history_encoding[:, -1])
        #     type_probs = F.softmax(type_logits, dim=1).cpu().numpy()
        #     # next_type = np.random.choice(self.num_event_types, p=type_probs) + 1

        #     batch_size, num_event_types = type_probs.shape
        #     next_types = np.array([
        #         np.random.choice(num_event_types, p=type_probs[i])
        #         for i in range(batch_size)
        #     ]) + 1
            
        #     for i in range(batch_size):
        #         events[i].append({
        #             'idx_event': event_idx,
        #             'type_event': next_types[i],
        #             'time_since_start': next_times[i].item(),
        #             'time_since_last_event': inter_times[i].item()
        #         })
            
        #     history_times = torch.cat([history_times, next_times.unsqueeze(1).to(device)], dim=1).to(history_times)
        #     history_types = torch.cat([history_types, torch.tensor(next_types, dtype=torch.long).unsqueeze(1).to(device)], dim=1).to(history_types)
        #     time_deltas = torch.cat([time_deltas, inter_times.unsqueeze(1).to(device)], dim=1).to(time_deltas)
        #     event_idx += 1
        #     print(f"Forecasted event {event_idx} / {forecast_horizon}")
        
        # event_sequences = [EventSequence(evts) for evts in events]
        
        # return event_sequences
