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
                 dropout: float = 0.1,):
        super(SurFModel, self).__init__()
        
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

        transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=transformer_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=dropout,
            batch_first=True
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

    def forward(self, 
                abs_time_seq: torch.Tensor, 
                inter_time_seq: torch.Tensor,
                type_seq: torch.Tensor, 
                causal_mask: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                eos_mask: Optional[torch.Tensor] = None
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


        abs_time_seq, inter_time_seq = torch.log1p(abs_time_seq), torch.log1p(inter_time_seq)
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
        x = self.transformer_encoder(history_input, src_key_padding_mask=attention_mask * eos_mask, mask=causal_mask) # (batch_size, seq_len, d_model)

        # Type prediction
        type_logits = self.type_net(x) # (batch_size, seq_len, type_embedding_dim)

        # Intensity prediction
        intensity_preds = self.intensity_net(x) # (batch_size, seq_len, 2)

        return type_logits, intensity_preds
    
    def unfreeze_all(self):
        """Unfreeze all parameters"""
        for param in self.parameters():
            param.requires_grad = True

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
    

    # @torch.no_grad()
    # def forecast_sequence(self, context_seqs: List[EventSequence], forecast_horizon: int,
    #                      domain_ids: torch.Tensor) -> List[EventSequence]:
    #     # Assumption: All context sequences have the same length and are from the same domain
        
    #     self.eval()
    #     device = next(self.parameters()).device

    #     history_times = torch.tensor([list(context_seq.times) for context_seq in context_seqs]).to(device)
    #     history_types = torch.tensor([list(context_seq.types) for context_seq in context_seqs]).to(device)

    #     batch_size, seq_len = history_times.shape

    #     time_deltas = torch.zeros_like(history_times).to(device)
    #     time_deltas[:, 1:] = history_times[:, 1:] - history_times[:, :-1]
        
    #     events = [[] for _ in range(batch_size)]
    #     event_idx = 1
        
    #     for i in range(forecast_horizon):
    #         times_tensor = torch.tensor(history_times, dtype=torch.float32, device=device)
    #         types_tensor = torch.tensor(history_types, dtype=torch.long, device=device)
    #         lengths_tensor = seq_len * torch.ones(batch_size, dtype=torch.long, device=device)
    #         time_deltas_tensor = torch.tensor(time_deltas, dtype=torch.float32, device=device)
            
    #         history_encoding, _, _ = self.encode_history( # it's expecting domain_ids instead of domain_name
    #             times_tensor, types_tensor, lengths_tensor,
    #             domain_ids=domain_ids.to(device)
    #         )
            
    #         intensity, slopes = self.compute_intensity_with_slope(history_encoding, time_deltas_tensor) # add time deltas
            
    #         lambda_vals = intensity[:, -1, 0]
    #         alpha_vals = slopes[:, -1, 0]

    #         lambda_vals = torch.clamp(lambda_vals, min=1e-8, max=100.0)

    #         u = torch.rand(batch_size).to(device)
    #         z = -torch.log(u).to(device)
    #         # u = np.random.uniform(0, 1, batch_size)
    #         # z = -np.log(u)

    #         alpha_vals_mask = (alpha_vals < 1e-6).bool()
    #         alpha_vals = torch.where(alpha_vals_mask, torch.tensor(1e-6, device=device), alpha_vals)

    #         discriminant = lambda_vals ** 2 + 2 * alpha_vals * z

    #         discriminant_mask = (discriminant < 0).bool()
    #         discriminant = torch.where(discriminant_mask, torch.tensor(0.0, device=device), discriminant)

    #         inter_times = (-lambda_vals + torch.sqrt(discriminant)) / alpha_vals
    #         inter_times = torch.where(inter_times < 0 | discriminant_mask | alpha_vals_mask, z / lambda_vals, inter_times)

    #         inter_times = torch.clamp(inter_times, 1e-6, forecast_horizon)

    #         next_times = history_times[:, -1] + inter_times
            
    #         type_logits = self.type_predictor(history_encoding[:, -1])
    #         type_probs = F.softmax(type_logits, dim=1).cpu().numpy()
    #         # next_type = np.random.choice(self.num_event_types, p=type_probs) + 1

    #         batch_size, num_event_types = type_probs.shape
    #         next_types = np.array([
    #             np.random.choice(num_event_types, p=type_probs[i])
    #             for i in range(batch_size)
    #         ]) + 1
            
    #         for i in range(batch_size):
    #             events[i].append({
    #                 'idx_event': event_idx,
    #                 'type_event': next_types[i],
    #                 'time_since_start': next_times[i].item(),
    #                 'time_since_last_event': inter_times[i].item()
    #             })
            
    #         history_times = torch.cat([history_times, next_times.unsqueeze(1).to(device)], dim=1).to(history_times)
    #         history_types = torch.cat([history_types, torch.tensor(next_types, dtype=torch.long).unsqueeze(1).to(device)], dim=1).to(history_types)
    #         time_deltas = torch.cat([time_deltas, inter_times.unsqueeze(1).to(device)], dim=1).to(time_deltas)
    #         event_idx += 1
    #         print(f"Forecasted event {event_idx} / {forecast_horizon}")
        
    #     event_sequences = [EventSequence(evts) for evts in events]
        
    #     return event_sequences
