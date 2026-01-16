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
from model import SurFModel

warnings.filterwarnings('ignore')

# TODO: make sure to add the type encoding and predictor later on
class FewShotSurFModel(nn.Module):
    def __init__(self, 
                 time_embedding_dim: int,
                 pred_net_hidden_dim: int,
                 transformer_encoder_ff_dim: int,
                 transformer_encoder_layers: int,
                 transformer_encoder_heads: int,
                 transformer_decoder_ff_dim: int,
                 transformer_decoder_layers: int,
                 transformer_decoder_heads: int,
                 dropout: float = 0.1,
                 epsilon: float = 1e-4):
        super(FewShotSurFModel, self).__init__()

        self.epsilon = epsilon
        
        # Type embedding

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

        d_model = time_embedding_dim + d_time
        self.d_model = d_model

        transformer_encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=transformer_encoder_heads,
            dim_feedforward=transformer_encoder_ff_dim,
            dropout=dropout,
            batch_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            transformer_encoder_layer, num_layers=transformer_encoder_layers
        )

        # Transformer Decoder Layers

        self.transformer_decocer_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=transformer_decoder_heads,
            dim_feedforward=transformer_decoder_ff_dim,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )

        self.transformer_decoder = nn.TransformerDecoder(
            self.transformer_decocer_layer,
            num_layers=transformer_decoder_layers
        )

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
                abs_time_seqs_context: Optional[torch.Tensor] = None,
                inter_time_seqs_context: Optional[torch.Tensor] = None, 
                causal_mask_encoder: Optional[torch.Tensor] = None, # encoder
                src_key_padding_mask_encoder: Optional[torch.Tensor] = None, # encoder
                causal_mask_decoder: Optional[torch.Tensor] = None, # decoder
                src_key_padding_mask_decoder: Optional[torch.Tensor] = None, # decoder
                src_key_padding_mask_memory: Optional[torch.Tensor] = None, # decoder
                memory_mask: Optional[torch.Tensor] = None, # decoder
                support_size: int = 0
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

        if abs_time_seqs_context is None and inter_time_seqs_context is None:
            # print("Memory for normal forward pass:")
            abs_time_seq, inter_time_seq =(abs_time_seq)**(1/4), (inter_time_seq)**(1/4)

            # Absolute time embedding
            abs_time_emb = self.absolute_time_embedding(abs_time_seq) # (batch_size, seq_len, time_embedding_dim)

            # Inter-event time embedding
            inter_time_emb = self.inter_time_embedding(inter_time_seq) # (batch_size, seq_len, d_time)
            # print(f"Allocated after embedding: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            # Combine embeddings
            history_input = torch.concat([abs_time_emb, inter_time_emb], dim=-1) # (batch_size, seq_len, d_model)
                                                                                            # where d_model = type_embedding_dim + time_embedding_dim + d_time

            # Transformer encoding

            x = self.transformer_encoder(history_input, src_key_padding_mask=src_key_padding_mask_encoder, mask=causal_mask_encoder) # (batch_size, seq_len, d_model)
            # print(f"Allocated after transformer encoder: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            # Intensity prediction
            intensity_preds = self.intensity_net(x) # (batch_size, seq_len, 1)
            # print("*"*20 + '\n')
            return intensity_preds
        else:
            # print("Input shapes for fewshot forward pass:")
            # print(f"abs_time_seq: {abs_time_seq.shape}")
            # print(f"inter_time_seq: {inter_time_seq.shape}")
            # print(f"abs_time_seqs_context: {abs_time_seqs_context.shape}")
            # print(f"inter_time_seqs_context: {inter_time_seqs_context.shape}")
            # print("\nMemory for fewshot forward pass:")

            abs_time_seq, inter_time_seq, abs_time_seqs_context, inter_time_seqs_context =(abs_time_seq)**(1/4), (inter_time_seq)**(1/4), (abs_time_seqs_context)**(1/4), (inter_time_seqs_context)**(1/4)
            # Absolute time embedding
            abs_time_emb = self.absolute_time_embedding(abs_time_seq) # (batch_size, seq_len, time_embedding_dim)
            abs_time_emb_context = self.absolute_time_embedding(abs_time_seqs_context) # (batch_size, seq_len_context, time_embedding_dim)
            # Inter-event time embedding
            inter_time_emb = self.inter_time_embedding(inter_time_seq) # (batch_size, seq_len, d_time)
            inter_time_emb_context = self.inter_time_embedding(inter_time_seqs_context) # (batch_size, seq_len_context, d_time)
            # print(f"Allocated after embedding: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            # Combine embeddings
            history_input = torch.concat([abs_time_emb, inter_time_emb], dim=-1) # (batch_size, seq_len, d_model)
            context_input = torch.concat([abs_time_emb_context, inter_time_emb_context], dim=-1) # (batch_size, seq_len_context, d_model)
            
            # Transformer encoding
            memory = self.transformer_encoder(context_input, src_key_padding_mask=src_key_padding_mask_encoder, mask=causal_mask_encoder) # (batch_size, seq_len_context, d_model)
            # print(f"Allocated after transformer encoder: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            seq_len_context = memory.shape[1]
            memory_new = torch.zeros(memory.shape[0] // support_size, memory.shape[1] * support_size + support_size -1, memory.shape[2], device=memory.device)
            memory = memory.reshape(memory.shape[0] // support_size, -1, memory.shape[2])
            for i in range(support_size):
                memory_new[:, i * seq_len_context + i: seq_len_context * (i + 1) + i, :] = memory[:, i * seq_len_context: (i + 1) * seq_len_context, :]
            # print(f"Allocated after creation of memory new: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            x = self.transformer_decoder(history_input, memory_new, tgt_key_padding_mask=src_key_padding_mask_decoder, memory_key_padding_mask=src_key_padding_mask_memory, 
                                         tgt_mask=causal_mask_decoder, memory_mask=memory_mask) # (batch_size, seq_len, d_model)
            # print(f"Allocated after transformer decoder: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            # Intensity prediction
            intensity_preds = self.intensity_net(x) # (batch_size, seq_len, 1)
            # print("*"*20 + '\n')
            return intensity_preds


    def unfreeze_all(self):
        """Unfreeze all parameters"""
        for param in self.parameters():
            param.requires_grad = True


    @torch.no_grad()
    def forecast_sequence(self, context_seqs: List[EventSequence], forecast_horizon: int, 
                          support_seqs: List[List[EventSequence]], support_size: int) -> List[EventSequence]:
        # Assumption: All context sequences have the same length and are from the same domain
        self.eval()
        device = next(self.parameters()).device
        batch_size = len(context_seqs)

        history_times = torch.tensor([list(context_seq.times) for context_seq in context_seqs]).to(device)
        
        max_support_len = max([max([support_seq.length for support_seq in support_set]) for support_set in support_seqs]) + 1
        
        support_times = torch.zeros(batch_size * support_size, max_support_len, device=device)
        support_time_deltas = torch.zeros(batch_size * support_size, max_support_len, device=device)
        support_encoder_eos_mask_positions = torch.zeros(batch_size * support_size, max_support_len, device=device, dtype=torch.float32)
        support_decoder_mask_positions = torch.zeros(batch_size, max_support_len * support_size + support_size - 1, device=device, dtype=torch.float32)
        support_encoder_causal_mask = torch.triu(torch.ones((max_support_len, max_support_len), device=device), diagonal=1)

        for i, support_set in enumerate(support_seqs):
            for j, seq in enumerate(support_set):
                idx = i * support_size + j
                seq_len = seq.length
                
                times_tensor = torch.tensor(seq.times, dtype=torch.float32)

                support_times[idx, 1:seq_len + 1] = times_tensor.to(device)
                support_time_deltas[idx, 1:seq_len + 1] = torch.tensor(seq.inter_times, dtype=torch.float32).to(device)
                # event_types[idx, seq_len + 1:] = -1

                if seq_len > 1:
                    # No masking for support set
                    support_encoder_eos_mask_positions[idx, seq_len+1:] = 1.0
        
        # for support decoder mask positions, considering concatenated support sequences with EOS tokens in between
        # eos_positions = torch.arange(1, support_size + 1, device=device) * max_len - 1
        # support_decoder_mask_positions[:, eos_positions] = 1.0
        support_padding_mask = support_encoder_eos_mask_positions.view(batch_size, support_size, max_support_len)

        # Create output with EOS tokens inserted between sequences
        for i in range(support_size):
            start_idx = i * (max_support_len + 1)  # Each sequence takes max_len + 1 positions (including EOS after it)
            end_idx = start_idx + max_support_len
            
            # Copy padding mask for this sequence
            support_decoder_mask_positions[:, start_idx:end_idx] = support_padding_mask[:, i, :]
            
            # Add EOS separator after this sequence (except after the last one)
            if i < support_size - 1:
                support_decoder_mask_positions[:, end_idx] = 1.0


        ################################


        batch_size, seq_len = history_times.shape

        time_deltas = torch.tensor([list(context_seq.inter_times) for context_seq in context_seqs]).to(device)
        
        # time_deltas = torch.zeros_like(history_times).to(device)
        # time_deltas[:, 1:] = torch.abs(history_times[:, 1:] - history_times[:, :-1])
        
        events = [[] for _ in range(batch_size)]
        event_idx = 1
        
        for i in range(forecast_horizon):
            times_tensor = torch.tensor(history_times, dtype=torch.float32, device=device)
            time_deltas_tensor = torch.tensor(time_deltas, dtype=torch.float32, device=device)
            lambdas = self.forward(
                abs_time_seq=times_tensor.unsqueeze(-1),
                inter_time_seq=time_deltas_tensor.unsqueeze(-1),
                abs_time_seqs_context=support_times.reshape(batch_size * support_size, -1).unsqueeze(-1),
                inter_time_seqs_context=support_time_deltas.reshape(batch_size * support_size, -1).unsqueeze(-1),
                causal_mask_decoder=torch.triu(torch.ones((times_tensor.shape[1], times_tensor.shape[1]), device=device), diagonal=1).bool(),
                causal_mask_encoder=support_encoder_causal_mask,
                src_key_padding_mask_encoder=support_encoder_eos_mask_positions,
                src_key_padding_mask_memory=support_decoder_mask_positions,
                support_size=support_size
            )
        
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
                    'time_since_start': next_times[i].item(),
                    'time_since_last_event': inter_times[i].item(),
                    'type_event': 0  # Placeholder for type, as type prediction is not implemented yet
                })

            history_times = torch.cat([history_times, next_times.to(device)], dim=1).to(history_times)
            time_deltas = torch.cat([time_deltas, inter_times.to(device)], dim=1).to(time_deltas)
            event_idx += 1
            print(f"Forecasted event {event_idx-1} / {forecast_horizon}")
        
        event_sequences = [EventSequence(evts) for evts in events]
        
        return event_sequences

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
