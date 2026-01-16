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

class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super(VectorQuantizer, self).__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost

        # The Codebook
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)

    def forward(self, inputs):
        # inputs shape: [batch_size, seq_len, embedding_dim]
        
        # 1. Flatten input
        flat_input = inputs.view(-1, self.embedding_dim)

        # 2. Calculate distances between inputs and codebook vectors
        # (a-b)^2 = a^2 + b^2 - 2ab
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) 
                    + torch.sum(self.embedding.weight**2, dim=1)
                    - 2 * torch.matmul(flat_input, self.embedding.weight.t()))

        # 3. Get the codebook indices (Quantization)
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)

        # 4. Quantize and reshape back to [batch, seq, dim]
        quantized = torch.matmul(encodings, self.embedding.weight).view(inputs.shape)

        # 5. Losses
        # Loss 1: Codebook Loss (move codebook vectors closer to encoder outputs)
        # Loss 2: Commitment Loss (prevent encoder output from growing too much)
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # 6. Straight Through Estimator
        # We want gradients to flow from decoder -> encoder, bypassing the quantization
        quantized = inputs + (quantized - inputs).detach()

        return quantized, loss, encoding_indices

warnings.filterwarnings('ignore')
class QuantizedSurFModel(SurFModel):
    def __init__(self, 
                 num_types: int, 
                 time_embedding_dim: int,
                 type_embedding_dim: int,
                 pred_net_hidden_dim: int,
                 transformer_ff_dim: int,
                 num_codebook_embeddings: int = 512, 
                 codebook_dim: int = 64,
                 transformer_layers: int = 6,
                 transformer_heads: int = 8,
                 dropout: float = 0.1,
                 epsilon: float = 1e-4):
        super(QuantizedSurFModel, self).__init__(
            num_types,
            time_embedding_dim,
            type_embedding_dim,
            pred_net_hidden_dim,
            transformer_ff_dim,
            transformer_layers,
            transformer_heads,
            dropout,
            epsilon
        )

        self.pre_vq_proj = nn.Linear(self.d_model, codebook_dim)
        self.vq_layer = VectorQuantizer(num_codebook_embeddings, codebook_dim, commitment_cost=0.25)
        self.post_vq_proj = nn.Linear(codebook_dim, self.d_model)

    def forward(self, 
                abs_time_seq: torch.Tensor, 
                inter_time_seq: torch.Tensor,
                type_seq: torch.Tensor, 
                causal_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: # Note the extra return type
        
        # ... [Embedding logic same as your code] ...
        abs_time_seq, inter_time_seq = (abs_time_seq)**(1/4), (inter_time_seq)**(1/4)
        type_emb = self.type_embedding(type_seq) 
        abs_time_emb = self.absolute_time_embedding(abs_time_seq)
        inter_time_emb = self.inter_time_embedding(inter_time_seq)
        history_input = torch.concat([type_emb, abs_time_emb, inter_time_emb], dim=-1)

        # 1. Get continuous representation from Transformer
        x = self.transformer_encoder(history_input, src_key_padding_mask=src_key_padding_mask, mask=causal_mask)

        # 2. Project down to Codebook Dimension
        x_proj = self.pre_vq_proj(x)

        # 3. Quantize
        # x_quantized has gradient flow enabled via straight-through estimator
        x_quantized, vq_loss, perplexity = self.vq_layer(x_proj)

        # 4. Project back up to Model Dimension
        x_reconstructed = self.post_vq_proj(x_quantized)
        
        # Add residual connection (Optional but recommended for stability)
        x_final = x + x_reconstructed 

        # 5. Prediction Heads
        type_logits = self.type_net(x_final)
        intensity_preds = self.intensity_net(x_final)

        return type_logits, intensity_preds, vq_loss
    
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
            type_outputs, lambdas, vq_loss = self.forward(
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