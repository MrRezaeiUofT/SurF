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
# import hydra
from data import EventSequence

try:
    from mamba_ssm.modules.mamba_simple import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False
    print("Warning: mamba_ssm not installed. Install with: pip install mamba-ssm")

warnings.filterwarnings('ignore')


# =============================================================================
# Temporal Encoding (unchanged)
# =============================================================================

class TemporalEncoding(nn.Module):
    """Learnable sinusoidal temporal encoding for continuous time.
    
    Maps a scalar time value to a d_model-dimensional embedding using
    learned frequency bases:  t → Linear(1, d/2) → [sin(·), cos(·)]
    """
    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        half = d_model // 2
        self.freq = nn.Linear(1, half)
        self.proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, t):
        phase = self.freq(t)
        emb = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)
        return self.drop(self.norm(self.proj(emb)))


# =============================================================================
# NEW: Mixture-of-Exponentials intensity head
# Replaces intensity_net + slope_net
# =============================================================================

class MixtureOfExponentialsHead(nn.Module):
    """Predicts mixture-of-exponentials intensity parameters.
    
    Parameterizes the intensity between events as:
        λ(s | H) = Σ_{j=1}^{J} w_j · exp(-γ_j · (s - t_prev))
    
    Properties:
    - Guaranteed positivity (sum of positive terms — no clamping needed)
    - Exact closed-form integral: Σ_j (w_j / γ_j) · (1 - exp(-γ_j · τ))
    - Multi-scale dynamics (each component captures a different timescale)
    - Naturally models excitation + decay (Hawkes-like)
    """
    def __init__(self, d_model: int, hidden_dim: int, num_components: int = 6, dropout: float = 0.1):
        super().__init__()
        self.num_components = num_components
        
        self.shared_net = nn.Sequential(
            nn.Linear(d_model, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        self.weight_head = nn.Linear(hidden_dim, num_components)
        self.rate_head = nn.Linear(hidden_dim, num_components)
        
        # Initialize rates to span multiple timescales
        # After softplus these become γ ≈ [0.13, 0.5, 1.4, 3.5, 12, 55, 100+]
        with torch.no_grad():
            init_rates = torch.linspace(-2.0, 4.0, num_components)
            self.rate_head.bias.copy_(init_rates)
            self.weight_head.bias.fill_(0.0)
    
    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: (batch, seq_len, d_model) transformer output
        Returns:
            weights: (batch, seq_len, J) positive mixture weights w_j > 0
            rates:   (batch, seq_len, J) positive decay rates γ_j > 0
        """
        feat = self.shared_net(h)
        weights = F.softplus(self.weight_head(feat))        # w_j > 0
        rates = F.softplus(self.rate_head(feat)) + 1e-6     # γ_j > 0 (avoid /0)
        return weights, rates


# =============================================================================
# NEW: MoE intensity utility functions
# =============================================================================

def moe_intensity_at_tau(weights: torch.Tensor, rates: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """λ(τ) = Σ_j w_j · exp(-γ_j · τ)"""
    if tau.dim() == 2:
        tau = tau.unsqueeze(-1)
    return (weights * torch.exp(-rates * tau)).sum(dim=-1)


def moe_integral(weights: torch.Tensor, rates: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """∫_0^τ λ(s) ds = Σ_j (w_j / γ_j) · (1 - exp(-γ_j · τ))"""
    if tau.dim() == 2:
        tau = tau.unsqueeze(-1)
    return ((weights / rates) * (1.0 - torch.exp(-rates * tau))).sum(dim=-1)


# =============================================================================
# NEW: Loss functions for MoE intensity
# =============================================================================

def moe_mle_loss(
    weights: torch.Tensor,        # (batch, N, J)
    rates: torch.Tensor,           # (batch, N, J)
    tau: torch.Tensor,             # (batch, N) inter-arrival times
    mask: Optional[torch.Tensor] = None,
    T_remaining: Optional[torch.Tensor] = None,
    weights_last: Optional[torch.Tensor] = None,
    rates_last: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact MLE loss for mixture-of-exponentials intensity.
    
    L = Σ_i [ Σ_j (w_j^i / γ_j^i)(1 - exp(-γ_j^i · τ_i)) ]   (integral / survival)
      - Σ_i log[ Σ_j w_j^i · exp(-γ_j^i · τ_i) ]               (log-intensity at event)
      + survival term for [t_N, T]
    """
    # Integral term: ∫ λ(s) ds over each inter-event interval
    integral = moe_integral(weights, rates, tau)                    # (batch, N)
    
    # Log-intensity at each event: log λ(τ_i)
    intensity_at_event = moe_intensity_at_tau(weights, rates, tau)  # (batch, N)
    log_intensity = torch.log(intensity_at_event.clamp(min=1e-8))   # (batch, N)
    
    # Apply mask for padding
    if mask is not None:
        integral = integral * mask
        log_intensity = log_intensity * mask
    
    # Survival term for [t_N, T]
    survival = torch.zeros(tau.shape[0], device=tau.device)
    if T_remaining is not None and weights_last is not None and rates_last is not None:
        T_rem = T_remaining.unsqueeze(-1)                           # (batch, 1)
        survival = ((weights_last / rates_last) * (1.0 - torch.exp(-rates_last * T_rem))).sum(dim=-1)
    
    # NLL = Σ integrals + survival - Σ log_intensities
    nll = integral.sum(dim=-1) + survival - log_intensity.sum(dim=-1)  # (batch,)
    return nll.mean()


def moe_matching_loss(
    weights: torch.Tensor,
    rates: torch.Tensor,
    tau: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    T_remaining: Optional[torch.Tensor] = None,
    weights_last: Optional[torch.Tensor] = None,
    rates_last: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Intensity matching loss (TRT-based).
    
    By Time Rescaling Theorem, Δz_i = ∫ λ(s)ds should be Exp(1) → E[Δz_i] = 1.
    L_match = Σ_i (Δz_i - 1)²
    """
    integral = moe_integral(weights, rates, tau)
    
    if mask is not None:
        deviation = (integral - 1.0) ** 2 * mask
        num_events = mask.sum().clamp(min=1.0)
    else:
        deviation = (integral - 1.0) ** 2
        num_events = torch.tensor(tau.numel(), dtype=tau.dtype, device=tau.device)
    
    loss = deviation.sum() / num_events
    
    if T_remaining is not None and weights_last is not None and rates_last is not None:
        T_rem = T_remaining.unsqueeze(-1)
        surv = ((weights_last / rates_last) * (1.0 - torch.exp(-rates_last * T_rem))).sum(dim=-1)
        loss = loss + (surv ** 2).mean()
    
    return loss


# =============================================================================
# Conformer Components
# =============================================================================

class Swish(nn.Module):
    """Swish activation function: x * sigmoid(x)"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class ConformerFeedForward(nn.Module):
    """Feed-forward module with Swish activation and dropout.
    
    Architecture:
        LayerNorm → Linear → Swish → Dropout → Linear → Dropout
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.swish = Swish()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = self.linear1(x)
        x = self.swish(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


class ConformerConvolution(nn.Module):
    """Convolution module with depthwise separable convolution.
    
    Architecture:
        LayerNorm → Pointwise Conv → GLU → Depthwise Conv → BatchNorm → Swish → Pointwise Conv → Dropout
    """
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        
        # Pointwise expansion (with GLU, so we need 2x the channels)
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        
        # Depthwise convolution
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2, groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.swish = Swish()
        
        # Pointwise projection
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        x = self.layer_norm(x)
        
        # Transpose for conv1d: (batch, d_model, seq_len)
        x = x.transpose(1, 2)
        
        # Pointwise expansion + GLU
        x = self.pointwise_conv1(x)
        x = F.glu(x, dim=1)  # Splits along channel dim and applies gating
        
        # Depthwise convolution
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.swish(x)
        
        # Pointwise projection
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        
        # Transpose back: (batch, seq_len, d_model)
        x = x.transpose(1, 2)
        return x


class ConformerBlock(nn.Module):
    """Single Conformer block with Macaron-style feed-forward.
    
    Architecture:
        x → FF(x/2) → MHSA(x) → Conv(x) → FF(x/2) → LayerNorm → output
        
    Each sub-module has a residual connection.
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        kernel_size: int = 31,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Two feed-forward modules (Macaron-style)
        self.ff1 = ConformerFeedForward(d_model, d_ff, dropout)
        self.ff2 = ConformerFeedForward(d_model, d_ff, dropout)
        
        # Multi-head self-attention
        self.mhsa_layer_norm = nn.LayerNorm(d_model)
        self.mhsa = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.mhsa_dropout = nn.Dropout(dropout)
        
        # Convolution module
        self.conv = ConformerConvolution(d_model, kernel_size, dropout)
        
        # Final layer norm
        self.final_layer_norm = nn.LayerNorm(d_model)
        
    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
            attn_mask: (seq_len, seq_len) or (batch*n_heads, seq_len, seq_len)
            key_padding_mask: (batch, seq_len)
        Returns:
            (batch, seq_len, d_model)
        """
        # First FF module (half-step residual)
        residual = x
        x = residual + 0.5 * self.ff1(x)
        
        # Multi-head self-attention
        residual = x
        x = self.mhsa_layer_norm(x)
        x_attn, _ = self.mhsa(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False
        )
        x = residual + self.mhsa_dropout(x_attn)
        
        # Convolution module
        residual = x
        x = residual + self.conv(x)
        
        # Second FF module (half-step residual)
        residual = x
        x = residual + 0.5 * self.ff2(x)
        
        # Final layer norm
        x = self.final_layer_norm(x)
        
        return x


class ConformerEncoder(nn.Module):
    """Stack of Conformer blocks."""
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        num_layers: int,
        kernel_size: int = 31,
        dropout: float = 0.1
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            ConformerBlock(d_model, n_heads, d_ff, kernel_size, dropout)
            for _ in range(num_layers)
        ])
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
            mask: causal mask (seq_len, seq_len)
            src_key_padding_mask: padding mask (batch, seq_len)
        Returns:
            (batch, seq_len, d_model)
        """
        for layer in self.layers:
            x = layer(x, attn_mask=mask, key_padding_mask=src_key_padding_mask)
        return x


# =============================================================================
# Mamba Type Prediction Head
# =============================================================================

class MambaTypePredictionHead(nn.Module):
    """Mamba-based type prediction with residual type embedding connection.
    
    Architecture:
        concat(encoder_output, original_type_emb) → Mamba layers → type_logits
    
    Benefits:
    - Causal by design (no masking needed)
    - Selective state mechanism learns relevant type patterns
    - Linear complexity O(L) vs transformer's O(L²)
    - Residual type embeddings preserve pure type sequence information
    """
    def __init__(self, 
                 d_model: int, 
                 type_embedding_dim: int,
                 output_dim: int,
                 n_layers: int = 2, 
                 d_state: int = 16,
                 d_conv: int = 4,
                 expand: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        
        if not MAMBA_AVAILABLE:
            raise ImportError("mamba_ssm is required. Install with: pip install mamba-ssm")
        
        self.d_model = d_model
        self.type_embedding_dim = type_embedding_dim
        
        # Project concatenated input [encoder_output, type_emb] to mamba dimension
        input_dim = d_model + type_embedding_dim
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        
        # Stack of Mamba blocks for causal type modeling
        self.mamba_layers = nn.ModuleList([
            Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand
            )
            for _ in range(n_layers)
        ])
        
        # Layer norms for each Mamba block
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        
        # Output projection to type embedding space
        self.output_proj = nn.Linear(d_model, output_dim)
    
    def forward(self, encoder_output: torch.Tensor, type_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoder_output: (batch, seq_len, d_model) - shared encoder output
            type_emb: (batch, seq_len, type_embedding_dim) - original type embeddings
        
        Returns:
            type_logits: (batch, seq_len, output_dim) - type prediction logits
        """
        # Concatenate encoder features with original type embeddings
        # This gives Mamba both contextualized and raw type information
        x = torch.cat([encoder_output, type_emb], dim=-1)  # (B, L, d_model + type_emb_dim)
        
        # Project to Mamba dimension
        x = self.input_proj(x)  # (B, L, d_model)
        x = self.input_norm(x)
        
        # Apply Mamba layers with residual connections
        for mamba_layer, layer_norm in zip(self.mamba_layers, self.layer_norms):
            residual = x
            x = layer_norm(x)
            x = mamba_layer(x) + residual
            x = self.dropout(x)
        
        # Project to type logits
        type_logits = self.output_proj(x)  # (B, L, output_dim)
        
        return type_logits


# =============================================================================
# SurFModel — updated with MoE intensity
# =============================================================================

class SurFModel(nn.Module):
    """SurF model with Mixture-of-Exponentials intensity.
    
    Changes from the piecewise-linear version:
    ─────────────────────────────────────────────
    REMOVED:
        - self.intensity_net   (nn.Sequential → scalar λ)
        - self.slope_net       (nn.Sequential → scalar α)
    
    ADDED:
        - self.intensity_head  (MixtureOfExponentialsHead → weights w_j, rates γ_j)
        - self.compute_loss()  (handles MLE / matching / hybrid loss)
    
    CHANGED:
        - forward() returns (type_logits, weights, rates) instead of (type_logits, intensity, slope)
        - forecast_sequence() uses Newton's method instead of quadratic formula
    """
    def __init__(self, 
                 num_types: int, 
                 time_embedding_dim: int,
                 type_embedding_dim: int,
                 pred_net_hidden_dim: int,
                 transformer_ff_dim: int,
                 transformer_layers: int = 6,
                 transformer_heads: int = 8,
                 dropout: float = 0.1,
                 epsilon: float = 1e-4,
                 num_mix_components: int = 6,
                 use_conformer: bool = False,
                 conformer_kernel_size: int = 31,
                 use_mamba_type: bool = True,
                 mamba_n_layers: int = 2,
                 mamba_d_state: int = 16):
        super(SurFModel, self).__init__()
        self.epsilon = epsilon
        self.num_mix_components = num_mix_components
        self.use_conformer = use_conformer
        self.use_mamba_type = use_mamba_type and MAMBA_AVAILABLE
        
        if use_mamba_type and not MAMBA_AVAILABLE:
            print("Warning: use_mamba_type=True but mamba_ssm not available. Falling back to MLP.")
            self.use_mamba_type = False

        # Learnable time normalization parameters
        self.register_buffer('abs_time_mean', torch.tensor(0.0))
        self.register_buffer('abs_time_std', torch.tensor(1.0))
        self.register_buffer('inter_time_mean', torch.tensor(0.0))
        self.register_buffer('inter_time_std', torch.tensor(1.0))
        
        # Type embedding
        self.type_embedding = nn.Embedding(num_types, type_embedding_dim)
        self.register_buffer('valid_type_mask', None)  # (num_types,)

        # Temporal encodings (learnable sinusoidal bases)
        self.absolute_time_embedding = TemporalEncoding(time_embedding_dim, dropout=dropout * 0.5)
        d_time = time_embedding_dim // 2
        self.dtime = d_time
        self.inter_time_embedding = TemporalEncoding(d_time, dropout=dropout)

        # Sequence Encoder (Conformer or Transformer)
        d_model = time_embedding_dim + type_embedding_dim + d_time
        self.d_model = d_model

        if use_conformer:
            # Use Conformer encoder
            self.encoder = ConformerEncoder(
                d_model=d_model,
                n_heads=transformer_heads,
                d_ff=transformer_ff_dim,
                num_layers=transformer_layers,
                kernel_size=conformer_kernel_size,
                dropout=dropout
            )
        else:
            # Use standard Transformer encoder
            transformer_encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, 
                nhead=transformer_heads,
                dim_feedforward=transformer_ff_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True
            )
            self.encoder = nn.TransformerEncoder(
                transformer_encoder_layer, num_layers=transformer_layers
            )

        # Type predictor - Mamba-based or MLP fallback
        if self.use_mamba_type:
            self.type_predictor = MambaTypePredictionHead(
                d_model=d_model,
                type_embedding_dim=type_embedding_dim,
                output_dim=type_embedding_dim,
                n_layers=mamba_n_layers,
                d_state=mamba_d_state,
                d_conv=4,
                expand=2,
                dropout=dropout
            )
        else:
            # Fallback to original MLP
            self.type_net = nn.Sequential(
                nn.Linear(d_model, pred_net_hidden_dim),
                nn.LayerNorm(pred_net_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(pred_net_hidden_dim, type_embedding_dim)
            )

        # ── NEW: replaces intensity_net + slope_net ──
        self.intensity_head = MixtureOfExponentialsHead(
            d_model=d_model,
            hidden_dim=pred_net_hidden_dim,
            num_components=num_mix_components,
            dropout=dropout,
        )

    def set_valid_types_for_domain(self, valid_type_indices: List[int]):
        """Call this before finetuning on a specific domain.
        
        Args:
            valid_type_indices: List of type IDs that exist in this domain
        """
        num_types = self.type_embedding.num_embeddings
        mask = torch.zeros(num_types, dtype=torch.bool)
        mask[valid_type_indices] = True
        self.valid_type_mask = mask

    # ─────────────────────────────────────────────────────────────
    # Time normalization (unchanged)
    # ─────────────────────────────────────────────────────────────

    def set_time_statistics(self, abs_times: torch.Tensor, inter_times: torch.Tensor):
        log_abs = torch.log1p(abs_times)
        log_inter = torch.log1p(inter_times)
        self.abs_time_mean = log_abs.mean()
        self.abs_time_std = log_abs.std() + 1e-8
        self.inter_time_mean = log_inter.mean()
        self.inter_time_std = log_inter.std() + 1e-8
    
    def normalize_times(self, abs_time_seq, inter_time_seq):
        abs_time_seq = torch.log1p(abs_time_seq)
        inter_time_seq = torch.log1p(inter_time_seq)
        abs_time_seq = (abs_time_seq - self.abs_time_mean) / self.abs_time_std
        inter_time_seq = (inter_time_seq - self.inter_time_mean) / self.inter_time_std
        return abs_time_seq, inter_time_seq

    # ─────────────────────────────────────────────────────────────
    # Forward (CHANGED: returns weights, rates instead of λ, α)
    # ─────────────────────────────────────────────────────────────

    def forward(self, 
                abs_time_seq: torch.Tensor, 
                inter_time_seq: torch.Tensor,
                type_seq: torch.Tensor, 
                causal_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None,
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            abs_time_seq:  (batch, seq_len, 1)
            inter_time_seq: (batch, seq_len, 1)
            type_seq:       (batch, seq_len)
            causal_mask / src_key_padding_mask: optional masks

        Returns:
            type_logits: (batch, seq_len, type_embedding_dim)
            weights:     (batch, seq_len, J) mixture weights w_j > 0
            rates:       (batch, seq_len, J) decay rates γ_j > 0
        """
        abs_time_seq, inter_time_seq = self.normalize_times(abs_time_seq, inter_time_seq)

        # Store original type embeddings for Mamba residual connection
        type_emb = self.type_embedding(type_seq)
        abs_time_emb = self.absolute_time_embedding(abs_time_seq)
        inter_time_emb = self.inter_time_embedding(inter_time_seq)

        history_input = torch.cat([type_emb, abs_time_emb, inter_time_emb], dim=-1)
        
        # Shared encoder for both tasks
        if self.use_conformer:
            encoder_output = self.encoder(history_input, mask=causal_mask, src_key_padding_mask=src_key_padding_mask)
        else:
            encoder_output = self.encoder(history_input, src_key_padding_mask=src_key_padding_mask, mask=causal_mask)

        # Type prediction branch - Mamba with type embedding residual or MLP
        if self.use_mamba_type:
            type_logits = self.type_predictor(encoder_output, type_emb)
        else:
            type_logits = self.type_net(encoder_output)
        
        # Intensity prediction branch - unchanged
        weights, rates = self.intensity_head(encoder_output)

        return type_logits, weights, rates

    # ─────────────────────────────────────────────────────────────
    # NEW: Unified loss computation
    # ─────────────────────────────────────────────────────────────

    def compute_loss(self,
                     type_logits: torch.Tensor,
                     weights: torch.Tensor,
                     rates: torch.Tensor,
                     target_types: torch.Tensor,
                     tau: torch.Tensor,
                     mask: Optional[torch.Tensor] = None,
                     T_remaining: Optional[torch.Tensor] = None,
                     loss_type: str = 'mle',
                     type_loss_weight: float = 1.0,
                     ) -> Dict[str, torch.Tensor]:
        """Compute combined temporal + type loss.
        
        Teacher-forcing: position i's output predicts the interval (t_i, t_{i+1}].
        So we shift: weights/rates from [0..N-2] predict tau at [1..N-1].
        """
        # Shift for next-event prediction
        pred_weights = weights[:, :-1, :]   # (batch, N-1, J)
        pred_rates = rates[:, :-1, :]       # (batch, N-1, J)
        target_tau = tau[:, 1:]             # (batch, N-1)
        pred_mask = mask[:, 1:] if mask is not None else None
        
        last_weights = weights[:, -1, :]    # (batch, J) for survival
        last_rates = rates[:, -1, :]        # (batch, J)
        
        # ── Temporal loss ──
        if loss_type == 'mle':
            temporal_loss = moe_mle_loss(
                pred_weights, pred_rates, target_tau, pred_mask,
                T_remaining, last_weights, last_rates)
        elif loss_type == 'matching':
            temporal_loss = moe_matching_loss(
                pred_weights, pred_rates, target_tau, pred_mask,
                T_remaining, last_weights, last_rates)
        elif loss_type == 'hybrid':
            temporal_loss = moe_mle_loss(
                pred_weights, pred_rates, target_tau, pred_mask,
                T_remaining, last_weights, last_rates
            ) + 0.1 * moe_matching_loss(
                pred_weights, pred_rates, target_tau, pred_mask,
                T_remaining, last_weights, last_rates)
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")
        
        # Type loss with masking
        all_type_emb = self.type_embedding.weight
        type_scores = torch.matmul(type_logits[:, :-1, :], all_type_emb.T)
        # (batch, seq_len-1, num_types)

        # Apply masking if in domain-specific mode
        if self.valid_type_mask is not None:
            # Set invalid type logits to -inf
            type_scores = type_scores.masked_fill(
                ~self.valid_type_mask.unsqueeze(0).unsqueeze(0), 
                float('-inf')
            )
        
        type_targets = target_types[:, 1:]
        
        # Standard cross-entropy (now only over valid types)
        if pred_mask is not None:
            type_loss = F.cross_entropy(
                type_scores.reshape(-1, all_type_emb.shape[0]),
                type_targets.reshape(-1),
                reduction='none'
            )
            type_loss = (type_loss * pred_mask.reshape(-1)).sum() / pred_mask.sum().clamp(min=1.0)
        else:
            type_loss = F.cross_entropy(
                type_scores.reshape(-1, all_type_emb.shape[0]),
                type_targets.reshape(-1)
            )
        
        total_loss = temporal_loss + type_loss_weight * type_loss
        
        return {
            'total_loss': total_loss,
            'temporal_loss': temporal_loss.detach(),
            'type_loss': type_loss.detach(),
        }

    # ─────────────────────────────────────────────────────────────
    # Utilities (unchanged)
    # ─────────────────────────────────────────────────────────────

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True

    def init_weights(self, type='kaiming'):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                if type == 'kaiming':
                    nn.init.kaiming_normal_(param)
                elif type == 'xavier':
                    nn.init.xavier_normal_(param)
            elif 'bias' in name:
                if 'rate_head' not in name:  # preserve MoE timescale init
                    nn.init.constant_(param, 0.0)

    # ─────────────────────────────────────────────────────────────
    # Forecasting (CHANGED: Newton's method replaces quadratic)
    # ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def forecast_sequence(self, context_seqs: List[EventSequence], forecast_horizon: int, verbose: bool = False,
                          max_forecast_dt: float = 1e4) -> List[EventSequence]:
        """
        Autoregressive forecasting via inverse transform sampling for MoE intensity.
        
        Solves: Σ_j (w_j/γ_j)(1 - exp(-γ_j·Δt)) = -log(U)
        
        The LHS is monotonically increasing in Δt, so Newton's method converges
        reliably in 5-8 iterations. F'(Δt) = λ(Δt) = Σ_j w_j·exp(-γ_j·Δt).
        Predicted inter-arrival times are clamped to [epsilon, max_forecast_dt] for stability.
        """
        self.eval()
        device = next(self.parameters()).device

        history_times = torch.tensor(
            [list(cs.times) for cs in context_seqs], dtype=torch.float32, device=device)
        history_types = torch.tensor(
            [list(cs.types) for cs in context_seqs], dtype=torch.long, device=device)
        time_deltas = torch.tensor(
            [list(cs.inter_times) for cs in context_seqs], dtype=torch.float32, device=device)
        
        batch_size = history_times.shape[0]
        events = [[] for _ in range(batch_size)]
        event_idx = 1
        
        for step in range(forecast_horizon):
            seq_len = history_times.shape[1]
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), device=device), diagonal=1).bool()
            
            type_outputs, weights, rates = self.forward(
                abs_time_seq=history_times.unsqueeze(-1),
                inter_time_seq=time_deltas.unsqueeze(-1),
                type_seq=history_types,
                causal_mask=causal_mask,
                src_key_padding_mask=None)

            # ── Type prediction ──
            all_type_embeddings = self.type_embedding.weight
            type_logits = torch.matmul(
                type_outputs[:, -1:, :], all_type_embeddings.T)
            next_types = type_logits.argmax(dim=-1)  # (batch, 1)

            # ── Sample inter-arrival time via Newton's method ──
            w = weights[:, -1, :]  # (batch, J)
            g = rates[:, -1, :]    # (batch, J)
            
            u = torch.rand(batch_size, 1, device=device).clamp(min=1e-8)
            z = -torch.log(u).squeeze(-1)  # (batch,)
            
            # Initial guess: Δt ≈ z / λ(0) where λ(0) = Σ_j w_j
            lambda_0 = w.sum(dim=-1)
            dt = z / lambda_0.clamp(min=self.epsilon)
            
            # Newton iterations: Δt ← Δt - (F(Δt) - z) / F'(Δt)
            # F(Δt) = Σ_j (w_j/γ_j)(1 - exp(-γ_j·Δt))   (monotone increasing)
            # F'(Δt) = Σ_j w_j·exp(-γ_j·Δt) = λ(Δt)      (always positive)
            for _ in range(8):
                dt = dt.clamp(min=self.epsilon, max=max_forecast_dt)
                exp_term = torch.exp(-g * dt.unsqueeze(-1))        # (batch, J)
                F_val = ((w / g) * (1.0 - exp_term)).sum(dim=-1)   # (batch,)
                F_prime = (w * exp_term).sum(dim=-1)                # (batch,)
                dt = dt - (F_val - z) / F_prime.clamp(min=self.epsilon)
                dt = dt.clamp(min=self.epsilon, max=max_forecast_dt)
            dt = dt.clamp(min=self.epsilon, max=max_forecast_dt)
            inter_times = dt.unsqueeze(-1)  # (batch, 1)
            next_times = history_times[:, -1:] + inter_times

            for b in range(batch_size):
                events[b].append({
                    'idx_event': event_idx,
                    'type_event': next_types[b, 0].item(),
                    'time_since_start': next_times[b, 0].item(),
                    'time_since_last_event': inter_times[b, 0].item()
                })

            history_times = torch.cat([history_times, next_times], dim=1)
            history_types = torch.cat([history_types, next_types], dim=1)
            time_deltas = torch.cat([time_deltas, inter_times], dim=1)
            event_idx += 1
            if verbose:
                print(f"Forecasted event {event_idx-1} / {forecast_horizon}")
        
        return [EventSequence(evts) for evts in events]