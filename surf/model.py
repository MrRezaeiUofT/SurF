import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple
from .data import EventSequence


def load_surf_state_dict_compatible(model: nn.Module, state_dict: dict) -> Tuple[int, List[str], List[str]]:
    """Load state dict with backward compatibility for old checkpoints.

    Old checkpoints (pre-architecture improvements) may be missing:
    tau_type_embedding, type_net.tau_fc, intensity_head.type_*_bias, type_classifier.
    They may also have shape mismatches (e.g. type_net.gate for 2 vs 3 branches).

    Returns:
        (num_loaded, skipped_keys, missing_keys)
    """
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in state_dict.items():
        if k not in model_state:
            skipped.append(k)
            continue
        if model_state[k].shape != v.shape:
            skipped.append(k)
            continue
        filtered[k] = v

    missing = [k for k in model_state if k not in filtered]
    model.load_state_dict(filtered, strict=False)
    return len(filtered), skipped, missing


class MultiScaleTemporalEncoding(nn.Module):
    """Multi-scale sinusoidal encoding for irregular continuous time.
    
    Uses multiple frequency bands 2^0, 2^1, ..., 2^(L-1) so that both
    short inter-arrival times and long horizons are well represented.
    Output dimension is d_model so it can replace TemporalEncoding drop-in.
    """
    def __init__(self, d_model: int, num_freq_bands: int = 8, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.num_freq_bands = num_freq_bands
        # 2 * num_freq_bands features per scalar (sin and cos per band)
        self.register_buffer('freqs', 2.0 ** torch.arange(0, num_freq_bands, dtype=torch.float32))
        feat_dim = 2 * num_freq_bands
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (..., 1) -> (..., num_freq_bands)
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        phase = t * self.freqs.to(t.device)  # (..., num_freq_bands)
        emb = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)  # (..., 2*num_freq_bands)
        return self.proj(emb)


class ContinuousTimeLinearEncoding(nn.Module):
    """CTLPE-style continuous-time linear positional encoding for irregular time series.
    
    p(t) = k*t + b with learned slope k and bias b per dimension. Satisfies
    monotonicity and translation invariance (ideal for irregular time gaps).
    Use when time is already normalized (e.g. log1p + standardize).
    """
    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.linear = nn.Linear(1, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1).unsqueeze(-1)
        elif t.dim() == 2:
            t = t.unsqueeze(-1)
        return self.drop(self.linear(t))


# =============================================================================
# Conformer: convolution-augmented transformer for local + global patterns
# =============================================================================

class CausalDepthwiseConv1d(nn.Module):
    """Causal depthwise Conv1d: each channel filtered independently, no future leak."""
    def __init__(self, d_model: int, kernel_size: int = 31):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.pad_len = kernel_size - 1
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, d_model) -> (batch, d_model, seq)
        x = x.transpose(1, 2)
        x = F.pad(x, (self.pad_len, 0), mode='constant', value=0.0)
        x = self.conv(x)
        return x.transpose(1, 2)


class ConformerEncoderLayer(nn.Module):
    """Single Conformer block: FFN (half) -> self-attention -> depthwise conv -> FFN (half).
    Captures both long-range (attention) and local patterns (conv) for event sequences.
    """
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048,
                 dropout: float = 0.1, conv_kernel_size: int = 31):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.conv_module = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GLU(dim=-1),
            CausalDepthwiseConv1d(d_model, conv_kernel_size),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )
        self.norm4 = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, src: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None,
                causal_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Macaron half-step FFN
        src = src + 0.5 * self.ffn1(self.norm1(src))
        # Self-attention (causal)
        sa, _ = self.self_attn(
            self.norm2(src), self.norm2(src), self.norm2(src),
            key_padding_mask=src_key_padding_mask, attn_mask=causal_mask
        )
        src = src + sa
        # Convolution (local)
        src = src + self.conv_module(self.norm3(src))
        # Second half FFN
        src = src + 0.5 * self.ffn2(self.norm4(src))
        return src


class ConformerEncoderStack(nn.Module):
    """Stack of ConformerEncoderLayer with same forward API as nn.TransformerEncoder."""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, num_layers: int,
                 dropout: float = 0.1, conv_kernel_size: int = 31):
        super().__init__()
        self.layers = nn.ModuleList([
            ConformerEncoderLayer(d_model, nhead, dim_feedforward, dropout=dropout, conv_kernel_size=conv_kernel_size)
            for _ in range(num_layers)
        ])

    def forward(self, src: torch.Tensor, mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for layer in self.layers:
            src = layer(src, src_key_padding_mask=src_key_padding_mask, causal_mask=mask)
        return src


# =============================================================================
# Mixture-of-Exponentials intensity head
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
    
    Optionally mark-conditioned: when num_types > 0, a learned per-type bias
    modulates weights and rates so the intensity is type-aware.
    """
    def __init__(self, d_model: int, hidden_dim: int, num_components: int = 6,
                 dropout: float = 0.1, num_types: int = 0):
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
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.residual_proj = nn.Linear(d_model, hidden_dim)
        
        self.weight_head = nn.Linear(hidden_dim, num_components)
        self.rate_head = nn.Linear(hidden_dim, num_components)

        # Mark-conditioned intensity: per-type bias on weights and rates
        self.mark_conditioned = num_types > 0
        if self.mark_conditioned:
            self.type_weight_bias = nn.Embedding(num_types, num_components)
            self.type_rate_bias = nn.Embedding(num_types, num_components)
            nn.init.zeros_(self.type_weight_bias.weight)
            nn.init.zeros_(self.type_rate_bias.weight)
        
        # Initialize rates to span multiple timescales.  softplus(-6)~0.0025,
        # softplus(8)~8.0 → expected dt from ~0.125 to ~403 raw time units,
        # covering datasets from sub-second intervals to multi-day gaps.
        with torch.no_grad():
            init_rates = torch.linspace(-6.0, 8.0, num_components)
            self.rate_head.bias.copy_(init_rates)
            self.weight_head.bias.fill_(0.0)
    
    def forward(self, h: torch.Tensor, type_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: (batch, seq_len, d_model) transformer output
            type_ids: (batch, seq_len) preceding event type indices (for mark conditioning)
        Returns:
            weights: (batch, seq_len, J) positive mixture weights w_j > 0
            rates:   (batch, seq_len, J) positive decay rates γ_j > 0
        """
        feat = self.shared_net(h) + 0.1 * self.residual_proj(h)
        w_logits = self.weight_head(feat)
        r_logits = self.rate_head(feat)

        if self.mark_conditioned and type_ids is not None:
            w_logits = w_logits + self.type_weight_bias(type_ids)
            r_logits = r_logits + self.type_rate_bias(type_ids)

        weights = F.softplus(w_logits)        # w_j > 0
        rates = F.softplus(r_logits) + 1e-6   # γ_j > 0 (avoid /0)
        return weights, rates


# =============================================================================
# Cumulative Softplus Basis head (SurF-CSB, paper Eq. 7-8)
# =============================================================================

class CumulativeSoftplusBasisHead(nn.Module):
    """Predicts cumulative intensity via a sum of monotone softplus basis functions.

    Λ(Δt | h) = Σ_m α_m(h) · Φ(β_m(h)·Δt + δ_m(h))

    where Φ(x) = softplus(x) − softplus(δ_m) ensures Λ(0)=0, and
    α_m = softplus(α̂_m) > 0, β_m = softplus(β̂_m) > 0.

    The derivative (instantaneous intensity) is closed-form:
    λ(Δt | h) = Σ_m α_m · β_m · σ(β_m·Δt + δ_m)

    This is a universal approximator for positive functions and supports
    arbitrary intensity shapes (non-monotonic, multimodal, delayed excitation).
    """

    def __init__(self, d_model: int, hidden_dim: int, num_basis: int = 12,
                 dropout: float = 0.1, num_types: int = 0):
        super().__init__()
        self.num_basis = num_basis

        self.shared_net = nn.Sequential(
            nn.Linear(d_model, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.residual_proj = nn.Linear(d_model, hidden_dim)

        self.alpha_head = nn.Linear(hidden_dim, num_basis)
        self.beta_head = nn.Linear(hidden_dim, num_basis)
        self.delta_head = nn.Linear(hidden_dim, num_basis)

        self.mark_conditioned = num_types > 0
        if self.mark_conditioned:
            self.type_alpha_bias = nn.Embedding(num_types, num_basis)
            self.type_beta_bias = nn.Embedding(num_types, num_basis)
            self.type_delta_bias = nn.Embedding(num_types, num_basis)
            nn.init.zeros_(self.type_alpha_bias.weight)
            nn.init.zeros_(self.type_beta_bias.weight)
            nn.init.zeros_(self.type_delta_bias.weight)

        with torch.no_grad():
            self.beta_head.bias.copy_(torch.linspace(-4.0, 6.0, num_basis))
            self.alpha_head.bias.fill_(0.0)
            self.delta_head.bias.copy_(torch.linspace(-2.0, 2.0, num_basis))

    def forward(self, h: torch.Tensor,
                type_ids: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (alpha, beta, delta) all (batch, seq, M)."""
        feat = self.shared_net(h) + 0.1 * self.residual_proj(h)
        a_logits = self.alpha_head(feat)
        b_logits = self.beta_head(feat)
        d_logits = self.delta_head(feat)

        if self.mark_conditioned and type_ids is not None:
            a_logits = a_logits + self.type_alpha_bias(type_ids)
            b_logits = b_logits + self.type_beta_bias(type_ids)
            d_logits = d_logits + self.type_delta_bias(type_ids)

        alpha = F.softplus(a_logits)           # α > 0
        beta = F.softplus(b_logits) + 1e-6     # β > 0
        delta = d_logits                        # unconstrained
        return alpha, beta, delta


def csb_cumulative_intensity(alpha: torch.Tensor, beta: torch.Tensor,
                             delta: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Λ(τ) = Σ_m α_m · [softplus(β_m·τ + δ_m) − softplus(δ_m)]"""
    # Accept tau without basis axis for both (B,) and (B, T) layouts.
    if tau.dim() == alpha.dim() - 1:
        tau = tau.unsqueeze(-1)
    arg = beta * tau + delta                    # (..., M)
    return (alpha * (F.softplus(arg) - F.softplus(delta))).sum(dim=-1)


def csb_intensity(alpha: torch.Tensor, beta: torch.Tensor,
                  delta: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """λ(τ) = Σ_m α_m · β_m · σ(β_m·τ + δ_m)"""
    # Accept tau without basis axis for both (B,) and (B, T) layouts.
    if tau.dim() == alpha.dim() - 1:
        tau = tau.unsqueeze(-1)
    return (alpha * beta * torch.sigmoid(beta * tau + delta)).sum(dim=-1)


# =============================================================================
# Gauss-Legendre Quadrature head (SurF-GLQ, paper Eq. 9)
# =============================================================================

def _gauss_legendre_nodes_weights(Q: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Q-point Gauss-Legendre nodes and weights on [-1, 1] via numpy."""
    nodes, weights = np.polynomial.legendre.leggauss(Q)
    return torch.tensor(nodes, dtype=torch.float32), torch.tensor(weights, dtype=torch.float32)


class GaussLegendreQuadratureHead(nn.Module):
    """Free-form positive intensity integrated by fixed-point Gauss-Legendre quadrature.

    λ̃(Δt | h) = softplus(f_θ(Δt, h))  where f_θ is an unconstrained MLP.

    Λ(Δt | h) = (Δt/2) · Σ_q w_q · λ̃((Δt/2)(1 + x_q), h)

    Architecture upgrades (vs. baseline GLQ):
    - Deeper time encoder (log1p domain + residual) for smoother λ(Δt).
    - Residual intensity trunk so gradients flow more easily.
    - Optional low-rank mark interaction (type → hidden bias) instead of scalar bias only.
    - ``get_type_branch_features``: MLP(h) + log λ at reference Δt (MoE-like coupling for the type head).
    """

    def __init__(self, d_model: int, hidden_dim: int, num_quad_points: int = 8,
                 dropout: float = 0.1, num_types: int = 0,
                 type_branch_out_dim: int = 24, num_log_intensity_refs: int = 3):
        super().__init__()
        self.d_model = d_model
        self.num_quad_points = num_quad_points
        self.type_branch_out_dim = int(type_branch_out_dim)
        self.num_log_intensity_refs = int(num_log_intensity_refs)

        nodes, weights = _gauss_legendre_nodes_weights(num_quad_points)
        self.register_buffer('gl_nodes', nodes)    # (Q,)
        self.register_buffer('gl_weights', weights)  # (Q,)

        time_feat_dim = 32
        self.time_feat_dim = time_feat_dim
        # Encode Δt in log1p space (matches typical inter-arrival scales better than raw Δt alone).
        self.time_proj = nn.Sequential(
            nn.Linear(1, time_feat_dim),
            nn.LayerNorm(time_feat_dim),
            nn.GELU(),
            nn.Linear(time_feat_dim, time_feat_dim),
            nn.LayerNorm(time_feat_dim),
            nn.GELU(),
        )

        d_in = d_model + time_feat_dim
        self.intensity_in_proj = nn.Linear(d_in, hidden_dim)
        self.intensity_residual = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.intensity_out = nn.Linear(hidden_dim, 1)

        self.mark_conditioned = num_types > 0
        if self.mark_conditioned:
            self.type_bias = nn.Embedding(num_types, 1)
            nn.init.zeros_(self.type_bias.weight)
            # Low-rank mark modulation of the hidden state (stronger than scalar on raw).
            r = max(4, min(32, hidden_dim // 4))
            self.type_hidden_bias = nn.Embedding(num_types, r)
            self.type_hidden_proj = nn.Linear(r, hidden_dim, bias=False)
            nn.init.zeros_(self.type_hidden_bias.weight)

        # Type predictor "intensity" branch: MoE uses 2J explicit scalars; we approximate with
        # MLP features + a few fixed-point log-intensities.
        slots = min(self.num_log_intensity_refs, self.type_branch_out_dim)
        self.num_log_slots = int(slots)
        self._n_mlp_type = self.type_branch_out_dim - self.num_log_slots
        if self._n_mlp_type > 0:
            mid = min(hidden_dim, max(64, d_model))
            self.type_branch_mlp = nn.Sequential(
                nn.Linear(d_model, mid),
                nn.LayerNorm(mid),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(mid, self._n_mlp_type),
            )
        else:
            self.type_branch_mlp = None
        # Reference Δt (raw time) for summary λ̃(Δt|h): 0 plus a spread up to ~2 time units.
        if self.num_log_slots == 0:
            self.register_buffer('type_ref_dt', torch.zeros(0, dtype=torch.float32))
        else:
            r = torch.zeros(self.num_log_slots, dtype=torch.float32)
            r[0] = 0.0
            if self.num_log_slots > 1:
                r[1:] = torch.linspace(1e-4, 2.0, self.num_log_slots - 1)
            self.register_buffer('type_ref_dt', r.contiguous())

    def _eval_intensity_pre_softplus(self, h: torch.Tensor, dt: torch.Tensor,
                                     type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Raw f(dt,h) before softplus (for sharing mark bias)."""
        if dt.dim() < h.dim():
            dt = dt.unsqueeze(-1)
        # log1p stabilizes scale; keep sign of dt via clamp
        dt_safe = dt.clamp(min=0.0)
        t_in = torch.log1p(dt_safe)
        t_feat = self.time_proj(t_in)
        inp = torch.cat([h, t_feat], dim=-1)
        z0 = self.intensity_in_proj(inp)
        if self.mark_conditioned and type_ids is not None:
            z0 = z0 + self.type_hidden_proj(self.type_hidden_bias(type_ids))
        z = self.intensity_residual(z0) + z0
        raw = self.intensity_out(z).squeeze(-1)
        if self.mark_conditioned and type_ids is not None:
            raw = raw + self.type_bias(type_ids).squeeze(-1)
        return raw

    def _eval_intensity(self, h: torch.Tensor, dt: torch.Tensor,
                        type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """λ̃(dt | h) = softplus(f(dt, h))."""
        return F.softplus(self._eval_intensity_pre_softplus(h, dt, type_ids))

    def get_type_branch_features(
        self, h: torch.Tensor, type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Features for TypePredictorHead intensity branch (same width as MoE's 2J scalars).

        Concatenates MLP(context) with log λ̃(Δt_k | h) at a few fixed Δt_k so the type head
        sees explicit rate information, not only a linear projection of h.
        """
        B, S, _ = h.shape
        device, dtype = h.device, h.dtype
        parts = []
        if self.type_branch_mlp is not None:
            parts.append(self.type_branch_mlp(h))
        if self.num_log_slots > 0:
            refs = self.type_ref_dt.to(device=device, dtype=dtype)
            log_lams = []
            for k in range(self.num_log_slots):
                t_k = torch.full((B, S), float(refs[k].item()), device=device, dtype=dtype)
                lam_k = self._eval_intensity(h, t_k, type_ids)
                log_lams.append(torch.log(lam_k.clamp(min=1e-8)))
            parts.append(torch.stack(log_lams, dim=-1))
        return torch.cat(parts, dim=-1)

    def forward(self, h: torch.Tensor,
                type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Returns h (pass-through) — GLQ head stores h for later tau-dependent eval."""
        return h

    def compute_cumulative_and_intensity(
        self, h: torch.Tensor, tau: torch.Tensor,
        type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (Lambda, lambda) at given tau values.

        Args:
            h:   (batch, seq, d_model)
            tau: (batch, seq) inter-arrival times
        Returns:
            Lambda: (batch, seq)
            lam:    (batch, seq)
        """
        lam = self._eval_intensity(h, tau, type_ids)

        half_tau = (tau / 2.0).unsqueeze(-1)          # (batch, seq, 1)
        eval_pts = half_tau * (1.0 + self.gl_nodes)   # (batch, seq, Q)

        B, S = h.shape[:2]
        Q = self.num_quad_points
        h_exp = h.unsqueeze(-2).expand(B, S, Q, -1)   # (batch, seq, Q, d_model)
        tid_exp = None
        if type_ids is not None:
            tid_exp = type_ids.unsqueeze(-1).expand(B, S, Q)

        lam_q = self._eval_intensity(
            h_exp.reshape(B * S * Q, -1),
            eval_pts.reshape(B * S * Q),
            type_ids=tid_exp.reshape(B * S * Q) if tid_exp is not None else None,
        ).reshape(B, S, Q)                             # (batch, seq, Q)

        Lambda = half_tau.squeeze(-1) * (self.gl_weights * lam_q).sum(dim=-1)
        return Lambda, lam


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
# Unified amortized cumulative intensity losses (Eq. 6 and 13 from the paper)
# These operate on pre-computed Lambda (cumulative intensity) and lambda
# (instantaneous intensity) values, so they work for MoE, CSB, and GLQ.
# =============================================================================

def amortized_nll_loss(
    Lambda_vals: torch.Tensor,
    lambda_vals: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    Lambda_survival: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Amortized NLL loss (paper Eq. 6).

    L = sum_i Lambda(tau_i | h_{i-1}) + Lambda(DeltaT | h_N)
      - sum_i log lambda(tau_i | h_{i-1})

    Args:
        Lambda_vals:    (batch, N) cumulative intensity at each inter-arrival
        lambda_vals:    (batch, N) instantaneous intensity at each inter-arrival
        mask:           (batch, N) valid-event mask (1=valid, 0=pad)
        Lambda_survival:(batch,)   cumulative intensity over right-censored interval
    """
    log_lambda = torch.log(lambda_vals.clamp(min=1e-8))

    if mask is not None:
        Lambda_masked = Lambda_vals * mask
        log_lambda_masked = log_lambda * mask
    else:
        Lambda_masked = Lambda_vals
        log_lambda_masked = log_lambda

    nll = Lambda_masked.sum(dim=-1) - log_lambda_masked.sum(dim=-1)

    if Lambda_survival is not None:
        nll = nll + Lambda_survival

    return nll.mean()


def amortized_matching_loss(
    Lambda_vals: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    Lambda_survival: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Intensity matching regularizer (paper Eq. 13).

    L_match = sum_i (Lambda(tau_i | h_{i-1}) - 1)^2 + Lambda(DeltaT | h_N)^2

    By the TRT, Lambda(tau_i) should be Exp(1) with E[.] = 1.
    """
    if mask is not None:
        deviation = (Lambda_vals - 1.0) ** 2 * mask
        num_events = mask.sum().clamp(min=1.0)
    else:
        deviation = (Lambda_vals - 1.0) ** 2
        num_events = torch.tensor(Lambda_vals.numel(), dtype=Lambda_vals.dtype,
                                  device=Lambda_vals.device)

    loss = deviation.sum() / num_events

    if Lambda_survival is not None:
        loss = loss + (Lambda_survival ** 2).mean()

    return loss


# =============================================================================
# Type refinement tower — lightweight causal transformer for type-focused context
# =============================================================================

class TypeRefinementTower(nn.Module):
    """Lightweight causal transformer stack on top of encoder output for type prediction.
    
    Gives type prediction a dedicated attention pass over the sequence (e.g. "after A, B
    is likely") without sharing the main encoder's capacity with time. Same in/out shape as
    encoder output; use type_refinement_layers=0 to disable.
    """
    def __init__(
        self,
        d_model: int,
        num_layers: int,
        nhead: int = 4,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        dim_ff = dim_feedforward or min(4 * d_model, 512)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_ff,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_mask=causal_mask, src_key_padding_mask=src_key_padding_mask)
        return x


# =============================================================================
# Type predictor head — two-branch (context + intensity) for better type prediction
# =============================================================================

class TypePredictorHead(nn.Module):
    """Improved type prediction: context + intensity + tau branches, then gated fusion.
    
    - Context branch: deeper MLP on encoder output for richer event-type reasoning.
    - Intensity branch: small MLP on weights/rates so when-to-happen helps what-type.
    - Tau branch: embeds the inter-arrival time so the model knows *when* the next event
      occurs before deciding *what type* it is (per paper: predict type after time).
    - Gated fusion: learned mix of all branches before final projection.
    """
    def __init__(
        self,
        d_model: int,
        intensity_dim: int,
        hidden_dim: int,
        type_embedding_dim: int,
        tau_dim: int = 0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.intensity_dim = intensity_dim
        self.tau_dim = tau_dim

        # Context branch: encoder state -> type-relevant features (2 layers + residual)
        self.context_fc1 = nn.Linear(d_model, hidden_dim)
        self.context_ln1 = nn.LayerNorm(hidden_dim)
        self.context_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.context_ln2 = nn.LayerNorm(hidden_dim)
        self.context_drop = nn.Dropout(dropout * 0.5)

        # Intensity branch: weights/rates -> small contribution to type
        self.intensity_fc = nn.Sequential(
            nn.Linear(intensity_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Tau branch: inter-arrival time embedding -> type-relevant signal
        if tau_dim > 0:
            self.tau_fc = nn.Sequential(
                nn.Linear(tau_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.3),
                nn.Linear(hidden_dim // 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            n_branches = 3
        else:
            self.tau_fc = None
            n_branches = 2

        # Gated fusion: learn how much to use each branch
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * n_branches, hidden_dim),
            nn.Sigmoid(),
        )

        # Project fused representation to type embedding space
        self.out_fc = nn.Linear(hidden_dim, type_embedding_dim)
        self.out_ln = nn.LayerNorm(type_embedding_dim)

    def forward(self, type_input: torch.Tensor, tau_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        context = type_input[..., : self.d_model]
        intensity = type_input[..., self.d_model :]

        # Context branch with residual
        h = self.context_ln1(F.gelu(self.context_fc1(context)))
        h = h + self.context_ln2(F.gelu(self.context_fc2(self.context_drop(h))))
        context_out = self.context_drop(h)

        intensity_out = self.intensity_fc(intensity)

        # Gated fusion with tau branch (zeros when tau_emb unavailable keeps gate shape consistent)
        if self.tau_fc is not None:
            if tau_emb is not None:
                tau_out = self.tau_fc(tau_emb)
            else:
                tau_out = torch.zeros_like(context_out)
            combined = torch.cat([context_out, intensity_out, tau_out], dim=-1)
        else:
            combined = torch.cat([context_out, intensity_out], dim=-1)

        g = self.gate(combined)
        fused = g * context_out + (1 - g) * intensity_out

        # Additive tau contribution: the gate modulates context vs intensity,
        # but tau information must also flow into the output (not just the gate).
        if self.tau_fc is not None and tau_emb is not None:
            fused = fused + tau_out

        return self.out_ln(self.out_fc(fused))


# =============================================================================
# SurFModel — Amortized cumulative intensity with MoE / CSB / GLQ variants
# =============================================================================

class SurFModel(nn.Module):
    """SurF model with amortized cumulative intensity (MoE / CSB / GLQ).

    Intensity variant options (intensity_variant):
    ───────────────────────────────────────────────
    'moe' — Mixture-of-Exponentials (closed-form, monotonically decaying between events)
    'csb' — Cumulative Softplus Basis (universal approximator, arbitrary intensity shapes)
    'glq' — Gauss-Legendre Quadrature (free-form positive intensity via MLP)

    All three implement the same amortized cumulative intensity framework:
    the network directly learns Λ_θ(Δt | h) and recovers λ_θ via differentiation.
    Training uses the unified loss L_SurF^Amort (Eq. 6) with optional matching
    regularizer (Eq. 13) and hybrid annealing (Eq. 14).

    Encoder backbone:
    ─────────────────
    Standard pre-norm nn.TransformerEncoder (norm_first=True), combined with:
        - MultiScaleTemporalEncoding / ContinuousTimeLinearEncoding
        - Intensity head  (MoE / CSB / GLQ)
        - TypePredictorHead          (context + intensity + tau branches)
        - forecast_sequence() / forecast_one_step()  (Newton's-method sampling)

    Optional conformer pre-encoder:
    ───────────────────────────────
    Set ``use_conformer_pre_encoder=True`` to inject a convolution-augmented
    representation immediately before the main encoder.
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
                 time_encoding: str = 'multiscale',
                 conv_kernel_size: int = 31,
                 use_conformer_pre_encoder: bool = False,
                 conformer_pre_encoder_layers: int = 1,
                 conformer_pre_encoder_scale: float = 1.0,
                 type_refinement_layers: int = 0,
                 type_refinement_heads: int = 4,
                 intensity_variant: str = 'moe',
                 num_csb_basis: int = 12,
                 num_glq_points: int = 8,
                 num_glq_log_intensity_refs: int = 3):
        super(SurFModel, self).__init__()
        self.epsilon = epsilon
        self.num_mix_components = num_mix_components
        self.time_encoding = time_encoding.lower()
        self.use_conformer_pre_encoder = bool(use_conformer_pre_encoder)
        self.conformer_pre_encoder_scale = float(conformer_pre_encoder_scale)
        self.intensity_variant = intensity_variant.lower()
        self.num_csb_basis = num_csb_basis
        self.num_glq_points = num_glq_points
        self.num_glq_log_intensity_refs = int(num_glq_log_intensity_refs)

        # Learnable time normalization parameters
        self.register_buffer('abs_time_mean', torch.tensor(0.0))
        self.register_buffer('abs_time_std', torch.tensor(1.0))
        self.register_buffer('inter_time_mean', torch.tensor(0.0))
        self.register_buffer('inter_time_std', torch.tensor(1.0))
        
        # Type embedding
        self.type_embedding = nn.Embedding(num_types, type_embedding_dim)

        # Temporal encodings: multiscale (sinusoidal) or CTLPE-style linear for irregular time
        d_time = time_embedding_dim // 2
        self.dtime = d_time
        if self.time_encoding == 'linear':
            self.absolute_time_embedding = ContinuousTimeLinearEncoding(time_embedding_dim, dropout=dropout * 0.5)
            self.inter_time_embedding = ContinuousTimeLinearEncoding(d_time, dropout=dropout)
        else:
            self.absolute_time_embedding = MultiScaleTemporalEncoding(
                time_embedding_dim, num_freq_bands=8, dropout=dropout * 0.5
            )
            self.inter_time_embedding = MultiScaleTemporalEncoding(
                d_time, num_freq_bands=6, dropout=dropout
            )

        d_model = time_embedding_dim + type_embedding_dim + d_time
        self.d_model = d_model

        self.sos_abs = nn.Parameter(torch.randn(1, 1, time_embedding_dim))

        # inter_time_embedding output dim = time_embedding_dim // 2 (which is d_time)
        self.sos_inter = nn.Parameter(torch.randn(1, 1, self.dtime))

        # Initialize them small so they don't explode the initial gradients
        nn.init.normal_(self.sos_abs, std=0.02)
        nn.init.normal_(self.sos_inter, std=0.02)

        # Input projection (residual MLP) for richer history representation before encoder
        self.input_projection = nn.Sequential(
            nn.Linear(d_model, min(transformer_ff_dim, d_model * 2)),
            nn.GELU(),
            nn.LayerNorm(min(transformer_ff_dim, d_model * 2)),
            nn.Linear(min(transformer_ff_dim, d_model * 2), d_model),
            nn.LayerNorm(d_model),
        )

        if self.use_conformer_pre_encoder and conformer_pre_encoder_layers > 0:
            self.conformer_pre_encoder = ConformerEncoderStack(
                d_model=d_model,
                nhead=transformer_heads,
                dim_feedforward=transformer_ff_dim,
                num_layers=int(conformer_pre_encoder_layers),
                dropout=dropout,
                conv_kernel_size=conv_kernel_size,
            )
        else:
            self.conformer_pre_encoder = None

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

        # Optional type refinement: causal transformer layers for type-only context (better type prediction)
        self.type_refinement_layers = type_refinement_layers
        if type_refinement_layers > 0:
            self.type_refinement_tower = TypeRefinementTower(
                d_model=d_model,
                num_layers=type_refinement_layers,
                nhead=min(type_refinement_heads, d_model // 4) or 1,
                dim_feedforward=min(transformer_ff_dim, 4 * d_model),
                dropout=dropout,
            )
        else:
            self.type_refinement_tower = None

        # Tau embedding for type head: embed the target inter-arrival time so type conditions on time
        self.tau_type_dim = d_time
        self.tau_type_embedding = MultiScaleTemporalEncoding(
            d_time, num_freq_bands=6, dropout=dropout
        )

        # Intensity head: variant-dependent (MoE / CSB / GLQ)
        if self.intensity_variant == 'csb':
            self.intensity_head = CumulativeSoftplusBasisHead(
                d_model=d_model,
                hidden_dim=pred_net_hidden_dim,
                num_basis=num_csb_basis,
                dropout=dropout,
                num_types=num_types,
            )
            # CSB outputs 3*M params (alpha, beta, delta) for type predictor's intensity branch
            intensity_param_dim = 3 * num_csb_basis
        elif self.intensity_variant == 'glq':
            intensity_param_dim = 2 * num_mix_components
            self.intensity_head = GaussLegendreQuadratureHead(
                d_model=d_model,
                hidden_dim=pred_net_hidden_dim,
                num_quad_points=num_glq_points,
                dropout=dropout,
                num_types=num_types,
                type_branch_out_dim=intensity_param_dim,
                num_log_intensity_refs=self.num_glq_log_intensity_refs,
            )
        else:
            # Default: MoE
            self.intensity_head = MixtureOfExponentialsHead(
                d_model=d_model,
                hidden_dim=pred_net_hidden_dim,
                num_components=num_mix_components,
                dropout=dropout,
                num_types=num_types,
            )
            intensity_param_dim = 2 * num_mix_components

        # Type predictor: three-branch (context + intensity + tau) then fuse
        self.type_net_input_dim = d_model + intensity_param_dim
        self.type_net = TypePredictorHead(
            d_model=d_model,
            intensity_dim=intensity_param_dim,
            hidden_dim=pred_net_hidden_dim,
            type_embedding_dim=type_embedding_dim,
            tau_dim=d_time,
            dropout=dropout,
        )

        # Direct logit projection for type classification (replaces dot-product with type_embedding.weight)
        self.type_classifier = nn.Linear(type_embedding_dim, num_types)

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

    def encode(self,
               abs_time_seq: torch.Tensor,
               inter_time_seq: torch.Tensor,
               type_seq: torch.Tensor,
               causal_mask: Optional[torch.Tensor] = None,
               src_key_padding_mask: Optional[torch.Tensor] = None,
               type_mask_prob: float = 0.0,
               force_mask_types: bool = False,
              ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode event history and produce intensity params + type-input representation.

        For MoE:
            Returns (type_input, weights, rates) where weights/rates are (batch, seq, J).
        For CSB:
            Returns (type_input, (alpha, beta, delta), None) — params are (batch, seq, M) each.
        For GLQ:
            Returns (type_input, encoder_output, None) — h is (batch, seq, d_model).
        """
        abs_time_seq, inter_time_seq = self.normalize_times(abs_time_seq, inter_time_seq)

        masked_type_seq = self._mask_type_sequence(
            type_seq, type_mask_prob=type_mask_prob, force_mask_types=force_mask_types
        )
        type_emb = self.type_embedding(masked_type_seq)
        abs_time_emb = self.absolute_time_embedding(abs_time_seq)
        inter_time_emb = self.inter_time_embedding(inter_time_seq)

        batch_size = abs_time_seq.size(0)
        sos_abs = self.sos_abs.expand(batch_size, -1, -1)
        sos_inter = self.sos_inter.expand(batch_size, -1, -1)
        abs_time_emb = torch.cat([sos_abs, abs_time_emb[:,1:]], dim=1)
        inter_time_emb = torch.cat([sos_inter, inter_time_emb[:,1:]], dim=1)

        history_input = torch.cat([type_emb, abs_time_emb, inter_time_emb], dim=-1)
        history_input = history_input + self.input_projection(history_input)

        if self.conformer_pre_encoder is not None:
            pre_ctx = self.conformer_pre_encoder(
                history_input,
                mask=causal_mask,
                src_key_padding_mask=src_key_padding_mask,
            )
            history_input = history_input + self.conformer_pre_encoder_scale * pre_ctx

        x = self.encoder(history_input, src_key_padding_mask=src_key_padding_mask, mask=causal_mask)
        type_context = self.type_refinement_tower(x, causal_mask, src_key_padding_mask) if self.type_refinement_tower is not None else x

        if self.intensity_variant == 'csb':
            alpha, beta, delta = self.intensity_head(x, type_ids=masked_type_seq)
            type_input = torch.cat([type_context, alpha, beta, delta], dim=-1)
            return type_input, (alpha, beta, delta), None
        elif self.intensity_variant == 'glq':
            self.intensity_head(x, type_ids=masked_type_seq)
            self._glq_encoder_out = x
            self._glq_type_ids = masked_type_seq
            glq_feat = self.intensity_head.get_type_branch_features(x, masked_type_seq)
            type_input = torch.cat([type_context, glq_feat], dim=-1)
            return type_input, x, None
        else:
            weights, rates = self.intensity_head(x, type_ids=masked_type_seq)
            type_input = torch.cat([type_context, weights, rates], dim=-1)
            return type_input, weights, rates

    def predict_types(self, type_input: torch.Tensor, tau: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Predict type logits from the type_input representation and optional tau.

        Args:
            type_input: (batch, seq_len, d_model + 2*J) from encode()
            tau:        (batch, seq_len) or (batch, seq_len, 1) inter-arrival times (raw)
        Returns:
            type_repr: (batch, seq_len, type_embedding_dim) — pass to type_classifier for logits
        """
        tau_emb = None
        if tau is not None:
            if tau.dim() == 2:
                tau = tau.unsqueeze(-1)
            # Normalize tau the same way the encoder normalizes inter-arrival times
            # so the type head sees a consistent distribution across datasets.
            normalized_tau = (torch.log1p(tau) - self.inter_time_mean) / self.inter_time_std
            tau_emb = self.tau_type_embedding(normalized_tau)
        return self.type_net(type_input, tau_emb=tau_emb)

    def forward(self, 
                abs_time_seq: torch.Tensor, 
                inter_time_seq: torch.Tensor,
                type_seq: torch.Tensor, 
                causal_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None,
                target_tau: Optional[torch.Tensor] = None,
                type_mask_prob: float = 0.0,
                force_mask_types: bool = False,
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            abs_time_seq:   (batch, seq_len, 1)
            inter_time_seq: (batch, seq_len, 1)
            type_seq:       (batch, seq_len)
            causal_mask / src_key_padding_mask: optional masks
            target_tau:     (batch, seq_len, 1) ground-truth next-event inter-arrival times
                            for tau-conditioned type prediction (training only; None at inference)

        Returns:
            type_logits: (batch, seq_len, type_embedding_dim)
            weights:     (batch, seq_len, J) mixture weights w_j > 0
            rates:       (batch, seq_len, J) decay rates γ_j > 0
        """
        type_input, weights, rates = self.encode(
            abs_time_seq, inter_time_seq, type_seq, causal_mask, src_key_padding_mask,
            type_mask_prob=type_mask_prob, force_mask_types=force_mask_types)
        type_logits = self.predict_types(type_input, tau=target_tau)
        return type_logits, weights, rates

    # ─────────────────────────────────────────────────────────────
    # Amortized cumulative intensity: unified Λ / λ computation
    # ─────────────────────────────────────────────────────────────

    def compute_cumulative_and_intensity(
        self,
        head_out,
        tau: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (Lambda, lambda) for the current intensity variant.

        Args:
            head_out: output of encode() — second return value
                MoE: (weights, rates) tuple unpacked as head_out=weights, with rates from encode
                CSB: (alpha, beta, delta) tuple
                GLQ: encoder hidden state h
            tau: (batch, seq) inter-arrival times

        Returns:
            Lambda: (batch, seq) cumulative intensity Λ(τ | h)
            lam:    (batch, seq) instantaneous intensity λ(τ | h)
        """
        if self.intensity_variant == 'csb':
            alpha, beta, delta = head_out
            Lambda = csb_cumulative_intensity(alpha, beta, delta, tau)
            lam = csb_intensity(alpha, beta, delta, tau)
            return Lambda, lam
        elif self.intensity_variant == 'glq':
            h = head_out
            type_ids = getattr(self, '_glq_type_ids', None)
            return self.intensity_head.compute_cumulative_and_intensity(h, tau, type_ids)
        else:
            weights, rates = head_out
            Lambda = moe_integral(weights, rates, tau)
            lam = moe_intensity_at_tau(weights, rates, tau)
            return Lambda, lam

    def _newton_solve(
        self,
        head_out,
        z: torch.Tensor,
        max_dt: float,
        n_iter: int = 8,
    ) -> torch.Tensor:
        """Newton's method to solve Λ(Δt | h) = z for Δt (paper Eq. 15-16).

        Works for all intensity variants. Uses:
            Δt^{n+1} = Δt^n - (Λ(Δt^n) - z) / λ(Δt^n)

        Args:
            head_out: intensity parameters from encode() — variant-specific
            z: (batch,) or (batch, N) target cumulative intensity values
            max_dt: upper clamp for Newton iterates
            n_iter: number of Newton iterations

        Returns:
            dt: same shape as z, the solved inter-arrival times
        """
        eps = self.epsilon

        if self.intensity_variant == 'csb':
            alpha, beta, delta = head_out
            lam_0 = csb_intensity(alpha, beta, delta, torch.zeros_like(z))
            dt = z / lam_0.clamp(min=eps)
            for _ in range(n_iter):
                dt = dt.clamp(min=eps, max=max_dt)
                Lambda = csb_cumulative_intensity(alpha, beta, delta, dt)
                lam = csb_intensity(alpha, beta, delta, dt)
                dt = dt - (Lambda - z) / lam.clamp(min=eps)
            return dt.clamp(min=eps, max=max_dt)

        elif self.intensity_variant == 'glq':
            h = head_out
            type_ids = getattr(self, '_glq_type_ids', None)
            squeeze_back = False
            # One-step forecasting passes h as (B, 1, D) and z as (B,).
            # Align z to (B, 1) so dt/tau features remain rank-compatible with h.
            if h.dim() == 3 and z.dim() == 1 and h.size(1) == 1:
                z = z.unsqueeze(-1)
                squeeze_back = True
            # Sampling often passes only the last position h: (B, 1, D) while _glq_type_ids
            # is still (B, L) from encode — align so embedding bias matches h.
            if type_ids is not None and h.dim() == 3 and h.size(1) != type_ids.size(1):
                if h.size(1) == 1:
                    type_ids = type_ids[:, -1:]
                else:
                    type_ids = type_ids[:, : h.size(1)]
            # GLQ initial guess: λ(0) = softplus(f(0, h))
            lam_0 = self.intensity_head._eval_intensity(h, torch.zeros_like(z), type_ids)
            dt = z / lam_0.clamp(min=eps)
            for _ in range(n_iter):
                dt = dt.clamp(min=eps, max=max_dt)
                Lambda, lam = self.intensity_head.compute_cumulative_and_intensity(
                    h, dt, type_ids)
                dt = dt - (Lambda - z) / lam.clamp(min=eps)
            dt = dt.clamp(min=eps, max=max_dt)
            if squeeze_back:
                dt = dt.squeeze(-1)
            return dt

        else:
            # MoE
            w, g = head_out
            w = w.clamp(min=eps)
            g = g.clamp(min=eps, max=1e2)
            lambda_0 = w.sum(dim=-1)
            initial_dt = z / lambda_0.clamp(min=eps)
            dt = initial_dt.clone()
            for _ in range(n_iter):
                dt = dt.clamp(min=eps, max=max_dt)
                exp_term = torch.exp(-g * dt.unsqueeze(-1))
                F_val = ((w / g) * (1.0 - exp_term)).sum(dim=-1)
                F_prime = (w * exp_term).sum(dim=-1)
                dt = dt - (F_val - z) / F_prime.clamp(min=eps)
            dt = dt.clamp(min=eps, max=max_dt)
            # Fall back where Newton didn't converge
            exp_final = torch.exp(-g * dt.unsqueeze(-1))
            F_final = ((w / g) * (1.0 - exp_final)).sum(dim=-1)
            not_converged = (F_final - z).abs() > 0.1
            dt = torch.where(not_converged,
                             initial_dt.clamp(min=eps, max=max_dt), dt)
            return dt

    # ─────────────────────────────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────────────────────────────

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True

    def init_weights(self, type='kaiming'):
        skip_patterns = ('rate_head', 'type_weight_bias', 'type_rate_bias')
        for name, param in self.named_parameters():
            if any(p in name for p in skip_patterns):
                continue
            if 'weight' in name and param.dim() > 1:
                if type == 'kaiming':
                    nn.init.kaiming_normal_(param)
                elif type == 'xavier':
                    nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def _mask_type_sequence(
        self,
        type_seq: torch.Tensor,
        type_mask_prob: float = 0.0,
        force_mask_types: bool = False,
    ) -> torch.Tensor:
        """Mask type inputs to token id 0 for leave-one-out robustness."""
        if force_mask_types:
            return torch.where(type_seq != 0, torch.zeros_like(type_seq), type_seq)
        if self.training and type_mask_prob > 0.0:
            drop = torch.rand_like(type_seq.float()) < float(type_mask_prob)
            to_mask = drop & (type_seq != 0)
            return torch.where(to_mask, torch.zeros_like(type_seq), type_seq)
        return type_seq

    # ─────────────────────────────────────────────────────────────
    # Forecasting (CHANGED: Newton's method replaces quadratic)
    # ─────────────────────────────────────────────────────────────

    def _extract_last_head_out(self, head_out, rates_or_none, idx=-1):
        """Extract head params at a single position for Newton solve."""
        if self.intensity_variant == 'csb':
            alpha, beta, delta = head_out
            return (alpha[:, idx, :], beta[:, idx, :], delta[:, idx, :])
        elif self.intensity_variant == 'glq':
            return head_out[:, idx:idx+1, :] if idx != -1 else head_out[:, -1:, :]
        else:
            w = head_out[:, idx, :]
            r = rates_or_none[:, idx, :]
            return (w, r)

    def _set_forecast_mode(self, enable_dropout_stochasticity: bool = False) -> None:
        """Inference mode with optional MC-dropout (dropout-only train mode)."""
        self.eval()
        if enable_dropout_stochasticity:
            for module in self.modules():
                if isinstance(module, nn.Dropout):
                    module.train()

    @torch.no_grad()
    def forecast_sequence(self, context_seqs: List[EventSequence], forecast_horizon: int, verbose: bool = False,
                          max_forecast_dt: float = None,
                          valid_type_ids: Optional[List[int]] = None,
                          deterministic: bool = False,
                          force_mask_types: bool = False,
                          enable_dropout_stochasticity: bool = False) -> List[EventSequence]:
        """Autoregressive forecasting via inverse transform sampling (paper Eq. 15-16).

        Solves Λ_θ(Δt | h) = z via Newton's method for all intensity variants.

        Args:
            valid_type_ids: restrict type predictions to this set of global type indices.
            deterministic: if True, use z=1 (expected inter-arrival) instead of sampling.
        """
        self._set_forecast_mode(enable_dropout_stochasticity=enable_dropout_stochasticity)
        device = next(self.parameters()).device

        if max_forecast_dt is None:
            all_inter = []
            for s in context_seqs:
                all_inter.extend(s.inter_times[1:])
            observed_max = max(all_inter) if all_inter else 1.0
            max_forecast_dt = observed_max * 10.0
        num_types = self.type_embedding.num_embeddings

        type_mask = None
        if valid_type_ids is not None:
            safe_valid_type_ids = []
            seen = set()
            for tid in valid_type_ids:
                tid = int(tid)
                if 0 <= tid < num_types and tid not in seen:
                    safe_valid_type_ids.append(tid)
                    seen.add(tid)
            if safe_valid_type_ids:
                type_mask = torch.full((num_types,), float('-inf'), device=device)
                for tid in safe_valid_type_ids:
                    type_mask[tid] = 0.0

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

            type_input, head_out, rates_or_none = self.encode(
                abs_time_seq=history_times.unsqueeze(-1),
                inter_time_seq=time_deltas.unsqueeze(-1),
                type_seq=history_types,
                causal_mask=causal_mask,
                src_key_padding_mask=None,
                force_mask_types=force_mask_types)

            last_head = self._extract_last_head_out(head_out, rates_or_none)

            if deterministic:
                z = torch.ones(batch_size, device=device)
            else:
                u = torch.rand(batch_size, 1, device=device).clamp(min=1e-8)
                z = -torch.log(u).squeeze(-1)

            dt = self._newton_solve(last_head, z, max_forecast_dt)
            inter_times = dt.unsqueeze(-1)
            next_times = history_times[:, -1:] + inter_times

            type_repr = self.predict_types(type_input[:, -1:, :], tau=inter_times)
            type_logits = self.type_classifier(type_repr)
            if type_mask is not None:
                type_logits = type_logits + type_mask.unsqueeze(0).unsqueeze(0)
            next_types = type_logits.argmax(dim=-1)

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

    @torch.no_grad()
    def forecast_one_step(
        self, 
        sequences: List[EventSequence], 
        max_forecast_dt: float = None,
        valid_type_ids: Optional[List[int]] = None,
        deterministic: bool = False,
        force_mask_types: bool = False,
        enable_dropout_stochasticity: bool = False,
    ) -> List[EventSequence]:
        """One-step forecast for all intensity variants using unified Newton solve."""
        self._set_forecast_mode(enable_dropout_stochasticity=enable_dropout_stochasticity)
        device = next(self.parameters()).device
        batch_size = len(sequences)

        if max_forecast_dt is None:
            all_inter = []
            for s in sequences:
                all_inter.extend(s.inter_times[1:])
            observed_max = max(all_inter) if all_inter else 1.0
            max_forecast_dt = observed_max * 10.0

        lengths = [len(s.times) for s in sequences]
        max_len = max(lengths)

        pad_abs_times = torch.zeros((batch_size, max_len, 1), device=device)
        pad_inter_times = torch.zeros((batch_size, max_len, 1), device=device)
        pad_types = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        src_key_padding_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)

        for i, seq in enumerate(sequences):
            l = lengths[i]
            pad_abs_times[i, :l, 0] = torch.tensor(seq.times, device=device)
            pad_inter_times[i, :l, 0] = torch.tensor(seq.inter_times, device=device)
            pad_types[i, :l] = torch.tensor(seq.types, device=device)
            src_key_padding_mask[i, l:] = True

        causal_mask = torch.triu(torch.ones((max_len, max_len), device=device), diagonal=1).bool()

        type_input, head_out, rates_or_none = self.encode(
            abs_time_seq=pad_abs_times,
            inter_time_seq=pad_inter_times,
            type_seq=pad_types,
            causal_mask=causal_mask,
            src_key_padding_mask=src_key_padding_mask,
            force_mask_types=force_mask_types
        )

        batch_indices = torch.arange(batch_size, device=device)
        last_event_indices = torch.tensor(lengths, device=device, dtype=torch.long) - 1

        # Extract params at the last valid position per sequence
        if self.intensity_variant == 'csb':
            alpha, beta, delta = head_out
            last_head = (
                alpha[batch_indices, last_event_indices, :],
                beta[batch_indices, last_event_indices, :],
                delta[batch_indices, last_event_indices, :],
            )
        elif self.intensity_variant == 'glq':
            last_head = head_out[batch_indices, last_event_indices, :].unsqueeze(1)
        else:
            w = head_out[batch_indices, last_event_indices, :]
            r = rates_or_none[batch_indices, last_event_indices, :]
            last_head = (w, r)

        if deterministic:
            z = torch.ones(batch_size, device=device)
        else:
            z = -torch.log(torch.rand(batch_size, device=device).clamp(min=1e-8))

        dt = self._newton_solve(last_head, z, max_forecast_dt)

        last_type_input = type_input[batch_indices, last_event_indices, :].unsqueeze(1)
        inter_times_tensor = dt.unsqueeze(-1)
        type_repr = self.predict_types(last_type_input, tau=inter_times_tensor)
        type_logits = self.type_classifier(type_repr).squeeze(1)

        if valid_type_ids is not None:
            num_types = self.type_embedding.num_embeddings
            safe_valid_type_ids = []
            seen = set()
            for tid in valid_type_ids:
                tid = int(tid)
                if 0 <= tid < num_types and tid not in seen:
                    safe_valid_type_ids.append(tid)
                    seen.add(tid)
            if safe_valid_type_ids:
                type_mask_t = torch.full((num_types,), float('-inf'), device=device)
                valid_idx = torch.tensor(safe_valid_type_ids, device=device, dtype=torch.long)
                type_mask_t[valid_idx] = 0.0
                type_logits = type_logits + type_mask_t.unsqueeze(0)

        next_types = type_logits.argmax(dim=-1)

        return [
            EventSequence([{
                'idx_event': len(sequences[i].events) + 1,
                'type_event': next_types[i].item(),
                'time_since_start': sequences[i].times[-1] + dt[i].item(),
                'time_since_last_event': dt[i].item()
            }]) for i in range(batch_size)
        ]