
import os
import math
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.integrate import solve_ivp, quad
from scipy.stats import expon, weibull_min
from lifelines import KaplanMeierFitter
from typing import List, Optional, Tuple, Callable
from torchdiffeq import odeint
from lifelines import CoxPHFitter
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
from lifelines.utils import concordance_index
from sklearn.metrics import brier_score_loss
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
import matplotlib.patches as mpatches

# Set global style parameters
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'figure.titlesize': 18,
    'lines.linewidth': 2.5,
    'lines.markersize': 8,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'axes.grid': True,
    'axes.axisbelow': True,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white'
})

# Define a professional color palette
COLORS = {
    'true': '#2E7D32',  # Dark green
    'predicted': '#D32F2F',  # Dark red
    'generated': '#7B1FA2',  # Dark purple
    'events': '#1976D2',  # Dark blue
    'censored': '#F57C00',  # Dark orange
    'kmf': '#00796B',  # Teal
    'cox': '#303F9F',  # Indigo
    'rsf': '#C2185B',  # Pink
    'initial': '#FBC02D',  # Amber
    'surf': '#D32F2F'  # Dark red (same as predicted)
}
# Set style for better plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class SurvivalDataGenerator:
    """Generate synthetic survival data with known ground truth"""
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        torch.manual_seed(seed)

    def generate_weibull_data(self,
                              n_samples: int = 1000,
                              shape: float = 2.0,
                              scale: float = 5.0,
                              censoring_rate: float = 0.3
                              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 1) sample true event times
        true_times = np.random.weibull(shape, n_samples) * scale

        # 2) choose a fixed censoring time so that approximately
        #    `censoring_rate` fraction of samples exceed it
        censor_time = np.percentile(true_times, 100 * (1 - censoring_rate))

        # 3) apply right‐censoring at that fixed time
        observed = np.minimum(true_times, censor_time)
        censored = (true_times > censor_time).astype(int)

        return observed, censored, true_times

    def generate_mixed_hazard_data(self,
                               n_samples: int = 1000,
                               censoring_rate: float = 0.25,
                               covariate_effect_type: str = 'non_proportional'
                               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Callable]:
        """
        Generates survival data with a mixed (time-varying) baseline hazard
        and potentially a covariate with a non-proportional effect.

        Args:
            n_samples: Number of samples to generate.
            censoring_rate: Approximate rate of censoring.
            covariate_effect_type: 'none', 'proportional', 'non_proportional'
        Returns:
            Tuple: (observed_times, censoring_indicators, true_event_times, covariates, hazard_func)
        """

        # Generate a single covariate (e.g., a continuous one)
        covariates = np.random.normal(loc=0.0, scale=1.0, size=n_samples) # Example: standard normal covariate

        # Define a complex baseline hazard function
        def baseline_hazard(t: float) -> float:
            return 0.1 + 0.3 * np.sin(t / 2) + 0.05 * t + 0.01 * np.exp(-t/5)

        # Define covariate effect function
        def covariate_effect(t: float, x: float, effect_type: str) -> float:
            if effect_type == 'none':
                return 0.0
            elif effect_type == 'proportional':
                # Simple proportional hazard: hazard(t,x) = hazard_0(t) * exp(beta * x)
                # Let beta = 0.5
                return 0.5 * x
            elif effect_type == 'non_proportional':
                # Non-proportional hazard: effect changes over time
                # Example 1: effect fades over time
                # return 0.5 * x * np.exp(-t / 5.0)
                # Example 2: effect has a peak/trough over time
                return 0.5 * x * (1 + np.sin(t / 3)) # Effect varies sinusoidally with time
            else:
                raise ValueError("Invalid covariate_effect_type")

        # Define the full hazard function for a given sample (t, x)
        def full_hazard_func(t: float, x: float) -> float:
            return baseline_hazard(t) * np.exp(covariate_effect(t, x, covariate_effect_type))

        # 1) Sample event times by inversion
        # We need to numerically solve for t given the cumulative hazard.
        true_times: List[float] = []
        for i in range(n_samples):
            ui = np.random.uniform(0, 1)
            target_cum_hazard = -np.log(ui)
            
            x_i = covariates[i]

            # Define a cumulative hazard for a specific x_i
            def sample_cum_hazard(t: float) -> float:
                # Integrate the full_hazard_func for a specific x_i
                result, _ = quad(lambda s: full_hazard_func(s, x_i), 0, t)
                return result

            # Use bisection method to find t
            low, high = 0.0, 30.0 # Increased upper bound for potentially longer times
            mid = (low + high) / 2 # Initialize mid
            
            # Check if target_cum_hazard is already exceeded at low
            if sample_cum_hazard(low) >= target_cum_hazard:
                true_times.append(low)
                continue
            
            # Check if high is too low
            if sample_cum_hazard(high) < target_cum_hazard:
                # If even at high, target is not met, this sample has a very long event time
                # We can cap it or re-sample, for simplicity let's cap it at high
                true_times.append(high)
                continue
                
            for _ in range(100): # Max iterations for bisection
                if high - low < 1e-5: # Tolerance for convergence
                    break
                mid = (low + high) / 2
                if sample_cum_hazard(mid) < target_cum_hazard:
                    low = mid
                else:
                    high = mid
            true_times.append(mid)

        true_times = np.array(true_times)

        # 2) Generate random censoring times for each sample
        #    Set some censoring distribution — e.g., uniform between 0 and max(true_times)
        #    To make censoring more challenging, let's tie it to the true times somewhat.
        #    For example, censoring times could be sampled from a distribution related to true times.
        #    Let's keep it simple for now: uniform, but with an upper bound that makes censoring likely.
        
        # Calculate a censoring threshold such that approximately `censoring_rate` of samples are censored
        # This will make the censoring somewhat "informative" (related to longer true times)
        censor_percentile_val = np.percentile(true_times, 100 * (1 - censoring_rate))
        
        # Sample censoring times from a uniform distribution up to this calculated percentile
        # This makes it more likely for longer true times to be censored
        censoring_times = np.random.uniform(0, censor_percentile_val * 1.5, n_samples) # Multiply by 1.5 to ensure some censoring below the percentile
        
        # 3) Observed time = min(true_time, censoring_time)
        observed = np.minimum(true_times, censoring_times)

        # 4) Censorship indicator: 1 if event observed (true_time <= censoring_time), else 0
        censored = (true_times > censoring_times).astype(int) # 1 if censored, 0 if event

        return observed, censored, true_times, covariates, full_hazard_func

    
    def get_true_survival_function(self,
                                   t_grid: np.ndarray,
                                   hazard_func: Callable,
                                   x_val: float = 0.0 # Specify x for which to compute S(t)
                                   ) -> np.ndarray:
        """
        Compute true survival function S(t | x) = exp(-∫₀ᵗ λ(s | x)ds)
        for a specific covariate value x_val.
        """
        survival_values = []
        for t in t_grid:
            # Integrate the hazard function for the given x_val
            cum_hazard, _ = quad(lambda s: hazard_func(s, x_val), 0, t)
            survival_values.append(np.exp(-cum_hazard))
        return np.array(survival_values)

class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding"""
    def __init__(self, dim: int = 16):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half)
        args = t.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

class SurFToyModel(nn.Module):
    """
    Multi-layer self-attention model for velocity field.
    Input: (time_emb + ε [+ covariate_emb]) → transformer encoder → velocity
    """
    def __init__(self, hidden_dim: int = 64, num_layers: int = 3, time_emb_dim: int = 16, num_heads: int = 4, num_covariates: int = 0):
        super().__init__()
        self.time_embed = TimeEmbedding(dim=time_emb_dim)

        # Adjust input_dim to potentially include covariates
        self.num_covariates = num_covariates
        input_dim = time_emb_dim + 1  # ε is a scalar
        if num_covariates > 0:
            # Simple linear projection for covariates. Could be more complex.
            self.covariate_proj = nn.Linear(num_covariates, time_emb_dim)  # Project to same dim as time emb for consistency
            input_dim += time_emb_dim  # Add projected covariate dim
        else:
            self.covariate_proj = None

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            activation='relu',
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # The velocity head (now with its own training parameters)
        self.velocity_proj = nn.Linear(hidden_dim, 1)
        
        # The new intensity head (with its own training parameters)
        self.intensity_proj = nn.Linear(hidden_dim, 1)

    def get_features(self, t: torch.Tensor, xt: torch.Tensor, covariates: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Computes the shared intermediate features from the transformer encoder.
        """
        t_flat = t.reshape(-1)
        eps_flat = xt.reshape(-1, 1)  # xt here acts as epsilon in the flow
        t_emb = self.time_embed(t_flat)  # (B, time_emb_dim)

        if self.num_covariates > 0 and covariates is not None:
            # Ensure covariates are (B, num_covariates)
            covariates_flat = covariates.reshape(t_flat.shape[0], self.num_covariates)
            cov_emb = self.covariate_proj(covariates_flat)  # (B, time_emb_dim)
            x = torch.cat([t_emb, eps_flat, cov_emb], dim=1)  # (B, time_emb_dim + 1 + time_emb_dim)
        else:
            x = torch.cat([t_emb, eps_flat], dim=1)  # (B, time_emb_dim + 1)

        # Add sequence dimension: (B, 1, D)
        x_seq = self.input_proj(x).unsqueeze(1)

        # Pass through transformer
        x_enc = self.transformer(x_seq)  # (B, 1, hidden_dim)
        return x_enc

    def get_velocity(self, t: torch.Tensor, xt: torch.Tensor, covariates: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Computes v(t, ε, x_cov) for each sample
        """
        x_enc = self.get_features(t, xt, covariates)
        # Project to scalar and squeeze: (B,)
        velocity = self.velocity_proj(x_enc).squeeze(1).squeeze(-1)
        return velocity

    def get_intensity(self, t: torch.Tensor, xt: torch.Tensor, covariates: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Computes the intensity λ(t, x_t, x_cov) using its own head.
        """
        x_enc = self.get_features(t, xt, covariates)
        # Project to scalar and squeeze: (B,)
        intensity = self.intensity_proj(x_enc).squeeze(1).squeeze(-1)
        return F.softplus(intensity)

    def forward(self, t: torch.Tensor, xt: torch.Tensor, covariates: Optional[torch.Tensor] = None) -> torch.Tensor:
        # The forward method can be used for the primary output, which is typically velocity
        return self.get_velocity(t, xt, covariates)


class SurFToyTrainer:
    def __init__(self,
                 model: nn.Module,
                 device: str = 'cpu',
                 save_dir: str = './surf_toy_results'):
        self.model = model.to(device)
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.optimizer = optim.Adam(model.parameters(), lr=1e-4)
        self.best_loss = float('inf')
        self.train_history = {'epoch': [], 'cfm_loss': [], 'survival_loss': [], 'total_loss': []}

    def compute_loss_items_intensity(self,
                           observed: torch.Tensor,   # shape (B,)
                           censored: torch.Tensor,   # shape (B,)
                           covariates: Optional[torch.Tensor] = None, # Added covariates
                           num_int_steps: int = 50
                           ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (cfm_loss, surv_loss, total_loss).
        The survival loss is
          ℓ_i = -Δ_i * log λ(t_i) + ∫₀^{t_i} λ(s) ds
        approximated with trapz on a per‐sample basis.
        """
        B = observed.shape[0]

        # 1) Flow‐matching (CFM) term
        z   = torch.distributions.Exponential(1.0).sample((B,)).to(self.device)
        t = torch.rand(B, device=self.device)
        x_t = (1 - t) * z + t * observed
        target = observed - z
        cfm_loss = torch.mean(((self.model.get_velocity(t, x_t, covariates)- target) ** 2))
        
        # 2) Survival term
        #  2a) instantaneous intensities λ(t_i)
        intensities = self.model.get_intensity(t, x_t, covariates) + 1e-8
        events = 1.0 - censored  # Δ_i

        #  2b) approximate ∫₀^{t_i} λ(s | ε_i, x_cov_i) ds with trapezoidal rule
        # build a (B × S) grid of times from 0 to t_i
        t_max   = observed.unsqueeze(1)                               # (B,1)
        grid    = torch.linspace(0.0, 1.0, steps=num_int_steps,
                                  device=self.device)                # (S,)
        t_grid  = t_max * grid.unsqueeze(0)                           # (B,S)
        eps_grid = t.unsqueeze(1).expand_as(t_grid)                 # (B,S)
        
        # Expand covariates for each point in the grid
        cov_grid = None
        if covariates is not None:
            # `covariates` is (B, num_covariates)
            cov_grid = covariates.unsqueeze(1).expand(-1, num_int_steps, -1) # (B, S, num_covariates)
            cov_grid = cov_grid.reshape(-1, covariates.shape[-1]) # (B*S, num_covariates)

        # get_intensity flattens inputs, so we flatten and then reshape back
        flat = self.model.get_intensity(t_grid.flatten(), eps_grid.flatten(), cov_grid)  # (B*S,)
        λ_grid = flat.view(B, num_int_steps)                             # (B,S)

        # integrate each row along dim=1
        cumulative = torch.trapz(λ_grid, t_grid, dim=1)                  # (B,)

        # per‐sample NLL
        nll = -events * torch.log(intensities) + cumulative
        surv_loss = (nll).mean()

        return cfm_loss, surv_loss, t

    def compute_loss_items_velocity(self,
                                observed: torch.Tensor,   # shape (B,)
                                censored: torch.Tensor,   # shape (B,)
                                covariates: Optional[torch.Tensor] = None, # Added covariates
                                num_int_steps: int = 20
                                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute flow-matching loss and censoring-aware survival loss using only velocity field.
        
        Implements Algorithm: SurF Training with Velocity-Based Intensity following the paper.
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: (cfm_loss, censor_loss, interpolated points x_epsilon)
        """
        B = observed.shape[0]
        
        # Sample base distribution z_i ~ Exp(1) and interpolation ε_i ~ U(0,1)
        z = torch.distributions.Exponential(1.0).sample((B,)).to(self.device)
        epsilon = torch.rand(B, device=self.device)
        
        # Compute interpolated points: x_ε = (1-ε) z + ε t
        x_epsilon = (1 - epsilon) * z + epsilon * observed
        
        # CFM Loss: ||v_θ(x_ε, ε, x_cov) - (t - z)||²
        target_velocity = observed - z
        pred_velocity = self.model.get_velocity(epsilon, x_epsilon, covariates)
        cfm_loss = torch.mean((pred_velocity - target_velocity) ** 2)
        
        # For censoring loss, we need to handle censored observations properly
        observed_for_grad = observed.clone().requires_grad_(True)
        
        # Evaluate velocity at observed times (assuming z ≈ y for small velocity corrections)
        # Here we fix epsilon to 1 for the intensity calculation, corresponding to the observed time point.
        # Ensure covariates also get cloned for autograd if necessary, or are passed as is if detached
        if covariates is not None:
            covariates_for_grad = covariates.clone() # No need to require_grad for covariates here
        else:
            covariates_for_grad = None

        v_at_observed = self.model.get_velocity(torch.ones_like(observed_for_grad), observed_for_grad, covariates_for_grad)
        
        # Compute gradient ∂v_θ/∂x_t (where x_t is the input that also corresponds to observed_for_grad)
        grad_v = torch.autograd.grad(
            outputs=v_at_observed.sum(),
            inputs=covariates_for_grad,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Intensity: λ_θ(y_i, x_cov_i) = (1.0 + ∂v_θ/∂x_t)^{-1}
        lambda_theta = (1.0 + grad_v).clamp(min=1e-3).reciprocal()
        
        # Cumulative hazard: Λ_θ(y_i, x_cov_i) = ∫_0^{y_i} λ_θ(s, x_cov_i) ds
        # Use numerical integration with trapezoidal rule
        
        max_time_observed = observed.max().item()
        effective_num_int_steps = max(2, num_int_steps)
        integration_points = torch.linspace(0, 1, effective_num_int_steps, device=self.device) # Normalized grid [0,1]
        
        # Scale grid for each observation: (B, effective_num_int_steps)
        scaled_int_grid = integration_points.unsqueeze(0) * observed.unsqueeze(1)
        
        int_points_flat = scaled_int_grid.reshape(-1)  # (B * effective_num_int_steps,)
        int_points_flat.requires_grad_(True)
        
        # Expand covariates for integration points if applicable
        cov_int_flat = None
        if covariates is not None:
            # `covariates` is (B, num_covariates)
            # We want to expand it to (B, effective_num_int_steps, num_covariates)
            # then flatten to (B * effective_num_int_steps, num_covariates)
            cov_int_flat = covariates.unsqueeze(1).expand(-1, effective_num_int_steps, covariates.shape[-1])
            cov_int_flat = cov_int_flat.reshape(-1, covariates.shape[-1])
            
        # Evaluate velocity at integration points (epsilon fixed to 1 for intensity)
        v_int = self.model.get_velocity(torch.ones_like(int_points_flat), int_points_flat, cov_int_flat)
        
        # Compute gradients wrt x_t (which is `int_points_flat` in this context)
        grad_v_int = torch.autograd.grad(
            outputs=v_int.sum(),
            inputs=int_points_flat,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Compute intensity at integration points
        lambda_int = (1.0 + grad_v_int).clamp(min=1e-8).reciprocal()
        lambda_int = lambda_int.reshape(B, effective_num_int_steps)  # (B, effective_num_int_steps)
        
        # Trapezoidal integration for each sample
        cumulative_lambda = torch.zeros(B, device=self.device)
        for i in range(B):
            cumulative_lambda[i] = torch.trapz(lambda_int[i], scaled_int_grid[i])

        event_indicator = (1.0 - censored) # 1 if event, 0 if censored
        
        log_likelihood_term = -event_indicator * torch.log(lambda_theta + 1e-8)
        survival_term = cumulative_lambda
        
        censor_loss = torch.mean(log_likelihood_term + survival_term)
        
        return cfm_loss, censor_loss, x_epsilon


    def train_step(self,
                observed: np.ndarray,
                censored: np.ndarray,
                covariates: Optional[np.ndarray] = None, # Added covariates
                alpha: float = 1.0,
                mode: str = 'velocity'
                ) -> Tuple[float, float, float]:
        """
        Single training step with proper loss computation.
        
        Args:
            observed: Observed event times (possibly censored)
            censored: Censoring indicators (1 if event observed, 0 if censored)
            covariates: Covariate values for each sample.
            alpha: Weight for censoring loss
            mode: 'intensity' or 'velocity' mode
        
        Returns:
            Tuple of (cfm_loss, survival_loss, total_loss)
        """
        obs = torch.tensor(observed, dtype=torch.float32, device=self.device)
        cen = torch.tensor(censored, dtype=torch.float32, device=self.device)
        
        covs_tensor = None
        if covariates is not None:
            covs_tensor = torch.tensor(covariates, dtype=torch.float32, device=self.device)
            # Ensure it's 2D: (batch_size, num_covariates)
            if covs_tensor.dim() == 1:
                covs_tensor = covs_tensor.unsqueeze(1) # If it's (B,), make it (B, 1)
        
        self.optimizer.zero_grad()
        
        if mode == 'intensity':
            l_cfm, l_surv, ts = self.compute_loss_items_intensity(obs, cen, covs_tensor)
        else: # 'velocity'
            l_cfm, l_surv, ts = self.compute_loss_items_velocity(obs, cen, covs_tensor)
        
        total = l_cfm + alpha * l_surv
        
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        
        return l_cfm.item(), l_surv.item(), total.item()

    def apply_random_censoring(self, 
                            event_times: torch.Tensor,
                            c_min: float = 0.1,
                            c_max: float = 2.0
                            ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply random censoring to simulate incomplete observations.
        
        Args:
            event_times: True event times
            c_min, c_max: Censoring threshold range
        
        Returns:
            Tuple of (censored_times, censoring_indicators)
        """
        B = event_times.shape[0]
        
        # Sample censoring thresholds: c_i ~ U(c_min, c_max)
        c_thresholds = torch.rand(B, device=self.device) * (c_max - c_min) + c_min
        
        # Apply censoring: y_i = min(t_i, c_i)
        censored_times = torch.min(event_times, c_thresholds)
        
        # Censoring indicators: δ_i = I(t_i ≤ c_i)
        censoring_indicators = (event_times <= c_thresholds).float()
        
        return censored_times, censoring_indicators

    def train(self,
              observed: np.ndarray,
              censored: np.ndarray,
              covariates: Optional[np.ndarray] = None, # Added covariates
              num_epochs: int = 200,
              mode: str = 'intensity',
              alpha: float = 1.0,
              batch_size: int = 64,
              log_interval: int = 20):
        n = len(observed)
        for ep in range(1, num_epochs + 1):
            idx = np.random.choice(n, batch_size, replace=False)
            
            batch_covs = covariates[idx] if covariates is not None else None
            
            l_cfm, l_surv, l_tot = self.train_step(observed[idx], censored[idx], batch_covs, alpha, mode=mode)
            self.train_history['epoch'].append(ep)
            self.train_history['cfm_loss'].append(l_cfm)
            self.train_history['survival_loss'].append(l_surv)
            self.train_history['total_loss'].append(l_tot)
            if l_tot < self.best_loss:
                self.best_loss = l_tot
                self.best_loss_cfm = l_cfm
                self.best_loss_surv = l_surv
                torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'best_model.pth'))
            if ep % log_interval == 0:
                print(f"Epoch {ep:4d} — CFM: {l_cfm:.4f}  Surv: {l_surv:.4f}  Total: {l_tot:.4f}  (best: {self.best_loss:.4f},cfm:{self.best_loss_cfm:.4f},surv:{self.best_loss_surv:.4f})")

    def plot_training_history(self):
        """Enhanced training history plot with better aesthetics"""
        epochs = self.train_history['epoch']
        cfm = self.train_history['cfm_loss']
        surv = self.train_history['survival_loss']
        tot = self.train_history['total_loss']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Training History', fontsize=18, fontweight='bold', y=1.02)
        
        # CFM Loss
        axes[0].plot(epochs, cfm, color=COLORS['predicted'], linewidth=2.5, alpha=0.9)
        axes[0].set_title('CFM Loss', fontweight='bold', pad=10)
        axes[0].set_xlabel('Epoch', fontweight='bold')
        axes[0].set_ylabel('Loss', fontweight='bold')
        axes[0].set_yscale('log')
        axes[0].grid(True, alpha=0.3, linestyle='--')
        axes[0].xaxis.set_minor_locator(AutoMinorLocator())
        
        # Survival Loss
        axes[1].plot(epochs, surv, color=COLORS['events'], linewidth=2.5, alpha=0.9)
        axes[1].set_title('Survival Loss', fontweight='bold', pad=10)
        axes[1].set_xlabel('Epoch', fontweight='bold')
        axes[1].set_ylabel('Loss', fontweight='bold')
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3, linestyle='--')
        axes[1].xaxis.set_minor_locator(AutoMinorLocator())
        
        # Total Loss
        axes[2].plot(epochs, tot, color=COLORS['generated'], linewidth=2.5, alpha=0.9)
        axes[2].set_title('Total Loss', fontweight='bold', pad=10)
        axes[2].set_xlabel('Epoch', fontweight='bold')
        axes[2].set_ylabel('Loss', fontweight='bold')
        axes[2].set_yscale('log')
        axes[2].grid(True, alpha=0.3, linestyle='--')
        axes[2].xaxis.set_minor_locator(AutoMinorLocator())
        
        # Add best loss annotation
        best_epoch = epochs[np.argmin(tot)]
        axes[2].axvline(x=best_epoch, color='gray', linestyle=':', alpha=0.7)
        axes[2].annotate(f'Best: {self.best_loss:.4f}', 
                        xy=(best_epoch, self.best_loss),
                        xytext=(best_epoch + 10, self.best_loss * 1.2),
                        arrowprops=dict(arrowstyle='->', color='gray', alpha=0.7),
                        fontsize=10, ha='left')
        
        plt.tight_layout()
        path_png = os.path.join(self.save_dir, 'training_history.png')
        path_svg = os.path.join(self.save_dir, 'training_history.svg')
        plt.savefig(path_png, dpi=300, bbox_inches='tight')
        plt.savefig(path_svg, bbox_inches='tight')
        plt.show()


class SurFToyAnalyzer:
    def __init__(self,
                 model: nn.Module,
                 device: str = 'cpu',
                 save_dir: str = './surf_toy_results'):
        self.model = model.to(device)
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.model.eval()

    def get_learned_survival_function(self, t_grid: np.ndarray, x_val: float = 0.0, n_points: int = 100) -> np.ndarray:
        """
        Compute learned survival function:
            S(t | x_val) = exp( - ∫₀ᵗ λ_θ(s, x_val) ds )
        with λ_θ(s, x_val) = (1 + dv/dx_t)^{-1}.
        
        This assumes a fixed epsilon (e.g. 1) for the intensity calculation related to S(t).
        We approximate derivative of v_θ w.r.t x_t numerically.
        """
        survival_values = []
        
        # Prepare covariate tensor for the desired x_val
        x_val_tensor = torch.tensor([[x_val]], dtype=torch.float32, device=self.device)

        # Removed the outer torch.no_grad() for safety, as we need gradients inside the loop
        # with torch.no_grad(): 
        for t_end in t_grid:
            if t_end <= 0:
                survival_values.append(1.0)
                continue

            # Create a local grid from 0 to t_end
            t_grid_local = np.linspace(0, t_end, n_points)
            
            # t_tensor is the 'xt' argument for velocity, representing the current position
            t_tensor = torch.tensor(t_grid_local, dtype=torch.float32, device=self.device).requires_grad_(True)
            
            # epsilon_fixed is the 't' argument for velocity (the flow time)
            # Make it require grad as well, even though it's conceptually constant for this part
            epsilon_expanded = torch.ones_like(t_tensor).requires_grad_(True) # Match shape and require grad

            # Expand x_val_tensor to match t_tensor's batch size
            x_val_expanded = x_val_tensor.expand(t_tensor.shape[0], -1)

            # Call get_velocity: first argument is `t` (epsilon), second is `xt` (position)
            v_values = self.model.get_velocity(epsilon_expanded, t_tensor, x_val_expanded)
            
            # Compute gradients ∂v_θ/∂x_t with respect to t_tensor
            grad_v = torch.autograd.grad(
                outputs=v_values.sum(),
                inputs=t_tensor,
                create_graph=True,
                retain_graph=True
            )[0]
            
            # Compute λ = (1 + ∂v_θ/∂x_t)^{-1}
            lambda_theta = (1.0 + grad_v).clamp(min=1e-8).reciprocal()

            # Integrate cumulative hazard
            lambda_np = lambda_theta.detach().cpu().numpy()
            cum_hazard = np.trapezoid(lambda_np, t_grid_local)

            survival_values.append(np.exp(-cum_hazard))

        return np.array(survival_values)
    def sample_ode_method(self,
                  n_samples: int = 1000,
                  covariates: Optional[np.ndarray] = None, # Added covariates for sampling
                  mode: str = 'velocity',
                  method: str = 'rk4',
                  rtol: float = 1e-6,
                  atol: float = 1e-8
                  ) -> np.ndarray:
        """
        Sample event times from the model, optionally conditioned on covariates.

        Args:
            n_samples: number of samples
            covariates: (n_samples, num_covariates) np.ndarray of covariate values to condition on.
                        If None, samples are generated without conditioning.
            mode: 'velocity' (default) or 'intensity'
            method: ODE solver method (only for velocity)
            rtol, atol: ODE tolerances

        Returns:
            np.ndarray of sampled event times (n_samples,)
        """
        with torch.no_grad():
            if mode == 'velocity':
                # --- velocity-based flow sampling ---
                z0 = torch.distributions.Exponential(1.0).sample((n_samples, 1)).to(self.device)  # (B,1)
                eps_grid = torch.linspace(0.0, 1.0, steps=8, device=self.device)  # ε ∈ [0,1]

                covs_tensor = None
                if covariates is not None:
                    # Ensure covariates are (n_samples, num_covariates)
                    covs_tensor = torch.tensor(covariates, dtype=torch.float32, device=self.device)
                    if covs_tensor.dim() == 1: # If 1D, assume it's (B,) and reshape to (B,1)
                        covs_tensor = covs_tensor.unsqueeze(1)


                def vector_field(eps, z):
                    eps_vec = eps.expand(n_samples)
                    z_flat = z.squeeze(-1)
                    # Pass covariates to get_velocity
                    v = self.model.get_velocity(eps_vec, z_flat, covs_tensor)
                    return v.unsqueeze(-1)

                zt = odeint(
                    func=vector_field,
                    y0=z0,
                    t=eps_grid,
                    method=method,
                    rtol=rtol,
                    atol=atol
                )
                final_samples = zt[-1].squeeze(-1).clamp(min=0.0)  # (B,)

            elif mode == 'intensity':
                # --- intensity-based inverse transform sampling with covariates ---
                print("Performing conditional inverse transform sampling...")
                u = torch.rand(n_samples, device=self.device).clamp(min=1e-8)
                target_cum_hazard = -torch.log(u)

                t_samples = []
                t_max = 30.0  # upper bound for search
                n_grid = 200 # More grid points for better accuracy
                grid = torch.linspace(0.0, t_max, n_grid, device=self.device)  # (n_grid,)
                eps = torch.rand(1, device=self.device)  # fixed ε for all

                # Check for covariates and reshape them
                covs_tensor = None
                if covariates is not None:
                    # Ensure covariates are (n_samples, num_covariates)
                    covs_tensor = torch.tensor(covariates, dtype=torch.float32, device=self.device)
                    if covs_tensor.dim() == 1:
                        covs_tensor = covs_tensor.unsqueeze(1)
                
                for i in range(n_samples):
                    # For each sample, compute its specific cumulative hazard
                    # using the i-th covariate value.
                    current_cov = covs_tensor[i].unsqueeze(0) if covs_tensor is not None else None
                    
                    # Expand epsilon and covariate to match the grid size
                    expanded_eps = eps.expand_as(grid)
                    expanded_cov = current_cov.expand(n_grid, -1) if current_cov is not None else None
                    
                    lambda_vals = self.model.get_intensity(grid, expanded_eps, expanded_cov)
                    cum_hazard = torch.cumsum(lambda_vals, dim=0) * (grid[1] - grid[0])
                    
                    # Find the time corresponding to the target cumulative hazard
                    h = target_cum_hazard[i]
                    idx = torch.searchsorted(cum_hazard, h)
                    t = grid[min(idx, n_grid - 1)]
                    t_samples.append(t)
                
                final_samples = torch.stack(t_samples)
            else:
                raise ValueError(f"Unsupported mode: {mode}")

        return final_samples.cpu().numpy()


    def plot_comprehensive_analysis(self,
                                   observed: np.ndarray,
                                   censored: np.ndarray,
                                   true_times: np.ndarray,
                                   covariates: np.ndarray,
                                   hazard_func: callable,
                                   data_generator: SurvivalDataGenerator,
                                   n_samples: int = 1000,
                                   mode: str = 'velocity'):
        """Enhanced comprehensive analysis with improved visualizations"""
        
        # Generate samples
        sample_indices = np.random.choice(len(covariates), n_samples, replace=True)
        covariates_for_sampling = covariates[sample_indices]
        
        print("Generating samples from learned model...")
        generated_samples = self.sample_ode_method(n_samples, covariates=covariates_for_sampling, mode=mode)
        
        # Create time grid
        t_max = max(np.max(true_times), np.max(observed), np.max(generated_samples))
        t_grid = np.linspace(0.1, t_max, 100)
        
        # Get survival functions
        x_val_for_plots = 0.0
        true_survival = data_generator.get_true_survival_function(t_grid, hazard_func, x_val=x_val_for_plots)
        predicted_survival = self.get_learned_survival_function(t_grid, x_val=x_val_for_plots)
        
        # Create figure with better layout
        fig = plt.figure(figsize=(20, 14))
        fig.suptitle('Comprehensive SurF Model Analysis', fontsize=20, fontweight='bold', y=0.98)
        
        # Create GridSpec for better control
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25, 
                             left=0.08, right=0.95, top=0.93, bottom=0.08)
        
        axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
        
        # Plot 1: Initial data distribution with improved styling
        events = observed[censored == 0]
        censored_times = observed[censored == 1]
        
        # Use KDE for smoother distributions
        from scipy.stats import gaussian_kde
        
        # Create histogram data
        bins = np.linspace(0, t_max, 50)
        
        # Plot histograms with transparency
        n1, _, _ = axes[0].hist(true_times, bins=bins, alpha=0.5, density=True, 
                               label=f'True Times (n={len(true_times)})', 
                               color=COLORS['true'], edgecolor='black', linewidth=0.5)
        n2, _, _ = axes[0].hist(events, bins=bins, alpha=0.5, density=True, 
                               label=f'Observed Events (n={len(events)})', 
                               color=COLORS['events'], edgecolor='black', linewidth=0.5)
        n3, _, _ = axes[0].hist(censored_times, bins=bins, alpha=0.5, density=True, 
                               label=f'Censored (n={len(censored_times)})', 
                               color=COLORS['censored'], edgecolor='black', linewidth=0.5)
        
        # Add KDE overlays for smoother visualization
        if len(true_times) > 10:
            kde_true = gaussian_kde(true_times)
            kde_x = np.linspace(0, t_max, 200)
            axes[0].plot(kde_x, kde_true(kde_x), color=COLORS['true'], 
                        linewidth=2.5, linestyle='-', alpha=0.8)
        
        axes[0].set_title('Data Distribution Overview', fontsize=16, fontweight='bold', pad=15)
        axes[0].set_xlabel('Time', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Density', fontsize=14, fontweight='bold')
        axes[0].set_yscale('log')
        axes[0].set_ylim(bottom=1e-4, top=1000)
        axes[0].legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
        axes[0].grid(True, alpha=0.3, linestyle='--')
        
        # Add censoring rate annotation
        censor_rate = 100 * np.mean(censored)
        axes[0].text(0.02, 0.95, f'Censoring Rate: {censor_rate:.1f}%', 
                    transform=axes[0].transAxes, fontsize=12, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                    verticalalignment='top')
        
        # Plot 2: Survival functions with confidence bands
        axes[1].plot(t_grid, true_survival, color=COLORS['true'], linewidth=3, 
                    label=f'True S(t|x={x_val_for_plots})', linestyle='-')
        axes[1].plot(t_grid, predicted_survival, color=COLORS['predicted'], linewidth=3, 
                    label=f'SurF S(t|x={x_val_for_plots})', linestyle='--')
        
        # Add Kaplan-Meier
        from lifelines import KaplanMeierFitter
        kmf = KaplanMeierFitter()
        kmf.fit(observed, event_observed=(1 - censored))
        axes[1].plot(kmf.timeline, kmf.survival_function_, color=COLORS['kmf'], 
                    linewidth=2.5, label='Kaplan-Meier', linestyle=':')
        
        # Add shaded region between true and predicted
        axes[1].fill_between(t_grid, true_survival, predicted_survival, 
                           alpha=0.2, color='gray', label='Prediction Error')
        
        axes[1].set_title('Survival Function Comparison', fontsize=16, fontweight='bold', pad=15)
        axes[1].set_xlabel('Time', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Survival Probability S(t)', fontsize=14, fontweight='bold')
        axes[1].set_ylim(-0.05, 1.05)
        axes[1].legend(loc='lower left', frameon=True, fancybox=True, shadow=True)
        axes[1].grid(True, alpha=0.3, linestyle='--')
        
        # Add MAE annotation
        mae_survival = np.mean(np.abs(true_survival - predicted_survival))
        axes[1].text(0.98, 0.95, f'MAE: {mae_survival:.4f}', 
                    transform=axes[1].transAxes, fontsize=12, 
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                    verticalalignment='top', horizontalalignment='right')
        
        # Plot 3: Generated samples comparison
        bins_gen = np.linspace(0, t_max, 50)
        
        axes[2].hist(true_times, bins=bins_gen, alpha=0.5, density=True, 
                    label=f'True Distribution', color=COLORS['true'], 
                    edgecolor='black', linewidth=0.5)
        axes[2].hist(generated_samples, bins=bins_gen, alpha=0.5, density=True, 
                    label=f'Generated Samples', color=COLORS['generated'], 
                    edgecolor='black', linewidth=0.5)
        
        # Add KDE overlays
        if len(generated_samples) > 10:
            kde_gen = gaussian_kde(generated_samples)
            kde_x = np.linspace(0, t_max, 200)
            axes[2].plot(kde_x, kde_gen(kde_x), color=COLORS['generated'], 
                        linewidth=2.5, linestyle='-', alpha=0.8)
        
        axes[2].set_title('Generated vs True Distribution', fontsize=16, fontweight='bold', pad=15)
        axes[2].set_xlabel('Time', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Density', fontsize=14, fontweight='bold')
        axes[2].set_yscale('log')
        axes[2].set_ylim(bottom=1e-4, top=1000)
        axes[2].legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
        axes[2].grid(True, alpha=0.3, linestyle='--')
        
        # Add KL divergence or other metric if needed
        mean_diff = np.abs(np.mean(generated_samples) - np.mean(true_times))
        std_diff = np.abs(np.std(generated_samples) - np.std(true_times))
        axes[2].text(0.02, 0.95, f'Mean Diff: {mean_diff:.3f}\nStd Diff: {std_diff:.3f}', 
                    transform=axes[2].transAxes, fontsize=11, 
                    bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
                    verticalalignment='top')
        
        # Plot 4: Flow visualization
        exp_samples = np.random.exponential(1.0, min(1000, n_samples))
        
        axes[3].hist(exp_samples, bins=50, alpha=0.6, density=True, 
                    label='Initial: Exp(1)', color=COLORS['initial'], 
                    edgecolor='black', linewidth=0.5)
        
        # Add theoretical exponential curve
        x_exp = np.linspace(0, np.max(exp_samples), 200)
        axes[3].plot(x_exp, np.exp(-x_exp), color='black', linewidth=2.5, 
                    linestyle='--', alpha=0.7, label='Theoretical Exp(1)')
        
        axes[3].set_title('Flow Starting Distribution', fontsize=16, fontweight='bold', pad=15)
        axes[3].set_xlabel('Value', fontsize=14, fontweight='bold')
        axes[3].set_ylabel('Density', fontsize=14, fontweight='bold')
        axes[3].set_yscale('log')
        axes[3].set_ylim(bottom=1e-4, top=1000)
        axes[3].legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
        axes[3].grid(True, alpha=0.3, linestyle='--')
        
        # Add flow annotation
        axes[3].annotate('', xy=(np.mean(generated_samples), 0.1), 
                        xytext=(1.0, 0.5),
                        arrowprops=dict(arrowstyle='->', color='red', lw=3, alpha=0.7))
        axes[3].text(np.mean([1.0, np.mean(generated_samples)]), 0.3, 
                    'Flow\nTransformation', fontsize=12, ha='center', 
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'comprehensive_analysis.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.save_dir, 'comprehensive_analysis.svg'), bbox_inches='tight')
        plt.show()
        
        # Print enhanced summary statistics
        print("\n" + "="*70)
        print("COMPREHENSIVE ANALYSIS SUMMARY")
        print("="*70)
        print(f"{'Metric':<30} {'Value':>15}")
        print("-"*70)
        print(f"{'Dataset size':<30} {len(observed):>15,}")
        print(f"{'Censoring rate':<30} {100 * np.mean(censored):>14.1f}%")
        print(f"{'Events':<30} {len(events):>15,}")
        print(f"{'Censored':<30} {len(censored_times):>15,}")
        print("\n" + "-"*70)
        print(f"{'Distribution':<30} {'Mean':>15} {'Std':>15}")
        print("-"*70)
        print(f"{'True times':<30} {np.mean(true_times):>15.3f} {np.std(true_times):>15.3f}")
        print(f"{'Observed':<30} {np.mean(observed):>15.3f} {np.std(observed):>15.3f}")
        print(f"{'Generated':<30} {np.mean(generated_samples):>15.3f} {np.std(generated_samples):>15.3f}")
        print("-"*70)
        print(f"{'Survival Function MAE':<30} {mae_survival:>15.6f}")
        print("="*70)
        
        return generated_samples, true_survival, predicted_survival

    def compare_with_baselines_and_samples(self,
                                      observed: np.ndarray,
                                      censored: np.ndarray,
                                      true_times: np.ndarray,
                                      covariates: np.ndarray,
                                      data_generator: SurvivalDataGenerator,
                                      hazard_func: Callable,
                                      t_grid: np.ndarray,
                                      n_samples: int = 1000,
                                      mode: str = 'velocity'):
        """Enhanced baseline comparison with improved visualizations"""
        
        # Set up data
        import pandas as pd
        from lifelines import CoxPHFitter
        from sksurv.ensemble import RandomSurvivalForest
        from sksurv.util import Surv
        from lifelines.utils import concordance_index
        from sklearn.metrics import brier_score_loss
        
        df = pd.DataFrame({
            'time': observed,
            'event': 1 - censored,
            'covariate': covariates.flatten()
        })

        # --- Baseline models ---
        cox = CoxPHFitter()
        cox.fit(df, duration_col='time', event_col='event')

        X_rsf = df[['covariate']].values
        y_rsf = Surv.from_arrays(event=(df['event']).astype(bool), time=df['time'])
        rsf = RandomSurvivalForest(n_estimators=100, random_state=42)
        rsf.fit(X_rsf, y_rsf)

        metrics = []
        results = {}

        # Variables to store survival curves and samples
        surf_predicted_x0, surf_predicted_x05, surf_predicted_x1 = None, None, None
        cox_surv_x0, cox_surv_x05, cox_surv_x1 = None, None, None
        rsf_surv_x0, rsf_surv_x05, rsf_surv_x1 = None, None, None
        rsf_times_x0, rsf_times_x05, rsf_times_x1 = None, None, None
        
        surf_samples_x0, surf_samples_x05, surf_samples_x1 = None, None, None
        cox_samples_x0, cox_samples_x05, cox_samples_x1 = None, None, None
        rsf_samples_x0, rsf_samples_x05, rsf_samples_x1 = None, None, None
        
        # Filter true times for each covariate value
        true_times_x0 = true_times[np.abs(covariates.flatten()) < 0.25]
        true_times_x05 = true_times[np.abs(covariates.flatten() - 0.5) < 0.25]
        true_times_x1 = true_times[np.abs(covariates.flatten() - 1.0) < 0.25]

        for x_val in [0.0, 0.5, 1.0]:
            label = f"(x={x_val})"

            # True survival
            true_s = data_generator.get_true_survival_function(t_grid, hazard_func, x_val=x_val)

            # SurF
            surf_s = self.get_learned_survival_function(t_grid, x_val=x_val)

            # CoxPH
            cox_df = pd.DataFrame({'covariate': [x_val]})
            cox_s = cox.predict_survival_function(cox_df, times=t_grid).values.flatten()

            # RSF
            rsf_fn = rsf.predict_survival_function(np.array([[x_val]]))[0]
            rsf_s_interp = np.interp(t_grid, rsf_fn.x, rsf_fn.y)

            # Store for plotting
            if x_val == 0.0:
                surf_predicted_x0 = surf_s
                cox_surv_x0 = cox_s
                rsf_surv_x0 = rsf_fn.y
                rsf_times_x0 = rsf_fn.x
            elif x_val == 0.5:
                surf_predicted_x05 = surf_s
                cox_surv_x05 = cox_s
                rsf_surv_x05 = rsf_fn.y
                rsf_times_x05 = rsf_fn.x
            else:
                surf_predicted_x1 = surf_s
                cox_surv_x1 = cox_s
                rsf_surv_x1 = rsf_fn.y
                rsf_times_x1 = rsf_fn.x

            # MAE/MSE
            metrics.append({
                'Model': f'SurF {label}',
                'MAE_S(t)': np.mean(np.abs(true_s - surf_s)),
                'MSE_S(t)': np.mean((true_s - surf_s) ** 2)
            })
            metrics.append({
                'Model': f'CoxPH {label}',
                'MAE_S(t)': np.mean(np.abs(true_s - cox_s)),
                'MSE_S(t)': np.mean((true_s - cox_s) ** 2)
            })
            metrics.append({
                'Model': f'RSF {label}',
                'MAE_S(t)': np.mean(np.abs(true_s - rsf_s_interp)),
                'MSE_S(t)': np.mean((true_s - rsf_s_interp) ** 2)
            })

            # Sampling
            cov_samples = np.full((n_samples, 1), x_val)
            surf_samples = self.sample_ode_method(n_samples, covariates=cov_samples, mode=mode)

            # Sample from survival curves for baselines
            def sample_from_survival(surv_curve, t_points, n_samples):
                cdf_curve = 1.0 - surv_curve
                unique_t_points, unique_indices = np.unique(t_points, return_index=True)
                unique_cdf_curve = cdf_curve[unique_indices]
                u = np.random.uniform(0, 1, n_samples)
                samples = np.interp(u, unique_cdf_curve, unique_t_points)
                return samples

            cox_samples = sample_from_survival(cox_s, t_grid, n_samples)
            rsf_samples = sample_from_survival(rsf_s_interp, t_grid, n_samples)

            results[f'surf_s_x{x_val}'] = surf_samples
            results[f'cox_s_x{x_val}'] = cox_samples
            results[f'rsf_s_x{x_val}'] = rsf_samples

            if x_val == 0.0:
                surf_samples_x0 = surf_samples
                cox_samples_x0 = cox_samples
                rsf_samples_x0 = rsf_samples
            elif x_val == 0.5:
                surf_samples_x05 = surf_samples
                cox_samples_x05 = cox_samples
                rsf_samples_x05 = rsf_samples
            else:
                surf_samples_x1 = surf_samples
                cox_samples_x1 = cox_samples
                rsf_samples_x1 = rsf_samples

            # C-index & Integrated Brier Score calculation
            risk_scores_surf, risk_scores_cox, risk_scores_rsf = [], [], []
            observed_subset = []
            event_obs_subset = []

            t_eval_points = np.linspace(0.1, np.percentile(t_grid, 90), 10)

            for i in range(len(observed)):
                x_i = covariates[i, 0]
                if abs(x_i - x_val) > 0.25:
                    continue
                t_i = observed[i]

                observed_subset.append(t_i)
                event_obs_subset.append(1 - censored[i])

                # SurF risk
                s_t_surf = self.get_learned_survival_function(np.array([t_i]), x_val=x_i)[0]
                risk_scores_surf.append(1 - s_t_surf)

                # Cox
                df_xi = pd.DataFrame({'covariate': [x_i]})
                s_t_cox = cox.predict_survival_function(df_xi, times=[t_i]).values.flatten()[0]
                risk_scores_cox.append(1 - s_t_cox)

                # RSF
                rsf_fn_xi = rsf.predict_survival_function(np.array([[x_i]]))[0]
                s_t_rsf = np.interp(t_i, rsf_fn_xi.x, rsf_fn_xi.y)
                risk_scores_rsf.append(1 - s_t_rsf)

            observed_subset = np.array(observed_subset)
            event_obs_subset = np.array(event_obs_subset)

            # Only compute C-index and IBS if there are enough valid samples
            if len(observed_subset) > 1 and np.sum(event_obs_subset) > 0:
                try:
                    metrics[-3]['C-index'] = concordance_index(observed_subset, risk_scores_surf, event_obs_subset)
                except ValueError:
                    metrics[-3]['C-index'] = np.nan
                try:
                    metrics[-2]['C-index'] = concordance_index(observed_subset, risk_scores_cox, event_obs_subset)
                except ValueError:
                    metrics[-2]['C-index'] = np.nan
                try:
                    metrics[-1]['C-index'] = concordance_index(observed_subset, risk_scores_rsf, event_obs_subset)
                except ValueError:
                    metrics[-1]['C-index'] = np.nan

                # Calculate Integrated Brier Score (IBS)
                def calculate_ibs(model_type, x_val):
                    brier_scores = []
                    for t_eval in t_eval_points:
                        if t_eval >= np.max(observed_subset):
                            break
                        
                        probs_at_t = []
                        true_events_at_t = []
                        
                        for i in range(len(observed_subset)):
                            x_i = x_val
                            
                            if model_type == 'surf':
                                s_eval = self.get_learned_survival_function(np.array([t_eval]), x_val=x_i)[0]
                                probs_at_t.append(1 - s_eval)
                            elif model_type == 'cox':
                                df_xi = pd.DataFrame({'covariate': [x_i]})
                                s_eval = cox.predict_survival_function(df_xi, times=[t_eval]).values.flatten()[0]
                                probs_at_t.append(1 - s_eval)
                            elif model_type == 'rsf':
                                rsf_fn_xi = rsf.predict_survival_function(np.array([[x_i]]))[0]
                                s_eval = np.interp(t_eval, rsf_fn_xi.x, rsf_fn_xi.y)
                                probs_at_t.append(1 - s_eval)
                            
                            true_events_at_t.append(1 if (observed_subset[i] <= t_eval and event_obs_subset[i] == 1) else 0)
                        
                        if len(set(true_events_at_t)) > 1:
                            brier_scores.append(brier_score_loss(true_events_at_t, probs_at_t))
                    
                    return np.mean(brier_scores) if brier_scores else np.nan

                if len(event_obs_subset) > 0:
                    metrics[-3]['IBS'] = calculate_ibs('surf', x_val)
                    metrics[-2]['IBS'] = calculate_ibs('cox', x_val)
                    metrics[-1]['IBS'] = calculate_ibs('rsf', x_val)
                else:
                    metrics[-3]['IBS'] = np.nan
                    metrics[-2]['IBS'] = np.nan
                    metrics[-1]['IBS'] = np.nan
            else:
                metrics[-3]['C-index'] = np.nan
                metrics[-2]['C-index'] = np.nan
                metrics[-1]['C-index'] = np.nan
                metrics[-3]['IBS'] = np.nan
                metrics[-2]['IBS'] = np.nan
                metrics[-1]['IBS'] = np.nan

        metrics_df = pd.DataFrame(metrics)

        print("\n" + "=" * 60)
        print("MODEL PERFORMANCE METRICS")
        print("=" * 60)
        print(metrics_df.to_string(index=False))
        print("=" * 60)

        # Define color palette
        COLORS = {
            'true': '#2E7D32',  # Dark green
            'predicted': '#D32F2F',  # Dark red
            'generated': '#7B1FA2',  # Dark purple
            'events': '#1976D2',  # Dark blue
            'censored': '#F57C00',  # Dark orange
            'kmf': '#00796B',  # Teal
            'cox': '#303F9F',  # Indigo
            'rsf': '#C2185B',  # Pink
            'initial': '#FBC02D',  # Amber
            'surf': '#D32F2F'  # Dark red (same as predicted)
        }

        # --- Enhanced Survival Function Plots ---
        fig_surv = plt.figure(figsize=(24, 8))
        fig_surv.suptitle('Survival Function Comparison Across Covariate Values', 
                        fontsize=20, fontweight='bold', y=0.98)
        
        gs = fig_surv.add_gridspec(1, 3, hspace=0.3, wspace=0.25,
                                left=0.06, right=0.96, top=0.90, bottom=0.12)
        axes_surv = [fig_surv.add_subplot(gs[0, i]) for i in range(3)]
        
        # Common plotting function for cleaner code
        def plot_survival_comparison(ax, x_val, true_s, surf_s, cox_s, rsf_times, rsf_surv):
            # Plot lines with different styles
            ax.plot(t_grid, true_s, color=COLORS['true'], linewidth=3.5, 
                label='Ground Truth', linestyle='-', alpha=0.9)
            ax.plot(t_grid, surf_s, color=COLORS['surf'], linewidth=3, 
                label='SurF', linestyle='--', alpha=0.9)
            ax.plot(t_grid, cox_s, color=COLORS['cox'], linewidth=3, 
                label='Cox PH', linestyle='-.', alpha=0.9)
            ax.plot(rsf_times, rsf_surv, color=COLORS['rsf'], linewidth=3, 
                label='RSF', linestyle=':', alpha=0.9)
            
            # Add confidence region for true vs predicted
            ax.fill_between(t_grid, true_s, surf_s, alpha=0.15, color=COLORS['surf'])
            
            # Styling
            ax.set_xlabel('Time', fontsize=14, fontweight='bold')
            ax.set_ylabel('Survival Probability', fontsize=14, fontweight='bold')
            ax.set_title(f'Covariate x = {x_val}', fontsize=16, fontweight='bold', pad=12)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlim(0, t_grid[-1])
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
            ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
            
            # Legend
            ax.legend(loc='lower left', frameon=True, fancybox=True, 
                    shadow=True, fontsize=12)
            
            # Add performance metrics as text
            mae_surf = np.mean(np.abs(true_s - surf_s))
            mae_cox = np.mean(np.abs(true_s - cox_s))
            mae_rsf = np.mean(np.abs(true_s - np.interp(t_grid, rsf_times, rsf_surv)))
            
            metrics_text = f'MAE:\nSurF: {mae_surf:.4f}\nCox: {mae_cox:.4f}\nRSF: {mae_rsf:.4f}'
            ax.text(0.98, 0.95, metrics_text, transform=ax.transAxes, 
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
        
        # Plot for each covariate value
        plot_survival_comparison(axes_surv[0], 0.0, 
                            data_generator.get_true_survival_function(t_grid, hazard_func, x_val=0.0),
                            surf_predicted_x0, cox_surv_x0, rsf_times_x0, rsf_surv_x0)
        
        plot_survival_comparison(axes_surv[1], 0.5,
                            data_generator.get_true_survival_function(t_grid, hazard_func, x_val=0.5),
                            surf_predicted_x05, cox_surv_x05, rsf_times_x05, rsf_surv_x05)
        
        plot_survival_comparison(axes_surv[2], 1.0,
                            data_generator.get_true_survival_function(t_grid, hazard_func, x_val=1.0),
                            surf_predicted_x1, cox_surv_x1, rsf_times_x1, rsf_surv_x1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'survival_function_comparison_all.png'), 
                dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.save_dir, 'survival_function_comparison_all.svg'), 
                bbox_inches='tight')
        plt.show()
        
        # --- Enhanced Sample Distribution Plots ---
        fig_hist = plt.figure(figsize=(24, 8))
        fig_hist.suptitle('Sample Distribution Comparison Across Models', 
                        fontsize=20, fontweight='bold', y=0.98)
        
        gs = fig_hist.add_gridspec(1, 3, hspace=0.3, wspace=0.25,
                                left=0.06, right=0.96, top=0.90, bottom=0.12)
        axes_hist = [fig_hist.add_subplot(gs[0, i]) for i in range(3)]
        
        def plot_sample_distributions(ax, x_val, true_times_subset, surf_samples, 
                                    cox_samples, rsf_samples):
            # Create bins
            all_samples = np.concatenate([true_times_subset, surf_samples, 
                                        cox_samples, rsf_samples])
            bins = np.linspace(0, np.percentile(all_samples, 95), 40)
            
            # Plot histograms
            ax.hist(true_times_subset, bins=bins, alpha=0.6, density=True, 
                label=f'True (n={len(true_times_subset)})', color=COLORS['true'], 
                edgecolor='black', linewidth=0.5)
            ax.hist(surf_samples, bins=bins, alpha=0.5, density=True, 
                label='SurF', color=COLORS['surf'], 
                edgecolor='black', linewidth=0.5)
            ax.hist(cox_samples, bins=bins, alpha=0.5, density=True, 
                label='Cox PH', color=COLORS['cox'], 
                edgecolor='black', linewidth=0.5)
            ax.hist(rsf_samples, bins=bins, alpha=0.5, density=True, 
                label='RSF', color=COLORS['rsf'], 
                edgecolor='black', linewidth=0.5)
            
            # Add KDE for smoother comparison
            from scipy.stats import gaussian_kde
            kde_x = np.linspace(0, bins[-1], 200)
            
            if len(surf_samples) > 10:
                kde_surf = gaussian_kde(surf_samples)
                ax.plot(kde_x, kde_surf(kde_x), color=COLORS['surf'], 
                    linewidth=2.5, linestyle='-', alpha=0.8)
            
            # Styling
            ax.set_xlabel('Time', fontsize=14, fontweight='bold')
            ax.set_ylabel('Density', fontsize=14, fontweight='bold')
            ax.set_title(f'Covariate x = {x_val}', fontsize=16, fontweight='bold', pad=12)
            ax.set_yscale('log')
            ax.set_ylim(bottom=1e-4, top=1000)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
            ax.legend(loc='upper right', frameon=True, fancybox=True, 
                    shadow=True, fontsize=12)
            
            # Add statistics
            stats_text = (f'Mean±Std:\n'
                        f'True: {np.mean(true_times_subset):.2f}±{np.std(true_times_subset):.2f}\n'
                        f'SurF: {np.mean(surf_samples):.2f}±{np.std(surf_samples):.2f}\n'
                        f'Cox: {np.mean(cox_samples):.2f}±{np.std(cox_samples):.2f}\n'
                        f'RSF: {np.mean(rsf_samples):.2f}±{np.std(rsf_samples):.2f}')
            
            ax.text(0.98, 0.95, stats_text, transform=ax.transAxes, 
                fontsize=9, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
        
        # Plot for each covariate value
        plot_sample_distributions(axes_hist[0], 0.0, true_times_x0,
                                surf_samples_x0, cox_samples_x0, rsf_samples_x0)
        
        plot_sample_distributions(axes_hist[1], 0.5, true_times_x05,
                                surf_samples_x05, cox_samples_x05, rsf_samples_x05)
        
        plot_sample_distributions(axes_hist[2], 1.0, true_times_x1,
                                surf_samples_x1, cox_samples_x1, rsf_samples_x1)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'sample_distribution_comparison_all.png'), 
                dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.save_dir, 'sample_distribution_comparison_all.svg'), 
                bbox_inches='tight')
        plt.show()
        
        # Return results as before
        return (metrics_df,
                results['surf_s_x0.0'], results['cox_s_x0.0'], results['rsf_s_x0.0'],
                results['surf_s_x0.5'], results['cox_s_x0.5'], results['rsf_s_x0.5'],
                results['surf_s_x1.0'], results['cox_s_x1.0'], results['rsf_s_x1.0'])
    def plot_marginal_and_survival(self,
                               observed: np.ndarray,
                               censored: np.ndarray,
                               true_times: np.ndarray,
                               covariates: np.ndarray,
                               data_generator: SurvivalDataGenerator,
                               hazard_func: callable,
                               n_samples: int = 1000,
                               x_values: list = [0.0, 0.5, 1.0],
                               mode: str = 'velocity'):
        """
        Create a figure showing marginal distributions and survival functions
        for different covariate values.
        
        Args:
            observed: Observed event times
            censored: Censoring indicators
            true_times: True event times
            covariates: Covariate values
            data_generator: Data generator instance
            hazard_func: Hazard function
            n_samples: Number of samples to generate
            x_values: List of covariate values to plot
            mode: Sampling mode ('velocity' or 'intensity')
        """
        
        # Define color palette
        colors = plt.cm.viridis(np.linspace(0, 0.8, len(x_values)))
        
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Marginal Distribution and Survival Function Analysis', 
                    fontsize=18, fontweight='bold')
        
        # Time grid for evaluation
        t_max = max(np.max(true_times), np.max(observed)) * 1.2
        t_grid = np.linspace(0, t_max, 200)
        
        # Plot for each covariate value
        for idx, x_val in enumerate(x_values):
            color = colors[idx]
            
            # Generate samples for this covariate value
            cov_samples = np.full((n_samples, 1), x_val)
            generated_samples = self.sample_ode_method(n_samples, covariates=cov_samples, mode=mode)
            
            # --- Left plot: Marginal Distribution ---
            # Use KDE for smooth distribution
            from scipy.stats import gaussian_kde
            
            # Filter true times for this covariate range
            mask = np.abs(covariates.flatten() - x_val) < 0.25
            true_times_filtered = true_times[mask] if np.any(mask) else true_times
            
            # Plot KDE for generated samples
            if len(generated_samples) > 10:
                kde_gen = gaussian_kde(generated_samples)
                kde_x = np.linspace(0, np.percentile(generated_samples, 99), 300)
                ax1.plot(kde_x, kde_gen(kde_x), color=color, linewidth=2.5, 
                        label=f'SurF (x={x_val})', linestyle='-')
            
            # Plot histogram in background with low alpha
            ax1.hist(generated_samples, bins=50, alpha=0.2, density=True, 
                    color=color, edgecolor='none')
            
            # Add true distribution if available
            if len(true_times_filtered) > 10 and idx == 0:  # Only show true for first x_val
                kde_true = gaussian_kde(true_times_filtered)
                ax1.plot(kde_x, kde_true(kde_x), 'k--', linewidth=2, 
                        label='True Distribution', alpha=0.7)
            
            # --- Right plot: Survival Function ---
            # Get true survival function
            true_survival = data_generator.get_true_survival_function(t_grid, hazard_func, x_val=x_val)
            
            # Get predicted survival function
            predicted_survival = self.get_learned_survival_function(t_grid, x_val=x_val)
            
            # Plot survival functions
            ax2.plot(t_grid, true_survival, color=color, linewidth=2, 
                    linestyle='--', alpha=0.7, label=f'True (x={x_val})')
            ax2.plot(t_grid, predicted_survival, color=color, linewidth=3, 
                    linestyle='-', label=f'SurF (x={x_val})')
        
        # --- Customize left plot (Marginal Distribution) ---
        ax1.set_xlabel('Time', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Density', fontsize=14, fontweight='bold')
        ax1.set_title('Marginal Time Distribution', fontsize=16, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
        ax1.set_xlim(0, np.percentile(t_grid, 90))
        
        # Add annotation for mean values
        mean_text = "Mean Times:\n"
        for idx, x_val in enumerate(x_values):
            cov_samples = np.full((n_samples, 1), x_val)
            samples = self.sample_ode_method(n_samples, covariates=cov_samples, mode=mode)
            mean_text += f"x={x_val}: {np.mean(samples):.2f}\n"
        
        ax1.text(0.95, 0.95, mean_text[:-1], transform=ax1.transAxes, 
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # --- Customize right plot (Survival Function) ---
        ax2.set_xlabel('Time', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Survival Probability S(t)', fontsize=14, fontweight='bold')
        ax2.set_title('Survival Functions', fontsize=16, fontweight='bold')
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(loc='lower left', frameon=True, fancybox=True, shadow=True)
        ax2.set_ylim(-0.02, 1.02)
        ax2.set_xlim(0, np.percentile(t_grid, 90))
        
        # Add reference lines
        ax2.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5, linewidth=1)
        ax2.axhline(y=0.25, color='gray', linestyle=':', alpha=0.3, linewidth=1)
        ax2.axhline(y=0.75, color='gray', linestyle=':', alpha=0.3, linewidth=1)
        
        # Add median survival time annotations
        median_text = "Median Survival:\n"
        for idx, x_val in enumerate(x_values):
            predicted_survival = self.get_learned_survival_function(t_grid, x_val=x_val)
            # Find median survival time (where S(t) = 0.5)
            median_idx = np.argmin(np.abs(predicted_survival - 0.5))
            median_time = t_grid[median_idx]
            median_text += f"x={x_val}: {median_time:.2f}\n"
        
        ax2.text(0.95, 0.50, median_text[:-1], transform=ax2.transAxes, 
                fontsize=10, verticalalignment='center', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        
        # Save the figure
        plt.savefig(os.path.join(self.save_dir, 'marginal_and_survival.png'), 
                    dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.save_dir, 'marginal_and_survival.svg'), 
                    bbox_inches='tight')
        plt.show()
        
        # Optional: Create a second figure with joint visualization
        fig2, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # Create a 2D visualization showing both density and survival
        for idx, x_val in enumerate(x_values):
            color = colors[idx]
            
            # Generate samples
            cov_samples = np.full((n_samples, 1), x_val)
            samples = self.sample_ode_method(n_samples, covariates=cov_samples, mode=mode)
            
            # Get survival function
            survival = self.get_learned_survival_function(t_grid, x_val=x_val)
            
            # Plot survival function
            ax.plot(t_grid, survival, color=color, linewidth=3, label=f'S(t|x={x_val})')
            
            # Add shaded density region (scaled for visualization)
            if len(samples) > 10:
                kde = gaussian_kde(samples)
                density = kde(t_grid)
                # Scale density to fit nicely with survival function
                density_scaled = density / np.max(density) * 0.3
                ax.fill_between(t_grid, 0, density_scaled, color=color, alpha=0.3)
        
        ax.set_xlabel('Time', fontsize=14, fontweight='bold')
        ax.set_ylabel('Probability', fontsize=14, fontweight='bold')
        ax.set_title('Joint View: Survival Functions with Marginal Densities', 
                    fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='center right', frameon=True, fancybox=True, shadow=True)
        ax.set_ylim(0, 1.1)
        ax.set_xlim(0, np.percentile(t_grid, 90))
        
        # Add text annotation
        ax.text(0.02, 0.95, 'Solid lines: Survival functions\nShaded areas: Marginal densities (scaled)', 
                transform=ax.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'joint_marginal_survival.png'), 
                    dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(self.save_dir, 'joint_marginal_survival.svg'), 
                    bbox_inches='tight')
        plt.show()

if __name__ == '__main__':
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = f'./surf_toy_results_{ts}'
    os.makedirs(out, exist_ok=True)
    SAMPLE_SIZE = 4000
    NUM_COVARIATES = 1

    print("1. Generating data with non-proportional hazards...")
    gen = SurvivalDataGenerator(seed=42)
    obs_m, cen_m, true_m, covariates, hz = gen.generate_mixed_hazard_data(
        SAMPLE_SIZE, censoring_rate=0.0, covariate_effect_type='non_proportional'
    )
    covariates = covariates.reshape(-1, NUM_COVARIATES)
    print(f"Mixed: {len(obs_m)} samples, {100 * np.mean(cen_m):.1f}% censored")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    print("\n2. Training SurF model (with covariate awareness)...")
    model = SurFToyModel(hidden_dim=64, num_layers=3, time_emb_dim=16, num_covariates=NUM_COVARIATES)
    trainer = SurFToyTrainer(model, device=device, save_dir=out)
    trainer.train(obs_m, cen_m, covariates=covariates, mode='intensity', num_epochs=1000, alpha=.6, batch_size=128, log_interval=10)
    trainer.plot_training_history()

    model.load_state_dict(torch.load(os.path.join(out, 'best_model.pth'), map_location=device))

    print("\n3. Analysis: SurF (Conditional S(t) and Sample Generation)...")
    analyzer = SurFToyAnalyzer(model, device=device, save_dir=out)
    generated_samples, true_survival_at_x0, predicted_survival_at_x0 = analyzer.plot_comprehensive_analysis(
        obs_m, cen_m, true_m, covariates, hz, gen, n_samples=SAMPLE_SIZE, mode='velocity'
    )

    t_grid = np.linspace(0.1, max(true_m.max(), obs_m.max()), 100)

    print("\n4. Baseline model comparison & sample distributions...")
    df_metrics, surf_s_x0, cox_s_x0, rsf_s_x0, surf_s_x05, cox_s_x05, rsf_s_x05, surf_s_x1, cox_s_x1, rsf_s_x1 = analyzer.compare_with_baselines_and_samples(
        obs_m, cen_m, true_m, covariates, gen, hz, t_grid, n_samples=SAMPLE_SIZE, mode='velocity'
    )
    analyzer.plot_marginal_and_survival(
    observed=obs_m,
    censored=cen_m,
    true_times=true_m,
    covariates=covariates,
    data_generator=gen,
    hazard_func=hz,
    n_samples=1000,
    x_values=[0.0, 0.5, 1.0],  # Covariate values to plot
    mode='intensity'
)

    print("\n5. Summary report...")
    summary = {
        'Dataset': 'Mixed Hazard (Non-Proportional Covariate Effect)',
        'N_samples': len(obs_m),
        'Censoring_rate': f"{100 * np.mean(cen_m):.1f}%",
        'True_mean': f"{np.mean(true_m):.3f}",
        'Observed_mean': f"{np.mean(obs_m):.3f}",
        'Generated_mean_SurF_x0': f"{np.mean(surf_s_x0):.3f}",
        'Generated_mean_CoxPH_x0': f"{np.mean(cox_s_x0):.3f}",
        'Generated_mean_RSF_x0': f"{np.mean(rsf_s_x0):.3f}",
        'Generated_mean_SurF_x05': f"{np.mean(surf_s_x05):.3f}",
        'Generated_mean_CoxPH_x05': f"{np.mean(cox_s_x05):.3f}",
        'Generated_mean_RSF_x05': f"{np.mean(rsf_s_x05):.3f}",
        'Generated_mean_SurF_x1': f"{np.mean(surf_s_x1):.3f}",
        'Generated_mean_CoxPH_x1': f"{np.mean(cox_s_x1):.3f}",
        'Generated_mean_RSF_x1': f"{np.mean(rsf_s_x1):.3f}",
        'Model_params': sum(p.numel() for p in model.parameters()),
        'Final_CFM_loss': f"{trainer.train_history['cfm_loss'][-1]:.6f}",
        'Final_survival_loss': f"{trainer.train_history['survival_loss'][-1]:.6f}"
    }

    for _, row in df_metrics.iterrows():
        summary[f"{row['Model']}_MAE_St"] = f"{row['MAE_S(t)']:.6f}"
        summary[f"{row['Model']}_MSE_St"] = f"{row['MSE_S(t)']:.6f}"

    with open(os.path.join(out, 'analysis_summary.txt'), 'w') as f:
        f.write("SurF Toy Model Analysis Summary\n")
        f.write("="*50 + "\n\n")
        for k, v in summary.items():
            f.write(f"{k.replace('_', ' ').title()}: {v}\n")

    pd.DataFrame([summary]).to_csv(os.path.join(out, 'analysis_summary.csv'), index=False)

    print(f"\n✅ Analysis complete. Results saved in: {out}")