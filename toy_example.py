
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
        input_dim = time_emb_dim + 1 # ε is a scalar
        if num_covariates > 0:
            # Simple linear projection for covariates. Could be more complex.
            self.covariate_proj = nn.Linear(num_covariates, time_emb_dim) # Project to same dim as time emb for consistency
            input_dim += time_emb_dim # Add projected covariate dim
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

        self.output_proj = nn.Linear(hidden_dim, 1)

    def get_velocity(self, t: torch.Tensor, xt: torch.Tensor, covariates: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Computes v(t, ε, x_cov) for each sample
        """
        t_flat = t.reshape(-1)
        eps_flat = xt.reshape(-1, 1) # xt here acts as epsilon in the flow
        t_emb = self.time_embed(t_flat)  # (B, time_emb_dim)
        
        if self.num_covariates > 0 and covariates is not None:
            # Ensure covariates are (B, num_covariates)
            covariates_flat = covariates.reshape(t_flat.shape[0], self.num_covariates)
            cov_emb = self.covariate_proj(covariates_flat) # (B, time_emb_dim)
            x = torch.cat([t_emb, eps_flat, cov_emb], dim=1)  # (B, time_emb_dim + 1 + time_emb_dim)
        else:
            x = torch.cat([t_emb, eps_flat], dim=1)  # (B, time_emb_dim + 1)

        # Add sequence dimension: (B, 1, D)
        x_seq = self.input_proj(x).unsqueeze(1)

        # Pass through transformer
        x_enc = self.transformer(x_seq)  # (B, 1, hidden_dim)

        # Project to scalar and squeeze: (B,)
        velocity = self.output_proj(x_enc).squeeze(1).squeeze(-1)
        return velocity

    def get_intensity(self, t: torch.Tensor, xt: torch.Tensor, covariates: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        λ(t, x_t, x_cov) = softplus(v(t, x_t, x_cov))
        """
        return F.softplus(self.get_velocity(t, xt, covariates))

    def forward(self, t: torch.Tensor, xt: torch.Tensor, covariates: Optional[torch.Tensor] = None) -> torch.Tensor:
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
        self.optimizer = optim.Adam(model.parameters(), lr=2e-4)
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
                                num_int_steps: int = 10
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
            inputs=observed_for_grad,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Intensity: λ_θ(y_i, x_cov_i) = (1.0 + ∂v_θ/∂x_t)^{-1}
        lambda_theta = (1.0 + grad_v).clamp(min=1e-8).reciprocal()
        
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
                torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'best_model.pth'))
            if ep % log_interval == 0:
                print(f"Epoch {ep:4d} — CFM: {l_cfm:.4f}  Surv: {l_surv:.4f}  Total: {l_tot:.4f}  (best: {self.best_loss:.4f})")

    def plot_training_history(self):
        epochs = self.train_history['epoch']
        cfm = self.train_history['cfm_loss']
        surv = self.train_history['survival_loss']
        tot = self.train_history['total_loss']
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].plot(epochs, cfm); axes[0].set(title='CFM Loss', xlabel='Epoch', ylabel='Loss')
        axes[1].plot(epochs, surv); axes[1].set(title='Survival Loss', xlabel='Epoch', ylabel='Loss')
        axes[2].plot(epochs, tot); axes[2].set(title='Total Loss', xlabel='Epoch', ylabel='Loss')
        plt.tight_layout()
        path = os.path.join(self.save_dir, 'training_history.png')
        plt.savefig(path, dpi=150)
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
            cum_hazard = np.trapz(lambda_np, t_grid_local)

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
                # --- intensity-based inverse transform sampling ---
                # This mode needs re-working to incorporate covariates properly for sampling.
                # For now, it will effectively ignore covariates.
                # To incorporate: you'd need to run this per covariate, or have a way to sample
                # from a conditional cumulative hazard. This is more complex for inverse transform.
                print("Warning: Intensity-based sampling does not currently support covariates.")
                u = torch.rand(n_samples, device=self.device).clamp(min=1e-8)
                target_cum_hazard = -torch.log(u)

                t_samples = []
                t_max = 30.0  # upper bound for search, increased for mixed hazard
                n_grid = 200 # More grid points for better accuracy
                grid = torch.linspace(0.0, t_max, n_grid, device=self.device)  # (n_grid,)

                # precompute λ(t) and cumulative Λ(t) for some average/fixed covariate value
                # This is a limitation without a proper conditional inverse transform sampler
                eps = torch.rand(1, device=self.device)  # fixed ε for all
                
                # If you want to use a fixed covariate for intensity mode sampling, define it here:
                fixed_covariate_for_sampling = torch.tensor([[0.0]], dtype=torch.float32, device=self.device) # e.g., mean covariate
                lambda_vals = self.model.get_intensity(grid, eps.expand_as(grid), fixed_covariate_for_sampling.expand(n_grid, -1))
                cum_hazard = torch.cumsum(lambda_vals, dim=0) * (grid[1] - grid[0])  # trapezoidal approx

                # for each target, find smallest t where Λ(t) >= target
                for h in target_cum_hazard:
                    idx = torch.searchsorted(cum_hazard, h)
                    t = grid[min(idx, n_grid-1)]
                    t_samples.append(t)

                final_samples = torch.stack(t_samples)

            else:
                raise ValueError(f"Unsupported mode: {mode}")

        return final_samples.cpu().numpy()


    def plot_comprehensive_analysis(self,
                                   observed: np.ndarray,
                                   censored: np.ndarray,
                                   true_times: np.ndarray,
                                   covariates: np.ndarray, # Added covariates
                                   hazard_func: callable,
                                   data_generator: SurvivalDataGenerator,
                                   n_samples: int = 1000,
                                   mode: str = 'velocity'):
        """
        Comprehensive analysis with 4 key plots:
        1. Initial data distribution (observed vs true times)
        2. True vs predicted survival functions
        3. Generated samples comparison
        4. Sampling process visualization
        """
        
        # Generate samples using the model, conditioned on a sample of covariates
        # For a representative sample, we might use a random subset of original covariates
        sample_indices = np.random.choice(len(covariates), n_samples, replace=True) # Changed to replace=True to handle small sample_size vs n_samples
        covariates_for_sampling = covariates[sample_indices]
        
        print("Generating samples from learned model...")
        generated_samples = self.sample_ode_method(n_samples, covariates=covariates_for_sampling, mode=mode)
        
        # Create time grid for survival function comparison
        t_max = max(np.max(true_times), np.max(observed), np.max(generated_samples))
        t_grid = np.linspace(0.1, t_max, 100)
        
        # Get true and predicted survival functions for a specific covariate value (e.g., x=0.0)
        x_val_for_plots = 0.0 # Standard covariate value for plotting S(t)
        true_survival = data_generator.get_true_survival_function(t_grid, hazard_func, x_val=x_val_for_plots)
        predicted_survival = self.get_learned_survival_function(t_grid, x_val=x_val_for_plots)
        
        # Create the comprehensive plot
        fig, axes = plt.subplots(2, 2,sharex=True, figsize=(15, 12))
        
        # Plot 1: Initial data distribution
        events = observed[censored == 0]
        censored_times = observed[censored == 1]
        
        axes[0, 0].hist(true_times, bins=50, alpha=0.6, density=True, label='True Times', color='green')
        axes[0, 0].hist(events, bins=50, alpha=0.6, density=True, label='Observed Events', color='blue')
        axes[0, 0].hist(censored_times, bins=50, alpha=0.6, density=True, label='Censored Times', color='red')
        axes[0, 0].set_title('Initial Data Distribution')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Density')
        axes[0, 0].legend()
        axes[0, 0].set_yscale('log')
        
        # Plot 2: True vs Predicted Survival Functions
        axes[0, 1].plot(t_grid, true_survival, 'g-', linewidth=2, label=f'True S(t) (x={x_val_for_plots})')
        axes[0, 1].plot(t_grid, predicted_survival, 'r--', linewidth=2, label=f'Predicted S(t) (x={x_val_for_plots})')
        
        # Add Kaplan-Meier estimator (overall, not conditional on x)
        kmf = KaplanMeierFitter()
        kmf.fit(observed, event_observed=(1 - censored))
        axes[0, 1].plot(kmf.timeline, kmf.survival_function_, 'b:', linewidth=2, label='Kaplan-Meier (Overall)')
        
        axes[0, 1].set_title('Survival Function Comparison')
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('S(t)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Generated Samples vs Ground Truth
        axes[1, 0].hist(true_times, bins=50, alpha=0.6, density=True, label='True Times', color='green')
        axes[1, 0].hist(generated_samples, bins=50, alpha=0.6, density=True, label='Generated Samples', color='purple')
        axes[1, 0].set_title('Generated Samples vs Ground Truth')
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Density')
        axes[1, 0].legend()
        axes[1, 0].set_yscale('log')
        
        # Plot 4: Sampling Process - Initial Distribution (Exponential)
        exp_samples = np.random.exponential(1.0, n_samples)
        axes[1, 1].hist(exp_samples, bins=50, alpha=0.6, density=True, label='Initial Exp(1)', color='orange')
        axes[1, 1].set_title('Initial Sampling Distribution')
        axes[1, 1].set_xlabel('Value')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].legend()
        axes[1, 1].set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'comprehensive_analysis.png'), dpi=150, bbox_inches='tight')
        plt.show()
        
        # Print summary statistics
        print("\n" + "="*60)
        print("ANALYSIS SUMMARY")
        print("="*60)
        print(f"Dataset size: {len(observed)} samples")
        print(f"Censoring rate: {100 * np.mean(censored):.1f}%")
        print(f"Events: {len(events)}, Censored: {len(censored_times)}")
        print("\nDistribution Statistics:")
        print(f"True times    - Mean: {np.mean(true_times):.3f}, Std: {np.std(true_times):.3f}")
        print(f"Observed      - Mean: {np.mean(observed):.3f}, Std: {np.std(observed):.3f}")
        print(f"Generated     - Mean: {np.mean(generated_samples):.3f}, Std: {np.std(generated_samples):.3f}")
        
        # Compute survival function errors for the plotted x_val
        mae_survival = np.mean(np.abs((true_survival - predicted_survival)))
        print(f"\nSurvival Function MAE (for x={x_val_for_plots}): {mae_survival:.6f}")
        
        return generated_samples, true_survival, predicted_survival
    
    def compare_with_baselines_and_samples(self,
                                        observed: np.ndarray,
                                        censored: np.ndarray,
                                        true_times: np.ndarray,
                                        covariates: np.ndarray, # Pass covariates here
                                        data_generator: SurvivalDataGenerator, # To get true S(t|x)
                                        hazard_func: Callable, # To get true S(t|x)
                                        t_grid: np.ndarray,
                                        n_samples: int = 1000,
                                        mode: str = 'velocity') -> pd.DataFrame:
        """
        Compare SurF with CoxPH and RSF baselines on survival functions and sample distributions.
        Now includes covariates in baseline models and evaluates SurF against a specific covariate value.
        """
        df = pd.DataFrame({
            'time': observed,
            'event': 1 - censored, # lifelines expects 1 for event, 0 for censored
            'covariate': covariates.flatten() # Ensure 1D for DataFrame
        })

        # --- Baseline: Cox Proportional Hazards (CoxPH) ---
        cox = CoxPHFitter()
        cox.fit(df, duration_col='time', event_col='event')
        
        # Predict survival for specific covariate values
        cox_pred_df_x0 = pd.DataFrame({'covariate': [0.0]})
        cox_pred_df_x1 = pd.DataFrame({'covariate': [1.0]})
        
        cox_surv_x0 = cox.predict_survival_function(cox_pred_df_x0, times=t_grid).values.flatten()
        cox_surv_x1 = cox.predict_survival_function(cox_pred_df_x1, times=t_grid).values.flatten()

        # --- Baseline: Random Survival Forest (RSF) ---
        X_rsf = df[['covariate']].values # RSF takes features
        y_rsf = Surv.from_arrays(event=(df['event']).astype(bool), time=df['time'])
        rsf = RandomSurvivalForest(n_estimators=100, random_state=42)
        rsf.fit(X_rsf, y_rsf)
        
        # Predict survival for specific covariate values for RSF
        rsf_surv_fn_x0 = rsf.predict_survival_function(np.array([[0.0]]))[0]
        rsf_times_x0, rsf_surv_x0 = rsf_surv_fn_x0.x, rsf_surv_fn_x0.y
        
        rsf_surv_fn_x1 = rsf.predict_survival_function(np.array([[1.0]]))[0]
        rsf_times_x1, rsf_surv_x1 = rsf_surv_fn_x1.x, rsf_surv_fn_x1.y

        # --- SurF predicted ---
        # Get SurF's conditional survival functions for x=0 and x=1
        surf_predicted_x0 = self.get_learned_survival_function(t_grid, x_val=0.0)
        surf_predicted_x1 = self.get_learned_survival_function(t_grid, x_val=1.0)

        # --- Inverse transform sampling from survival curves ---
        def sample_from_survival(surv_curve, t_points, n_samples):
            # Ensure survival curve is monotonically decreasing and starts at 1, ends at 0 (approx)
            surv_curve = np.clip(surv_curve, 0.0, 1.0) # Clip values
            
            # Create a CDF from the survival function: CDF(t) = 1 - S(t)
            cdf_curve = 1.0 - surv_curve
            
            # Use np.interp with CDF values on y-axis and time points on x-axis
            u = np.random.uniform(0, 1, n_samples)
            
            # Handle potential non-monotonicity or duplicate values in CDF for interp
            unique_cdf, unique_indices = np.unique(cdf_curve, return_index=True)
            unique_t_points = t_points[unique_indices]

            # If there are not enough unique points to interpolate, return a default
            if len(unique_cdf) < 2 or len(unique_t_points) < 2:
                # Return the maximum time from t_points if curve is flat or problematic
                return np.full(n_samples, t_points[-1] if len(t_points) > 0 else 0.0)

            # Interpolate: given U (values for y-axis), find x values (times)
            samples = np.interp(u, unique_cdf, unique_t_points)
            return samples

        # --- Generate samples conditional on covariates for SurF ---
        # For sampling, we need to provide covariates. Let's sample for x=0 and x=1
        # Create synthetic covariates for sampling (n_samples for each x_val)
        covariates_for_surf_samples_x0 = np.full((n_samples, 1), 0.0)
        covariates_for_surf_samples_x1 = np.full((n_samples, 1), 1.0)

        surf_samples_x0 = self.sample_ode_method(n_samples, covariates=covariates_for_surf_samples_x0, mode=mode)
        surf_samples_x1 = self.sample_ode_method(n_samples, covariates=covariates_for_surf_samples_x1, mode=mode)
        
        # Sample from baseline survival functions
        cox_samples_x0 = sample_from_survival(cox_surv_x0, t_grid, n_samples)
        cox_samples_x1 = sample_from_survival(cox_surv_x1, t_grid, n_samples)
        
        rsf_samples_x0 = sample_from_survival(rsf_surv_x0, rsf_times_x0, n_samples)
        rsf_samples_x1 = sample_from_survival(rsf_surv_x1, rsf_times_x1, n_samples)

        # Plot survival curves
        fig_surv, axes_surv = plt.subplots(1, 2, figsize=(18, 7))

        # Plot for x=0
        axes_surv[0].plot(t_grid, data_generator.get_true_survival_function(t_grid, hazard_func, x_val=0.0), 'g-', label='True S(t) (x=0)', linewidth=2)
        axes_surv[0].plot(t_grid, surf_predicted_x0, 'r--', label='SurF S(t) (x=0)', linewidth=2)
        axes_surv[0].plot(t_grid, cox_surv_x0, 'b-.', label='CoxPH S(t) (x=0)', linewidth=2)
        axes_surv[0].plot(rsf_times_x0, rsf_surv_x0, 'm:', label='RSF S(t) (x=0)', linewidth=2)
        axes_surv[0].set_xlabel('Time')
        axes_surv[0].set_ylabel('Survival Probability')
        axes_surv[0].set_title('Survival Function Comparison (Covariate x=0)')
        axes_surv[0].legend()
        axes_surv[0].grid(True)
        axes_surv[0].set_ylim(0, 1)

        # Plot for x=1
        axes_surv[1].plot(t_grid, data_generator.get_true_survival_function(t_grid, hazard_func, x_val=1.0), 'g-', label='True S(t) (x=1)', linewidth=2)
        axes_surv[1].plot(t_grid, surf_predicted_x1, 'r--', label='SurF S(t) (x=1)', linewidth=2)
        axes_surv[1].plot(t_grid, cox_surv_x1, 'b-.', label='CoxPH S(t) (x=1)', linewidth=2)
        axes_surv[1].plot(rsf_times_x1, rsf_surv_x1, 'm:', label='RSF S(t) (x=1)', linewidth=2)
        axes_surv[1].set_xlabel('Time')
        axes_surv[1].set_ylabel('Survival Probability')
        axes_surv[1].set_title('Survival Function Comparison (Covariate x=1)')
        axes_surv[1].legend()
        axes_surv[1].grid(True)
        axes_surv[1].set_ylim(0, 1)

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'survival_function_comparison_all.png'), dpi=150)
        plt.show()

        # Plot sample distributions
        fig_hist, axes_hist = plt.subplots(1, 2, figsize=(18, 7))

        # Plot for x=0 relevant samples (true and generated)
        # Filter true times for samples where covariate is near 0
        true_times_x0 = true_times[np.abs(covariates.flatten()) < 0.5] # Selecting a band around x=0
        
        axes_hist[0].hist(true_times_x0, bins=50, alpha=0.4, density=True, label='True (x~0)', color='green')
        axes_hist[0].hist(surf_samples_x0, bins=50, alpha=0.4, density=True, label='SurF (x=0)', color='red')
        axes_hist[0].hist(cox_samples_x0, bins=50, alpha=0.4, density=True, label='CoxPH (x=0)', color='blue')
        axes_hist[0].hist(rsf_samples_x0, bins=50, alpha=0.4, density=True, label='RSF (x=0)', color='purple')
        axes_hist[0].set_xlabel('Time')
        axes_hist[0].set_ylabel('Density')
        axes_hist[0].set_title('Sample Distributions (Covariate x=0)')
        axes_hist[0].legend()
        axes_hist[0].set_yscale('log')

        # Plot for x=1 relevant samples
        true_times_x1 = true_times[np.abs(covariates.flatten() - 1.0) < 0.5] # Selecting a band around x=1
        
        axes_hist[1].hist(true_times_x1, bins=50, alpha=0.4, density=True, label='True (x~1)', color='green')
        axes_hist[1].hist(surf_samples_x1, bins=50, alpha=0.4, density=True, label='SurF (x=1)', color='red')
        axes_hist[1].hist(cox_samples_x1, bins=50, alpha=0.4, density=True, label='CoxPH (x=1)', color='blue')
        axes_hist[1].hist(rsf_samples_x1, bins=50, alpha=0.4, density=True, label='RSF (x=1)', color='purple')
        axes_hist[1].set_xlabel('Time')
        axes_hist[1].set_ylabel('Density')
        axes_hist[1].set_title('Sample Distributions (Covariate x=1)')
        axes_hist[1].legend()
        axes_hist[1].set_yscale('log')

        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'sample_distribution_comparison_all.png'), dpi=150)
        plt.show()

        # Metrics (MAE, MSE for survival functions)
        metrics = []
        
        true_s_x0 = data_generator.get_true_survival_function(t_grid, hazard_func, x_val=0.0)
        true_s_x1 = data_generator.get_true_survival_function(t_grid, hazard_func, x_val=1.0)

        # SurF (x=0)
        metrics.append({
            'Model': 'SurF (x=0)',
            'MAE_S(t)': np.mean(np.abs(true_s_x0 - surf_predicted_x0)),
            'MSE_S(t)': np.mean((true_s_x0 - surf_predicted_x0) ** 2)
        })
        # SurF (x=1)
        metrics.append({
            'Model': 'SurF (x=1)',
            'MAE_S(t)': np.mean(np.abs(true_s_x1 - surf_predicted_x1)),
            'MSE_S(t)': np.mean((true_s_x1 - surf_predicted_x1) ** 2)
        })
        
        # CoxPH (x=0)
        metrics.append({
            'Model': 'CoxPH (x=0)',
            'MAE_S(t)': np.mean(np.abs(true_s_x0 - cox_surv_x0)),
            'MSE_S(t)': np.mean((true_s_x0 - cox_surv_x0) ** 2)
        })
        # CoxPH (x=1)
        metrics.append({
            'Model': 'CoxPH (x=1)',
            'MAE_S(t)': np.mean(np.abs(true_s_x1 - cox_surv_x1)),
            'MSE_S(t)': np.mean((true_s_x1 - cox_surv_x1) ** 2)
        })

        # RSF (x=0) - need to interpolate RSF curve to t_grid for direct comparison
        rsf_surv_x0_interp = np.interp(t_grid, rsf_times_x0, rsf_surv_x0)
        metrics.append({
            'Model': 'RSF (x=0)',
            'MAE_S(t)': np.mean(np.abs(true_s_x0 - rsf_surv_x0_interp)),
            'MSE_S(t)': np.mean((true_s_x0 - rsf_surv_x0_interp) ** 2)
        })
        # RSF (x=1)
        rsf_surv_x1_interp = np.interp(t_grid, rsf_times_x1, rsf_surv_x1)
        metrics.append({
            'Model': 'RSF (x=1)',
            'MAE_S(t)': np.mean(np.abs(true_s_x1 - rsf_surv_x1_interp)),
            'MSE_S(t)': np.mean((true_s_x1 - rsf_surv_x1_interp) ** 2)
        })

        metrics_df = pd.DataFrame(metrics)
        print("\n" + "="*60)
        print("MODEL PERFORMANCE METRICS (Survival Function MAE/MSE)")
        print("="*60)
        print(metrics_df.to_string(index=False))
        print("="*60)
        
        return metrics_df, surf_samples_x0, cox_samples_x0, rsf_samples_x0, surf_samples_x1, cox_samples_x1, rsf_samples_x1

if __name__ == '__main__':
    ts = datetime.now().strftime("%Y%m%d_%H%M%S") # Added timestamp for unique dir
    out = f'./surf_toy_results_{ts}'
    os.makedirs(out, exist_ok=True)
    SAMPLE_SIZE = 4000
    NUM_COVARIATES = 1 # We're generating one covariate

    print("1. Generating data with non-proportional hazards...")
    gen = SurvivalDataGenerator(seed=42)
    # Using 'non_proportional' to challenge baselines
    obs_m, cen_m, true_m, covariates, hz = gen.generate_mixed_hazard_data(
        SAMPLE_SIZE, censoring_rate=0.4, covariate_effect_type='non_proportional'
    )
    # Ensure covariates has correct shape for model (N, num_covariates)
    covariates = covariates.reshape(-1, NUM_COVARIATES) 
    print(f"Mixed: {len(obs_m)} samples, {100 * np.mean(cen_m):.1f}% censored")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    print("\n2. Training SurF model (with covariate awareness)...")
    # Pass num_covariates to the model
    model = SurFToyModel(hidden_dim=64, num_layers=3, time_emb_dim=16, num_covariates=NUM_COVARIATES)
    trainer = SurFToyTrainer(model, device=device, save_dir=out)
    # Pass covariates to the trainer for training
    trainer.train(obs_m, cen_m, covariates=covariates, mode='velocity', num_epochs=200, alpha=1, batch_size=128, log_interval=50)
    trainer.plot_training_history()

    # Load best model
    model.load_state_dict(torch.load(os.path.join(out, 'best_model.pth'), map_location=device))

    print("\n3. Analysis: SurF (Conditional S(t) and Sample Generation)...")
    analyzer = SurFToyAnalyzer(model, device=device, save_dir=out)
    # plot_comprehensive_analysis will now use covariates for sampling and for plotting S(t) at x=0
    generated_samples, true_survival_at_x0, predicted_survival_at_x0 = analyzer.plot_comprehensive_analysis(
        obs_m, cen_m, true_m, covariates, hz, gen, n_samples=SAMPLE_SIZE, mode='velocity'
    )

    t_grid = np.linspace(0.1, max(true_m.max(), obs_m.max()), 100) # Adjust max time for t_grid

    print("\n4. Baseline model comparison & sample distributions...")
    df_metrics, surf_s_x0, cox_s_x0, rsf_s_x0, surf_s_x1, cox_s_x1, rsf_s_x1 = analyzer.compare_with_baselines_and_samples(
        obs_m, cen_m, true_m, covariates, gen, hz, t_grid, n_samples=SAMPLE_SIZE, mode='velocity'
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
