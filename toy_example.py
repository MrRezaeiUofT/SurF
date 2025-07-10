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
from typing import List, Optional, Tuple
from torchdiffeq import odeint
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
                               censoring_rate: float = 0.25
                               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, callable]:

        # define true hazard & cumulative hazard
        def hazard_func(t: float) -> float:
            return 0.05 + 0.5 * np.sin(t / 3) + 0.02 * t

        def cum_hazard(t: float) -> float:
            result, _ = quad(hazard_func, 0, t)
            return result

        # 1) sample event times by inversion
        u = np.random.uniform(0, 1, n_samples)
        true_times: List[float] = []
        for ui in u:
            target = -np.log(ui)
            low, high = 0.0, 20.0
            while high - low > 1e-6:
                mid = (low + high) / 2
                if cum_hazard(mid) < target:
                    low = mid
                else:
                    high = mid
            true_times.append(mid)
        true_times = np.array(true_times)

        # 2) generate random censoring times for each sample
        #    set some censoring distribution — e.g., uniform between 0 and max(true_times)
        censoring_times = np.random.uniform(0, np.max(true_times), n_samples)

        # 3) randomly decide which samples to censor
        is_censored = np.random.rand(n_samples) < censoring_rate  # binary mask: True = will censor

        # 4) observed time = min(true_time, censoring_time) if censored, else true_time
        observed = np.where(is_censored, np.minimum(true_times, censoring_times), true_times)

        # 5) censorship indicator: 1 if censored (observed < true_time), else 0
        censored = (observed < true_times).astype(int)

        return observed, censored, true_times, hazard_func


    def get_true_survival_function(self, t_grid: np.ndarray, hazard_func: callable) -> np.ndarray:
        """Compute true survival function S(t) = exp(-∫₀ᵗ λ(s)ds)"""
        survival_values = []
        for t in t_grid:
            cum_hazard, _ = quad(hazard_func, 0, t)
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
    Input: (time_emb + ε) → transformer encoder → velocity
    """
    def __init__(self, hidden_dim: int = 64, num_layers: int = 3, time_emb_dim: int = 16, num_heads: int = 4):
        super().__init__()
        self.time_embed = TimeEmbedding(dim=time_emb_dim)
        input_dim = time_emb_dim + 1  # ε is a scalar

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

    def get_velocity(self, t: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        """
        Computes v(t, ε) for each sample
        """
        t_flat = t.reshape(-1)
        eps_flat = xt.reshape(-1, 1)
        t_emb = self.time_embed(t_flat)  # (B, time_emb_dim)
        x = torch.cat([t_emb, eps_flat], dim=1)  # (B, time_emb_dim+1)

        # Add sequence dimension: (B, 1, D)
        x_seq = self.input_proj(x).unsqueeze(1)

        # Pass through transformer
        x_enc = self.transformer(x_seq)  # (B, 1, hidden_dim)

        # Project to scalar and squeeze: (B,)
        velocity = self.output_proj(x_enc).squeeze(1).squeeze(-1)
        return velocity

    def get_intensity(self, t: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        """
        λ(t, x_t) = softplus(v(t, x_t))
        """
        return F.softplus(self.get_velocity(t, xt))

    def forward(self, t: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        return self.get_velocity(t, xt)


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
        # z   =torch.rand(observed.shape).to(self.device)
        t = torch.rand(B, device=self.device)
        x_t = (1 - t) * z + t * observed
        target = observed - z
        cfm_loss = torch.mean(((self.model.get_velocity(t, x_t)- target) ** 2))
        # 2) Survival term
        #  2a) instantaneous intensities λ(t_i)
        intensities = self.model.get_intensity(t, x_t) + 1e-8
        events = 1.0 - censored  # Δ_i

        #  2b) approximate ∫₀^{t_i} λ(s | ε_i) ds with trapezoidal rule
        # build a (B × S) grid of times from 0 to t_i
        t_max   = observed.unsqueeze(1)                               # (B,1)
        grid    = torch.linspace(0.0, 1.0, steps=num_int_steps,
                                  device=self.device)                # (S,)
        t_grid  = t_max * grid.unsqueeze(0)                           # (B,S)
        eps_grid = t.unsqueeze(1).expand_as(t_grid)                 # (B,S)

        # get_intensity flattens inputs, so we flatten and then reshape back
        flat = self.model.get_intensity(t_grid.flatten(), eps_grid.flatten())  # (B*S,)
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
        
        # CFM Loss: ||v_θ(x_ε, ε) - (t - z)||²
        target_velocity = observed - z
        pred_velocity = self.model.get_velocity(epsilon, x_epsilon)
        cfm_loss = torch.mean((pred_velocity - target_velocity) ** 2)
        
        # For censoring loss, we need to handle censored observations properly
        # Apply censoring: y_i = min(t_i, c_i), δ_i = I(t_i ≤ c_i)
        # Here we assume censored is already the censoring indicator δ_i
        # and observed contains the censored times y_i
        
        # Compute intensity λ_θ(y_i) = (1 + ∂v_θ/∂z)^{-1} at z = T_θ^{-1}(y_i)
        # Since we're using time-independent velocity: T_θ(z) = z + v_θ(z)
        # We need to find z such that z + v_θ(z) = y_i
        
        # For computational efficiency, we approximate by evaluating at observed times
        # This assumes the inverse transformation is approximately identity for small velocities
        observed_for_grad = observed.clone().requires_grad_(True)
        
        # Evaluate velocity at observed times (assuming z ≈ y for small velocity corrections)
        v_at_observed = self.model.get_velocity(torch.ones_like(observed_for_grad), observed_for_grad)
        
        # Compute gradient ∂v_θ/∂z
        grad_v = torch.autograd.grad(
            outputs=v_at_observed.sum(),
            inputs=observed_for_grad,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Intensity: λ_θ(y_i) = (1 + ∂v_θ/∂z)^{-1}
        lambda_theta = (1.0 + grad_v).clamp(min=1e-8).reciprocal()
        
        # Cumulative hazard: Λ_θ(y_i) = ∫_0^{y_i} λ_θ(s) ds
        # Use numerical integration with trapezoidal rule
        
        # Create integration grid for each observation
        max_time = observed.max().item()
        integration_points = torch.linspace(0, max_time, num_int_steps, device=self.device)
        
        # Expand for batch processing
        int_grid = integration_points.unsqueeze(0).expand(B, -1)  # (B, num_int_steps)
        
        # Scale integration points for each observation
        time_ratios = observed.unsqueeze(1) / max_time  # (B, 1)
        scaled_int_grid = int_grid * time_ratios  # (B, num_int_steps)
        
        # Flatten for batch processing
        int_points_flat = scaled_int_grid.reshape(-1)  # (B * num_int_steps,)
        int_points_flat.requires_grad_(True)
        
        # Evaluate velocity at integration points
        v_int = self.model.get_velocity(torch.ones_like(int_points_flat), int_points_flat)
        
        # Compute gradients
        grad_v_int = torch.autograd.grad(
            outputs=v_int.sum(),
            inputs=int_points_flat,
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Compute intensity at integration points
        lambda_int = (1.0 + grad_v_int).clamp(min=1e-8).reciprocal()
        lambda_int = lambda_int.reshape(B, num_int_steps)  # (B, num_int_steps)
        
        # Trapezoidal integration
        dt = observed.unsqueeze(1) / (num_int_steps - 1)  # (B, 1)
        
        # Trapezoidal rule: ∫f(x)dx ≈ (b-a) * [f(a) + 2*sum(f(x_i)) + f(b)] / (2*n)
        cumulative_lambda = dt.squeeze() * (
            0.5 * lambda_int[:, 0] +  # First point
            torch.sum(lambda_int[:, 1:-1], dim=1) +  # Middle points
            0.5 * lambda_int[:, -1]  # Last point
        )
        
        # Censoring-aware survival loss: -δ_i * log(λ_θ(y_i)) + Λ_θ(y_i)
        # where δ_i is the censoring indicator (1 if event observed, 0 if censored)
        log_likelihood_term = -censored * torch.log(lambda_theta + 1e-8)
        survival_term = cumulative_lambda
        
        censor_loss = torch.mean(log_likelihood_term + survival_term)
        
        return cfm_loss, censor_loss, x_epsilon


    def train_step(self,
                observed: np.ndarray,
                censored: np.ndarray,
                alpha: float = 1.0,
                mode: str = 'velocity'
                ) -> Tuple[float, float, float]:
        """
        Single training step with proper loss computation.
        
        Args:
            observed: Observed event times (possibly censored)
            censored: Censoring indicators (1 if event observed, 0 if censored)
            alpha: Weight for censoring loss
            mode: 'intensity' or 'velocity' mode
        
        Returns:
            Tuple of (cfm_loss, survival_loss, total_loss)
        """
        obs = torch.tensor(observed, dtype=torch.float32, device=self.device)
        cen = torch.tensor(censored, dtype=torch.float32, device=self.device)
        
        self.optimizer.zero_grad()
        
        if mode == 'intensity':
            l_cfm, l_surv, ts = self.compute_loss_items_intensity(obs, cen)
        else:
            l_cfm, l_surv, ts = self.compute_loss_items_velocity(obs, cen)
        
        # Total loss: L_CFM + α * L_censor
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
              num_epochs: int = 200,
              mode: str = 'intensity',
              alpha: float = 1.0,
              batch_size: int = 64,
              log_interval: int = 20):
        n = len(observed)
        for ep in range(1, num_epochs + 1):
            idx = np.random.choice(n, batch_size, replace=False)
            l_cfm, l_surv, l_tot = self.train_step(observed[idx], censored[idx], alpha, mode=mode)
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

    def get_learned_survival_function(self, t_grid: np.ndarray, n_points: int = 100) -> np.ndarray:
        """
        Compute learned survival function:
            S(t) = exp( - ∫₀ᵗ λ_θ(s) ds )
        with λ_θ(s) = (1 + dv/dz)^{-1}.

        We approximate derivative of v_θ w.r.t z numerically.
        """
        survival_values = []

        with torch.no_grad():
            # Sample a fixed ε for this survival curve
            epsilon_scalar = torch.rand(1, device=self.device)

            for t_end in t_grid:
                if t_end <= 0:
                    survival_values.append(1.0)
                    continue

                # Create grid from 0 to t
                t_grid_local = np.linspace(0, t_end, n_points)
                t_tensor = torch.tensor(t_grid_local, dtype=torch.float32, device=self.device)
                eps_tensor = epsilon_scalar.expand_as(t_tensor)

                # Estimate z corresponding to each t via inverse mapping approx
                # Here we approximate z ≈ t - v(t,z=0) (could be refined with Newton-Raphson)
                z_tensor = t_tensor - self.model.get_velocity(t_tensor, eps_tensor)

                # Compute velocity at z and z+h for derivative
                h = 1e-4
                z_plus_h = z_tensor + h
                v_z = self.model.get_velocity(t_tensor, eps_tensor)
                v_z_plus_h = self.model.get_velocity(t_tensor, eps_tensor + h)

                # Approximate derivative d v/d z
                dv_dz = (v_z_plus_h - v_z) / h

                # Compute λ = 1 / (1 + dv/dz)
                lambda_theta = (1.0 + dv_dz).clamp(min=1e-6).reciprocal()

                # Integrate cumulative hazard
                lambda_np = lambda_theta.cpu().numpy()
                cum_hazard = np.trapz(lambda_np, t_grid_local)

                survival_values.append(np.exp(-cum_hazard))

        return np.array(survival_values)


    def sample_ode_method(self,
                  n_samples: int = 1000,
                  mode: str = 'velocity',  # or 'intensity'
                  method: str = 'rk4',
                  rtol: float = 1e-6,
                  atol: float = 1e-8
                  ) -> np.ndarray:
        """
        Sample event times from the model.

        Args:
            n_samples: number of samples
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

                def vector_field(eps, z):
                    eps_vec = eps.expand(n_samples)
                    z_flat = z.squeeze(-1)
                    v = self.model.get_velocity(eps_vec, z_flat)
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
                # u ~ Uniform(0,1), then t = Λ⁻¹(-log(u))
                u = torch.rand(n_samples, device=self.device).clamp(min=1e-8)
                target_cum_hazard = -torch.log(u)

                t_samples = []
                t_max = 10.0  # upper bound for search
                n_grid = 100
                grid = torch.linspace(0.0, t_max, n_grid, device=self.device)  # (n_grid,)

                # precompute λ(t) and cumulative Λ(t)
                eps = torch.rand(1, device=self.device)  # fixed ε for all
                lambda_vals = self.model.get_intensity(grid, eps.expand_as(grid))  # (n_grid,)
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
        
        # Generate samples using the model
        print("Generating samples from learned model...")
        generated_samples = self.sample_ode_method(n_samples,mode=mode)
        
        # Create time grid for survival function comparison
        t_max = max(np.max(true_times), np.max(observed), np.max(generated_samples))
        t_grid = np.linspace(0.1, t_max, 100)
        
        # Get true and predicted survival functions
        true_survival = data_generator.get_true_survival_function(t_grid, hazard_func)
        predicted_survival = self.get_learned_survival_function(t_grid)
        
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
        axes[0, 1].plot(t_grid, true_survival, 'g-', linewidth=2, label='True S(t)')
        axes[0, 1].plot(t_grid, predicted_survival, 'r--', linewidth=2, label='Predicted S(t)')
        
        # Add Kaplan-Meier estimator
        kmf = KaplanMeierFitter()
        kmf.fit(observed, event_observed=(1 - censored))
        axes[0, 1].plot(kmf.timeline, kmf.survival_function_, 'b:', linewidth=2, label='Kaplan-Meier')
        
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
        axes[0, 0].set_yscale('log')
        
        # Plot 4: Sampling Process - Initial Distribution (Exponential)
        # Show the initial exponential distribution used in the sampling process
        exp_samples = np.random.exponential(1.0, n_samples)
        axes[1, 1].hist(exp_samples, bins=50, alpha=0.6, density=True, label='Initial Exp(1)', color='orange')
        # axes[1, 1].plot(t_grid[:50], np.exp(-t_grid[:50]), 'k-', linewidth=2, label='Exp(1) PDF')
        axes[1, 1].set_title('Initial Sampling Distribution')
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].legend()
        axes[0, 0].set_yscale('log')
        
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
        
        # Compute survival function errors
        mae_survival = np.mean(np.abs((true_survival - predicted_survival)))
        print(f"\nSurvival Function MAE: {mae_survival:.6f}")
        
        return generated_samples, true_survival, predicted_survival



if __name__ == '__main__':
    ts = datetime.now().strftime("%Y%m%d")
    out = f'./surf_toy_results_{ts}'
    os.makedirs(out, exist_ok=True)
    SAMPLE_SIZE = 4000

    print("1. Generating data...")
    gen = SurvivalDataGenerator(seed=42)
    # obs_w, cen_w, true_w = gen.generate_weibull_data(SAMPLE_SIZE, 0.5, 2.0, 0.0)
    obs_m, cen_m, true_m, hz = gen.generate_mixed_hazard_data(SAMPLE_SIZE, 0.2)
    # print(f"Weibull: {len(obs_w)} samples, {100 * np.mean(cen_w):.1f}% censored")
    print(f"Mixed: {len(obs_m)} samples, {100 * np.mean(cen_m):.1f}% censored")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    print("\n2. Training model...")
    model = SurFToyModel(hidden_dim=16, num_layers=3, time_emb_dim=16)
    trainer = SurFToyTrainer(model, device=device, save_dir=out)
    trainer.train(obs_m, cen_m,mode='velocity', num_epochs=2000, alpha=1, batch_size=128, log_interval=500)
    trainer.plot_training_history()

    # Load best model
    best = os.path.join(out, 'best_model.pth')
    model.load_state_dict(torch.load(best, map_location=device))


    print("\n3. Analysis...velocity..")
    analyzer = SurFToyAnalyzer(model, device=device, save_dir=out)
    generated_samples, true_survival, predicted_survival = analyzer.plot_comprehensive_analysis(
        obs_m, cen_m, true_m, hz, gen, n_samples=SAMPLE_SIZE, mode='velocity')

    print("\n4. Generating summary report...")
    summary = {
        'Dataset': 'Mixed Hazard',
        'N_samples': len(obs_m),
        'Censoring_rate': f"{100 * np.mean(cen_m):.1f}%",
        'True_mean': f"{np.mean(true_m):.3f}",
        'Observed_mean': f"{np.mean(obs_m):.3f}",
        'Generated_mean': f"{np.mean(generated_samples):.3f}",
        'Model_params': sum(p.numel() for p in model.parameters()),
        'Final_CFM_loss': f"{trainer.train_history['cfm_loss'][-1]:.6f}",
        'Final_survival_loss': f"{trainer.train_history['survival_loss'][-1]:.6f}",
        'Survival_MSE': f"{np.mean((true_survival - predicted_survival) ** 2):.6f}"
    }
    
    # Save summary
    txt_path = os.path.join(out, 'analysis_summary.txt')
    with open(txt_path, 'w') as f:
        f.write("SurF Toy Model Analysis Summary\n")
        f.write("="*50 + "\n\n")
        for k, v in summary.items():
            f.write(f"{k.replace('_', ' ').title()}: {v}\n")
    
    pd.DataFrame([summary]).to_csv(os.path.join(out, 'analysis_summary.csv'), index=False)
    print(f"Analysis complete! Results saved to {out}")
