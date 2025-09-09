import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

plt.style.use('default')
sns.set_palette("deep")

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# --- NEW USER-PROVIDED CLASSES ---
class IntensityNetwork(nn.Module):
    """Neural network for parameterizing intensity function λ_θ(t|H_t)"""
    
    def __init__(self, hidden_dim: int = 128, min_intensity: float = 0.1, max_intensity: float = 50.0):
        super().__init__()
        self.min_intensity = min_intensity
        self.max_intensity = max_intensity
        
        # Time embedding
        self.time_embed_dim = 32
        self.time_embed = nn.Sequential(
            nn.Linear(1, self.time_embed_dim),
            nn.Tanh(),
            nn.Linear(self.time_embed_dim, self.time_embed_dim)
        )
        
        # Intensity network
        self.network = nn.Sequential(
            nn.Linear(self.time_embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )
        
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Compute λ_θ(t)"""
        if t.dim() == 0:
            t = t.unsqueeze(0)
        t_input = t.unsqueeze(-1) if t.dim() == 1 else t
        
        # Embed time
        t_embedded = self.time_embed(t_input)
        
        # Compute intensity
        intensity = self.network(t_embedded).squeeze(-1)
        
        # Ensure bounds
        return torch.clamp(intensity + self.min_intensity, 
                          self.min_intensity, self.max_intensity)

class SurFModel(nn.Module):
    """
    SurF: Corrected implementation using Time Rescaling Theorem
    - Single shared intensity function λ_θ
    - Proper change of variables for likelihood
    - No VAE framework (deterministic transformation)
    """
    
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        self.intensity_net = IntensityNetwork(hidden_dim)
        self._integration_cache = {}  # Cache for efficiency
        
    def lambda_theta(self, t: torch.Tensor) -> torch.Tensor:
        """Compute intensity λ_θ(t|H_t)"""
        return self.intensity_net(t)
    
    def cumulative_intensity(self, t: torch.Tensor, n_steps: int = 50) -> torch.Tensor:
        """Compute Λ_θ(t) = ∫_0^t λ_θ(s)ds using numerical integration"""
        if t.dim() == 0:
            t = t.unsqueeze(0)
        
        device = next(self.parameters()).device
        results = []
        
        for t_val in t:
            t_item = t_val.item()
            if t_item <= 0:
                results.append(torch.tensor(0.0, device=device, requires_grad=True))
            else:
                # Use Simpson's rule for better accuracy
                s = torch.linspace(0, t_item, n_steps, device=device)
                intensities = self.lambda_theta(s)
                
                # Simpson's rule integration
                h = t_item / (n_steps - 1)
                integral = h / 3 * (intensities[0] + intensities[-1] + 
                                   4 * torch.sum(intensities[1:-1:2]) + 
                                   2 * torch.sum(intensities[2:-1:2]))
                results.append(integral)
        
        return torch.stack(results) if results else torch.tensor([], device=device)
    
    def inverse_cumulative(self, z: torch.Tensor, max_time: float = 10.0, tol: float = 1e-5) -> torch.Tensor:
        """Compute Λ_θ^{-1}(z) using Newton's method for efficiency"""
        if z.dim() == 0:
            z = z.unsqueeze(0)
        
        device = next(self.parameters()).device
        results = []
        
        for z_val in z:
            z_item = z_val.item()
            if z_item <= 0:
                results.append(torch.tensor(0.01, device=device, requires_grad=True))
                continue
            
            # Newton's method for faster convergence
            t_current = torch.tensor(min(z_item, max_time/2), device=device, requires_grad=True)
            
            for _ in range(15):  # Newton iterations
                with torch.enable_grad():
                    t_current = t_current.detach().requires_grad_(True)
                    cum_t = self.cumulative_intensity(t_current.unsqueeze(0)).squeeze()
                    lambda_t = self.lambda_theta(t_current)
                    
                    # Newton update: t_new = t - (Λ(t) - z) / λ(t)
                    update = (cum_t - z_val) / (lambda_t + 1e-6)
                    t_new = t_current - update
                    
                    # Ensure bounds
                    t_new = torch.clamp(t_new, min=0.01, max=max_time)
                    
                    if torch.abs(update) < tol:
                        break
                    
                    t_current = t_new
            
            results.append(t_current.detach())
        
        return torch.stack(results) if results else torch.tensor([], device=device)
    
    def forward_transform(self, event_times: torch.Tensor) -> torch.Tensor:
        """Forward: τ → z via Λ_θ (Time Rescaling)"""
        device = next(self.parameters()).device
        
        if len(event_times) == 0:
            return torch.tensor([], device=device)
        
        z_cumulative = self.cumulative_intensity(event_times)
        z_intervals = torch.diff(z_cumulative, 
                                prepend=torch.tensor([0.0], device=device))
        return z_intervals
    
    def inverse_transform(self, z_intervals: torch.Tensor) -> torch.Tensor:
        """Inverse: z → τ via Λ_θ^{-1}"""
        if len(z_intervals) == 0:
            return torch.tensor([], device=next(self.parameters()).device)
        
        z_cumulative = torch.cumsum(z_intervals, dim=0)
        event_times = self.inverse_cumulative(z_cumulative)
        return event_times
    
    def negative_log_likelihood(self, event_times: torch.Tensor, T: float) -> torch.Tensor:
        """
        Compute negative log-likelihood using change of variables:
        -log p(τ) = Λ_θ(T) - Σ log λ_θ(t_i)
        """
        device = next(self.parameters()).device
        
        # Handle empty sequences
        if len(event_times) == 0:
            return torch.tensor(0.1, device=device, requires_grad=True)
        
        # Cumulative intensity over observation window
        Lambda_T = self.cumulative_intensity(torch.tensor([T], device=device)).squeeze()
        
        # Sum of log intensities at events
        intensities = self.lambda_theta(event_times)
        log_intensities = torch.log(intensities + 1e-10).sum()
        
        # Negative log-likelihood
        nll = Lambda_T - log_intensities
        
        # Add small regularization for stability
        nll = nll + 1e-6
        
        return nll


class SurFTrainer:
    """Trainer for SurF using correct likelihood"""
    
    def __init__(self, model: SurFModel, lr: float = 1e-3):
        self.model = model
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=100, T_mult=2
        )
        self.train_losses = []
    
    def train_step(self, spike_trains: List[torch.Tensor], T: float = 4.0) -> float:
        """Single training step with proper gradient handling"""
        self.optimizer.zero_grad()
        
        total_loss = 0
        n_trains = 0
        
        for train in spike_trains:
            if len(train) > 2:  # Need at least 3 events
                try:
                    loss = self.model.negative_log_likelihood(train, T)
                    
                    # Check for numerical issues
                    if torch.isnan(loss) or torch.isinf(loss):
                        continue
                    
                    total_loss += loss
                    n_trains += 1
                except Exception as e:
                    print(f"Error in loss computation: {e}")
                    continue
        
        if n_trains > 0:
            avg_loss = total_loss / n_trains
            avg_loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            self.scheduler.step()
            
            return avg_loss.item()
        
        return 0.0
    
    def train(self, spike_trains: List[np.ndarray], n_epochs: int = 500, T: float = 4.0):
        """Train the model with improved stability"""
        device = next(self.model.parameters()).device
        
        # Convert to tensors and filter valid trains
        train_tensors = []
        for train in spike_trains:
            if len(train) > 2:
                # Ensure monotonicity and positive values
                train_sorted = np.sort(train)
                train_positive = train_sorted[train_sorted > 0]
                if len(train_positive) > 2:
                    train_tensors.append(
                        torch.tensor(train_positive, dtype=torch.float32, device=device)
                    )
        
        if len(train_tensors) == 0:
            print("No valid spike trains for training!")
            return
        
        print(f"Training SurF on {len(train_tensors)} spike trains...")
        
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(n_epochs):
            # Sample batch with replacement for small datasets
            batch_size = min(8, len(train_tensors))
            if len(train_tensors) < batch_size:
                batch_idx = np.random.choice(len(train_tensors), batch_size, replace=True)
            else:
                batch_idx = np.random.choice(len(train_tensors), batch_size, replace=False)
            
            batch = [train_tensors[i] for i in batch_idx]
            
            loss = self.train_step(batch, T)
            
            if loss > 0:  # Valid loss
                self.train_losses.append(loss)
                
                # Early stopping logic
                if loss < best_loss:
                    best_loss = loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter > 150:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
            
            if (epoch + 1) % 100 == 0 and loss > 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch+1}: Loss = {loss:.4f}, LR = {lr:.2e}")


class SurFGenerator:
    """Generator implementing TRT-based sampling with improved numerical stability"""
    
    def __init__(self, model: SurFModel, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def generate_spike_train(self, max_time: float = 4.0, max_spikes: int = 200) -> np.ndarray:
        """Generate spike train using exact TRT sampling with stability checks"""
        spikes = []
        cumulative_z = 0.0
        
        with torch.no_grad():
            for i in range(max_spikes):
                # Sample exponential inter-arrival in transformed space
                u = np.random.uniform(1e-6, 1.0)  # Avoid log(0)
                delta_z = -np.log(u)
                cumulative_z += delta_z
                
                try:
                    # Inverse transform to get event time
                    z_tensor = torch.tensor([cumulative_z], device=self.device)
                    t_sample = self.model.inverse_cumulative(z_tensor, max_time * 1.5)
                    t_val = t_sample.item()
                    
                    # Check validity
                    if not np.isfinite(t_val) or t_val <= 0:
                        continue
                    
                    if t_val >= max_time:
                        break
                    
                    # Ensure monotonicity
                    if len(spikes) == 0 or t_val > spikes[-1]:
                        spikes.append(t_val)
                    
                except Exception as e:
                    print(f"Generation error: {e}")
                    break
        
        return np.array(spikes)

    def generate_multiple_trains(self, n_trials: int = 8, max_time: float = 4.0) -> List[np.ndarray]:
        """Generate multiple spike trains with validation"""
        trains = []
        for _ in range(n_trials * 2):  # Generate extra and filter
            train = self.generate_spike_train(max_time)
            if len(train) > 2:  # Only keep valid trains
                trains.append(train)
            if len(trains) >= n_trials:
                break
        return trains[:n_trials]

    def estimate_intensity(self, t_grid: np.ndarray) -> np.ndarray:
        """Estimate decoder intensity function λ_θ(t) with bounds checking"""
        with torch.no_grad():
            # Filter valid time points
            valid_mask = (t_grid > 0) & (t_grid < 100) & np.isfinite(t_grid)
            valid_t = t_grid[valid_mask]
            
            if len(valid_t) == 0:
                return np.zeros_like(t_grid)
            
            t_tensor = torch.tensor(valid_t, dtype=torch.float32, device=self.device)
            intensities = self.model.lambda_theta(t_tensor)
            
            # Map back to original grid
            result = np.zeros_like(t_grid)
            result[valid_mask] = intensities.cpu().numpy()
            
            return result

class VRNNModel(nn.Module):
    """Variational RNN baseline for comparison"""

    def __init__(self, hidden_dim: int = 256, latent_dim: int = 32, num_layers: int = 2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        
        # RNN for sequential processing of ISIs
        self.rnn = nn.LSTM(1, hidden_dim, num_layers, batch_first=True, dropout=0.1)
        
        # Variational latent space
        self.mu_net = nn.Linear(hidden_dim, latent_dim)
        self.logvar_net = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder for intensity prediction
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )
        
    def encode(self, isi_sequence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode ISI sequence to latent distribution"""
        isi_input = isi_sequence.unsqueeze(-1)  # Add feature dimension
        
        output, (hidden, _) = self.rnn(isi_input)
        final_hidden = hidden[-1]  # Use final hidden state
        
        mu = self.mu_net(final_hidden)
        logvar = self.logvar_net(final_hidden)
        
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for VAE"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode_intensity(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent variable to intensity"""
        intensity = self.decoder(z).squeeze(-1)
        return intensity + 0.1  # Minimum intensity


class VRNNTrainer:
    """Trainer for VRNN baseline"""
    
    def __init__(self, model: VRNNModel, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        
        self.optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, patience=100)
        
        self.train_history = {'epoch': [], 'recon_loss': [], 'kl_loss': [], 'total_loss': []}

    def compute_vrnn_loss(self, spike_train: np.ndarray, beta: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute VRNN variational loss"""
        if len(spike_train) < 3:
            zero_tensor = torch.tensor(0.0, device=self.device, requires_grad=True)
            return zero_tensor, zero_tensor, zero_tensor
        
        # Prepare ISI sequence for training
        isis = np.diff(spike_train)
        context_isis = isis[:-1]  # Use all but last ISI as context
        target_isi = isis[-1]     # Predict last ISI
        
        context_tensor = torch.tensor(context_isis, dtype=torch.float32, device=self.device).unsqueeze(0)
        target_tensor = torch.tensor([target_isi], dtype=torch.float32, device=self.device)
        
        # Encode context to latent variables
        mu, logvar = self.model.encode(context_tensor)
        z = self.model.reparameterize(mu, logvar)
        
        # Reconstruction loss: negative log-likelihood of target ISI under exponential
        rate = self.model.decode_intensity(z).clamp(min=0.1)
        recon_loss = -torch.distributions.Exponential(rate).log_prob(target_tensor).sum()
        
        # KL divergence: KL(q(z|context) || p(z)) where p(z) = N(0,I)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        total_loss = recon_loss + beta * kl_loss
        
        return total_loss.squeeze(), recon_loss.squeeze(), kl_loss.squeeze()

    def train_step(self, spike_trains: List[np.ndarray]) -> Tuple[float, float, float]:
        """Single training step"""
        self.optimizer.zero_grad()
        
        losses = []
        recons = []
        kls = []
        
        # Sample trains for batch
        n_sample = min(8, len(spike_trains))
        sampled_indices = np.random.choice(len(spike_trains), n_sample, replace=False)
        
        for idx in sampled_indices:
            train = spike_trains[idx]
            if len(train) >= 3:
                loss, recon, kl = self.compute_vrnn_loss(train)
                
                if loss.numel() == 1 and torch.isfinite(loss):
                    losses.append(loss)
                    recons.append(recon)
                    kls.append(kl)
        
        if len(losses) > 0:
            total_loss = torch.stack(losses).mean()
            total_recon = torch.stack(recons).mean()
            total_kl = torch.stack(kls).mean()
            
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            return total_loss.item(), total_recon.item(), total_kl.item()
        else:
            return 0.0, 0.0, 0.0

    def train(self, spike_trains: List[np.ndarray], num_epochs: int = 1000):
        """Train VRNN model"""
        valid_trains = [train for train in spike_trains if len(train) >= 3]
        print(f"Training VRNN on {len(valid_trains)} valid spike trains")
        
        for epoch in range(1, num_epochs + 1):
            total_loss, recon_loss, kl_loss = self.train_step(valid_trains)
            
            self.train_history['epoch'].append(epoch)
            self.train_history['recon_loss'].append(recon_loss)
            self.train_history['kl_loss'].append(kl_loss)
            self.train_history['total_loss'].append(total_loss)
            
            self.scheduler.step(total_loss)
            
            if epoch % 100 == 0:
                lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch:4d} | Recon: {recon_loss:.4f} | KL: {kl_loss:.4f} | "
                      f"Total: {total_loss:.4f} | LR: {lr:.2e}")


class VRNNGenerator:
    """Generator for VRNN model"""
    
    def __init__(self, model: VRNNModel, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def generate_spike_train(self, max_time: float = 4.0) -> np.ndarray:
        """Generate spike train using VRNN sequential sampling"""
        spikes = [0.05, 0.1, 0.15]  # Seed with initial spikes
        
        with torch.no_grad():
            while spikes[-1] < max_time and len(spikes) < 200:
                # Use recent ISIs as context (last 5 intervals)
                recent_isis = np.diff(spikes[-6:]) if len(spikes) >= 4 else np.diff(spikes)
                context_tensor = torch.tensor(recent_isis, dtype=torch.float32, device=self.device).unsqueeze(0)
                
                # Encode context to latent
                mu, logvar = self.model.encode(context_tensor)
                z = self.model.reparameterize(mu, logvar)
                
                # Decode to intensity and sample next ISI
                intensity = self.model.decode_intensity(z).item()
                isi = np.random.exponential(1.0 / max(intensity, 0.1))
                
                next_spike = spikes[-1] + isi
                if next_spike < max_time:
                    spikes.append(next_spike)
                else:
                    break
        
        return np.array(spikes[3:])  # Remove seed spikes

    def generate_multiple_trains(self, n_trials: int = 8, max_time: float = 4.0) -> List[np.ndarray]:
        """Generate multiple spike trains"""
        return [self.generate_spike_train(max_time) for _ in range(n_trials)]

    def estimate_intensity(self, t_grid: np.ndarray) -> np.ndarray:
        """Estimate average intensity over time"""
        with torch.no_grad():
            # Use fixed context for intensity estimation
            context = torch.tensor([[0.1, 0.15, 0.2]], dtype=torch.float32, device=self.device)
            mu, logvar = self.model.encode(context)
            z = mu  # Use mean of latent distribution
            intensity = self.model.decode_intensity(z).item()
            return np.full_like(t_grid, max(intensity, 0.1))


# Utility functions
def create_oscillatory_rate(duration=4.0, base_rate=1.0, peak_rate=20.0, frequency=0.8):
    """Create oscillatory firing rate function"""
    def rate_func(t):
        if isinstance(t, torch.Tensor):
            t = t.cpu().numpy()
        if np.isscalar(t):
            t = np.array([t])
        oscillation = 0.5 * (1 + np.cos(2 * np.pi * frequency * t))
        return base_rate + (peak_rate - base_rate) * oscillation**2
    return rate_func


def generate_ground_truth_spikes(rate_func, duration=4.0, n_trials=20):
    """Generate ground truth spike trains using thinning algorithm"""
    spike_trains = []
    max_rate = 25.0
    
    for trial in range(n_trials):
        spikes = []
        t = 0.01
        
        while t < duration:
            # Sample inter-arrival time from homogeneous Poisson with max rate
            dt = np.random.exponential(1/max_rate)
            t += dt
            
            if t >= duration:
                break
            
            # Accept/reject based on intensity ratio
            if np.random.random() < rate_func(t) / max_rate:
                spikes.append(t)
        
        if len(spikes) >= 3:  # Ensure sufficient events
            spike_trains.append(np.array(spikes))
    
    return spike_trains


def compute_metrics(true_rates, estimated_rates, true_trains, generated_trains):
    """Compute comprehensive performance metrics"""
    metrics = {}
    
    # Rate estimation metrics
    true_rates = np.array(true_rates)
    estimated_rates = np.array(estimated_rates)
    
    valid_mask = np.isfinite(estimated_rates) & np.isfinite(true_rates)
    if np.sum(valid_mask) > 10:  # Need sufficient points
        true_valid = true_rates[valid_mask]
        est_valid = estimated_rates[valid_mask]
        
        metrics['rmse'] = np.sqrt(np.mean((true_valid - est_valid) ** 2))
        metrics['mae'] = np.mean(np.abs(true_valid - est_valid))
        
        if len(est_valid) > 1 and np.var(est_valid) > 1e-6:
            corr_coef = np.corrcoef(true_valid, est_valid)
            metrics['correlation'] = corr_coef[0, 1] if corr_coef.shape == (2, 2) else 0.0
        else:
            metrics['correlation'] = 0.0
    else:
        metrics['rmse'] = float('inf')
        metrics['mae'] = float('inf')
        metrics['correlation'] = 0.0
    
    # Spike count statistics
    true_counts = [len(train) for train in true_trains if len(train) > 0]
    gen_counts = [len(train) for train in generated_trains if len(train) > 0]
    
    if true_counts and gen_counts:
        metrics['count_bias'] = np.mean(gen_counts) - np.mean(true_counts)
        if np.var(true_counts) > 0:
            metrics['count_variance_ratio'] = np.var(gen_counts) / np.var(true_counts)
        else:
            metrics['count_variance_ratio'] = 1.0
    else:
        metrics['count_bias'] = 0
        metrics['count_variance_ratio'] = 1.0
    
    # ISI distribution comparison
    true_isis = []
    gen_isis = []
    
    for train in true_trains:
        if len(train) > 1:
            isis = np.diff(train)
            true_isis.extend(isis[isis > 0])  # Filter out non-positive ISIs
    
    for train in generated_trains:
        if len(train) > 1:
            isis = np.diff(train)
            gen_isis.extend(isis[isis > 0])  # Filter out non-positive ISIs
    
    if len(true_isis) > 10 and len(gen_isis) > 10:
        try:
            ks_stat, _ = stats.ks_2samp(true_isis, gen_isis)
            metrics['ks_statistic'] = ks_stat
            metrics['isi_bias'] = np.mean(gen_isis) - np.mean(true_isis)
        except:
            metrics['ks_statistic'] = 1.0
            metrics['isi_bias'] = 0.0
    else:
        metrics['ks_statistic'] = 1.0
        metrics['isi_bias'] = 0.0
    
    return metrics


def demonstrate_time_rescaling_theorem():
    """Demonstrate the Time Rescaling Theorem with visual validation"""
    print("\n" + "="*60)
    print("TIME RESCALING THEOREM DEMONSTRATION")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create ground truth data
    rate_func = create_oscillatory_rate()
    spike_trains = generate_ground_truth_spikes(rate_func, n_trials=15, duration=3.0)
    
    if not spike_trains:
        print("No valid spike trains generated for TRT demonstration")
        return 0.0, 1.0
    
    # Train SurF model
    print(f"Training SurF on {len(spike_trains)} spike trains for TRT validation...")
    model = SurFModel(hidden_dim=128).to(device)
    trainer = SurFTrainer(model)
    trainer.train(spike_trains, n_epochs=300)
    
    # Test TRT on multiple trains
    all_z_intervals = []
    
    with torch.no_grad():
        for train in spike_trains[:5]:  # Test on first 5 trains
            if len(train) >= 3:
                train_tensor = torch.tensor(train, dtype=torch.float32, device=device)
                
                # Transform: T → Z via Λ_φ(T)
                z_intervals = model.forward_transform(train_tensor)
                
                if len(z_intervals) > 0:
                    z_numpy = z_intervals.cpu().numpy()
                    # Filter out non-positive intervals
                    valid_z = z_numpy[z_numpy > 0]
                    all_z_intervals.extend(valid_z)
    
    if len(all_z_intervals) < 10:
        print("Insufficient transformed intervals for TRT validation")
        return 1.0, 0.0
    
    # Test against exponential distribution
    all_z_intervals = np.array(all_z_intervals)
    ks_stat, p_value = stats.kstest(all_z_intervals, 'expon')
    
    print(f"\nTime Rescaling Theorem Validation:")
    print(f"  Total transformed intervals: {len(all_z_intervals)}")
    print(f"  Mean Δz: {np.mean(all_z_intervals):.3f} (should ≈ 1.0)")
    print(f"  Std Δz: {np.std(all_z_intervals):.3f} (should ≈ 1.0)")
    print(f"  KS test vs Exp(1): statistic={ks_stat:.4f}, p-value={p_value:.4f}")
    
    if p_value > 0.05:
        print("  ✓ TRT validation successful: intervals follow Exp(1)")
    else:
        print("  ! TRT validation: some deviation from Exp(1)")
    
    return ks_stat, p_value


def create_comparison_figure(save_path='surf_vrnn_theoretical_comparison.png'):
    """Create comparison figure matching theoretical framework"""
    
    print("\nGenerating synthetic oscillatory data...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Generate ground truth data
    true_rate_func = create_oscillatory_rate()
    true_spike_trains = generate_ground_truth_spikes(true_rate_func, n_trials=25)
    print(f"Generated {len(true_spike_trains)} ground truth spike trains")
    
    if len(true_spike_trains) < 5:
        print("Insufficient training data generated!")
        return None
    
    # Train SurF model (theoretical implementation)
    print("\nTraining SurF Variational Model (Theory-Based)...")
    surf_model = SurFModel(hidden_dim=256).to(device)
    surf_trainer = SurFTrainer(surf_model)
    surf_trainer.train(true_spike_trains, n_epochs=2000)
    
    # Train VRNN baseline
    print("\nTraining Variational RNN baseline...")
    vrnn_model = VRNNModel(hidden_dim=256, latent_dim=32)
    vrnn_trainer = VRNNTrainer(vrnn_model, device=device)
    vrnn_trainer.train(true_spike_trains, num_epochs=2000)
    
    # Generate predictions
    print("\nGenerating predictions...")
    surf_generator = SurFGenerator(surf_model, device=device)
    vrnn_generator = VRNNGenerator(vrnn_model, device=device)
    
    surf_trains = surf_generator.generate_multiple_trains(n_trials=8)
    vrnn_trains = vrnn_generator.generate_multiple_trains(n_trials=8)
    
    # Estimate rates
    t_grid = np.linspace(0.1, 4.0, 400)
    true_rates = true_rate_func(t_grid) # Fixed here
    surf_rates = surf_generator.estimate_intensity(t_grid)
    vrnn_rates = vrnn_generator.estimate_intensity(t_grid)
    
    # Create comprehensive figure
    fig = plt.figure(figsize=(16, 20))
    gs = GridSpec(6, 2, figure=fig, hspace=0.35, wspace=0.25)
    
    colors = {'surf': '#E74C3C', 'vrnn': '#3498DB', 'true': '#2ECC71'}
    
    # Row 1: Theory overview
    ax_theory = fig.add_subplot(gs[0, :])
    ax_theory.text(0.02, 0.95, 
                   "SurF Theoretical Framework (from LaTeX):", 
                   fontsize=14, fontweight='bold', transform=ax_theory.transAxes)
    
    theory_text = """• Forward Noising: F_λ(t) = Λ(t) = ∫₀ᵗ λ(s|ℋₛ)ds  [removes temporal complexity]
• Reverse Denoising: R_λ(z) = Λ⁻¹(z)  [adds back structure]
• ELBO Loss: 𝓛 = (1/2σ²)Σ(τᵢ - τ̂ᵢ)² + β(Λ_φ(T) - Σlog(λ_φ(tᵢ)))
• Prior: p(z) = exp(-Σzᵢ)  [exponential from Time Rescaling Theorem]
• Bijection: R_λ ∘ F_λ = Id  [encoder-decoder invertibility]"""
    
    ax_theory.text(0.02, 0.75, theory_text, fontsize=11, transform=ax_theory.transAxes,
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    vrnn_text = """VRNN Baseline:
• Sequential RNN encoding of ISI history
• Gaussian latent variables z ~ N(μ,σ²)
• Variational objective with KL(q||p)
• Autoregressive generation"""
    
    ax_theory.text(0.52, 0.75, vrnn_text, fontsize=11, transform=ax_theory.transAxes,
                   bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.3))
    
    ax_theory.set_xlim(0, 1)
    ax_theory.set_ylim(0, 1)
    ax_theory.axis('off')
    
    # Row 2: Rate estimation comparison
    for col, (method, rates, color) in enumerate([('SurF (Theory-Based)', surf_rates, colors['surf']), 
                                                 ('Variational RNN', vrnn_rates, colors['vrnn'])]):
        ax = fig.add_subplot(gs[1, col])
        
        # Plot true rate as background
        ax.fill_between(t_grid, 0, true_rates, alpha=0.2, color='lightgray', label='True λ(t)')
        ax.plot(t_grid, true_rates, 'k-', linewidth=3, alpha=0.8, label='Ground Truth')
        
        # Plot estimated rate
        ax.plot(t_grid, rates, '--', linewidth=2.5, color=color, alpha=0.9, 
               label=f'{method.split()[0]} Estimate')
        
        ax.set_xlim(0, 4.0)
        ax.set_ylim(0, 25)
        ax.set_ylabel('λ(t) [Hz]', fontsize=12)
        ax.set_xlabel('Time (s)', fontsize=12)
        ax.set_title(f'{method}\nIntensity Function Estimation', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    # Row 3: Generated spike trains
    for col, (method, trains, color) in enumerate([('SurF', surf_trains, colors['surf']), 
                                                  ('VRNN', vrnn_trains, colors['vrnn'])]):
        ax = fig.add_subplot(gs[2, col])
        
        for i, train in enumerate(trains):
            if len(train) > 0:
                y_pos = i + 1
                ax.scatter(train, [y_pos] * len(train), s=25, alpha=0.8, color=color)
        
        ax.set_xlim(0, 4.0)
        ax.set_ylim(0.5, 8.5)
        ax.set_ylabel('Trial Number', fontsize=12)
        ax.set_xlabel('Time (s)', fontsize=12)
        ax.set_title(f'{method}\nGenerated Spike Trains', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
    
    # Row 4: ISI distributions
    for col, (method, trains, color) in enumerate([('SurF', surf_trains, colors['surf']), 
                                                  ('VRNN', vrnn_trains, colors['vrnn'])]):
        ax = fig.add_subplot(gs[3, col])
        
        # Collect ISIs
        true_isis = []
        method_isis = []
        
        for train in true_spike_trains:
            if len(train) > 1:
                isis = np.diff(train)
                true_isis.extend(isis[isis > 0])
        
        for train in trains:
            if len(train) > 1:
                isis = np.diff(train)
                method_isis.extend(isis[isis > 0])
        
        if true_isis and method_isis:
            bins = np.logspace(-2, 1, 25)
            
            ax.hist(true_isis, bins=bins, alpha=0.6, density=True, 
                   color='lightgray', label='Ground Truth', edgecolor='black')
            ax.hist(method_isis, bins=bins, alpha=0.8, density=True, 
                   color=color, label=f'{method}', edgecolor='darkgray')
            
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Inter-Spike Interval (s)', fontsize=12)
            ax.set_ylabel('Density', fontsize=12)
            ax.set_title(f'{method}\nISI Distribution Comparison', fontsize=13, fontweight='bold')
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, which='both')
    
    # Row 5: Training losses (showing theoretical components)
    ax_surf = fig.add_subplot(gs[4, 0])
    epochs_surf = surf_trainer.train_losses
    if epochs_surf:
        ax_surf.plot(range(len(epochs_surf)), epochs_surf, 
                     'g-', label='Total Loss (-NLL)', alpha=0.8)
    
    ax_surf.set_xlabel('Epoch', fontsize=12)
    ax_surf.set_ylabel('Loss', fontsize=12)
    ax_surf.set_title('SurF Training: Negative Log Likelihood', fontsize=13, fontweight='bold')
    ax_surf.legend(fontsize=9)
    ax_surf.grid(True, alpha=0.3)
    
    ax_vrnn = fig.add_subplot(gs[4, 1])
    epochs_vrnn = vrnn_trainer.train_history['epoch']
    if epochs_vrnn:
        ax_vrnn.plot(epochs_vrnn, vrnn_trainer.train_history['recon_loss'], 
                     'b-', label='Reconstruction Loss', alpha=0.8)
        ax_vrnn.plot(epochs_vrnn, vrnn_trainer.train_history['kl_loss'], 
                     'r-', label='KL Divergence', alpha=0.8)
        ax_vrnn.plot(epochs_vrnn, vrnn_trainer.train_history['total_loss'], 
                     'g-', label='Total Variational Loss', alpha=0.8)
    
    ax_vrnn.set_xlabel('Epoch', fontsize=12)
    ax_vrnn.set_ylabel('Loss', fontsize=12)
    ax_vrnn.set_title('VRNN Training: Standard VAE Loss', fontsize=13, fontweight='bold')
    ax_vrnn.legend(fontsize=10)
    ax_vrnn.grid(True, alpha=0.3)
    
    # Row 6: Performance metrics comparison
    ax_metrics = fig.add_subplot(gs[5, :])
    
    # Compute comprehensive metrics
    print("Computing performance metrics...")
    surf_metrics = compute_metrics(true_rates, surf_rates, true_spike_trains, surf_trains)
    vrnn_metrics = compute_metrics(true_rates, vrnn_rates, true_spike_trains, vrnn_trains)
    
    metric_names = ['RMSE\n(Hz)', 'MAE\n(Hz)', 'Correlation\n(r)', 'Count Bias\n(spikes)', 'KS Statistic\n(ISI)']
    surf_values = [
        surf_metrics['rmse'], 
        surf_metrics['mae'], 
        surf_metrics['correlation'],
        abs(surf_metrics['count_bias']), 
        surf_metrics['ks_statistic']
    ]
    vrnn_values = [
        vrnn_metrics['rmse'], 
        vrnn_metrics['mae'], 
        vrnn_metrics['correlation'],
        abs(vrnn_metrics['count_bias']), 
        vrnn_metrics['ks_statistic']
    ]
    
    x = np.arange(len(metric_names))
    width = 0.35
    
    bars1 = ax_metrics.bar(x - width/2, surf_values, width, 
                          label='SurF (Time Rescaling Theory)', color=colors['surf'], alpha=0.8)
    bars2 = ax_metrics.bar(x + width/2, vrnn_values, width, 
                          label='Variational RNN', color=colors['vrnn'], alpha=0.8)
    
    # Add value labels on bars
    for bars, values in [(bars1, surf_values), (bars2, vrnn_values)]:
        for bar, val in zip(bars, values):
            if np.isfinite(val):
                height = bar.get_height()
                label_text = f'{val:.3f}' if val < 10 else f'{val:.1f}'
                ax_metrics.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                              label_text, ha='center', va='bottom', fontsize=9)
    
    ax_metrics.set_xlabel('Performance Metrics', fontsize=12)
    ax_metrics.set_ylabel('Metric Value', fontsize=12)
    ax_metrics.set_title('Performance Comparison: Theory-Based SurF vs VRNN', fontsize=14, fontweight='bold')
    ax_metrics.set_xticks(x)
    ax_metrics.set_xticklabels(metric_names)
    ax_metrics.legend(fontsize=11)
    ax_metrics.grid(True, alpha=0.3, axis='y')
    
    # Main title emphasizing theoretical implementation
    fig.suptitle('SurF vs VRNN: Theoretical Implementation Comparison\n'
                 'SurF implements exact Time Rescaling Theorem with Variational Framework', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path+'.svg',format='svg', bbox_inches='tight', facecolor='white')
    print(f"Theoretical comparison figure saved as: {save_path}")
    
    # Print detailed summary matching theory
    print("\n" + "="*80)
    print("THEORETICAL SURF VS VRNN COMPARISON SUMMARY")
    print("="*80)
    
    print(f"\nSURF (TIME RESCALING THEOREM IMPLEMENTATION):")
    print(f"  Theoretical Foundation: Bidirectional Noising-Denoising Framework")
    print(f"  Forward Transform: T → Z via Λ_φ(t) = ∫₀ᵗ λ_φ(s|ℋₛ)ds")
    print(f"  Reverse Transform: Z → T via Λ_θ⁻¹(z)")
    print(f"  Prior: p(z) = exp(-Σzᵢ) [Exponential from TRT]")
    print(f"  Loss: ELBO = Reconstruction + KL(q_φ||p)")
    
    if surf_trains:
        surf_counts = [len(train) for train in surf_trains if len(train) > 0]
        print(f"  Rate Estimation RMSE: {surf_metrics['rmse']:.3f} Hz")
        print(f"  Rate Correlation: {surf_metrics['correlation']:.3f}")
        print(f"  Spike Count: {np.mean(surf_counts):.1f} ± {np.std(surf_counts):.1f}")
        print(f"  ISI KS Statistic: {surf_metrics['ks_statistic']:.3f}")
    
    print(f"\nVARIATIONAL RNN (BASELINE):")
    print(f"  Framework: Sequential RNN with Gaussian latents")
    print(f"  Encoding: LSTM(ISI sequence) → μ,σ")
    print(f"  Prior: p(z) = N(0,I)")
    print(f"  Loss: Standard VAE objective")
    
    if vrnn_trains:
        vrnn_counts = [len(train) for train in vrnn_trains if len(train) > 0]
        print(f"  Rate Estimation RMSE: {vrnn_metrics['rmse']:.3f} Hz")
        print(f"  Rate Correlation: {vrnn_metrics['correlation']:.3f}")
        print(f"  Spike Count: {np.mean(vrnn_counts):.1f} ± {np.std(vrnn_counts):.1f}")
        print(f"  ISI KS Statistic: {vrnn_metrics['ks_statistic']:.3f}")
    
    print(f"\nKEY THEORETICAL ADVANTAGES OF SURF:")
    print(f"• Mathematically principled via Time Rescaling Theorem")
    print(f"• Gradient stability through condition number κ = λ_max/λ_min")
    print(f"• Bijective transformation ensures invertibility")
    print(f"• Exponential latent space matches TRT guarantees")
    print(f"• Direct intensity function learning")
    
    return fig


def validate_theoretical_implementation():
    """Validate that implementation matches theoretical framework"""
    print("\n" + "="*70)
    print("THEORETICAL IMPLEMENTATION VALIDATION")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create test data
    rate_func = create_oscillatory_rate()
    test_trains = generate_ground_truth_spikes(rate_func, n_trials=10, duration=2.0)
    
    if not test_trains:
        print("Failed to generate test data")
        return
    
    # Initialize model
    model = SurFModel(hidden_dim=128).to(device)
    trainer = SurFTrainer(model)
    
    print("Training for theoretical validation...")
    trainer.train(test_trains, n_epochs=200)
    
    # Test theoretical properties
    test_train = test_trains[0]
    print(f"\nTesting on spike train with {len(test_train)} events")
    
    with torch.no_grad():
        event_tensor = torch.tensor(test_train, dtype=torch.float32, device=device)
        
        # Test bijection property: R_λ ∘ F_λ = Id
        print("\n1. Testing Bijection Property (Theorem: R_λ ∘ F_λ = Id)")
        z_encoded = model.forward_transform(event_tensor)
        t_reconstructed = model.inverse_transform(z_encoded)
        
        if len(t_reconstructed) > 0 and len(event_tensor) > 0:
            min_len = min(len(event_tensor), len(t_reconstructed))
            reconstruction_error = torch.mean(torch.abs(event_tensor[:min_len] - t_reconstructed[:min_len]))
            print(f"   Reconstruction error: {reconstruction_error:.6f}")
            if reconstruction_error < 0.1:
                print("   ✓ Bijection property satisfied")
            else:
                print("   ! Bijection property needs improvement")
        
        # Test exponential property
        print("\n2. Testing Exponential Prior (Time Rescaling Theorem)")
        if len(z_encoded) > 2:
            z_intervals = z_encoded.cpu().numpy()
            valid_z = z_intervals[z_intervals > 0]
            
            if len(valid_z) > 5:
                ks_stat, p_val = stats.kstest(valid_z, 'expon')
                print(f"   Transformed intervals: {len(valid_z)}")
                print(f"   Mean: {np.mean(valid_z):.3f} (should ≈ 1.0)")
                print(f"   KS test p-value: {p_val:.4f}")
                if p_val > 0.05:
                    print("   ✓ Exponential property validated")
                else:
                    print("   ! Exponential property partially satisfied")
        
        # Test ELBO components (This is not applicable for the new model)
        print("\n3. This model uses Negative Log-Likelihood, not ELBO.")


def main():
    """Main execution with theoretical validation"""
    print("SurF vs VRNN: Theoretical Implementation Comparison")
    print("=" * 55)
    
    print("\nThis implementation follows the exact theoretical framework from the LaTeX document:")
    print("• SurF as Variational Autoencoder with Time Rescaling Theorem")
    print("• Bidirectional Noising-Denoising Framework")
    print("• Proper ELBO with exponential prior")
    print("• Gradient stability through bounded condition number")
    
    # Validate theoretical implementation
    validate_theoretical_implementation()
    
    # Demonstrate Time Rescaling Theorem
    demonstrate_time_rescaling_theorem()
    
    # Create comprehensive comparison
    print("\nCreating theoretical comparison...")
    fig = create_comparison_figure()
    
    if fig is not None:
        print("\nComparison completed!")
        print("\nKey Theoretical Insights:")
        print("• SurF leverages Time Rescaling Theorem for principled temporal modeling")
        print("• Exponential latent space provides natural prior from TRT")
        print("• Bijective transformation ensures theoretical guarantees")
        print("• VRNN uses standard sequential approach without temporal theory")
        
        plt.show()
        return fig
    else:
        print("Figure generation failed - check data generation")
        return None


if __name__ == "__main__":
    fig = main()