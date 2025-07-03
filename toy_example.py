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
        true_times = np.random.weibull(shape, n_samples) * scale
        censor_param = np.percentile(true_times, 100 * (1 - censoring_rate))
        censoring_times = np.random.exponential(censor_param, n_samples)
        observed = np.minimum(true_times, censoring_times)
        censored = (true_times > censoring_times).astype(int)
        return observed, censored, true_times

    def generate_mixed_hazard_data(self,
                                   n_samples: int = 1000,
                                   censoring_rate: float = 0.25
                                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, callable]:
        def hazard_func(t: float) -> float:
            return 0.5 + 0.3 * np.sin(t / 2) + 0.1 * t

        def cum_hazard(t: float) -> float:
            result, _ = quad(hazard_func, 0, t)
            return result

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

        censor_param = np.percentile(true_times, 100 * (1 - censoring_rate))
        censoring_times = np.random.exponential(censor_param, n_samples)
        observed = np.minimum(true_times, censoring_times)
        censored = (true_times > censoring_times).astype(int)
        return observed, censored, true_times, hazard_func

class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding"""
    def __init__(self, dim: int = 16):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half)
        args = t.unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

class SurFToyModel(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_layers: int = 3, time_emb_dim: int = 16):
        super().__init__()
        self.time_embed = TimeEmbedding(dim=time_emb_dim)
        input_dim = time_emb_dim + 1
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.velocity_net = nn.Sequential(*layers)

    def get_velocity(self, t: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
        t_flat = t.reshape(-1)
        eps_flat = epsilon.reshape(-1,1)
        t_emb = self.time_embed(t_flat)
        x = torch.cat([t_emb, eps_flat], dim=1)
        return self.velocity_net(x).squeeze(-1)

    def get_intensity(self,
                      t: torch.Tensor,
                      epsilon: Optional[torch.Tensor] = None
                      ) -> torch.Tensor:
        if epsilon is None:
            epsilon =0.5+0*torch.rand_like(t)
        return F.softplus(self.get_velocity(t, epsilon))

    def forward(self, t: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
        return self.get_velocity(t, epsilon)

class SurFToyTrainer:
    def __init__(self,
                 model: nn.Module,
                 device: str = 'cpu',
                 save_dir: str = './surf_toy_results'):
        self.model = model.to(device)
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.optimizer = optim.AdamW(model.parameters(), lr=1e-3)
        self.best_loss = float('inf')
        self.train_history = {'epoch': [], 'cfm_loss': [], 'survival_loss': [], 'total_loss': []}

    def compute_cfm_loss(self, observed: torch.Tensor) -> torch.Tensor:
        batch = observed.size(0)
        z = torch.distributions.Exponential(1.0).sample((batch,)).to(self.device)
        eps = torch.rand(batch, device=self.device)
        x_eps = (1 - eps) * z + eps * observed
        target = observed - z
        return F.mse_loss(self.model.get_velocity(x_eps, eps), target)

    def compute_survival_loss(self,
                              observed: torch.Tensor,
                              censored: torch.Tensor
                              ) -> torch.Tensor:
        eps = torch.rand_like(observed)
        intensities = self.model.get_intensity(observed, eps)
        cum_haz = []
        for t in observed:
            grid = torch.linspace(0, t.item(), steps=50, device=self.device)
            cum_haz.append(torch.trapz(self.model.get_intensity(grid), grid))
        cum_haz = torch.stack(cum_haz)
        events = 1 - censored
        nll = -events * torch.log(intensities + 1e-8) + cum_haz
        return nll.mean()

    def train_step(self,
                   observed: np.ndarray,
                   censored: np.ndarray,
                   alpha: float = 1.0
                   ) -> Tuple[float, float, float]:
        obs = torch.tensor(observed, dtype=torch.float32, device=self.device)
        cen = torch.tensor(censored, dtype=torch.float32, device=self.device)
        self.optimizer.zero_grad()
        l_cfm = self.compute_cfm_loss(obs)
        l_surv = self.compute_survival_loss(obs, cen)
        total = l_cfm + alpha * l_surv
        total.backward()
        self.optimizer.step()
        return l_cfm.item(), l_surv.item(), total.item()

    def train(self,
              observed: np.ndarray,
              censored: np.ndarray,
              num_epochs: int = 200,
              alpha: float = 1.0,
              batch_size: int = 64,
              log_interval: int = 20):
        n = len(observed)
        for ep in range(1, num_epochs + 1):
            idx = np.random.choice(n, batch_size, replace=False)
            l_cfm, l_surv, l_tot = self.train_step(observed[idx], censored[idx], alpha)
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

    def sample_ode_method(self, n_samples: int = 1000, t_max: float = 10.0) -> np.ndarray:
        samples: List[float] = []
        with torch.no_grad():
            for _ in range(n_samples):
                z = float(np.random.exponential(1.0))
                def ode_func(t, y):
                    t_val = float(t)
                    t_tensor = torch.tensor([t_val], dtype=torch.float32, device=self.device)
                    intensity = self.model.get_intensity(t_tensor).item()
                    return np.array([1.0 / (intensity + 1e-8)])
                sol = solve_ivp(ode_func, [0, z], [0.0], dense_output=True, rtol=1e-6, atol=1e-8)
                if sol.success:
                    ts = sol.y[0, -1]
                    if ts <= t_max:
                        samples.append(ts)
        return np.array(samples)

    def sample_flow_method(self, n_samples: int = 1000) -> np.ndarray:
        with torch.no_grad():
            exp_dist = torch.distributions.Exponential(torch.tensor(1.0, device=self.device))
            z = exp_dist.sample((n_samples,))
            eps = torch.ones(n_samples, device=self.device)
            v = self.model.get_velocity(z, eps)
            t_samp = z + v
            t_samp = t_samp[t_samp > 0]
            return t_samp.cpu().numpy()

    def analyze_time_rescaling(self, observed: np.ndarray, n_points: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_grid = np.linspace(0.1, np.max(observed), n_points)
        with torch.no_grad():
            t_tensor = torch.tensor(t_grid, dtype=torch.float32, device=self.device)
            intensities = self.model.get_intensity(t_tensor).cpu().numpy()
        cum_int = np.cumsum(intensities[:-1] * np.diff(t_grid))
        cum_int = np.concatenate(([0], cum_int))
        return t_grid, intensities, cum_int

    def plot_learned_functions(self,
                               observed: np.ndarray,
                               true_hazard_func: Optional[callable] = None):
        tg, ints, cum_ints = self.analyze_time_rescaling(observed)
        fig, ax = plt.subplots(2, 2, figsize=(12, 10))
        ax[0,0].plot(tg, ints, label='Learned λ(t)')
        if true_hazard_func:
            ax[0,0].plot(tg, [true_hazard_func(t) for t in tg], '--', label='True λ(t)')
        ax[0,0].set(title='Intensity', xlabel='t', ylabel='λ(t)')
        ax[0,0].legend()
        ax[0,1].plot(tg, cum_ints, label='Λ(t)')
        ax[0,1].set(title='Cumulative Intensity', xlabel='t', ylabel='Λ(t)')
        ax[0,1].legend()
        surv = np.exp(-cum_ints)
        ax[1,0].plot(tg, surv, label='S(t)')
        ax[1,0].set(title='Survival Function', xlabel='t', ylabel='S(t)')
        ax[1,0].legend()
        dens = ints * surv
        ax[1,1].plot(tg, dens, label='f(t)')
        ax[1,1].set(title='Density', xlabel='t', ylabel='f(t)')
        ax[1,1].legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'learned_functions.png'), dpi=150)
        plt.show()

    def compare_sampling_methods(self,
                                 observed: np.ndarray,
                                 n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        print("Generating ODE samples...")
        ode_s = self.sample_ode_method(n_samples)
        print("Generating flow samples...")
        flow_s = self.sample_flow_method(n_samples)
        from scipy import stats
        fig, ax = plt.subplots(2, 2, figsize=(12, 10))
        ax[0,0].hist(observed, bins=30, alpha=0.7, density=True, label='Orig')
        ax[0,0].hist(ode_s, bins=30, alpha=0.7, density=True, label='ODE')
        ax[0,0].legend(); ax[0,0].set_title('ODE vs Orig')
        ax[0,1].hist(observed, bins=30, alpha=0.7, density=True, label='Orig')
        ax[0,1].hist(flow_s, bins=30, alpha=0.7, density=True, label='Flow')
        ax[0,1].legend(); ax[0,1].set_title('Flow vs Orig')
        stats.probplot(ode_s, dist=stats.expon, plot=ax[1,0]); ax[1,0].set_title('ODE Q-Q')
        stats.probplot(flow_s, dist=stats.expon, plot=ax[1,1]); ax[1,1].set_title('Flow Q-Q')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'sampling_comparison.png'), dpi=150)
        plt.show()
        print(f"Orig mean/std: {np.mean(observed):.3f}/{np.std(observed):.3f}")
        print(f"ODE  mean/std: {np.mean(ode_s):.3f}/{np.std(ode_s):.3f}")
        print(f"Flow mean/std: {np.mean(flow_s):.3f}/{np.std(flow_s):.3f}")
        return ode_s, flow_s

    def analyze_censoring_impact(self,
                                 observed: np.ndarray,
                                 censored: np.ndarray,
                                 true_times: Optional[np.ndarray] = None):
        fig, ax = plt.subplots(2, 2, figsize=(12, 10))
        events = observed[censored == 0]
        cens = observed[censored == 1]
        ax[0,0].hist(events, alpha=0.7, label='Events')
        ax[0,0].hist(cens, alpha=0.7, label='Censored')
        ax[0,0].legend(); ax[0,0].set_title('Events vs Censored')
        kmf = KaplanMeierFitter(); kmf.fit(observed, event_observed=1-censored)
        ax[0,1].plot(kmf.timeline, kmf.survival_function_, label='KM')
        tg, _, ci = self.analyze_time_rescaling(observed)
        ax[0,1].plot(tg, np.exp(-ci), '--', label='Learned')
        ax[0,1].legend(); ax[0,1].set_title('Survival Func')
        ax[1,0].scatter(observed, censored, c=censored, alpha=0.6)
        ax[1,0].set_title('Censoring Pattern')
        rescaled = []
        with torch.no_grad():
            for t in events:
                grid = torch.tensor(np.linspace(0.01, t, 50), dtype=torch.float32, device=self.device)
                ints = self.model.get_intensity(grid).cpu().numpy()
                rescaled.append(np.trapz(ints, grid.cpu().numpy()))
        rescaled = np.array(rescaled)
        ax[1,1].hist(rescaled, density=True, alpha=0.7)
        x = np.linspace(0, rescaled.max(), 100)
        ax[1,1].plot(x, np.exp(-x)); ax[1,1].set_title('Rescaled Times')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, 'censoring_analysis.png'), dpi=150)
        plt.show()
        print(f"Total: {len(observed)}, Events: {len(events)}, Censored: {len(cens)}")

def main():
    ts = datetime.now().strftime("%Y%m%d")
    out = f'./surf_toy_results_{ts}'
    os.makedirs(out, exist_ok=True)
    SAMPLE_SIZE=2000
    print("1. Generating data...")
    gen = SurvivalDataGenerator(seed=42)
    obs_w, cen_w, _ = gen.generate_weibull_data(SAMPLE_SIZE, 2.0, 3.0, 0.3)
    obs_m, cen_m, _, hz = gen.generate_mixed_hazard_data(SAMPLE_SIZE, 0.25)
    print(f"Weibull: {len(obs_w)} samples, {100*np.mean(cen_w):.1f}% cens")
    print(f"Mixed: {len(obs_m)} samples, {100*np.mean(cen_m):.1f}% cens")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    model = SurFToyModel(hidden_dim=64, num_layers=4, time_emb_dim=16)
    print(model)
    trainer = SurFToyTrainer(model, device=device, save_dir=out)
    trainer.train(obs_m, cen_m, num_epochs=2000, alpha=0.1, batch_size=128, log_interval=200)
    trainer.plot_training_history()

    best = os.path.join(out, 'best_model.pth')
    model.load_state_dict(torch.load(best, map_location=device))

    print("3. Analyzing model...")
    analyzer = SurFToyAnalyzer(model, device=device, save_dir=out)
    analyzer.plot_learned_functions(obs_m, true_hazard_func=hz)
    print("4. Comparing sampling methods...")
    ode_s, flow_s = analyzer.compare_sampling_methods(obs_m, n_samples=SAMPLE_SIZE)
    print("5. Analyzing censoring impact...")
    analyzer.analyze_censoring_impact(obs_m, cen_m)

    print("6. Generating report...")
    summary = {
        'Dataset': 'Mixed Hazard',
        'N': len(obs_m),
        'Censor%': f"{100*np.mean(cen_m):.1f}%",
        'Mean Event': f"{np.mean(obs_m[cen_m==0]):.3f}",
        'Mean Censor': f"{np.mean(obs_m[cen_m==1]):.3f}",
        'ODE Gen': len(ode_s),
        'Flow Gen': len(flow_s),
        'Params': sum(p.numel() for p in model.parameters()),
        'CFM Loss': f"{trainer.train_history['cfm_loss'][-1]:.6f}",
        'Surv Loss': f"{trainer.train_history['survival_loss'][-1]:.6f}"
    }
    txt = os.path.join(out, 'results_summary.txt')
    with open(txt, 'w') as f:
        for k, v in summary.items(): f.write(f"{k}: {v}\n")
    pd.DataFrame([summary]).to_csv(os.path.join(out, 'results_summary.csv'), index=False)
    print(f"Summary saved to {txt}")

if __name__ == '__main__':
    main()
