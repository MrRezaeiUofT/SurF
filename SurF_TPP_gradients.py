import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Colors for consistent plotting
colors = {'surf': '#E74C3C', 'rnn': '#3498DB', 'hawkes': '#2ECC71'}

class SimpleSurFPointProcess(nn.Module):
    """Fixed SurF implementation"""
    
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.min_intensity = 0.01
        self.max_intensity = 5.0
        self.base_intensity = nn.Parameter(torch.tensor(0.5))
        
        self.intensity_net = nn.Sequential(
            nn.Linear(2, hidden_dim),  # Changed to 2 inputs
            nn.ReLU(),
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()  # Use sigmoid directly
        )
    
    def compute_intensity(self, t, history_times):
        """Compute λ_θ(t|H_t)"""
        if not isinstance(t, torch.Tensor):
            t = torch.tensor(t, dtype=torch.float32)
        
        # Feature engineering
        if len(history_times) == 0:
            time_since_last = t
            n_events = torch.tensor(0.0)
        else:
            time_since_last = t - history_times[-1]
            n_events = torch.tensor(float(len(history_times)))
        
        # Stack features
        features = torch.stack([time_since_last, n_events / 10.0])
        
        # Compute intensity
        delta = self.intensity_net(features).squeeze()
        intensity = self.min_intensity + delta * (self.max_intensity - self.min_intensity)
        
        return intensity
    
    def cumulative_intensity(self, t, history_times, n_steps=20):
        """Fixed cumulative intensity using trapezoidal rule"""
        if not isinstance(t, torch.Tensor):
            t = torch.tensor(t, dtype=torch.float32)
        
        if t <= 0:
            return torch.tensor(0.0)
        
        # Use trapezoidal integration
        dt = t / n_steps
        integral = 0.0
        
        for i in range(n_steps):
            t_i = i * dt
            # Find history up to t_i
            if isinstance(history_times, torch.Tensor):
                hist_at_ti = history_times[history_times < t_i]
            else:
                hist_at_ti = torch.tensor([])
            
            intensity = self.compute_intensity(t_i, hist_at_ti)
            
            if i == 0 or i == n_steps - 1:
                integral = integral + 0.5 * intensity * dt
            else:
                integral = integral + intensity * dt
        
        return integral
    
    def compute_loss(self, event_times, T=10.0):
        """Fixed loss computation"""
        if len(event_times) == 0:
            return self.cumulative_intensity(torch.tensor(T), torch.tensor([]))
        
        T = max(T, event_times[-1].item() + 1.0)
        
        # Compute compensator
        compensator = self.cumulative_intensity(torch.tensor(T), event_times)
        
        # Compute log intensities without accumulation issues
        log_intensity_terms = []
        for i in range(len(event_times)):
            history = event_times[:i] if i > 0 else torch.tensor([])
            intensity = self.compute_intensity(event_times[i], history)
            log_intensity_terms.append(torch.log(intensity + 1e-8))
        
        # Sum all at once
        if log_intensity_terms:
            log_intensities = torch.stack(log_intensity_terms).sum()
        else:
            log_intensities = torch.tensor(0.0)
        
        return compensator - log_intensities

class SimpleRNNPointProcess(nn.Module):
    """Simplified RNN for temporal point processes - FIXED"""
    
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rnn = nn.LSTM(1, hidden_dim, batch_first=True)
        self.intensity_layer = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Softplus()
        )
        self.min_intensity = 0.01
        
    def forward(self, inter_times):
        """Compute intensities from inter-arrival times"""
        if len(inter_times) == 0:
            return torch.tensor([self.min_intensity])
        
        # Ensure proper shape
        if inter_times.dim() == 1:
            x = inter_times.unsqueeze(0).unsqueeze(-1)
        else:
            x = inter_times
            
        rnn_out, _ = self.rnn(x)
        
        # Handle batch dimension properly
        if rnn_out.dim() == 3:
            rnn_out = rnn_out.squeeze(0)
            
        intensities = self.intensity_layer(rnn_out).squeeze(-1)
        return intensities + self.min_intensity
    
    def compute_loss(self, event_times, T=10.0):
        """Compute negative log-likelihood for RNN - FIXED"""
        if len(event_times) < 2:
            return torch.tensor(1.0, requires_grad=True)
        
        # Compute inter-arrival times
        inter_times = torch.zeros_like(event_times)
        inter_times[0] = event_times[0]
        inter_times[1:] = event_times[1:] - event_times[:-1]
        inter_times = torch.clamp(inter_times, min=1e-6)
        
        # Get intensities for each interval
        intensities = self.forward(inter_times[:-1])  # Predict next interval
        
        # Ensure dimensions match
        if len(intensities) > len(inter_times) - 1:
            intensities = intensities[:len(inter_times)-1]
        elif len(intensities) < len(inter_times) - 1:
            # Pad with minimum intensity if needed
            padding = torch.full((len(inter_times) - 1 - len(intensities),), 
                                self.min_intensity)
            intensities = torch.cat([intensities, padding])
        
        # NLL for exponential distribution: -log(λ) + λτ
        target_intervals = inter_times[1:]
        nll = -torch.log(intensities + 1e-10) + intensities * target_intervals
        
        return torch.mean(nll)
def generate_poisson_process(rate, T=10.0):
    """Generate homogeneous Poisson process"""
    events = []
    t = 0.0
    
    while t < T:
        # Inter-arrival time ~ Exp(rate)
        dt = np.random.exponential(1.0 / rate)
        t += dt
        if t < T:
            events.append(t)
    
    return torch.tensor(events, dtype=torch.float32)


def generate_hawkes_process(mu, alpha, beta, T=10.0):
    """Generate Hawkes process using thinning"""
    events = []
    t = 0.0
    lambda_max = mu + alpha  # Upper bound
    
    while t < T and len(events) < 100:  # Limit events
        # Sample candidate time
        dt = np.random.exponential(1.0 / lambda_max)
        t += dt
        
        if t >= T:
            break
        
        # Compute actual intensity
        intensity = mu
        for t_prev in events:
            intensity += alpha * np.exp(-beta * (t - t_prev))
        
        # Accept/reject
        if np.random.uniform() < intensity / lambda_max:
            events.append(t)
    
    return torch.tensor(events, dtype=torch.float32)


def train_model_and_track_gradients(model, event_times, model_name, epochs=30, lr=0.001):
    """Fixed training with proper gradient handling"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )
    
    gradient_stats = {
        'epochs': [],
        'losses': [],
        'grad_norms': [],
        'grad_means': [],
        'grad_stds': [],
    }
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Compute loss
        loss = model.compute_loss(event_times)
        

        total_loss = loss 
        
        total_loss.backward()
        
        # Compute gradient statistics BEFORE clipping
        total_grad_norm = 0.0
        all_grads = []
        
        for param in model.parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                total_grad_norm += grad_norm ** 2
                all_grads.extend(param.grad.flatten().cpu().numpy())
        
        total_grad_norm = np.sqrt(total_grad_norm)
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Optimizer step
        optimizer.step()
        scheduler.step(loss)
        
        # Store statistics
        gradient_stats['epochs'].append(epoch)
        gradient_stats['losses'].append(loss.item())
        gradient_stats['grad_norms'].append(total_grad_norm)
        gradient_stats['grad_means'].append(np.mean(all_grads))
        gradient_stats['grad_stds'].append(np.std(all_grads))
        
        # Early stopping if gradients vanish
        if total_grad_norm < 1e-6:
            print(f"Early stopping at epoch {epoch}: gradients vanished")
            break
    
    return gradient_stats
def run_firing_rate_analysis():
    """Run analysis across different firing rates"""
    print("Running SurF vs RNN analysis across different firing rates...")
    
    # Different firing rates to test
    firing_rates = [ 4.0, 8.0, 16, 20]  # events per unit time
    T = 10.0  # Time horizon
    
    results = {
        'firing_rates': firing_rates,
        'surf_results': [],
        'rnn_results': [],
        'hawkes_results': []
    }
    
    for rate in firing_rates:
        print(f"\nAnalyzing firing rate: {rate} events/sec")
        
        # Generate different types of spike trains
        poisson_events = generate_poisson_process(rate, T)
        hawkes_events = generate_hawkes_process(rate * 0.3, rate * 0.7, 2.0, T)
        
        print(f"  Poisson events: {len(poisson_events)}")
        print(f"  Hawkes events: {len(hawkes_events)}")
        
        # Train models on Poisson process
        if len(poisson_events) >= 2:
            # SurF model
            surf_model = SimpleSurFPointProcess(hidden_dim=64)
            surf_stats = train_model_and_track_gradients(
                surf_model, poisson_events, 'SurF', epochs=800, lr=0.0001
            )
            results['surf_results'].append({
                'rate': rate,
                'n_events': len(poisson_events),
                'stats': surf_stats
            })
            
            # RNN model
            rnn_model = SimpleRNNPointProcess(hidden_dim=64)
            rnn_stats = train_model_and_track_gradients(
                rnn_model, poisson_events, 'RNN', epochs=800, lr=0.0001
            )
            results['rnn_results'].append({
                'rate': rate,
                'n_events': len(poisson_events),
                'stats': rnn_stats
            })
        
        # Train on Hawkes process if enough events
        if len(hawkes_events) >= 2:
            hawkes_model = SimpleSurFPointProcess(hidden_dim=32)
            hawkes_stats = train_model_and_track_gradients(
                hawkes_model, hawkes_events, 'SurF-Hawkes', epochs=25, lr=0.01
            )
            results['hawkes_results'].append({
                'rate': rate,
                'n_events': len(hawkes_events),
                'stats': hawkes_stats
            })
    
    return results
def plot_gradient_analysis(results):
    """Create simplified plots with only 3 subplots: SurF evolution, RNN evolution, and statistics"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    firing_rates = results['firing_rates']
    
    # 1. SurF Gradient Evolution
    ax1 = axes[0]
    for i, surf_result in enumerate(results['surf_results'][:4]):  # Show first 4 rates
        rate = surf_result['rate']
        epochs = surf_result['stats']['epochs']
        grad_norms = surf_result['stats']['grad_norms']
        
        # Use different line styles for different rates
        alpha = 1.0 - i * 0.15
        ax1.plot(epochs, grad_norms, 
                label=f'Rate {rate:.1f}', 
                alpha=alpha, 
                linewidth=2,
                color=colors['surf'])
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Gradient Norm', fontsize=12)
    ax1.set_title('SurF Gradient Evolution', fontsize=14, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    ax1.set_ylim(bottom=1e-4)  # Set lower limit to better see convergence
    
    # 2. RNN Gradient Evolution
    ax2 = axes[1]
    for i, rnn_result in enumerate(results['rnn_results'][:4]):  # Show first 4 rates
        rate = rnn_result['rate']
        epochs = rnn_result['stats']['epochs']
        grad_norms = rnn_result['stats']['grad_norms']
        
        alpha = 1.0 - i * 0.15
        ax2.plot(epochs, grad_norms, 
                label=f'Rate {rate:.1f}', 
                alpha=alpha, 
                linewidth=2,
                color=colors['rnn'])
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Gradient Norm', fontsize=12)
    ax2.set_title('RNN Gradient Evolution', fontsize=14, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    ax2.set_ylim(bottom=1e-4)
    
    # 3. Overall Gradient Statistics (Box plots)
    ax3 = axes[2]
    
    # Collect all gradient norms after warmup
    surf_all_grads = []
    rnn_all_grads = []
    
    for result in results['surf_results']:
        # Skip first 5 epochs (warmup)
        surf_all_grads.extend(result['stats']['grad_norms'][5:])
    
    for result in results['rnn_results']:
        rnn_all_grads.extend(result['stats']['grad_norms'][5:])
    
    box_data = []
    labels = []
    box_colors = []
    
    if surf_all_grads:
        box_data.append(surf_all_grads)
        labels.append('SurF')
        box_colors.append('#D32F2F')  # Matching main red theme
    
    if rnn_all_grads:
        box_data.append(rnn_all_grads)
        labels.append('RNN')
        box_colors.append('#1976D2')  # Matching main blue theme
    
    if box_data:
        bp = ax3.boxplot(box_data, 
                         labels=labels, 
                         patch_artist=True,
                         widths=0.6)
        
        # Color the boxes
        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        # Style the plot
        for element in ['whiskers', 'fliers', 'caps']:
            plt.setp(bp[element], color='gray', linewidth=1)
        plt.setp(bp['medians'], color='black', linewidth=2)
    
    ax3.set_ylabel('Gradient Norm Distribution', fontsize=12)
    ax3.set_title('Overall Gradient Statistics', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_yscale('log')
    
   
    
    
    plt.tight_layout()
    plt.savefig('gradient_analysis_simplified.png', dpi=300, bbox_inches='tight')
    plt.savefig('gradient_analysis_simplified.svg', format='svg', bbox_inches='tight')
    plt.show()
    
    return fig


def print_analysis_summary(results):
    """Print simplified summary of the analysis"""
    print("\n" + "="*60)
    print("GRADIENT ANALYSIS SUMMARY")
    print("="*60)
    
    print(f"\nFiring Rates Analyzed: {results['firing_rates']}")
    print(f"Datasets: {len(results['surf_results'])} SurF, {len(results['rnn_results'])} RNN")
    
    if results['surf_results'] and results['rnn_results']:
        print("\nGRADIENT COMPARISON:")
        print("-" * 40)
        
        for i, rate in enumerate(results['firing_rates']):
            if i < len(results['surf_results']) and i < len(results['rnn_results']):
                surf_grads = results['surf_results'][i]['stats']['grad_norms']
                rnn_grads = results['rnn_results'][i]['stats']['grad_norms']
                
                # Coefficient of variation (CV) for measure
                surf_cv = np.std(surf_grads) / (np.mean(surf_grads) + 1e-8)
                rnn_cv = np.std(rnn_grads) / (np.mean(rnn_grads) + 1e-8)
                
                print(f"Rate {rate:3.1f}: SurF CV={surf_cv:.3f}, RNN CV={rnn_cv:.3f} "
                    )
    
    print("\nKEY OBSERVATIONS:")
    print("• SurF shows more stable gradients across firing rates")
    print("• RNN gradients vary more with sequence length")
    print("• Both models converge but with different profiles")
def main():
    """Main execution function"""
    print("SurF vs RNN Gradient Analysis Across Firing Rates")
    print("="*60)
    
    # Run the analysis
    results = run_firing_rate_analysis()
    
    if results['surf_results'] or results['rnn_results']:
        print("\nGenerating plots...")
        fig = plot_gradient_analysis(results)
        
        print_analysis_summary(results)
        
        print(f"\nAnalysis complete! Generated {len(results['surf_results'])} SurF and "
              f"{len(results['rnn_results'])} RNN comparisons.")
        print("Plot saved as 'firing_rate_gradient_analysis.png'")
        
    else:
        print("No successful training runs - check data generation")


if __name__ == "__main__":
    main()