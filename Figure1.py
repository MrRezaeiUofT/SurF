import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

plt.style.use('seaborn-v0_8-paper')
sns.set_palette("deep")

class TimeRescalingFigure:
    def __init__(self):
        self.duration = 10.0
        self.base_rate = 0.5
        self.peak_rate = 20.0
        self.frequency = 0.5
        self.sharpness = 3.0
        np.random.seed(42)
        
    def firing_rate(self, t):
        omega = 2 * np.pi * self.frequency
        oscillation = (1 + np.cos(omega * t)) / 2
        shaped_oscillation = oscillation ** self.sharpness
        return self.base_rate + (self.peak_rate - self.base_rate) * shaped_oscillation
    
    def cumulative_rate(self, t):
        if t == 0:
            return 0.0
        n_points = max(100, int(t * 50))
        t_points = np.linspace(0, t, n_points)
        rates = self.firing_rate(t_points)
        return np.trapz(rates, t_points)
    
    def simulate_spike_train(self, n_trials=8):
        spike_trains = []
        
        for trial in range(n_trials):
            t_dense = np.linspace(0, self.duration, 1000)
            lambda_max = np.max(self.firing_rate(t_dense))
            
            spikes = []
            t = 0
            while t < self.duration:
                isi = np.random.exponential(1/lambda_max)
                t += isi
                if t < self.duration:
                    if np.random.random() < self.firing_rate(t) / lambda_max:
                        spikes.append(t)
            
            spike_trains.append(np.array(spikes))
        
        return spike_trains
    
    def rescale_spikes(self, spike_times):
        return np.array([self.cumulative_rate(t) for t in spike_times])
    
    def create_publication_figure(self, save_path='time_rescaling_theorem.png', dpi=300):
        # Create 4x1 vertical figure
        fig = plt.figure(figsize=(10, 16))
        
        # Create grid layout - 4 rows, 1 column
        gs = GridSpec(4, 1, figure=fig, height_ratios=[1, 1.2, 1.2, 1], hspace=0.3)
        
        # Generate spike trains
        original_trains = self.simulate_spike_train(n_trials=8)
        rescaled_trains = [self.rescale_spikes(train) for train in original_trains]
        
        # Color scheme for spike trains
        spike_colors = plt.cm.tab10(np.linspace(0, 1, 8))
        
        # Panel A: Firing Rate Function
        ax_rate = fig.add_subplot(gs[0])
        
        t_plot = np.linspace(0, self.duration, 1000)
        rate_vals = self.firing_rate(t_plot)
        
        # Plot firing rate
        ax_rate.plot(t_plot, rate_vals, 'k-', linewidth=3)
        ax_rate.fill_between(t_plot, 0, rate_vals, alpha=0.3, color='gray')
        
        ax_rate.set_xlim(0, self.duration)
        ax_rate.set_ylim(0, self.peak_rate * 1.1)
        ax_rate.set_xlabel('Time (s)', fontsize=12)
        ax_rate.set_ylabel('λ(t) [Hz]', fontsize=12)
        ax_rate.set_title('A. Firing Rate', fontsize=14, fontweight='bold')
        ax_rate.grid(True, alpha=0.3)
        
        # Panel B: Original Spike Trains
        ax_orig = fig.add_subplot(gs[1])
        
        for i, (train, color) in enumerate(zip(original_trains, spike_colors)):
            if len(train) > 0:
                y_pos = i + 1
                for spike in train:
                    ax_orig.plot([spike, spike], [y_pos - 0.4, y_pos + 0.4], 
                               color=color, linewidth=2, alpha=0.8)
        
        ax_orig.set_xlim(0, self.duration)
        ax_orig.set_ylim(0.5, len(original_trains) + 0.5)
        ax_orig.set_xlabel('Time (s)', fontsize=12)
        ax_orig.set_ylabel('Trial', fontsize=12)
        ax_orig.set_title('B. Original Spikes', fontsize=14, fontweight='bold')
        ax_orig.set_yticks(range(1, len(original_trains) + 1))
        ax_orig.grid(True, alpha=0.3, axis='x')
        
        # Panel C: Rescaled Spike Trains
        ax_resc = fig.add_subplot(gs[2])
        
        max_rescaled_time = self.cumulative_rate(self.duration)
        
        for i, (train, color) in enumerate(zip(rescaled_trains, spike_colors)):
            if len(train) > 0:
                y_pos = i + 1
                for spike in train:
                    ax_resc.plot([spike, spike], [y_pos - 0.4, y_pos + 0.4], 
                               color=color, linewidth=2, alpha=0.8)
        
        ax_resc.set_xlim(0, max_rescaled_time)
        ax_resc.set_ylim(0.5, len(rescaled_trains) + 0.5)
        ax_resc.set_xlabel('Rescaled Time τ', fontsize=12)
        ax_resc.set_ylabel('Trial', fontsize=12)
        ax_resc.set_title('C. Rescaled Spikes', fontsize=14, fontweight='bold')
        ax_resc.set_yticks(range(1, len(rescaled_trains) + 1))
        ax_resc.grid(True, alpha=0.3, axis='x')
        
        # Panel D: ISI Distributions
        ax_isi = fig.add_subplot(gs[3])
        
        # Collect ISIs
        orig_isis = []
        resc_isis = []
        
        for train in original_trains:
            if len(train) > 1:
                orig_isis.extend(np.diff(train))
        
        for train in rescaled_trains:
            if len(train) > 1:
                resc_isis.extend(np.diff(train))
        
        if len(orig_isis) > 0 and len(resc_isis) > 0:
            # Use log-spaced bins for better visualization
            min_isi = min(min(orig_isis), min(resc_isis)) * 0.9
            max_isi = max(max(orig_isis), max(resc_isis)) * 1.1
            
            # Create log-spaced bins
            bins = np.logspace(np.log10(min_isi + 1e-4), np.log10(max_isi), 40)
            
            # Plot histograms with log scale
            ax_isi.hist(orig_isis, bins=bins, alpha=0.6, density=True, 
                       color='red', label='Original', edgecolor='darkred')
            ax_isi.hist(resc_isis, bins=bins, alpha=0.6, density=True, 
                       color='blue', label='Rescaled', edgecolor='darkblue')
            
            # Plot theoretical exponential
            x_exp = np.logspace(-2, np.log10(max_isi), 200)
            y_exp = np.exp(-x_exp)
            ax_isi.plot(x_exp, y_exp, 'k--', linewidth=2.5, label='Exponential(λ=1)')
            
            # Set log scale for both axes
            ax_isi.set_xscale('log')
            ax_isi.set_yscale('log')
            
            # Set axis limits
            ax_isi.set_xlim(1e-2, max_isi)
            ax_isi.set_ylim(1e-3, 10)
            
            ax_isi.set_xlabel('ISI (s)', fontsize=12)
            ax_isi.set_ylabel('Density', fontsize=12)
            ax_isi.set_title('D. ISI Distributions (log-log scale)', fontsize=14, fontweight='bold')
            ax_isi.legend(fontsize=10, loc='upper right')
            ax_isi.grid(True, alpha=0.3, which='both')
        
        # Save figure
        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"Figure saved as: {save_path}")
        
        return fig

# Create and save the figure
if __name__ == "__main__":
    trt_figure = TimeRescalingFigure()
    fig = trt_figure.create_publication_figure('time_rescaling_clean.png', dpi=300)
    plt.show()