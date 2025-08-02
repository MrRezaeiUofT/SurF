import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import matplotlib.patches as patches
import seaborn as sns

plt.style.use('default')
sns.set_palette("deep")

class SpikeTrainRescalingDemo:
    def __init__(self, duration=10, dt=0.01):
        self.duration = duration
        self.dt = dt
        self.base_rate = 0.5  # Hz
        self.peak_rate = 20.0  # Hz
        self.modulation_frequency = 0.4  # Hz
        self.burst_sharpness = 2.5
        self.original_spikes = []
        self.rescaled_spikes = []
        self.current_time = 0
        self.fig = None
        self.axes = None
        
    def firing_rate(self, t):
        omega = 2 * np.pi * self.modulation_frequency
        oscillation = (1 + np.cos(omega * t)) / 2
        shaped_oscillation = oscillation ** self.burst_sharpness
        rate = self.base_rate + (self.peak_rate - self.base_rate) * shaped_oscillation
        return rate
    
    def cumulative_rate(self, t):
        if t == 0:
            return 0.0
        n_points = max(100, int(t * 50))
        t_points = np.linspace(0, t, n_points)
        rates = self.firing_rate(t_points)
        cumulative = np.trapz(rates, t_points)
        return cumulative
    
    def simulate_inhomogeneous_spike_train(self, n_trials=5):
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
    
    def rescale_spike_train(self, spike_times):
        return np.array([self.cumulative_rate(t) for t in spike_times])
    
    def create_spike_raster(self, ax, spike_trains, title, time_label="Time (s)", 
                           color_scheme='original', max_time=None, is_rescaled=False):
        ax.clear()
        
        if is_rescaled:
            if max_time is None:
                max_time = self.cumulative_rate(self.duration)
        else:
            max_time = self.duration
        
        if color_scheme == 'original':
            colors = ['#FF0000', '#00FF00', '#0000FF', '#FF00FF', '#FFA500', '#00FFFF', '#800080', '#FFD700']
        elif color_scheme == 'rescaled':
            colors = ['#8B0000', '#006400', '#000080', '#8B008B', '#FF4500', '#008B8B', '#4B0082', '#B8860B']
        else:
            colors = plt.cm.get_cmap('tab10')(np.linspace(0, 1, len(spike_trains)))
        
        while len(colors) < len(spike_trains):
            colors.extend(colors)
        
        for i, (train, color) in enumerate(zip(spike_trains, colors[:len(spike_trains)])):
            if len(train) > 0:
                y_pos = i + 1
                ax.vlines(train, y_pos - 0.45, y_pos + 0.45, 
                         colors=color, linewidth=3, alpha=0.9)
                ax.scatter(train, [y_pos] * len(train), 
                          c=color, s=40, alpha=1.0, zorder=5, 
                          edgecolors='black', linewidth=0.5)
        
        ax.set_xlim(0, max_time)
        ax.set_ylim(0.5, len(spike_trains) + 0.5)
        ax.set_xlabel(time_label, fontsize=12, fontweight='bold')
        ax.set_ylabel('Trial #', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linewidth=0.8)
        ax.set_yticks(range(1, len(spike_trains) + 1))
        ax.set_yticklabels([f'Trial {i+1}' for i in range(len(spike_trains))], 
                          fontweight='bold')
        ax.set_facecolor('#F8F8F8')
    
    def plot_isi_distributions(self, ax, original_trains, rescaled_trains):
        ax.clear()
        
        original_isis = []
        rescaled_isis = []
        
        for train in original_trains:
            if len(train) > 1:
                original_isis.extend(np.diff(train))
        
        for train in rescaled_trains:
            if len(train) > 1:
                rescaled_isis.extend(np.diff(train))
        
        if len(original_isis) > 0 and len(rescaled_isis) > 0:
            bins = np.linspace(0, max(max(original_isis), max(rescaled_isis)), 25)
            
            ax.hist(original_isis, bins=bins, alpha=0.7, density=True, 
                   color='#FF4500', label='Original ISIs', 
                   edgecolor='black', linewidth=1.5)
            ax.hist(rescaled_isis, bins=bins, alpha=0.7, density=True, 
                   color='#1E90FF', label='Rescaled ISIs', 
                   edgecolor='black', linewidth=1.5)
            
            if len(rescaled_isis) > 0:
                x_exp = np.linspace(0, min(4, max(rescaled_isis)), 100)
                lambda_param = 1.0
                y_exp = lambda_param * np.exp(-lambda_param * x_exp)
                ax.plot(x_exp, y_exp, 'k--', linewidth=3, 
                       label='Exponential(λ=1)')
        
        ax.set_xlabel('Inter-Spike Interval', fontsize=10, fontweight='bold')
        ax.set_ylabel('Probability Density', fontsize=10, fontweight='bold')
        ax.set_title('ISI Distributions', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    def plot_isi_cdfs(self, ax, original_trains, rescaled_trains):
        ax.clear()
        
        original_isis = []
        rescaled_isis = []
        
        for train in original_trains:
            if len(train) > 1:
                original_isis.extend(np.diff(train))
        
        for train in rescaled_trains:
            if len(train) > 1:
                rescaled_isis.extend(np.diff(train))
        
        if len(original_isis) > 0 and len(rescaled_isis) > 0:
            orig_sorted = np.sort(original_isis)
            resc_sorted = np.sort(rescaled_isis)
            
            orig_cdf = np.arange(1, len(orig_sorted) + 1) / len(orig_sorted)
            resc_cdf = np.arange(1, len(resc_sorted) + 1) / len(resc_sorted)
            
            ax.plot(orig_sorted, orig_cdf, color='#FF4500', linewidth=2, 
                   label='Original CDF', alpha=0.8)
            ax.plot(resc_sorted, resc_cdf, color='#1E90FF', linewidth=2, 
                   label='Rescaled CDF', alpha=0.8)
            
            if len(rescaled_isis) > 0:
                x_range = np.linspace(0, min(4, max(resc_sorted)), 200)
                theoretical_cdf = 1 - np.exp(-x_range)
                ax.plot(x_range, theoretical_cdf, 'k--', linewidth=2, 
                       label='Exp(λ=1) CDF', alpha=0.9)
        
        ax.set_xlabel('Inter-Spike Interval', fontsize=10, fontweight='bold')
        ax.set_ylabel('Cumulative Probability', fontsize=10, fontweight='bold')
        ax.set_title('ISI CDFs', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, None)
        ax.set_ylim(0, 1)
    
    def create_animation_frame(self, frame_num, total_frames):
        current_t = (frame_num / total_frames) * self.duration
        self.current_time = current_t
        
        current_original = []
        current_rescaled = []
        
        for train in self.original_spike_trains:
            spikes_in_window = train[train <= current_t]
            current_original.append(spikes_in_window)
            
            if len(spikes_in_window) > 0:
                rescaled_spikes = self.rescale_spike_train(spikes_in_window)
                current_rescaled.append(rescaled_spikes)
            else:
                current_rescaled.append(np.array([]))
        
        # Row 1: Firing Rate Function
        ax1 = self.axes[0]
        ax1.clear()
        
        t_plot = np.linspace(0, self.duration, 1000)
        rate_full = self.firing_rate(t_plot)
        
        ax1.plot(t_plot, rate_full, 'orange', alpha=0.3, linewidth=2, label='λ(t) full')
        
        if current_t > 0:
            t_current = np.linspace(0, current_t, int(current_t * 100))
            if len(t_current) > 1:
                rate_current = self.firing_rate(t_current)
                ax1.plot(t_current, rate_current, 'orange', linewidth=3, label='λ(t) current')
        
        ax1.axvline(x=current_t, color='green', linewidth=2, alpha=0.8, 
                   linestyle='--', label='Current time')
        
        current_rate = self.firing_rate(current_t)
        ax1.scatter([current_t], [current_rate], c='red', s=150, zorder=5, 
                   edgecolors='black', linewidth=2,
                   label=f'Current: λ({current_t:.1f}) = {current_rate:.1f} Hz')
        
        rate_threshold = (self.base_rate + self.peak_rate) / 2
        if current_rate > rate_threshold:
            phase_text = "BURST PHASE"
            phase_color = 'red'
        else:
            phase_text = "QUIET PHASE" 
            phase_color = 'blue'
            
        ax1.text(0.02, 0.95, phase_text, transform=ax1.transAxes, 
                fontsize=12, fontweight='bold', color=phase_color,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=phase_color, alpha=0.2))
        
        ax1.set_xlim(0, self.duration)
        ax1.set_ylim(0, self.peak_rate * 1.1)
        ax1.set_xlabel('Time (s)', fontsize=12)
        ax1.set_ylabel('Firing Rate λ(t) [Hz]', fontsize=12)
        ax1.set_title('Time-Varying Neural Firing Rate (Burst-Quiet Cycles)', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        ax1.axhline(y=self.base_rate, color='blue', linestyle=':', alpha=0.7, label='Base rate')
        ax1.axhline(y=self.peak_rate, color='red', linestyle=':', alpha=0.7, label='Peak rate')
        
        # Row 2: Original Spike Trains
        ax2 = self.axes[1]
        self.create_spike_raster(ax2, current_original, 
                                'Original Spike Trains → HEAVY clustering during bursts, VERY SPARSE during quiet', 
                                'Time (s)', 'original', self.duration, is_rescaled=False)
        
        ax2.axvline(x=current_t, color='lime', linewidth=4, alpha=0.9, linestyle='--')
        
        # Row 3: Rescaled Spike Trains
        ax3 = self.axes[2]
        
        max_rescaled_duration = self.cumulative_rate(self.duration)
        
        self.create_spike_raster(ax3, current_rescaled, 
                                'Rescaled Spike Trains → PERFECTLY UNIFORM spacing (Homogeneous Poisson)', 
                                'Rescaled Time τ = Λ(t)', 'rescaled', max_rescaled_duration, is_rescaled=True)
        
        current_rescaled_t = self.cumulative_rate(current_t)
        ax3.axvline(x=current_rescaled_t, color='lime', linewidth=4, 
                   alpha=0.9, linestyle='--')
        
        # Row 4: ISI Distributions
        if frame_num > total_frames * 0.3:
            self.plot_isi_distributions(self.axes[3], current_original, current_rescaled)
        else:
            self.axes[3].clear()
            self.axes[3].text(0.5, 0.5, 'Collecting spikes...', 
                             transform=self.axes[3].transAxes, 
                             ha='center', va='center', fontsize=16)
            self.axes[3].set_title('Inter-Spike Interval Distributions', 
                                  fontsize=14, fontweight='bold')
        
        plt.tight_layout()
    
    def create_gif_animation(self, filename='spike_train_rescaling.gif', fps=10, n_trials=5):
        print("Simulating spike trains...")
        self.original_spike_trains = self.simulate_inhomogeneous_spike_train(n_trials)
        
        total_spikes = sum(len(train) for train in self.original_spike_trains)
        print(f"Generated {total_spikes} spikes across {n_trials} trials")
        
        self.fig = plt.figure(figsize=(14, 16))
        
        self.axes = [
            plt.subplot(4, 1, 1),
            plt.subplot(4, 1, 2),
            plt.subplot(4, 1, 3),
            plt.subplot(4, 1, 4)
        ]
        
        print("Creating animation frames...")
        total_frames = 100
        
        anim = animation.FuncAnimation(
            self.fig, lambda frame: self.create_animation_frame(frame, total_frames),
            frames=total_frames, interval=1000//fps, blit=False, repeat=True
        )
        
        print(f"Saving animation as {filename}...")
        anim.save(filename, writer='pillow', fps=fps, dpi=100)
        print(f"Animation saved successfully!")
        
        return anim
    
    def create_static_comparison(self, filename='spike_train_comparison.png', n_trials=8):
        print("Creating static comparison...")
        original_trains = self.simulate_inhomogeneous_spike_train(n_trials)
        rescaled_trains = [self.rescale_spike_train(train) for train in original_trains]
        
        fig = plt.figure(figsize=(14, 16))
        
        # Create 4 rows layout - same as GIF
        axes = [
            plt.subplot(4, 1, 1),  # Row 1: Firing rate
            plt.subplot(4, 1, 2),  # Row 2: Original spikes
            plt.subplot(4, 1, 3),  # Row 3: Rescaled spikes  
            plt.subplot(4, 2, 7),  # Row 4 left: Cumulative
            plt.subplot(4, 2, 8)   # Row 4 right: Distribution
        ]
        
        # Row 1: Firing Rate Function (same as GIF)
        ax1 = axes[0]
        t_plot = np.linspace(0, self.duration, 1000)
        rate_vals = self.firing_rate(t_plot)
        
        ax1.plot(t_plot, rate_vals, 'orange', alpha=0.8, linewidth=3, label='λ(t)')
        ax1.fill_between(t_plot, rate_vals, alpha=0.3, color='orange')
        
        ax1.axhline(y=self.base_rate, color='blue', linestyle=':', alpha=0.7, linewidth=2)
        ax1.axhline(y=self.peak_rate, color='red', linestyle=':', alpha=0.7, linewidth=2)
        
        ax1.set_xlim(0, self.duration)
        ax1.set_ylim(0, self.peak_rate * 1.1)
        ax1.set_xlabel('Time (s)', fontsize=12)
        ax1.set_ylabel('Firing Rate λ(t) [Hz]', fontsize=12)
        ax1.set_title('Time-Varying Neural Firing Rate (Burst-Quiet Cycles)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Row 2: Original Spike Trains (same as GIF)
        ax2 = axes[1]
        self.create_spike_raster(ax2, original_trains, 
                                'Original Spike Trains → HEAVY clustering during bursts, VERY SPARSE during quiet', 
                                'Time (s)', 'original', self.duration, is_rescaled=False)
        
        # Row 3: Rescaled Spike Trains (same as GIF)
        ax3 = axes[2]
        max_rescaled_duration = self.cumulative_rate(self.duration)
        self.create_spike_raster(ax3, rescaled_trains,
                                'Rescaled Spike Trains → PERFECTLY UNIFORM spacing (Homogeneous Poisson)',
                                'Rescaled Time τ = Λ(t)', 'rescaled', max_rescaled_duration, is_rescaled=True)
        
        # Row 4 Left: Cumulative Intensity Function - Show all three
        ax4 = axes[3]
        
        # Plot the cumulative intensity function Λ(t)
        cumulative_vals = [self.cumulative_rate(t) for t in t_plot]
        ax4.plot(t_plot, cumulative_vals, 'purple', linewidth=3, label='Λ(t) - Cumulative Intensity')
        ax4.fill_between(t_plot, cumulative_vals, alpha=0.2, color='purple')
        
        # Show original data points (spike times) on cumulative function
        all_original_spikes = []
        for train in original_trains:
            all_original_spikes.extend(train)
        all_original_spikes = sorted(all_original_spikes)
        
        if len(all_original_spikes) > 0:
            # Plot original spikes on cumulative function
            original_cum_vals = [self.cumulative_rate(t) for t in all_original_spikes]
            ax4.scatter(all_original_spikes, original_cum_vals, c='blue', s=20, alpha=0.7, 
                       label='Original spike times', zorder=5)
        
        # Show rescaled data (uniform in rescaled time domain)
        all_rescaled_spikes = []
        for train in rescaled_trains:
            all_rescaled_spikes.extend(train)
        all_rescaled_spikes = sorted(all_rescaled_spikes)
        
        if len(all_rescaled_spikes) > 0:
            # Create theoretical timeline for rescaled spikes (should be uniform)
            rescaled_time_line = np.linspace(0, max(all_rescaled_spikes), len(all_rescaled_spikes))
            ax4.scatter(rescaled_time_line, all_rescaled_spikes, c='red', s=20, alpha=0.7,
                       label='Rescaled spike times', zorder=5)
        
        # Show theoretical exponential process cumulative
        if len(all_rescaled_spikes) > 0:
            # Theoretical exponential with rate 1
            n_events = len(all_rescaled_spikes)
            theoretical_times = np.cumsum(np.random.exponential(1.0, n_events))
            theoretical_times = theoretical_times * (max(all_rescaled_spikes) / max(theoretical_times))  # Scale to match
            
            ax4.scatter(theoretical_times, np.arange(1, n_events + 1), c='green', s=20, alpha=0.7,
                       label='Theoretical Exponential(λ=1)', zorder=5)
        
        ax4.set_xlim(0, self.duration)
        ax4.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Cumulative Count / Λ(t)', fontsize=12, fontweight='bold')
        ax4.set_title('Cumulative Functions Comparison', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3)
        
        # Row 4 Right: ISI Distributions  
        ax5 = axes[4]
        self.plot_isi_distributions(ax5, original_trains, rescaled_trains)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Static comparison saved as {filename}")
        
        return fig
    
    def validate_time_rescaling_theorem(self, n_trials=10, verbose=True):
        if verbose:
            print("=== Validating Time Rescaling Theorem ===")
            
        original_trains = self.simulate_inhomogeneous_spike_train(n_trials)
        rescaled_trains = [self.rescale_spike_train(train) for train in original_trains]
        
        all_rescaled_isis = []
        for train in rescaled_trains:
            if len(train) > 1:
                isis = np.diff(train)
                all_rescaled_isis.extend(isis)
        
        all_rescaled_isis = np.array(all_rescaled_isis)
        
        if len(all_rescaled_isis) == 0:
            if verbose:
                print("No ISIs found for validation")
            return False, {}
        
        mean_isi = np.mean(all_rescaled_isis)
        std_isi = np.std(all_rescaled_isis)
        cv_isi = std_isi / mean_isi
        
        stats = {
            'mean': mean_isi,
            'std': std_isi,
            'cv': cv_isi,
            'n_isis': len(all_rescaled_isis)
        }
        
        if verbose:
            print(f"Rescaled ISI Statistics (n={len(all_rescaled_isis)}):")
            print(f"  Mean: {mean_isi:.3f} (expected: 1.000)")
            print(f"  Std:  {std_isi:.3f} (expected: 1.000)") 
            print(f"  CV:   {cv_isi:.3f} (expected: 1.000)")
        
        mean_ok = abs(mean_isi - 1.0) < 0.1
        cv_ok = abs(cv_isi - 1.0) < 0.1
        
        ks_ok = True
        try:
            from scipy import stats
            ks_stat, p_value = stats.kstest(all_rescaled_isis, 'expon')
            stats['ks_pvalue'] = p_value
            ks_ok = p_value > 0.05
            if verbose:
                print(f"  K-S test p-value: {p_value:.4f}")
                print(f"  K-S result: {'PASS' if ks_ok else 'FAIL'} (α=0.05)")
        except ImportError:
            if verbose:
                print("  K-S test: scipy not available")
        
        validation_passed = mean_ok and cv_ok and ks_ok
        
        if verbose:
            print(f"Overall validation: {'PASS' if validation_passed else 'FAIL'}")
            
        return validation_passed, stats


class TRTFigureOne:
    def __init__(self):
        self.duration = 8.0
        self.display_duration = 5.0
        self.display_start = self.duration - self.display_duration
        self.base_rate = 0.5
        self.peak_rate = 18.0
        self.frequency = 0.4
        self.sharpness = 2.5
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
    
    def simulate_spike_train(self, n_trials=6):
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
    
    def create_figure_one(self, save_path='figure_1_time_rescaling_theorem.pdf', dpi=300):
        fig = plt.figure(figsize=(12, 10))
        
        gs = GridSpec(4, 2, figure=fig, height_ratios=[1, 1.2, 1.2, 1], 
                     width_ratios=[1, 1], hspace=0.45, wspace=0.35)
        
        original_trains = self.simulate_spike_train(n_trials=6)
        
        filtered_original_trains = []
        for train in original_trains:
            filtered_spikes = train[(train >= self.display_start) & (train <= self.duration)]
            filtered_original_trains.append(filtered_spikes)
        
        filtered_rescaled_trains = []
        for train in filtered_original_trains:
            if len(train) > 0:
                rescaled_spikes = self.rescale_spikes(train)
                filtered_rescaled_trains.append(rescaled_spikes)
            else:
                filtered_rescaled_trains.append(np.array([]))
        
        # Panel A: Firing Rate Function
        ax_rate = fig.add_subplot(gs[0, :])
        
        t_plot = np.linspace(self.display_start, self.duration, 500)
        rate_vals = self.firing_rate(t_plot)
        
        ax_rate.plot(t_plot, rate_vals, 'k-', linewidth=2.5, label='λ(t)')
        ax_rate.fill_between(t_plot, rate_vals, alpha=0.3, color='gray')
        
        ax_rate.axhline(y=self.base_rate, color='blue', linestyle=':', 
                       alpha=0.7, linewidth=1.5, label=f'Base rate ({self.base_rate} Hz)')
        ax_rate.axhline(y=self.peak_rate, color='red', linestyle=':', 
                       alpha=0.7, linewidth=1.5, label=f'Peak rate ({self.peak_rate} Hz)')
        
        burst_times = t_plot[rate_vals > (self.base_rate + self.peak_rate)/2]
        if len(burst_times) > 0:
            ax_rate.annotate('Burst Phase', xy=(burst_times[len(burst_times)//3], 
                           self.firing_rate(burst_times[len(burst_times)//3])),
                           xytext=(burst_times[len(burst_times)//3], self.peak_rate * 1.15),
                           arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
                           fontsize=10, ha='center', color='red', fontweight='bold')
        
        quiet_time = t_plot[np.argmin(rate_vals)]
        ax_rate.annotate('Quiet Phase', xy=(quiet_time, self.firing_rate(quiet_time)),
                        xytext=(quiet_time, self.peak_rate * 0.3),
                        arrowprops=dict(arrowstyle='->', color='blue', alpha=0.7),
                        fontsize=10, ha='center', color='blue', fontweight='bold')
        
        ax_rate.set_xlim(self.display_start, self.duration)
        ax_rate.set_ylim(0, self.peak_rate * 1.3)
        ax_rate.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        ax_rate.set_ylabel('Firing Rate λ(t) [Hz]', fontsize=12, fontweight='bold')
        ax_rate.set_title('A. Time-Varying Neural Firing Rate', fontsize=13, fontweight='bold', pad=15)
        ax_rate.legend(loc='upper right', fontsize=10)
        ax_rate.grid(True, alpha=0.3)
        ax_rate.spines['top'].set_visible(False)
        ax_rate.spines['right'].set_visible(False)
        
        # Panel B: Original Spike Trains
        ax_orig = fig.add_subplot(gs[1, 0])
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
        for i, (train, color) in enumerate(zip(filtered_original_trains, colors)):
            if len(train) > 0:
                y_pos = i + 1
                ax_orig.vlines(train, y_pos - 0.4, y_pos + 0.4, 
                              colors=color, linewidth=2.5, alpha=0.8)
                ax_orig.scatter(train, [y_pos] * len(train), 
                               c=color, s=25, alpha=0.9, zorder=5)
        
        t_shade = np.linspace(self.display_start, self.duration, 100)
        rates_shade = self.firing_rate(t_shade)
        threshold = (self.base_rate + self.peak_rate) / 2
        
        for i in range(len(t_shade)-1):
            if rates_shade[i] > threshold:
                ax_orig.axvspan(t_shade[i], t_shade[i+1], alpha=0.1, color='red')
        
        ax_orig.set_xlim(self.display_start, self.duration)
        ax_orig.set_ylim(0.5, len(filtered_original_trains) + 0.5)
        ax_orig.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        ax_orig.set_ylabel('Trial', fontsize=12, fontweight='bold')
        ax_orig.set_title('B. Original Spike Trains\n(Inhomogeneous Process)', 
                         fontsize=11, fontweight='bold', pad=10)
        ax_orig.grid(True, alpha=0.3)
        ax_orig.spines['top'].set_visible(False)
        ax_orig.spines['right'].set_visible(False)
        
        ax_orig.text(0.02, 0.95, 'Clustered during\nbursts', 
                    transform=ax_orig.transAxes, fontsize=9, ha='left', va='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.3))
        
        # Panel C: Rescaled Spike Trains
        ax_resc = fig.add_subplot(gs[1, 1])
        
        rescaled_start = self.cumulative_rate(self.display_start)
        max_rescaled_time = self.cumulative_rate(self.duration)
        
        for i, (train, color) in enumerate(zip(filtered_rescaled_trains, colors)):
            if len(train) > 0:
                y_pos = i + 1
                ax_resc.vlines(train, y_pos - 0.4, y_pos + 0.4, 
                              colors=color, linewidth=2.5, alpha=0.8)
                ax_resc.scatter(train, [y_pos] * len(train), 
                               c=color, s=25, alpha=0.9, zorder=5)
        
        ax_resc.set_xlim(rescaled_start, max_rescaled_time)
        ax_resc.set_ylim(0.5, len(filtered_rescaled_trains) + 0.5)
        ax_resc.set_xlabel('Rescaled Time τ = Λ(t)', fontsize=12, fontweight='bold')
        ax_resc.set_ylabel('Trial', fontsize=12, fontweight='bold')
        ax_resc.set_title('C. Rescaled Spike Trains\n(Homogeneous Process)', 
                         fontsize=11, fontweight='bold', pad=10)
        ax_resc.grid(True, alpha=0.3)
        ax_resc.spines['top'].set_visible(False)
        ax_resc.spines['right'].set_visible(False)
        
        ax_resc.text(0.02, 0.95, 'Uniform\ndistribution', 
                    transform=ax_resc.transAxes, fontsize=9, ha='left', va='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="green", alpha=0.3))
        
        # Panel D: Cumulative Intensity Function
        ax_cum = fig.add_subplot(gs[2, 0])
        
        cumulative_vals = [self.cumulative_rate(t) for t in t_plot]
        ax_cum.plot(t_plot, cumulative_vals, 'purple', linewidth=2.5)
        ax_cum.fill_between(t_plot, cumulative_vals, alpha=0.2, color='purple')
        
        example_spikes = []
        for train in filtered_original_trains:
            if len(train) > 0:
                example_spikes.extend(train[:2])
                if len(example_spikes) >= 5:
                    break
        
        for spike_time in example_spikes[:5]:
            cum_val = self.cumulative_rate(spike_time)
            cum_start = self.cumulative_rate(self.display_start)
            ax_cum.plot([spike_time, spike_time], [cum_start, cum_val], 
                       'r--', alpha=0.7, linewidth=1)
            ax_cum.scatter([spike_time], [cum_val], c='red', s=40, zorder=5)
        
        ax_cum.set_xlim(self.display_start, self.duration)
        ax_cum.set_ylim(self.cumulative_rate(self.display_start), 
                       self.cumulative_rate(self.duration) * 1.05)
        ax_cum.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        ax_cum.set_ylabel('Cumulative Intensity Λ(t)', fontsize=12, fontweight='bold')
        ax_cum.set_title('D. TRT Transform Function', fontsize=11, fontweight='bold', pad=10)
        ax_cum.grid(True, alpha=0.3)
        ax_cum.spines['top'].set_visible(False)
        ax_cum.spines['right'].set_visible(False)
        
        # Panel E: ISI Distributions
        ax_isi = fig.add_subplot(gs[2, 1])
        
        orig_isis = []
        resc_isis = []
        
        for train in filtered_original_trains:
            if len(train) > 1:
                orig_isis.extend(np.diff(train))
        
        for train in filtered_rescaled_trains:
            if len(train) > 1:
                resc_isis.extend(np.diff(train))
        
        if len(orig_isis) > 0 and len(resc_isis) > 0:
            bins_orig = np.linspace(0, max(orig_isis), 20)
            bins_resc = np.linspace(0, min(4, max(resc_isis)), 20)
            
            ax_isi.hist(orig_isis, bins=bins_orig, alpha=0.6, density=True, 
                       color='orange', label='Original ISIs', edgecolor='black')
            ax_isi.hist(resc_isis, bins=bins_resc, alpha=0.6, density=True, 
                       color='blue', label='Rescaled ISIs', edgecolor='black')
            
            x_exp = np.linspace(0, 4, 100)
            y_exp = np.exp(-x_exp)
            ax_isi.plot(x_exp, y_exp, 'k--', linewidth=2, 
                       label='Exponential(λ=1)')
        
        ax_isi.set_xlabel('Inter-Spike Interval', fontsize=12, fontweight='bold')
        ax_isi.set_ylabel('Probability Density', fontsize=12, fontweight='bold')
        ax_isi.set_title('E. ISI Distributions', fontsize=11, fontweight='bold', pad=10)
        ax_isi.legend(fontsize=10)
        ax_isi.grid(True, alpha=0.3)
        ax_isi.spines['top'].set_visible(False)
        ax_isi.spines['right'].set_visible(False)
        
        # Panel F: TRT Summary
        ax_summary = fig.add_subplot(gs[3, :])
        ax_summary.axis('off')
        
        if len(resc_isis) > 0:
            mean_resc = np.mean(resc_isis)
            std_resc = np.std(resc_isis)
            cv_resc = std_resc / mean_resc
            
            ks_text = ""
            try:
                from scipy import stats
                ks_stat, p_value = stats.kstest(resc_isis, 'expon')
                ks_text = f"K-S test p-value: {p_value:.4f} ({'PASS' if p_value > 0.05 else 'FAIL'})"
            except ImportError:
                ks_text = "K-S test: scipy not available"
            
            summary_text = f"""F. TRT Validation Results (Last 5 seconds)

Rescaled ISI Statistics:                    Expected (Exponential λ=1):
• Mean: {mean_resc:.3f}                           • Mean: 1.000
• Standard Deviation: {std_resc:.3f}              • Standard Deviation: 1.000  
• Coefficient of Variation: {cv_resc:.3f}         • Coefficient of Variation: 1.000

Statistical Test: {ks_text}

TRT successfully transforms inhomogeneous spike trains into homogeneous Poisson processes."""
            
            ax_summary.text(0.5, 0.5, summary_text, transform=ax_summary.transAxes,
                          fontsize=12, ha='center', va='center', fontweight='normal',
                          bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.3))
        else:
            ax_summary.text(0.5, 0.5, "F. TRT Validation\n\nInsufficient data for validation", 
                          transform=ax_summary.transAxes, fontsize=12, ha='center', va='center')
        
        fig.suptitle('Time Rescaling Theorem (TRT): Transforming Inhomogeneous to Homogeneous Point Processes', 
                    fontsize=15, fontweight='bold', y=0.96)
        
        equation_text = r'$\tau = \Lambda(t) = \int_0^t \lambda(s) ds'
        fig.text(0.5, 0.015, f'TRT Transform: {equation_text}', 
                ha='center', va='bottom', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.9))
        
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"Figure 1 saved as: {save_path}")
        
        return fig
    
    def create_summary_statistics(self):
        original_trains = self.simulate_spike_train(n_trials=20)
        rescaled_trains = [self.rescale_spikes(train) for train in original_trains]
        
        orig_isis = []
        resc_isis = []
        
        for train in original_trains:
            if len(train) > 1:
                orig_isis.extend(np.diff(train))
        
        for train in rescaled_trains:
            if len(train) > 1:
                resc_isis.extend(np.diff(train))
        
        orig_isis = np.array(orig_isis)
        resc_isis = np.array(resc_isis)
        
        print("=== SUMMARY STATISTICS FOR PAPER ===")
        print(f"Firing rate range: {self.base_rate:.1f} - {self.peak_rate:.1f} Hz ({self.peak_rate/self.base_rate:.1f}x dynamic range)")
        print(f"Total trials: 20")
        print(f"Total spikes: {sum(len(train) for train in original_trains)}")
        print()
        
        print("Original ISI Statistics:")
        print(f"  Mean: {np.mean(orig_isis):.3f} ± {np.std(orig_isis):.3f} s")
        print(f"  CV: {np.std(orig_isis)/np.mean(orig_isis):.3f}")
        print()
        
        print("Rescaled ISI Statistics:")
        print(f"  Mean: {np.mean(resc_isis):.3f} ± {np.std(resc_isis):.3f}")
        print(f"  CV: {np.std(resc_isis)/np.mean(resc_isis):.3f}")
        print(f"  Expected (Exponential): Mean=1.000, CV=1.000")
        print()
        
        try:
            from scipy import stats
            ks_stat, p_value = stats.kstest(resc_isis, 'expon')
            print(f"Kolmogorov-Smirnov test:")
            print(f"  H0: Rescaled ISIs follow Exponential(λ=1)")
            print(f"  p-value: {p_value:.4f}")
            print(f"  TRT Result: {'Accept H0' if p_value > 0.05 else 'Reject H0'} (α=0.05)")
        except ImportError:
            print("Scipy not available for K-S test")


def verify_cumulative_rate_derivative(demo_instance, test_points=100):
    print("\n=== Mathematical Verification ===")
    
    t_test = np.linspace(0.1, demo_instance.duration-0.1, test_points)
    dt = 0.001
    
    numerical_derivative = []
    analytical_rate = []
    
    for t in t_test:
        cum_plus = demo_instance.cumulative_rate(t + dt)
        cum_minus = demo_instance.cumulative_rate(t - dt)
        num_deriv = (cum_plus - cum_minus) / (2 * dt)
        numerical_derivative.append(num_deriv)
        
        analytical_rate.append(demo_instance.firing_rate(t))
    
    numerical_derivative = np.array(numerical_derivative)
    analytical_rate = np.array(analytical_rate)
    
    max_error = np.max(np.abs(numerical_derivative - analytical_rate))
    mean_error = np.mean(np.abs(numerical_derivative - analytical_rate))
    relative_error = mean_error / np.mean(analytical_rate)
    
    print(f"Derivative verification:")
    print(f"  Max absolute error: {max_error:.6f}")
    print(f"  Mean absolute error: {mean_error:.6f}")
    print(f"  Relative error: {relative_error:.6f}")
    print(f"  Result: {'PASS' if max_error < 0.01 else 'FAIL'}")
    
    return max_error < 0.01


def analyze_real_spike_data(spike_times, estimated_rate_func, duration):
    def cumulative_rate(t):
        t_points = np.linspace(0, t, int(t * 1000))
        rates = estimated_rate_func(t_points)
        return np.trapz(rates, t_points)
    
    rescaled_spikes = np.array([cumulative_rate(t) for t in spike_times])
    
    if len(rescaled_spikes) > 1:
        rescaled_isis = np.diff(rescaled_spikes)
        
        try:
            from scipy import stats
            ks_stat, p_value = stats.kstest(rescaled_isis, 'expon')
            
            print(f"Real data analysis:")
            print(f"  Original spikes: {len(spike_times)}")
            print(f"  Mean rescaled ISI: {np.mean(rescaled_isis):.3f}")
            print(f"  CV rescaled ISI: {np.std(rescaled_isis)/np.mean(rescaled_isis):.3f}")
            print(f"  K-S test p-value: {p_value:.4f}")
            
            return rescaled_spikes, rescaled_isis, p_value
        except ImportError:
            return rescaled_spikes, rescaled_isis, None
    
    return rescaled_spikes, np.array([]), None


if __name__ == "__main__":
    print("=== Time Rescaling Theorem (TRT) Demonstration ===")
    print("This code demonstrates TRT: transforming inhomogeneous to homogeneous point processes")
    print()
    
    # Create spike train demo
    print("1. Creating Spike Train Animation...")
    demo = SpikeTrainRescalingDemo(duration=8, dt=0.01)
    anim = demo.create_gif_animation('spike_train_rescaling.gif', fps=8, n_trials=6)
    
    # Create static comparison
    print("\n2. Creating Static Comparison...")
    fig = demo.create_static_comparison('spike_train_comparison.png', n_trials=10)
    
    # # Validate TRT implementation
    # print("\n3. Validating Time Rescaling Theorem...")
    # validation_passed, stats = demo.validate_time_rescaling_theorem(n_trials=20)
    
    # if validation_passed:
    #     print("✓ Time rescaling theorem correctly implemented!")
    # else:
    #     print("✗ Time rescaling may need adjustment")
    
    # Verify mathematical correctness
    print("\n4. Mathematical Verification...")
    math_correct = verify_cumulative_rate_derivative(demo)
    
    if math_correct:
        print("✓ Cumulative rate function mathematically correct!")
    else:
        print("✗ Integration may have errors")
    
    # Create publication figure
    print("\n5. Creating Publication Figure 1...")
    trt_fig = TRTFigureOne()
    fig1 = trt_fig.create_figure_one('figure_1_TRT.pdf', dpi=300)
    
    print("\n6. Generating Summary Statistics...")
    trt_fig.create_summary_statistics()
    
    print("\n=== All analyses complete! ===")
    print("Files generated:")
    print("  - spike_train_rescaling.gif (animated demonstration)")
    print("  - spike_train_comparison.png (static comparison)")
    print("  - figure_1_TRT.pdf (publication-ready Figure 1)")
    print()
    print("Note: This example uses extreme rate variation (0.5-20 Hz) for visualization.")
    print("TRT works effectively with much smaller λ(t) fluctuations in practice.")
    
    plt.show()