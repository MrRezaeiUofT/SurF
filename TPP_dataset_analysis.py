import pickle
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
from scipy import stats
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

class DatasetAnalyzer:
    """Analyze TPP datasets for distribution comparisons"""
    
    def __init__(self, data_dir='./data'):
        self.data_dir = data_dir
        self.datasets = ['taxi', 'amazon', 'retweet', 'stackoverflow', 'taobao', 'earthquake']
        self.dataset_stats = {}
        
    def load_dataset(self, dataset_name):
        """Load train, dev, and test data for a dataset"""
        print(f"Loading {dataset_name}...")
        
        train_path = os.path.join(self.data_dir, dataset_name, 'train.pkl')
        dev_path = os.path.join(self.data_dir, dataset_name, 'dev.pkl')
        test_path = os.path.join(self.data_dir, dataset_name, 'test.pkl')
        
        load_kwargs = {'encoding': 'latin1'} if dataset_name == 'retweet' else {}
        
        try:
            with open(train_path, 'rb') as f:
                train_dict = pickle.load(f, **load_kwargs)
            with open(dev_path, 'rb') as f:
                dev_dict = pickle.load(f, **load_kwargs)
            with open(test_path, 'rb') as f:
                test_dict = pickle.load(f, **load_kwargs)
            
            # Extract sequences
            train_data = train_dict.get('train', train_dict.get('sequences', []))
            dev_data = dev_dict.get('dev', dev_dict.get('valid', dev_dict.get('sequences', [])))
            test_data = test_dict.get('test', test_dict.get('sequences', []))
            
            # Get number of event types
            num_types = train_dict.get('dim_process', 
                                      dev_dict.get('dim_process', 
                                                  test_dict.get('dim_process', 10)))
            
            return {
                'train': train_data,
                'dev': dev_data,
                'test': test_data,
                'num_event_types': num_types
            }
        except Exception as e:
            print(f"Error loading {dataset_name}: {e}")
            return None
    
    def extract_statistics(self, sequences, dataset_name):
        """Extract times, types, and inter-arrival times from sequences"""
        all_times = []
        all_types = []
        all_inter_times = []
        sequence_lengths = []
        sequence_durations = []
        
        for seq in sequences:
            if isinstance(seq, list) and len(seq) > 0:
                times = []
                types = []
                
                for event in seq:
                    if isinstance(event, dict):
                        time_val = event.get('time_since_start', 
                                           event.get('time', 
                                                   event.get('timestamp', 
                                                           event.get('t', 0.0))))
                        type_val = event.get('type_event',
                                           event.get('event_type',
                                                   event.get('type',
                                                           event.get('mark', 1))))
                    elif isinstance(event, (list, tuple)) and len(event) >= 2:
                        time_val = float(event[0])
                        type_val = int(event[1])
                    else:
                        continue
                    
                    times.append(float(time_val))
                    types.append(int(type_val))
                
                if len(times) > 1:
                    all_times.extend(times)
                    all_types.extend(types)
                    sequence_lengths.append(len(times))
                    sequence_durations.append(max(times) - min(times))
                    
                    # Calculate inter-arrival times
                    inter_times = np.diff(times)
                    all_inter_times.extend(inter_times[inter_times > 0])
        
        return {
            'times': np.array(all_times),
            'types': np.array(all_types),
            'inter_times': np.array(all_inter_times),
            'sequence_lengths': np.array(sequence_lengths),
            'sequence_durations': np.array(sequence_durations)
        }
    
    def analyze_all_datasets(self):
        """Analyze all datasets and store statistics"""
        for dataset_name in self.datasets:
            data = self.load_dataset(dataset_name)
            
            if data is None:
                continue
            
            # Combine all splits for comprehensive analysis
            all_sequences = data['train'] + data['dev'] + data['test']
            
            stats = self.extract_statistics(all_sequences, dataset_name)
            stats['num_sequences'] = len(all_sequences)
            stats['num_event_types'] = data['num_event_types']
            stats['num_events'] = len(stats['times'])
            
            self.dataset_stats[dataset_name] = stats
            
            print(f"{dataset_name}: {stats['num_sequences']} sequences, "
                  f"{stats['num_events']} events, "
                  f"{stats['num_event_types']} types")
    
    def create_comparison_plots(self, save_dir='./analysis_results'):
        """Create comprehensive comparison visualizations"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        colors = plt.cm.Set2(np.linspace(0, 1, len(self.datasets)))
        
        # Create master figure with all comparisons
        fig = plt.figure(figsize=(20, 24))
        fig.suptitle('Temporal Point Process Dataset Comparison', fontsize=20, fontweight='bold', y=0.995)
        
        # 1. Inter-arrival Time Distributions (Linear)
        ax1 = plt.subplot(4, 3, 1)
        for i, (dataset_name, stats) in enumerate(self.dataset_stats.items()):
            inter_times = stats['inter_times']
            if len(inter_times) > 0:
                # Filter extreme outliers for better visualization
                filtered = inter_times[inter_times < np.percentile(inter_times, 95)]
                ax1.hist(filtered, bins=50, alpha=0.5, density=True, 
                        label=dataset_name, color=colors[i])
        ax1.set_xlabel('Inter-arrival Time', fontweight='bold')
        ax1.set_ylabel('Density', fontweight='bold')
        ax1.set_title('Inter-arrival Time Distributions (Linear)', fontweight='bold')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # 2. Inter-arrival Time Distributions (Log)
        ax2 = plt.subplot(4, 3, 2)
        for i, (dataset_name, stats) in enumerate(self.dataset_stats.items()):
            inter_times = stats['inter_times']
            if len(inter_times) > 0:
                log_inter = np.log(inter_times + 1e-8)
                ax2.hist(log_inter, bins=50, alpha=0.5, density=True, 
                        label=dataset_name, color=colors[i])
        ax2.set_xlabel('Log Inter-arrival Time', fontweight='bold')
        ax2.set_ylabel('Density', fontweight='bold')
        ax2.set_title('Log Inter-arrival Time Distributions', fontweight='bold')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # 3. Cumulative Distribution of Inter-arrival Times
        ax3 = plt.subplot(4, 3, 3)
        for i, (dataset_name, stats) in enumerate(self.dataset_stats.items()):
            inter_times = stats['inter_times']
            if len(inter_times) > 0:
                sorted_times = np.sort(inter_times)
                cdf = np.arange(1, len(sorted_times) + 1) / len(sorted_times)
                ax3.plot(sorted_times, cdf, label=dataset_name, 
                        color=colors[i], linewidth=2, alpha=0.8)
        ax3.set_xlabel('Inter-arrival Time', fontweight='bold')
        ax3.set_ylabel('Cumulative Probability', fontweight='bold')
        ax3.set_title('CDF of Inter-arrival Times', fontweight='bold')
        ax3.set_xscale('log')
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        # 4. Event Type Distributions
        ax4 = plt.subplot(4, 3, 4)
        bar_width = 0.8 / len(self.datasets)
        for i, (dataset_name, stats) in enumerate(self.dataset_stats.items()):
            types = stats['types']
            if len(types) > 0:
                type_counts = Counter(types)
                sorted_types = sorted(type_counts.keys())
                counts = [type_counts[t] for t in sorted_types]
                probs = np.array(counts) / sum(counts)
                
                x_pos = np.arange(len(sorted_types)) + i * bar_width
                ax4.bar(x_pos, probs, bar_width, alpha=0.7, 
                       label=dataset_name, color=colors[i])
        ax4.set_xlabel('Event Type', fontweight='bold')
        ax4.set_ylabel('Probability', fontweight='bold')
        ax4.set_title('Event Type Distributions', fontweight='bold')
        ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3, axis='y')
        
        # 5. Sequence Length Distributions
        ax5 = plt.subplot(4, 3, 5)
        for i, (dataset_name, stats) in enumerate(self.dataset_stats.items()):
            lengths = stats['sequence_lengths']
            if len(lengths) > 0:
                ax5.hist(lengths, bins=30, alpha=0.5, density=True, 
                        label=dataset_name, color=colors[i])
        ax5.set_xlabel('Sequence Length', fontweight='bold')
        ax5.set_ylabel('Density', fontweight='bold')
        ax5.set_title('Sequence Length Distributions', fontweight='bold')
        ax5.legend(fontsize=8)
        ax5.grid(True, alpha=0.3)
        
        # 6. Sequence Duration Distributions
        ax6 = plt.subplot(4, 3, 6)
        for i, (dataset_name, stats) in enumerate(self.dataset_stats.items()):
            durations = stats['sequence_durations']
            if len(durations) > 0:
                filtered_dur = durations[durations < np.percentile(durations, 95)]
                ax6.hist(filtered_dur, bins=30, alpha=0.5, density=True, 
                        label=dataset_name, color=colors[i])
        ax6.set_xlabel('Sequence Duration', fontweight='bold')
        ax6.set_ylabel('Density', fontweight='bold')
        ax6.set_title('Sequence Duration Distributions', fontweight='bold')
        ax6.legend(fontsize=8)
        ax6.grid(True, alpha=0.3)
        
        # 7. Box Plot: Inter-arrival Times
        ax7 = plt.subplot(4, 3, 7)
        box_data = []
        box_labels = []
        for dataset_name, stats in self.dataset_stats.items():
            inter_times = stats['inter_times']
            if len(inter_times) > 0:
                # Filter extreme outliers
                filtered = inter_times[inter_times < np.percentile(inter_times, 90)]
                box_data.append(filtered)
                box_labels.append(dataset_name)
        bp = ax7.boxplot(box_data, labels=box_labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax7.set_ylabel('Inter-arrival Time', fontweight='bold')
        ax7.set_title('Inter-arrival Time Box Plot', fontweight='bold')
        ax7.tick_params(axis='x', rotation=45)
        ax7.grid(True, alpha=0.3, axis='y')
        
        # 8. Box Plot: Sequence Lengths
        ax8 = plt.subplot(4, 3, 8)
        box_data = []
        for dataset_name, stats in self.dataset_stats.items():
            lengths = stats['sequence_lengths']
            if len(lengths) > 0:
                box_data.append(lengths)
        bp = ax8.boxplot(box_data, labels=box_labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax8.set_ylabel('Sequence Length', fontweight='bold')
        ax8.set_title('Sequence Length Box Plot', fontweight='bold')
        ax8.tick_params(axis='x', rotation=45)
        ax8.grid(True, alpha=0.3, axis='y')
        
        # 9. Event Rate Over Time (normalized)
        ax9 = plt.subplot(4, 3, 9)
        for i, (dataset_name, stats) in enumerate(self.dataset_stats.items()):
            times = stats['times']
            if len(times) > 0:
                # Normalize times to [0, 1]
                normalized_times = (times - times.min()) / (times.max() - times.min() + 1e-8)
                bins = np.linspace(0, 1, 50)
                counts, _ = np.histogram(normalized_times, bins=bins)
                rates = counts / (len(times) * (bins[1] - bins[0]))
                ax9.plot(bins[:-1], rates, label=dataset_name, 
                        color=colors[i], linewidth=2, alpha=0.8)
        ax9.set_xlabel('Normalized Time', fontweight='bold')
        ax9.set_ylabel('Event Rate', fontweight='bold')
        ax9.set_title('Event Rate Over Time (Normalized)', fontweight='bold')
        ax9.legend(fontsize=8)
        ax9.grid(True, alpha=0.3)
        
        # 10. Type Entropy Comparison
        ax10 = plt.subplot(4, 3, 10)
        entropies = []
        for dataset_name, stats in self.dataset_stats.items():
            types = stats['types']
            if len(types) > 0:
                type_counts = Counter(types)
                probs = np.array(list(type_counts.values())) / len(types)
                entropy = -np.sum(probs * np.log(probs + 1e-8))
                entropies.append(entropy)
            else:
                entropies.append(0)
        ax10.bar(range(len(self.datasets)), entropies, color=colors, alpha=0.7)
        ax10.set_xticks(range(len(self.datasets)))
        ax10.set_xticklabels(list(self.dataset_stats.keys()), rotation=45)
        ax10.set_ylabel('Entropy (nats)', fontweight='bold')
        ax10.set_title('Event Type Entropy', fontweight='bold')
        ax10.grid(True, alpha=0.3, axis='y')
        
        # 11. Coefficient of Variation
        ax11 = plt.subplot(4, 3, 11)
        cvs = []
        for dataset_name, stats in self.dataset_stats.items():
            inter_times = stats['inter_times']
            if len(inter_times) > 0:
                cv = np.std(inter_times) / (np.mean(inter_times) + 1e-8)
                cvs.append(cv)
            else:
                cvs.append(0)
        ax11.bar(range(len(self.datasets)), cvs, color=colors, alpha=0.7)
        ax11.set_xticks(range(len(self.datasets)))
        ax11.set_xticklabels(list(self.dataset_stats.keys()), rotation=45)
        ax11.set_ylabel('CV', fontweight='bold')
        ax11.set_title('Coefficient of Variation (Inter-arrival)', fontweight='bold')
        ax11.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Exponential (CV=1)')
        ax11.legend(fontsize=8)
        ax11.grid(True, alpha=0.3, axis='y')
        
        # 12. Summary Statistics Table
        ax12 = plt.subplot(4, 3, 12)
        ax12.axis('off')
        
        summary_data = []
        headers = ['Dataset', '# Seq', '# Events', '# Types', 'Mean Δt', 'Median Δt']
        
        for dataset_name, stats in self.dataset_stats.items():
            inter_times = stats['inter_times']
            summary_data.append([
                dataset_name,
                f"{stats['num_sequences']:,}",
                f"{stats['num_events']:,}",
                f"{stats['num_event_types']}",
                f"{np.mean(inter_times):.2f}" if len(inter_times) > 0 else "N/A",
                f"{np.median(inter_times):.2f}" if len(inter_times) > 0 else "N/A"
            ])
        
        table = ax12.table(cellText=summary_data, colLabels=headers,
                          cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 2)
        
        # Color table rows
        for i in range(len(summary_data)):
            for j in range(len(headers)):
                table[(i+1, j)].set_facecolor(colors[i])
                table[(i+1, j)].set_alpha(0.3)
        
        ax12.set_title('Summary Statistics', fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'dataset_comparison_comprehensive.png'), 
                   dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(save_dir, 'dataset_comparison_comprehensive.svg'), 
                   format='svg')
        plt.close()
        
        print(f"\nComprehensive comparison plot saved to {save_dir}")
    
    def print_statistical_summary(self):
        """Print detailed statistical summary for all datasets"""
        print("\n" + "="*100)
        print("DETAILED STATISTICAL SUMMARY")
        print("="*100)
        
        for dataset_name, stats in self.dataset_stats.items():
            print(f"\n{dataset_name.upper()}")
            print("-" * 100)
            
            inter_times = stats['inter_times']
            types = stats['types']
            lengths = stats['sequence_lengths']
            durations = stats['sequence_durations']
            
            print(f"  Sequences: {stats['num_sequences']:,}")
            print(f"  Total Events: {stats['num_events']:,}")
            print(f"  Event Types: {stats['num_event_types']}")
            print(f"  Avg Sequence Length: {np.mean(lengths):.2f} ± {np.std(lengths):.2f}")
            print(f"  Avg Sequence Duration: {np.mean(durations):.2f} ± {np.std(durations):.2f}")
            
            if len(inter_times) > 0:
                print(f"\n  Inter-arrival Times:")
                print(f"    Mean: {np.mean(inter_times):.4f}")
                print(f"    Median: {np.median(inter_times):.4f}")
                print(f"    Std: {np.std(inter_times):.4f}")
                print(f"    Min: {np.min(inter_times):.4f}")
                print(f"    Max: {np.max(inter_times):.4f}")
                print(f"    CV: {np.std(inter_times) / np.mean(inter_times):.4f}")
                
                # Fit exponential distribution
                try:
                    shape, loc, scale = stats.lognorm.fit(inter_times, floc=0)
                    print(f"    Log-normal fit: shape={shape:.3f}, scale={scale:.3f}")
                except:
                    pass
            
            if len(types) > 0:
                type_counts = Counter(types)
                probs = np.array(list(type_counts.values())) / len(types)
                entropy = -np.sum(probs * np.log(probs + 1e-8))
                
                print(f"\n  Event Types:")
                print(f"    Entropy: {entropy:.4f} nats")
                print(f"    Most common: {type_counts.most_common(3)}")
                print(f"    Least common: {sorted(type_counts.items(), key=lambda x: x[1])[:3]}")


def main():
    """Main analysis function"""
    # Initialize analyzer
    analyzer = DatasetAnalyzer(data_dir='../data')
    
    # Analyze all datasets
    analyzer.analyze_all_datasets()
    
    # Create visualizations
    analyzer.create_comparison_plots(save_dir='./dataset_analysis')
    
    # Print statistical summary
    analyzer.print_statistical_summary()
    
    print("\n" + "="*100)
    print("ANALYSIS COMPLETE!")
    print("="*100)
    print("Results saved to: ./dataset_analysis/")


if __name__ == "__main__":
    main()